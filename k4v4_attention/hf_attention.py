import math
import torch
import torch.nn.functional as F
from typing import Optional, Tuple
from .combine import paged_k4v4_forward
from . import hf_cache
from .hf_cache import K4V4DynamicCache


def k4v4_sdpa_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    past_key_values = kwargs.get("past_key_values", None)
    if past_key_values is None:
        past_key_values = kwargs.get("past_key_value", None)
    if past_key_values is None:
        past_key_values = hf_cache._ACTIVE_K4V4_CACHE

    layer_idx = getattr(module, "layer_idx", None)
    q_len = query.shape[2]
    scale = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])

    if isinstance(past_key_values, K4V4DynamicCache) and layer_idx is not None and q_len == 1:
        Kp, Ksc, Kzr, Vp, Vsc, Vzr, bt, seq_lens, fp16_k, fp16_v = past_key_values.get_layer_tensors(layer_idx)
        has_quant = (Kp is not None and seq_lens is not None and int(seq_lens.max().item()) > 0)

        q_rot = past_key_values.rotate_q(query)

        fp16_k_list, fp16_v_list = [], []
        if past_key_values.sink_k[layer_idx] is not None:
            fp16_k_list.append(past_key_values.sink_k[layer_idx])
            fp16_v_list.append(past_key_values.sink_v[layer_idx])
        if fp16_k is not None and fp16_k.shape[2] > 0:
            fp16_k_list.append(fp16_k)
            fp16_v_list.append(fp16_v)

        out_r, lse_r = None, None
        if fp16_k_list:
            k_rem = torch.cat(fp16_k_list, dim=2)
            v_rem = torch.cat(fp16_v_list, dim=2)
            Hq = q_rot.shape[1]
            Hkv = k_rem.shape[1]
            G = Hq // Hkv
            k_rep = k_rem.repeat_interleave(G, dim=1) if G > 1 else k_rem
            v_rep = v_rem.repeat_interleave(G, dim=1) if G > 1 else v_rem

            scores_r = torch.matmul(q_rot.float(), k_rep.float().transpose(-2, -1)) * scale
            lse_r = torch.logsumexp(scores_r, dim=-1).squeeze(-1)
            probs_r = torch.exp(scores_r - lse_r.unsqueeze(-1).unsqueeze(-1))
            out_r = torch.matmul(probs_r, v_rep.float())

        if has_quant:
            q_3d = q_rot.squeeze(2)
            out_q, lse_q = paged_k4v4_forward(
                q_3d, Kp, Ksc, Kzr, Vp, Vsc, Vzr, bt, seq_lens, return_lse=True
            )
            out_q = out_q.unsqueeze(2)

            if out_r is not None:
                m = torch.maximum(lse_q, lse_r)
                w_q = torch.exp(lse_q - m).unsqueeze(-1).unsqueeze(-1)
                w_r = torch.exp(lse_r - m).unsqueeze(-1).unsqueeze(-1)
                out_combined = ((out_q.float() * w_q + out_r * w_r) / (w_q + w_r)).to(query.dtype)
            else:
                out_combined = out_q
        else:
            out_combined = out_r.to(query.dtype)

        out_unrot = past_key_values.unrotate_out(out_combined)
        return out_unrot.transpose(1, 2).contiguous(), None

    causal = is_causal if is_causal is not None else (q_len > 1 and attention_mask is None)
    attn_output = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scale,
        is_causal=causal,
        enable_gqa=True,
    )
    return attn_output.transpose(1, 2).contiguous(), None


def register_paged_k4v4(model=None):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS["paged_k4v4"] = k4v4_sdpa_attention_forward
    if model is not None and hasattr(model, "config"):
        model.config._attn_implementation = "paged_k4v4"
    return model
