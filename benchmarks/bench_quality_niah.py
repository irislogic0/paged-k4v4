import functools
import random
import uuid
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.cache_utils import DynamicCache
from k4v4_attention import PagedK4V4LayerCache, paged_k4v4_forward
from k4v4_attention.sparse_kernel import select_top_pages_fused


def build_multi_key_niah(num_needles: int = 4, filler_repeats: int = 130):
    needles = {
        f"ALPHA-{random.randint(1000, 9999)}": str(uuid.uuid4())[:8].upper()
        for _ in range(num_needles)
    }
    filler = (
        "The architectural design of distributed memory systems relies on predictable "
        "cache line alignment, asynchronous DMA transfers, and minimizing host-device "
        "synchronization barriers across streaming multiprocessors. "
    )
    chunks = [filler for _ in range(filler_repeats)]
    for pos, (k, v) in zip([int(filler_repeats * p) for p in (0.15, 0.40, 0.65, 0.85)], needles.items()):
        chunks.insert(pos, f"\n[CONFIDENTIAL RECORD: The secret passkey for {k} is {v}.]\n")
    context = "".join(chunks)
    keys_str = ", ".join(needles.keys())
    prompt = (
        f"<|im_start|>system\nYou are a precise assistant. Extract exact passkeys from the text.<|im_end|>\n"
        f"<|im_start|>user\nRead the following technical log carefully:\n\n{context}\n\n"
        f"List the exact secret passkeys for these keys: {keys_str}. Format: KEY: PASSKEY.<|im_end|>\n<|im_start|>assistant\n"
    )
    return prompt, needles


def evaluate_niah(model, tokenizer, prompt: str, expected_needles: dict, keep_ratio: float = 1.0):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    seq_len = inputs.input_ids.shape[1]
    orig_forwards = {}
    caches = {}
    seen_tokens = {}

    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        orig_forwards[layer_idx] = attn.forward
        seen_tokens[layer_idx] = 0
        caches[layer_idx] = PagedK4V4LayerCache(
            max_blocks=max(256, (seq_len // 64) + 16),
            num_kv_heads=attn.config.num_key_value_heads,
            head_dim=attn.head_dim,
            block_size=64,
            device="cuda",
        )

        def make_k4_forward(l_idx, orig_fn, attn_mod):
            @functools.wraps(orig_fn)
            def k4_forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
                bsz, q_len, _ = hidden_states.size()
                num_heads = attn_mod.config.num_attention_heads
                num_kv_heads = attn_mod.config.num_key_value_heads
                head_dim = attn_mod.head_dim
                scale = head_dim ** -0.5
                c = caches[l_idx]

                q = attn_mod.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
                k = attn_mod.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                v = attn_mod.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

                start_pos = seen_tokens[l_idx]
                pos_ids = torch.arange(start_pos, start_pos + q_len, device="cuda").unsqueeze(0)
                cos, sin = model.model.rotary_emb(hidden_states, pos_ids)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                seen_tokens[l_idx] += q_len

                if q_len > 1:
                    for t in range(q_len):
                        _ = c.append_and_attend(q[:, :, t:t+1, :], k[:, :, t:t+1, :], v[:, :, t:t+1, :])
                    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                else:
                    if keep_ratio >= 0.999:
                        out = c.append_and_attend(q, k, v)
                    else:
                        _ = c.append_and_attend(q, k, v)
                        q_3d = q.squeeze(2).contiguous()
                        lens_q = torch.tensor([c.quantized_tokens], dtype=torch.int32, device="cuda")
                        sparse_bt, sparse_lens = select_top_pages_fused(
                            q_3d, c.Kmean, c.Krad, c.BT[:, :c.num_pages], lens_q,
                            keep_ratio=keep_ratio, min_pages=8
                        )
                        out_sparse, lse_sparse = paged_k4v4_forward(
                            q_3d, c.Kp, c.Ksc, c.Kzr, c.Vp, c.Vsc, c.Vzr,
                            sparse_bt, sparse_lens, return_lse=True
                        )
                        if c.res_k.shape[2] > 0:
                            kt = c.res_k.repeat_interleave(num_heads // num_kv_heads, dim=1)
                            vt = c.res_v.repeat_interleave(num_heads // num_kv_heads, dim=1)
                            scores = torch.matmul(q.float(), kt.float().transpose(-2, -1)) * scale
                            lse_res = torch.logsumexp(scores, dim=-1).squeeze(-1)
                            out_res = torch.matmul(torch.softmax(scores, dim=-1), vt.float()).squeeze(2)
                            m = torch.maximum(lse_sparse.float(), lse_res)
                            w1 = torch.exp(lse_sparse.float() - m).unsqueeze(-1)
                            w2 = torch.exp(lse_res - m).unsqueeze(-1)
                            out_sparse = ((out_sparse.float() * w1 + out_res * w2) / (w1 + w2)).to(q.dtype)
                        out = out_sparse.unsqueeze(2)

                out = out.transpose(1, 2).contiguous().view(bsz, q_len, num_heads * head_dim)
                return attn_mod.o_proj(out), None
            return k4_forward

        attn.forward = make_k4_forward(layer_idx, orig_forwards[layer_idx], attn)

    class DummyPassthroughCache(DynamicCache):
        def __init__(self):
            super().__init__()
            self._seen = 0
        def get_seq_length(self, layer_idx=0):
            return self._seen
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            if layer_idx == 0:
                self._seen += key_states.shape[-2]
            return key_states, value_states

    try:
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=90, do_sample=False, past_key_values=DummyPassthroughCache())
        ans = tokenizer.decode(out_ids[0][seq_len:], skip_special_tokens=True)
        hits = sum(1 for v in expected_needles.values() if v in ans)
        return hits, len(expected_needles), ans.strip()
    finally:
        for layer_idx, layer in enumerate(model.model.layers):
            layer.self_attn.forward = orig_forwards[layer_idx]


if __name__ == "__main__":
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda").eval()

    random.seed(42)
    prompt, needles = build_multi_key_niah(num_needles=4, filler_repeats=130)
    print(f"Multi-Key NIAH Evaluation | Target keys: {needles}\n")

    for kr in (1.00, 0.40, 0.20):
        hits, total, ans = evaluate_niah(model, tokenizer, prompt, needles, keep_ratio=kr)
        tag = "Dense K4V4 (100%)" if kr >= 0.999 else f"Block-Sparse + Sink ({int(kr*100)}%)"
        print(f"{tag:26s} | Recall: {hits}/{total} ({hits/total*100:.0f}%) | {ans.replace(chr(10), ' ')}")
