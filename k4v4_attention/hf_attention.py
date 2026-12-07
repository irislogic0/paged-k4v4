import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from .kernel import paged_k4v4_gqa_kernel
from .combine import reduce_splits_kernel, _select_optimal_splits
from .hf_cache import K4V4DynamicCache, get_hadamard_matrix


def paged_k4v4_attention_forward(
	module: torch.nn.Module,
	query: torch.Tensor,
	key: torch.Tensor,
	value: torch.Tensor,
	attention_mask: torch.Tensor | None,
	scaling: float,
	dropout: float = 0.0,
	**kwargs,
):
	past_key_values = kwargs.get("k4v4_cache", kwargs.get("past_key_values", None))
	layer_idx = module.layer_idx

	if not isinstance(past_key_values, K4V4DynamicCache):
		return ALL_ATTENTION_FUNCTIONS["sdpa"](
			module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
		)

	st = past_key_values.layers_state[layer_idx]
	B_orig = query.shape[0]
	B = st['batch_size']
	S_q = query.shape[2]
	D = query.shape[3]
	Hkv = key.shape[1]
	Hq = (B_orig * query.shape[1]) // B
	G = Hq // Hkv

	# 1. Faza PREFILL (S_q > 1): delegujemy dokładnie do wbudowanego sdpa (z jego pack_gqa i is_causal)
	if S_q > 1:
		return ALL_ATTENTION_FUNCTIONS["sdpa"](
			module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
		)

	# 2. Faza DECODE (S_q == 1): rozpakowujemy query z (B*Hkv, G, 1, D) na (B, Hq, D)
	q_unpacked = query.reshape(B, Hq, D).contiguous()
	q_dec = past_key_values.rotate_q(q_unpacked).contiguous()
	key = key.contiguous()
	value = value.contiguous()

	num_pages = st['num_pages']
	q_tokens = st['quantized_tokens']

	if num_pages == 0:
		if past_key_values.use_hadamard:
			H = get_hadamard_matrix(D, key.device, key.dtype)
			rk_rot = key @ H
			rv_rot = value @ H
		else:
			rk_rot, rv_rot = key, value
		out = F.scaled_dot_product_attention(
			q_dec.unsqueeze(2), rk_rot, rv_rot,
			scale=scaling, enable_gqa=True,
		).squeeze(2)
		out = past_key_values.unrotate_out(out)
		return out.reshape(B_orig, 1, query.shape[1], D).contiguous(), None

	BLK = past_key_values.block_size
	bt_slice = st['BT'][:, :num_pages].contiguous()
	lens_tensor = torch.full((B,), q_tokens, dtype=torch.int32, device=q_dec.device)
	num_splits = _select_optimal_splits(B, Hkv, num_pages, q_dec.device)

	res_len = key.shape[2]
	total_splits = num_splits + (1 if res_len > 0 else 0)
	pad_splits = 1 << (total_splits - 1).bit_length()

	Out = torch.zeros((B, Hq, pad_splits, D), dtype=torch.float32, device=q_dec.device)
	M = torch.full((B, Hq, pad_splits), -float('inf'), dtype=torch.float32, device=q_dec.device)
	L_buf = torch.zeros((B, Hq, pad_splits), dtype=torch.float32, device=q_dec.device)

	paged_k4v4_gqa_kernel[(B, Hkv, num_splits)](
		q_dec, st['Kp'], st['Ksc'], st['Kzr'],
		st['Vp'], st['Vsc'], st['Vzr'],
		bt_slice, lens_tensor, Out, M, L_buf, scaling,
		q_dec.stride(0), q_dec.stride(1), q_dec.stride(2),
		st['Kp'].stride(0), st['Kp'].stride(1), st['Kp'].stride(2), st['Kp'].stride(3),
		st['Ksc'].stride(0), st['Ksc'].stride(1), st['Ksc'].stride(2),
		st['Vp'].stride(0), st['Vp'].stride(1), st['Vp'].stride(2), st['Vp'].stride(3),
		st['Vsc'].stride(0), st['Vsc'].stride(1), st['Vsc'].stride(2), st['Vsc'].stride(3),
		bt_slice.stride(0), bt_slice.stride(1),
		Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
		M.stride(0), M.stride(1), M.stride(2),
		G=G, D=D, BLK=BLK, SPLITS=num_splits,
	)

	if res_len > 0:
		if past_key_values.use_hadamard:
			H = get_hadamard_matrix(D, key.device, key.dtype)
			rk_rot = (key @ H).repeat_interleave(G, dim=1)
			rv_rot = (value @ H).repeat_interleave(G, dim=1)
		else:
			rk_rot = key.repeat_interleave(G, dim=1)
			rv_rot = value.repeat_interleave(G, dim=1)

		scores = torch.matmul(q_dec.unsqueeze(2).float(), rk_rot.transpose(-1, -2).float()).squeeze(2) * scaling
		m_res = scores.max(dim=-1).values
		p_res = torch.exp(scores - m_res.unsqueeze(-1))
		l_res = p_res.sum(dim=-1)
		out_res = torch.matmul(p_res.unsqueeze(2), rv_rot.float()).squeeze(2)

		Out[:, :, num_splits, :] = out_res
		M[:, :, num_splits] = m_res
		L_buf[:, :, num_splits] = l_res

	Out_v = Out[:, :, :total_splits, :]
	M_v = M[:, :, :total_splits]
	L_v = L_buf[:, :, :total_splits]
	m_max = M_v.max(dim=-1, keepdim=True).values
	scaled_exp = torch.exp(M_v - m_max)
	sum_l = (L_v * scaled_exp).sum(dim=-1, keepdim=True).clamp_min(1e-9)
	alpha = (scaled_exp / sum_l).unsqueeze(-1)
	Final_Out = (Out_v * alpha).sum(dim=2).to(q_dec.dtype)

	Final_Out = past_key_values.unrotate_out(Final_Out)
	return Final_Out.reshape(B_orig, 1, query.shape[1], D).contiguous(), None


def register_paged_k4v4():
	ALL_ATTENTION_FUNCTIONS["paged_k4v4"] = paged_k4v4_attention_forward
