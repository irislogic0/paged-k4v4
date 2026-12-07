import math
import torch
import triton
import triton.language as tl
from .kernel import paged_k4v4_gqa_kernel

_SM_COUNT_CACHE: dict[int, int] = {}

def _get_num_sms(device: torch.device) -> int:
	idx = device.index if device.index is not None else torch.cuda.current_device()
	if idx not in _SM_COUNT_CACHE:
		_SM_COUNT_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
	return _SM_COUNT_CACHE[idx]

@triton.jit
def reduce_splits_kernel(
	Part_Out, Part_M, Part_L, Final_Out,
	sob, soh, sos, sod,
	smb, smh, sms,
	sfob, sfoh, sfod,
	D: tl.constexpr,
	SPLITS: tl.constexpr,
):
	b, hq = tl.program_id(0), tl.program_id(1)
	offs_s = tl.arange(0, SPLITS)
	offs_d = tl.arange(0, D)

	m = tl.load(Part_M + b * smb + hq * smh + offs_s * sms)
	l = tl.load(Part_L + b * smb + hq * smh + offs_s * sms)
	out = tl.load(Part_Out + b * sob + hq * soh + offs_s[:, None] * sos + offs_d[None, :] * sod)

	m_max = tl.max(m, axis=0)
	valid = m_max > -float('inf')

	scaled_exp = tl.where(valid & (m > -float('inf')), tl.exp(m - m_max), 0.0)
	sum_l = tl.maximum(tl.sum(l * scaled_exp, axis=0), 1e-9)
	alpha = tl.where(valid, scaled_exp / sum_l, 0.0)

	acc = tl.sum(out * alpha[:, None], axis=0)
	tl.store(Final_Out + b * sfob + hq * sfoh + offs_d * sfod, acc)

@triton.jit
def norm_single_split_kernel(
	Part_Out, Part_L, Final_Out,
	sob, soh, sod,
	smb, smh,
	sfob, sfoh, sfod,
	D: tl.constexpr,
):
	b, hq = tl.program_id(0), tl.program_id(1)
	offs_d = tl.arange(0, D)

	l = tl.load(Part_L + b * smb + hq * smh)
	out = tl.load(Part_Out + b * sob + hq * soh + offs_d * sod)

	inv_l = tl.where(l > 1e-9, 1.0 / l, 0.0)
	tl.store(Final_Out + b * sfob + hq * sfoh + offs_d * sfod, out * inv_l)

def _select_optimal_splits(batch_size: int, num_kv_heads: int, max_blocks: int, device: torch.device) -> int:
	if max_blocks <= 1:
		return 1
	num_sms = _get_num_sms(device)
	total_programs = batch_size * num_kv_heads
	target_splits = max(1, min(64, max_blocks, (num_sms * 2) // max(1, total_programs)))
	splits = 1 << (target_splits.bit_length() - 1)
	return max(1, min(splits, 64))

def paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits: int = None):
	B, Hq, D = q.shape
	Hkv, BLK = Kp.shape[1], Kp.shape[2]
	G = Hq // Hkv

	if num_splits is None:
		max_blocks = BT.shape[1]
		num_splits = _select_optimal_splits(B, Hkv, max_blocks, q.device)

	Out = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=q.device)
	M = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
	L_buf = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
	Final_Out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)

	paged_k4v4_gqa_kernel[(B, Hkv, num_splits)](
		q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Out, M, L_buf, 1.0 / math.sqrt(D),
		q.stride(0), q.stride(1), q.stride(2),
		Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
		Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
		Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
		Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
		BT.stride(0), BT.stride(1),
		Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
		M.stride(0), M.stride(1), M.stride(2),
		G=G, D=D, BLK=BLK, SPLITS=num_splits,
	)

	if num_splits == 1:
		norm_single_split_kernel[(B, Hq)](
			Out, L_buf, Final_Out,
			Out.stride(0), Out.stride(1), Out.stride(3),
			L_buf.stride(0), L_buf.stride(1),
			Final_Out.stride(0), Final_Out.stride(1), Final_Out.stride(2),
			D=D,
		)
	else:
		reduce_splits_kernel[(B, Hq)](
			Out, M, L_buf, Final_Out,
			Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
			M.stride(0), M.stride(1), M.stride(2),
			Final_Out.stride(0), Final_Out.stride(1), Final_Out.stride(2),
			D=D, SPLITS=num_splits,
		)

	return Final_Out
