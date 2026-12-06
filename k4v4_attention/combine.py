import math
import torch
import triton
import triton.language as tl
from .kernel import paged_k4v4_kernel


@triton.jit
def reduce_splits_kernel(
    Part_Out, Part_M, Part_L, Final_Out,
    sob, soh, sos, sod, smb, smh, sms, sfob, sfoh, sfod,
    D: tl.constexpr, SPLITS: tl.constexpr,
):
    b, hq = tl.program_id(0), tl.program_id(1)
    offs_s, offs_d = tl.arange(0, SPLITS), tl.arange(0, D)
    m = tl.load(Part_M + b * smb + hq * smh + offs_s * sms)
    l = tl.load(Part_L + b * smb + hq * smh + offs_s * sms)
    out = tl.load(Part_Out + b * sob + hq * soh + offs_s[:, None] * sos + offs_d[None, :] * sod)

    norm_out = out / tl.maximum(l[:, None], 1e-9)
    m_max = tl.max(m, axis=0)
    # Bezpieczne obliczenie wag unikające -inf - (-inf) = NaN dla pustych sekwencji
    valid = m_max > -float("inf")
    scaled_l = tl.where(valid & (m > -float("inf")), l * tl.exp(m - m_max), 0.0)
    sum_l = tl.maximum(tl.sum(scaled_l, axis=0), 1e-9)
    weights = tl.where(valid, scaled_l / sum_l, 0.0)

    tl.store(Final_Out + b * sfob + hq * sfoh + offs_d * sfod, tl.sum(norm_out * weights[:, None], axis=0))


def _select_optimal_splits(batch_size: int, num_heads: int, max_blocks: int, device: torch.device) -> int:
    """Dynamicznie dobiera liczbę splitów (potęga 2) aby nasycić SM na H100/A100."""
    if max_blocks <= 1:
        return 1
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    total_programs = batch_size * num_heads
    target_splits = max(1, min(64, max_blocks, (num_sms * 2) // max(1, total_programs)))
    # Zaokrąglenie do najbliższej potęgi dwójki dla triton.arange
    splits = 1 << (target_splits.bit_length() - 1)
    return max(1, min(splits, 64))


def paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits: int = None):
    B, Hq, D = q.shape
    Hkv, BLK = Kp.shape[1], Kp.shape[2]

    if num_splits is None:
        max_blocks = BT.shape[1]
        num_splits = _select_optimal_splits(B, Hq, max_blocks, q.device)

    Out = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=q.device)
    M = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    L_buf = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    Final_Out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)

    paged_k4v4_kernel[(B, Hq, num_splits)](
        q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Out, M, L_buf,
        1.0 / math.sqrt(D), Hq // Hkv,
        q.stride(0), q.stride(1), q.stride(2),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1),
        Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
        M.stride(0), M.stride(1), M.stride(2),
        D=D, BLK=BLK, SPLITS=num_splits,
    )
    reduce_splits_kernel[(B, Hq)](
        Out, M, L_buf, Final_Out,
        Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
        M.stride(0), M.stride(1), M.stride(2),
        Final_Out.stride(0), Final_Out.stride(1), Final_Out.stride(2),
        D=D, SPLITS=num_splits,
    )
    return Final_Out
