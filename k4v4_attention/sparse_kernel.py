import torch
import triton
import triton.language as tl
from .combine import paged_k4v4_forward


@triton.jit
def compute_page_rep_kernel(
    K_ptr, Kmean_ptr, Krad_ptr, BT_ptr,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_rb, stride_rh, stride_rd,
    stride_btb, stride_btp,aimport torch
import triton
import triton.language as tl
from .combine import paged_k4v4_forward


@triton.jit
def compute_page_rep_kernel(
    K_ptr, Kmean_ptr, Krad_ptr, BT_ptr,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_rb, stride_rh, stride_rd,
    stride_btb, stride_btp,
    D: tl.constexpr,
    BLK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_p = tl.program_id(2)

    phys_page = tl.load(BT_ptr + pid_b * stride_btb + pid_p * stride_btp)
    t_offs = tl.arange(0, BLK)[:, None]
    d_offs = tl.arange(0, D)[None, :]

    k_ptrs = (
        K_ptr
        + pid_b * stride_kb
        + pid_h * stride_kh
        + (pid_p * BLK + t_offs) * stride_kt
        + d_offs * stride_kd
    )
    k_blk = tl.load(k_ptrs).to(tl.float32)

    k_mean = tl.sum(k_blk, axis=0) / BLK
    k_rad = tl.max(tl.abs(k_blk - k_mean[None, :]), axis=0)

    out_off = phys_page * stride_rb + pid_h * stride_rh + tl.arange(0, D) * stride_rd
    tl.store(Kmean_ptr + out_off, k_mean.to(tl.float16))
    tl.store(Krad_ptr + out_off, k_rad.to(tl.float16))


@triton.jit
def fused_page_rep_score_kernel(
    Q_ptr, Kmean_ptr, Krad_ptr, BT_ptr, Lens_ptr, Out_scores_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_rp, stride_rh, stride_rd,
    stride_btb, stride_btp,
    stride_ob, stride_op,
    max_pages,
    BLK: tl.constexpr,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_pb = tl.program_id(1)

    seq_len = tl.load(Lens_ptr + pid_b)
    tot_pages_b = (seq_len + BLK - 1) // BLK

    p_offs = pid_pb * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p_offs < tot_pages_b

    phys_pages = tl.load(BT_ptr + pid_b * stride_btb + p_offs * stride_btp, mask=p_mask, other=0)
    d_offs = tl.arange(0, D)

    max_head_score = tl.full((BLOCK_P,), -1e9, dtype=tl.float32)

    for hkv in range(Hkv):
        r_offsets = phys_pages[:, None] * stride_rp + hkv * stride_rh + d_offs[None, :] * stride_rd
        k_mean = tl.load(Kmean_ptr + r_offsets, mask=p_mask[:, None], other=0.0).to(tl.float32)
        k_rad = tl.load(Krad_ptr + r_offsets, mask=p_mask[:, None], other=0.0).to(tl.float32)

        for g in range(G):
            hq = hkv * G + g
            q_vec = tl.load(Q_ptr + pid_b * stride_qb + hq * stride_qh + d_offs * stride_qd).to(tl.float32)
            # Tight dot-product upper bound: q * k_mean + |q| * k_rad
            ub = tl.sum(k_mean * q_vec[None, :] + k_rad * tl.abs(q_vec)[None, :], axis=1)
            max_head_score = tl.maximum(max_head_score, ub)

    is_pinned = (p_offs == 0) | (p_offs >= tot_pages_b - 2)
    scores = tl.where(is_pinned, 1e6, max_head_score)
    scores = tl.where(p_mask, scores, -1e9)

    tl.store(Out_scores_ptr + pid_b * stride_ob + p_offs * stride_op, scores, mask=(p_offs < max_pages))


@torch.no_grad()
def select_top_pages_fused(
    q: torch.Tensor,
    Kmean: torch.Tensor,
    Krad: torch.Tensor,
    BT: torch.Tensor,
    Lens: torch.Tensor,
    keep_ratio: float = 0.20,
    min_pages: int = 8,
    block_size: int = 64,
):
    B, Hq, D = q.shape
    Hkv = Kmean.shape[1]
    G = Hq // Hkv

    max_pages = BT.shape[1]
    target_pages = max(min_pages, int(max_pages * keep_ratio))

    if target_pages >= max_pages:
        return BT.contiguous(), Lens

    page_scores = torch.empty((B, max_pages), dtype=torch.float32, device=q.device)
    BLOCK_P = 64
    grid = (B, triton.cdiv(max_pages, BLOCK_P))

    fused_page_rep_score_kernel[grid](
        q, Kmean, Krad, BT, Lens, page_scores,
        q.stride(0), q.stride(1), q.stride(2),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        BT.stride(0), BT.stride(1),
        page_scores.stride(0), page_scores.stride(1),
        max_pages=max_pages,
        BLK=block_size,
        Hq=Hq, Hkv=Hkv, G=G, D=D, BLOCK_P=BLOCK_P,
    )

    _, top_idx = torch.topk(page_scores, k=target_pages, dim=1, sorted=False)
    top_idx_sorted, _ = torch.sort(top_idx, dim=1)
    sparse_bt = torch.gather(BT, 1, top_idx_sorted).contiguous()
    sparse_lens = torch.clamp(Lens, max=target_pages * block_size).to(torch.int32)
    return sparse_bt, sparse_lens


def paged_k4v4_sparse_forward(
    q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens,
    keep_ratio: float = 0.20,
    min_pages: int = 8,
    num_splits: int = None,
):
    sparse_bt, sparse_lens = select_top_pages_fused(
        q, Kmean, Krad, BT, Lens, keep_ratio=keep_ratio, min_pages=min_pages
    )
    return paged_k4v4_forward(
        q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, sparse_bt, sparse_lens, num_splits=num_splits
    )

    D: tl.constexpr,
    BLK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_p = tl.program_id(2)

    phys_page = tl.load(BT_ptr + pid_b * stride_btb + pid_p * stride_btp)
    t_offs = tl.arange(0, BLK)[:, None]
    d_offs = tl.arange(0, D)[None, :]

    k_ptrs = (
        K_ptr
        + pid_b * stride_kb
        + pid_h * stride_kh
        + (pid_p * BLK + t_offs) * stride_kt
        + d_offs * stride_kd
    )
    k_blk = tl.load(k_ptrs).to(tl.float32)  # [BLK, D]

    k_mean = tl.sum(k_blk, axis=0) / BLK    # [D]
    k_rad = tl.max(tl.abs(k_blk - k_mean[None, :]), axis=0)  # [D]

    out_off = phys_page * stride_rb + pid_h * stride_rh + tl.arange(0, D) * stride_rd
    tl.store(Kmean_ptr + out_off, k_mean.to(tl.float16))
    tl.store(Krad_ptr + out_off, k_rad.to(tl.float16))


@triton.jit
def fused_page_rep_score_kernel(
    Q_ptr, Kmean_ptr, Krad_ptr, BT_ptr, Out_scores_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_rp, stride_rh, stride_rd,
    stride_btb, stride_btp,
    stride_ob, stride_op,
    tot_pages,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_pb = tl.program_id(1)

    p_offs = pid_pb * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p_offs < tot_pages

    phys_pages = tl.load(BT_ptr + pid_b * stride_btb + p_offs * stride_btp, mask=p_mask, other=0)
    d_offs = tl.arange(0, D)

    max_head_score = tl.full((BLOCK_P,), -1e9, dtype=tl.float32)

    for hkv in range(Hkv):
        r_offsets = phys_pages[:, None] * stride_rp + hkv * stride_rh + d_offs[None, :] * stride_rd
        k_mean = tl.load(Kmean_ptr + r_offsets, mask=p_mask[:, None], other=0.0).to(tl.float32)
        k_rad = tl.load(Krad_ptr + r_offsets, mask=p_mask[:, None], other=0.0).to(tl.float32)

        for g in range(G):
            hq = hkv * G + g
            q_vec = tl.load(Q_ptr + pid_b * stride_qb + hq * stride_qh + d_offs * stride_qd).to(tl.float32)
            # Ścisłe górne ograniczenie iloczynu skalarnego: q * k_mean + |q| * k_rad
            ub = tl.sum(k_mean * q_vec[None, :] + k_rad * tl.abs(q_vec)[None, :], axis=1)
            max_head_score = tl.maximum(max_head_score, ub)

    is_pinned = (p_offs == 0) | (p_offs >= tot_pages - 2)
    scores = tl.where(is_pinned, 1e6, max_head_score)
    scores = tl.where(p_mask, scores, -1e9)

    tl.store(Out_scores_ptr + pid_b * stride_ob + p_offs * stride_op, scores, mask=p_mask)


@torch.no_grad()
def select_top_pages_fused(
    q: torch.Tensor,
    Kmean: torch.Tensor,
    Krad: torch.Tensor,
    BT: torch.Tensor,
    Lens: torch.Tensor,
    keep_ratio: float = 0.20,
    min_pages: int = 8,
    block_size: int = 64,
):
    B, Hq, D = q.shape
    Hkv = Kmean.shape[1]
    G = Hq // Hkv

    clen = int(Lens[0].item())
    tot_pages = (clen + block_size - 1) // block_size
    target_pages = max(min_pages, int(tot_pages * keep_ratio))

    if target_pages >= tot_pages:
        return BT[:, :tot_pages].contiguous(), Lens

    page_scores = torch.empty((B, tot_pages), dtype=torch.float32, device=q.device)
    BLOCK_P = 64
    grid = (B, triton.cdiv(tot_pages, BLOCK_P))

    fused_page_rep_score_kernel[grid](
        q, Kmean, Krad, BT, page_scores,
        q.stride(0), q.stride(1), q.stride(2),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        BT.stride(0), BT.stride(1),
        page_scores.stride(0), page_scores.stride(1),
        tot_pages=tot_pages,
        Hq=Hq, Hkv=Hkv, G=G, D=D, BLOCK_P=BLOCK_P,
    )

    _, top_idx = torch.topk(page_scores, k=target_pages, dim=1, sorted=False)
    top_idx_sorted, _ = torch.sort(top_idx, dim=1)
    sparse_bt = torch.gather(BT[:, :tot_pages], 1, top_idx_sorted).contiguous()
    sparse_lens = torch.full((B,), target_pages * block_size, dtype=torch.int32, device=q.device)
    return sparse_bt, sparse_lens


def paged_k4v4_sparse_forward(
    q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens,
    keep_ratio: float = 0.20,
    min_pages: int = 8,
    num_splits: int = None,
):
    sparse_bt, sparse_lens = select_top_pages_fused(
        q, Kmean, Krad, BT, Lens, keep_ratio=keep_ratio, min_pages=min_pages
    )
    return paged_k4v4_forward(
        q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, sparse_bt, sparse_lens, num_splits=num_splits
    )
