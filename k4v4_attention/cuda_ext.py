import math
import os
import torch
from torch.utils.cpp_extension import load
from .combine import reduce_splits_kernel, norm_single_split_kernel, _select_optimal_splits

_TC_EXT = None

def get_tc_ext():
    global _TC_EXT
    if _TC_EXT is None:
        src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "csrc", "paged_k4v4_tc.cu"))
        _TC_EXT = load(
            name="paged_k4v4_tc_ext",
            sources=[src_path],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--use_fast_math"],
            verbose=False,
        )
    return _TC_EXT

def paged_k4v4_tc_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits: int = None):
    B, Hq, D = q.shape
    Hkv, BLK = Kp.shape[1], Kp.shape[2]
    G = Hq // Hkv
    assert D == 128 and BLK == 64 and G <= 16

    ext = get_tc_ext()
    if num_splits is None:
        num_splits = _select_optimal_splits(B, Hkv, BT.shape[1], q.device)

    Out = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=q.device)
    M = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    L_buf = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    Final_Out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)

    ext.launch_paged_k4v4_tc(
        q.contiguous(), Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
        Out, M, L_buf, 1.0 / math.sqrt(D), num_splits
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
