import math
import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void paged_k4v4_cuda_warp_kernel(
    const __half* __restrict__ Q,
    const uint8_t* __restrict__ Kp,
    const __half* __restrict__ Ksc,
    const __half* __restrict__ Kzr,
    const uint8_t* __restrict__ Vp,
    const __half* __restrict__ Vsc,
    const __half* __restrict__ Vzr,
    const int32_t* __restrict__ BT,
    const int32_t* __restrict__ Lens,
    __half* __restrict__ Out,
    float scale,
    int Hq, int Hkv, int max_blocks, int BLK
) {
    int b = blockIdx.x;
    int hq = blockIdx.y;
    int lane = threadIdx.x;
    int G = Hq / Hkv;
    int hkv = hq / G;
    int seq_len = Lens[b];
    if (seq_len <= 0) return;

    const __half2* q_h2 = reinterpret_cast<const __half2*>(Q + (b * Hq + hq) * 128);
    __half2 q0 = q_h2[lane * 2];
    __half2 q1 = q_h2[lane * 2 + 1];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int num_pages = (seq_len + BLK - 1) / BLK;
    for (int p = 0; p < num_pages; ++p) {
        int phys_page = BT[b * max_blocks + p];
        int page_start = p * BLK;

        size_t ks_base = ((size_t)phys_page * Hkv + hkv) * 128;
        const __half2* ksc_h2 = reinterpret_cast<const __half2*>(Ksc + ks_base);
        const __half2* kzr_h2 = reinterpret_cast<const __half2*>(Kzr + ks_base);
        __half2 ksc0 = ksc_h2[lane * 2], ksc1 = ksc_h2[lane * 2 + 1];
        __half2 kzr0 = kzr_h2[lane * 2], kzr1 = kzr_h2[lane * 2 + 1];

        for (int t = 0; t < BLK; ++t) {
            int tok_idx = page_start + t;
            if (tok_idx >= seq_len) break;

            size_t kv_off = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 64 + lane * 2;
            uint16_t k_pack = *reinterpret_cast<const uint16_t*>(Kp + kv_off);

            float k0_f = (float)(k_pack & 0x0F);
            float k1_f = (float)((k_pack >> 4) & 0x0F);
            float k2_f = (float)((k_pack >> 8) & 0x0F);
            float k3_f = (float)((k_pack >> 12) & 0x0F);

            __half2 kh0 = __hfma2(__floats2half2_rn(k0_f, k1_f), ksc0, kzr0);
            __half2 kh1 = __hfma2(__floats2half2_rn(k2_f, k3_f), ksc1, kzr1);

            __half2 prod0 = __hmul2(q0, kh0);
            __half2 prod1 = __hmul2(q1, kh1);
            float partial = __half2float(prod0.x) + __half2float(prod0.y)
                          + __half2float(prod1.x) + __half2float(prod1.y);

            float score = warp_reduce_sum(partial) * scale;

            float m_new = fmaxf(m_max, score);
            float exp_old = expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * exp_old + w;
            m_max = m_new;

            uint16_t v_pack = *reinterpret_cast<const uint16_t*>(Vp + kv_off);
            int grp = lane >> 3;
            size_t vs_off = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 4 + grp;
            float vsc = __half2float(Vsc[vs_off]);
            float vzr = __half2float(Vzr[vs_off]);

            float v0 = ((float)(v_pack & 0x0F)) * vsc + vzr;
            float v1 = ((float)((v_pack >> 4) & 0x0F)) * vsc + vzr;
            float v2 = ((float)((v_pack >> 8) & 0x0F)) * vsc + vzr;
            float v3 = ((float)((v_pack >> 12) & 0x0F)) * vsc + vzr;

            acc0 = acc0 * exp_old + w * v0;
            acc1 = acc1 * exp_old + w * v1;
            acc2 = acc2 * exp_old + w * v2;
            acc3 = acc3 * exp_old + w * v3;
        }
    }

    float inv_l = (l_sum > 1e-9f) ? (1.0f / l_sum) : 0.0f;
    __half2* out_h2 = reinterpret_cast<__half2*>(Out + (b * Hq + hq) * 128);
    out_h2[lane * 2]     = __floats2half2_rn(acc0 * inv_l, acc1 * inv_l);
    out_h2[lane * 2 + 1] = __floats2half2_rn(acc2 * inv_l, acc3 * inv_l);
}

torch::Tensor paged_k4v4_cuda_forward_op(
    torch::Tensor q, torch::Tensor Kp, torch::Tensor Ksc, torch::Tensor Kzr,
    torch::Tensor Vp, torch::Tensor Vsc, torch::Tensor Vzr,
    torch::Tensor BT, torch::Tensor Lens, double scale
) {
    TORCH_CHECK(q.size(-1) == 128, "paged_k4v4_cuda_warp_kernel requires head_dim == 128");
    int B = q.size(0);
    int Hq = q.size(1);
    int Hkv = Kp.size(1);
    int BLK = Kp.size(2);
    int max_blocks = BT.size(1);
    auto out = torch::empty_like(q);
    paged_k4v4_cuda_warp_kernel<<<dim3(B, Hq), dim3(32)>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        Kp.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(Ksc.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(Kzr.data_ptr<at::Half>()),
        Vp.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(Vsc.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(Vzr.data_ptr<at::Half>()),
        BT.data_ptr<int32_t>(),
        Lens.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        (float)scale, Hq, Hkv, max_blocks, BLK
    );
    return out;
}
"""

_CPP_SRC = (
    "torch::Tensor paged_k4v4_cuda_forward_op("
    "torch::Tensor q, torch::Tensor Kp, torch::Tensor Ksc, torch::Tensor Kzr, "
    "torch::Tensor Vp, torch::Tensor Vsc, torch::Tensor Vzr, "
    "torch::Tensor BT, torch::Tensor Lens, double scale);"
)

_EXT = None


def get_cuda_ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="paged_k4v4_warp_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["paged_k4v4_cuda_forward_op"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
        )
    return _EXT


def paged_k4v4_cuda_forward(
    q: torch.Tensor,
    Kp: torch.Tensor,
    Ksc: torch.Tensor,
    Kzr: torch.Tensor,
    Vp: torch.Tensor,
    Vsc: torch.Tensor,
    Vzr: torch.Tensor,
    BT: torch.Tensor,
    Lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return get_cuda_ext().paged_k4v4_cuda_forward_op(
        q.contiguous(), Kp.contiguous(), Ksc.contiguous(), Kzr.contiguous(),
        Vp.contiguous(), Vsc.contiguous(), Vzr.contiguous(),
        BT.contiguous(), Lens.contiguous(), float(scale),
    )
