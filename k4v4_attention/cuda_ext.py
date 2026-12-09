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

__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* glob_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_and_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\\n" ::);
    asm volatile("cp.async.wait_group 0;\\n" ::);
#endif
}

__global__ void paged_k4v4_hopper_ampere_kernel(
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

    __shared__ __half smem_ksc[128];
    __shared__ __half smem_kzr[128];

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
        if (lane < 16) {
            cp_async_16B(&smem_ksc[lane * 8], Ksc + ks_base + lane * 8);
            cp_async_16B(&smem_kzr[lane * 8], Kzr + ks_base + lane * 8);
        }
        cp_async_commit_and_wait();
        __syncwarp();

        const __half2* ksc_h2 = reinterpret_cast<const __half2*>(smem_ksc);
        const __half2* kzr_h2 = reinterpret_cast<const __half2*>(smem_kzr);
        __half2 ksc0 = ksc_h2[lane * 2], ksc1 = ksc_h2[lane * 2 + 1];
        __half2 kzr0 = kzr_h2[lane * 2], kzr1 = kzr_h2[lane * 2 + 1];

        int t = 0;
        for (; t + 1 < BLK && (page_start + t + 1) < seq_len; t += 2) {
            size_t kv_off0 = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 64 + lane * 2;
            size_t kv_off1 = kv_off0 + 64;

            uint16_t kp0 = *reinterpret_cast<const uint16_t*>(Kp + kv_off0);
            uint16_t kp1 = *reinterpret_cast<const uint16_t*>(Kp + kv_off1);

            __half2 kh0_a = __hfma2(__floats2half2_rn((float)(kp0 & 0x0F), (float)((kp0 >> 4) & 0x0F)), ksc0, kzr0);
            __half2 kh1_a = __hfma2(__floats2half2_rn((float)((kp0 >> 8) & 0x0F), (float)((kp0 >> 12) & 0x0F)), ksc1, kzr1);

            __half2 kh0_b = __hfma2(__floats2half2_rn((float)(kp1 & 0x0F), (float)((kp1 >> 4) & 0x0F)), ksc0, kzr0);
            __half2 kh1_b = __hfma2(__floats2half2_rn((float)((kp1 >> 8) & 0x0F), (float)((kp1 >> 12) & 0x0F)), ksc1, kzr1);

            __half2 pa0 = __hmul2(q0, kh0_a), pa1 = __hmul2(q1, kh1_a);
            __half2 pb0 = __hmul2(q0, kh0_b), pb1 = __hmul2(q1, kh1_b);

            float part_a = __half2float(pa0.x) + __half2float(pa0.y) + __half2float(pa1.x) + __half2float(pa1.y);
            float part_b = __half2float(pb0.x) + __half2float(pb0.y) + __half2float(pb1.x) + __half2float(pb1.y);

            float sc_a = warp_reduce_sum(part_a) * scale;
            float sc_b = warp_reduce_sum(part_b) * scale;

            float m_ab = fmaxf(sc_a, sc_b);
            float m_new = fmaxf(m_max, m_ab);
            float exp_old = expf(m_max - m_new);
            float wa = expf(sc_a - m_new);
            float wb = expf(sc_b - m_new);
            l_sum = l_sum * exp_old + wa + wb;
            m_max = m_new;

            uint16_t vp0 = *reinterpret_cast<const uint16_t*>(Vp + kv_off0);
            uint16_t vp1 = *reinterpret_cast<const uint16_t*>(Vp + kv_off1);
            int grp = lane >> 3;
            size_t vs_off0 = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 4 + grp;
            size_t vs_off1 = vs_off0 + 4;

            float vsc_a = __half2float(Vsc[vs_off0]), vzr_a = __half2float(Vzr[vs_off0]);
            float vsc_b = __half2float(Vsc[vs_off1]), vzr_b = __half2float(Vzr[vs_off1]);

            acc0 = acc0 * exp_old + wa * (((float)(vp0 & 0x0F)) * vsc_a + vzr_a) + wb * (((float)(vp1 & 0x0F)) * vsc_b + vzr_b);
            acc1 = acc1 * exp_old + wa * (((float)((vp0 >> 4) & 0x0F)) * vsc_a + vzr_a) + wb * (((float)((vp1 >> 4) & 0x0F)) * vsc_b + vzr_b);
            acc2 = acc2 * exp_old + wa * (((float)((vp0 >> 8) & 0x0F)) * vsc_a + vzr_a) + wb * (((float)((vp1 >> 8) & 0x0F)) * vsc_b + vzr_b);
            acc3 = acc3 * exp_old + wa * (((float)((vp0 >> 12) & 0x0F)) * vsc_a + vzr_a) + wb * (((float)((vp1 >> 12) & 0x0F)) * vsc_b + vzr_b);
        }

        for (; t < BLK && (page_start + t) < seq_len; ++t) {
            size_t kv_off = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 64 + lane * 2;
            uint16_t kp = *reinterpret_cast<const uint16_t*>(Kp + kv_off);
            __half2 kh0 = __hfma2(__floats2half2_rn((float)(kp & 0x0F), (float)((kp >> 4) & 0x0F)), ksc0, kzr0);
            __half2 kh1 = __hfma2(__floats2half2_rn((float)((kp >> 8) & 0x0F), (float)((kp >> 12) & 0x0F)), ksc1, kzr1);
            __half2 p0 = __hmul2(q0, kh0), p1 = __hmul2(q1, kh1);
            float sc = warp_reduce_sum(__half2float(p0.x) + __half2float(p0.y) + __half2float(p1.x) + __half2float(p1.y)) * scale;
            float m_new = fmaxf(m_max, sc);
            float exp_old = expf(m_max - m_new);
            float w = expf(sc - m_new);
            l_sum = l_sum * exp_old + w;
            m_max = m_new;
            uint16_t vp = *reinterpret_cast<const uint16_t*>(Vp + kv_off);
            int grp = lane >> 3;
            size_t vs_off = (((size_t)phys_page * Hkv + hkv) * BLK + t) * 4 + grp;
            float vsc = __half2float(Vsc[vs_off]), vzr = __half2float(Vzr[vs_off]);
            acc0 = acc0 * exp_old + w * (((float)(vp & 0x0F)) * vsc + vzr);
            acc1 = acc1 * exp_old + w * (((float)((vp >> 4) & 0x0F)) * vsc + vzr);
            acc2 = acc2 * exp_old + w * (((float)((vp >> 8) & 0x0F)) * vsc + vzr);
            acc3 = acc3 * exp_old + w * (((float)((vp >> 12) & 0x0F)) * vsc + vzr);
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
    TORCH_CHECK(q.size(-1) == 128, "paged_k4v4_hopper_ampere_kernel requires head_dim == 128");
    int B = q.size(0);
    int Hq = q.size(1);
    int Hkv = Kp.size(1);
    int BLK = Kp.size(2);
    int max_blocks = BT.size(1);
    auto out = torch::empty_like(q);
    paged_k4v4_hopper_ampere_kernel<<<dim3(B, Hq), dim3(32)>>>(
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
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--use_fast_math"],
            verbose=False,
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
