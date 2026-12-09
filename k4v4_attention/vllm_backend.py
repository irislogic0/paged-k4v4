import math
import torch
import triton
import triton.language as tl

try:
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
        TritonAttentionMetadata,
        TritonAttentionMetadataBuilder,
    )
    _VLLM_AVAILABLE = True
except ImportError:
    _VLLM_AVAILABLE = False
    TritonAttentionBackend = object
    TritonAttentionImpl = object
    TritonAttentionMetadata = object
    TritonAttentionMetadataBuilder = object

from .sparse_kernel import paged_k4v4_sparse_forward
from .combine import paged_k4v4_forward


@triton.jit
def quantize_pages_k4v4_kernel(
    K_ptr, V_ptr, Slot_ptr,
    Kp_ptr, Ksc_ptr, Kzr_ptr, Vp_ptr, Vsc_ptr, Vzr_ptr, Kmean_ptr, Krad_ptr,
    sk_t, sk_h, sk_d,
    sv_t, sv_h, sv_d,
    skp_b, skp_h, skp_l, skp_d,
    sks_b, sks_h, sks_d,
    svp_b, svp_h, svp_l, svp_d,
    svs_b, svs_h, svs_l, svs_g,
    srm_b, srm_h, srm_d,
    num_tokens,
    BLK: tl.constexpr,
    D: tl.constexpr,
):
    page_chunk = tl.program_id(0)
    hkv = tl.program_id(1)

    ol = tl.arange(0, BLK)
    od = tl.arange(0, D)
    od2 = tl.arange(0, D // 2)

    tok_offs = page_chunk * BLK + ol
    tok_mask = tok_offs < num_tokens
    slots = tl.load(Slot_ptr + tok_offs, mask=tok_mask, other=-1)
    valid = tok_mask & (slots >= 0)

    first_slot = tl.min(tl.where(valid, slots, 2147483647), axis=0)
    if first_slot == 2147483647:
        return

    blk_idx = first_slot // BLK
    blk_offs = tl.where(valid, slots % BLK, 0)

    k = tl.load(K_ptr + tok_offs[:, None] * sk_t + hkv * sk_h + od[None, :] * sk_d, mask=valid[:, None], other=0.0).to(tl.float32)
    v = tl.load(V_ptr + tok_offs[:, None] * sv_t + hkv * sv_h + od[None, :] * sv_d, mask=valid[:, None], other=0.0).to(tl.float32)

    kmin = tl.min(tl.where(valid[:, None], k, float("inf")), axis=0)
    kmax = tl.max(tl.where(valid[:, None], k, -float("inf")), axis=0)
    kmin = tl.where(kmin == float("inf"), 0.0, kmin)
    kmax = tl.where(kmax == -float("inf"), 0.0, kmax)
    ksc = tl.maximum((kmax - kmin) / 15.0, 1e-6)
    kzr = kmin

    tl.store(Ksc_ptr + blk_idx * sks_b + hkv * sks_h + od * sks_d, ksc.to(tl.float16))
    tl.store(Kzr_ptr + blk_idx * sks_b + hkv * sks_h + od * sks_d, kzr.to(tl.float16))

    cnt = tl.maximum(tl.sum(valid.to(tl.float32), axis=0), 1.0)
    k_mean = tl.sum(tl.where(valid[:, None], k, 0.0), axis=0) / cnt
    k_rad = tl.max(tl.where(valid[:, None], tl.abs(k - k_mean[None, :]), 0.0), axis=0)
    tl.store(Kmean_ptr + blk_idx * srm_b + hkv * srm_h + od * srm_d, k_mean.to(tl.float16))
    tl.store(Krad_ptr + blk_idx * srm_b + hkv * srm_h + od * srm_d, k_rad.to(tl.float16))

    kq = tl.clamp(tl.extra.cuda.libdevice.round((k - kzr[None, :]) / ksc[None, :]), 0.0, 15.0).to(tl.uint8)
    kq_e, kq_o = tl.split(tl.reshape(kq, [BLK, D // 2, 2]))
    tl.store(
        Kp_ptr + blk_idx * skp_b + hkv * skp_h + blk_offs[:, None] * skp_l + od2[None, :] * skp_d,
        (kq_e & 0x0F) | ((kq_o & 0x0F) << 4),
        mask=valid[:, None],
    )

    v_grp = tl.reshape(v, [BLK, D // 32, 32])
    vmin = tl.min(v_grp, axis=2)
    vmax = tl.max(v_grp, axis=2)
    vsc = tl.maximum((vmax - vmin) / 15.0, 1e-6)
    vzr = vmin

    og = tl.arange(0, D // 32)
    tl.store(Vsc_ptr + blk_idx * svs_b + hkv * svs_h + blk_offs[:, None] * svs_l + og[None, :] * svs_g, vsc.to(tl.float16), mask=valid[:, None])
    tl.store(Vzr_ptr + blk_idx * svs_b + hkv * svs_h + blk_offs[:, None] * svs_l + og[None, :] * svs_g, vzr.to(tl.float16), mask=valid[:, None])

    vq = tl.clamp(tl.extra.cuda.libdevice.round((v_grp - vzr[:, :, None]) / vsc[:, :, None]), 0.0, 15.0).to(tl.uint8)
    vq_e, vq_o = tl.split(tl.reshape(tl.reshape(vq, [BLK, D]), [BLK, D // 2, 2]))
    tl.store(
        Vp_ptr + blk_idx * svp_b + hkv * svp_h + blk_offs[:, None] * svp_l + od2[None, :] * svp_d,
        (vq_e & 0x0F) | ((vq_o & 0x0F) << 4),
        mask=valid[:, None],
    )


def view_packed_kv(kv_cache: torch.Tensor, head_size: int):
    num_blocks, num_kv_heads, block_size, _ = kv_cache.shape
    raw = kv_cache.view(torch.uint8).flatten()
    bh = num_blocks * num_kv_heads

    d_half = head_size // 2
    g_cnt = head_size // 32
    sz_p = bh * block_size * d_half
    sz_vs = bh * block_size * g_cnt * 2
    sz_ks = bh * head_size * 2

    off = 0
    Kp = raw[off : off + sz_p].view(num_blocks, num_kv_heads, block_size, d_half)
    off += sz_p
    Vp = raw[off : off + sz_p].view(num_blocks, num_kv_heads, block_size, d_half)
    off += sz_p
    Vsc = raw[off : off + sz_vs].view(torch.float16).view(num_blocks, num_kv_heads, block_size, g_cnt)
    off += sz_vs
    Vzr = raw[off : off + sz_vs].view(torch.float16).view(num_blocks, num_kv_heads, block_size, g_cnt)
    off += sz_vs
    Ksc = raw[off : off + sz_ks].view(torch.float16).view(num_blocks, num_kv_heads, head_size)
    off += sz_ks
    Kzr = raw[off : off + sz_ks].view(torch.float16).view(num_blocks, num_kv_heads, head_size)
    off += sz_ks
    Kmean = raw[off : off + sz_ks].view(torch.float16).view(num_blocks, num_kv_heads, head_size)
    off += sz_ks
    Krad = raw[off : off + sz_ks].view(torch.float16).view(num_blocks, num_kv_heads, head_size)
    return Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad


class PagedK4V4VLLMBackend(TritonAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "PAGED_K4V4"

    @staticmethod
    def get_impl_cls():
        return PagedK4V4VLLMImpl

    @staticmethod
    def get_metadata_cls():
        return TritonAttentionMetadata

    @staticmethod
    def get_builder_cls():
        return TritonAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        total_bytes = block_size * (head_size // 2) * 2 + block_size * (head_size // 32) * 4 + head_size * 8
        return (num_blocks, num_kv_heads, block_size, math.ceil(total_bytes / block_size))


class PagedK4V4VLLMImpl(TritonAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes,
        sliding_window,
        kv_cache_dtype: str,
        logits_soft_cap=None,
        attn_type=None,
        kv_sharing_target_layer_name=None,
        keep_ratio: float = 0.20,
        sparse_threshold: int = 16384,
    ) -> None:
        if _VLLM_AVAILABLE:
            super().__init__(
                num_heads=num_heads,
                head_size=head_size,
                scale=scale,
                num_kv_heads=num_kv_heads,
                alibi_slopes=alibi_slopes,
                sliding_window=sliding_window,
                kv_cache_dtype=kv_cache_dtype,
                logits_soft_cap=logits_soft_cap,
                attn_type=attn_type,
                kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.keep_ratio = keep_ratio
        self.sparse_threshold = sparse_threshold
        self._layer_state = None

    def bind_packed_buffers(self, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad):
        self._layer_state = (Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad)

    def store_kv(self, key: torch.Tensor, value: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor):
        Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad = (
            self._layer_state if self._layer_state is not None else view_packed_kv(kv_cache, self.head_size)
        )
        num_tokens = key.shape[0]
        block_size = Kp.shape[2]
        grid = (triton.cdiv(num_tokens, block_size), self.num_kv_heads)
        quantize_pages_k4v4_kernel[grid](
            key, value, slot_mapping,
            Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad,
            key.stride(0), key.stride(1), key.stride(2),
            value.stride(0), value.stride(1), value.stride(2),
            Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
            Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
            Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
            Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
            Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
            num_tokens=num_tokens,
            BLK=block_size,
            D=self.head_size,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._layer_state is None and kv_cache is not None and getattr(attn_metadata, "slot_mapping", None) is not None:
            self.store_kv(key, value, kv_cache, attn_metadata.slot_mapping)

        if attn_metadata.max_query_len == 1:
            Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad = (
                self._layer_state if self._layer_state is not None else view_packed_kv(kv_cache, self.head_size)
            )
            BT = attn_metadata.block_table
            Lens = attn_metadata.seq_lens

            max_seq = getattr(attn_metadata, "max_seq_len", None)
            use_sparse = (self.keep_ratio < 1.0) and (
                (max_seq is not None and max_seq >= self.sparse_threshold)
                or (max_seq is None and BT.shape[1] * Kp.shape[2] >= self.sparse_threshold)
            )

            q_3d = query.view(-1, self.num_heads, self.head_size)
            q_2d = query.view(-1, self.num_heads * self.head_size)
            if use_sparse:
                res = paged_k4v4_sparse_forward(
                    q_3d, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens,
                    keep_ratio=self.keep_ratio,
                )
                out_flat = res.reshape(-1, self.num_heads * self.head_size)
            else:
                out_flat = paged_k4v4_forward(q_2d, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
            if output is not None:
                output.copy_(out_flat)
                return output
            return out_flat
