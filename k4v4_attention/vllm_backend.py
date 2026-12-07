import torch
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from .sparse_kernel import paged_k4v4_sparse_forward
from .combine import paged_k4v4_forward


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
        packed_bytes_per_token = (head_size // 2) * 2 + 40
        return (num_blocks, num_kv_heads, block_size, packed_bytes_per_token)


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
    ) -> None:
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
        self.keep_ratio = keep_ratio
        self._layer_state = None

    def bind_packed_buffers(self, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad):
        self._layer_state = (Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad)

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
        if self._layer_state is not None and attn_metadata.max_query_len == 1:
            Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad = self._layer_state
            BT = attn_metadata.block_table
            Lens = attn_metadata.seq_lens

            if self.keep_ratio < 1.0 and int(Lens[0].item()) >= 16384:
                res = paged_k4v4_sparse_forward(
                    query, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens,
                    keep_ratio=self.keep_ratio,
                )
            else:
                res = paged_k4v4_forward(query, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)

            out_flat = res.reshape(query.shape[0], self.num_heads * self.head_size)
            if output is not None:
                output.copy_(out_flat)
                return output
            return out_flat

        return super().forward(
            layer, query, key, value, kv_cache, attn_metadata,
            output=output, output_scale=output_scale, output_block_scale=output_block_scale,
        )
