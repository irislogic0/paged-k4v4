!git pull
import importlib, k4v4_attention
importlib.reload(k4v4_attention)

from .kernel import paged_k4v4_gqa_kernel
from .quantize import quantize_and_append_kv_kernel
from .combine import paged_k4v4_forward
from .sparse_kernel import paged_k4v4_sparse_forward, select_top_pages_fused
from .cache import PagedK4V4LayerCache


def register_vllm_plugin():
    try:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
        register_backend(
            AttentionBackendEnum.CUSTOM,
            "k4v4_attention.vllm_backend.PagedK4V4VLLMBackend",
        )
    except ImportError:
        pass

from .hf_cache import K4V4DynamicCache
from .hf_attention import register_paged_k4v4, k4v4_sdpa_attention_forward

try:
    register_paged_k4v4()
except Exception:
    pass

