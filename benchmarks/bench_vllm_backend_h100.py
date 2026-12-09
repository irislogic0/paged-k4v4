try:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl, TritonAttentionMetadata
except ImportError:
    print("[SKIP] vLLM is not installed. Run `pip install vllm` to execute this benchmark.")
    raise SystemExit(0)

import dataclasses
import time
import torch
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl, TritonAttentionMetadata
from k4v4_attention import quantize_and_append_kv_kernel
from k4v4_attention.sparse_kernel import compute_page_rep_kernel
from k4v4_attention.vllm_backend import PagedK4V4VLLMBackend, PagedK4V4VLLMImpl

print("GPU:", torch.cuda.get_device_name(0))
B, Hq, Hkv, D, BLK = 16, 32, 8, 128, 64
scale = D ** -0.5

vllm_std = TritonAttentionImpl(
    num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hkv,
    alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto"
)
vllm_k4v4 = PagedK4V4VLLMImpl(
    num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hkv,
    alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto", keep_ratio=0.20
)

class DummyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._k_scale = torch.tensor(1.0, device="cuda")
        self._v_scale = torch.tensor(1.0, device="cuda")

dummy_layer = DummyLayer()
q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")
k_new = torch.randn((B, Hkv, D), dtype=torch.float16, device="cuda")
v_new = torch.randn((B, Hkv, D), dtype=torch.float16, device="cuda")

print(f"\n=== vLLM 0.24.0 ATTENTION BACKEND BENCHMARK NA H100 (Batch={B}, BlockSize={BLK}) ===")
print(f"{'SeqLen':>8} | {'vLLM FP16 KV':>13} | {'vLLM K4V4 KV':>13} | {'vLLM Triton':>12} | {'vLLM+K4V4 v4':>13} | {'Speedup':>8}")
print("-" * 82)

for L in (16384, 32768, 65536, 131072):
    num_blocks = B * (L // BLK)
    fp16_shape = (num_blocks, Hkv, BLK, 2 * D)
    k4_shape = PagedK4V4VLLMBackend.get_kv_cache_shape(num_blocks, BLK, Hkv, D)

    kv_fp16 = torch.zeros(fp16_shape, dtype=torch.float16, device="cuda")
    kv_k4_raw = torch.zeros(k4_shape, dtype=torch.uint8, device="cuda")
    fp16_mb = kv_fp16.numel() * 2 / (1024**2)
    k4_mb = kv_k4_raw.numel() / (1024**2)

    BT = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(B, L // BLK)
    Lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
    slot_mapping = torch.arange(B, dtype=torch.int64, device="cuda")
    query_start_loc = torch.arange(B + 1, dtype=torch.int32, device="cuda")

    meta_kwargs = {
        "num_actual_tokens": B,
        "max_query_len": 1,
        "query_start_loc": query_start_loc,
        "max_seq_len": L,
        "seq_lens": Lens,
        "block_table": BT,
        "slot_mapping": slot_mapping,
    }
    valid_fields = {f.name for f in dataclasses.fields(TritonAttentionMetadata)}
    for f in dataclasses.fields(TritonAttentionMetadata):
        if f.name not in meta_kwargs and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            meta_kwargs[f.name] = False if f.type is bool else (0 if f.type is int else None)
    meta = TritonAttentionMetadata(**{k: v for k, v in meta_kwargs.items() if k in valid_fields})

    k_src = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
    v_src = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")

    Kp = torch.zeros((num_blocks, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Ksc = torch.zeros((num_blocks, Hkv, D), dtype=torch.float16, device="cuda")
    Kzr = torch.zeros((num_blocks, Hkv, D), dtype=torch.float16, device="cuda")
    Kmean = torch.zeros((num_blocks, Hkv, D), dtype=torch.float16, device="cuda")
    Krad = torch.zeros((num_blocks, Hkv, D), dtype=torch.float16, device="cuda")
    Vp = torch.zeros((num_blocks, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Vsc = torch.zeros((num_blocks, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
    Vzr = torch.zeros((num_blocks, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")

    quantize_and_append_kv_kernel[(B, Hkv, L // BLK)](
        k_src, v_src, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
        k_src.stride(0), k_src.stride(1), k_src.stride(2), k_src.stride(3),
        v_src.stride(0), v_src.stride(1), v_src.stride(2), v_src.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1), D=D, BLK=BLK,
    )
    compute_page_rep_kernel[(B, Hkv, L // BLK)](
        k_src, Kmean, Krad, BT,
        k_src.stride(0), k_src.stride(1), k_src.stride(2), k_src.stride(3),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        BT.stride(0), BT.stride(1), D=D, BLK=BLK,
    )
    vllm_k4v4.bind_packed_buffers(Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad)

    out_buf = torch.empty((B, Hq * D), dtype=torch.float16, device="cuda")

    for _ in range(15):
        vllm_std.forward(dummy_layer, q, k_new, v_new, kv_fp16, meta, output=out_buf)
        vllm_k4v4.forward(dummy_layer, q, k_new, v_new, kv_k4_raw, meta, output=out_buf)
    torch.cuda.synchronize()

    iters = 80
    t0 = time.perf_counter()
    for _ in range(iters):
        vllm_std.forward(dummy_layer, q, k_new, v_new, kv_fp16, meta, output=out_buf)
    torch.cuda.synchronize()
    ms_std = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        vllm_k4v4.forward(dummy_layer, q, k_new, v_new, kv_k4_raw, meta, output=out_buf)
    torch.cuda.synchronize()
    ms_k4 = (time.perf_counter() - t0) * 1000 / iters

    print(f"{L:8d} | {fp16_mb:9.0f} MB | {k4_mb:9.0f} MB | {ms_std:8.3f} ms | {ms_k4:9.3f} ms | {ms_std / ms_k4:7.2f}x")
    del kv_fp16, kv_k4_raw, k_src, v_src, Kp, Ksc, Kzr, Kmean, Krad, Vp, Vsc, Vzr
    torch.cuda.empty_cache()
