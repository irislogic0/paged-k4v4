import time
import torch
import torch.nn.functional as F
from k4v4_attention import quantize_and_append_kv_kernel, paged_k4v4_forward

print("GPU:", torch.cuda.get_device_name(0))
Hq, Hkv, D, BLK = 32, 8, 128, 64
L = 16384
batches = [8, 16, 32, 48, 64]

print(f"\n=== BATCH SCALING & MEMORY WALL NA H100 (Context = {L} tokens) ===")
print(f"{'Batch':>6} | {'FP16 Status / VRAM':>22} | {'K4V4 Status / VRAM':>22} | {'K4V4 Throughput':>18}")
print("-" * 78)

for B in batches:
    q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")

    fp16_str = "OOM (>80 GB)"
    try:
        k = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
        v = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
        vram_gb = (k.numel() + v.numel()) * 2 / (1024**3)
        _ = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True)
        torch.cuda.synchronize()
        fp16_str = f"OK ({vram_gb:.2f} GB)"
        del k, v
    except torch.cuda.OutOfMemoryError:
        fp16_str = "OOM (>80 GB)"
    torch.cuda.empty_cache()

    k4_str = "OOM"
    tps_str = "-"
    try:
        num_pages = B * (L // BLK)
        Lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
        BT = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(B, L // BLK)
        Kp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
        Ksc = torch.ones((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
        Kzr = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
        Vp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
        Vsc = torch.ones((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
        Vzr = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")

        bytes_total = sum(t.numel() * t.element_size() for t in (Kp, Ksc, Kzr, Vp, Vsc, Vzr))
        vram_gb = bytes_total / (1024**3)

        for _ in range(10):
            _ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters

        k4_str = f"OK ({vram_gb:.2f} GB)"
        tps_str = f"{B / dt:,.0f} seq/s"
        del Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens
    except torch.cuda.OutOfMemoryError:
        k4_str = "OOM"
    del q
    torch.cuda.empty_cache()

    print(f"{B:6d} | {fp16_str:>22} | {k4_str:>22} | {tps_str:>18}")
