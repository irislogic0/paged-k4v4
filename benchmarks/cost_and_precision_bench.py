import json
import time
import torch
from k4v4_attention import paged_k4v4_forward, quantize_and_append_kv_kernel

# Średnie rynkowe stawki wynajmu GPU w chmurze ($/godz.)
GPU_HOURLY_RATES = {
    "T4": 0.35,
    "L4": 0.80,
    "A100": 1.60,
    "H100": 2.50,
    "H200": 3.50,
    "B200": 5.00,
}

def get_hourly_rate(gpu_name: str) -> float:
    for key, rate in GPU_HOURLY_RATES.items():
        if key in gpu_name.upper():
            return rate
    return 1.00

def run_precision_and_cost_benchmark(B=16, seq_len=4096, BLK=16, Hq=32, Hkv=8, D=128):
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    hourly_rate = get_hourly_rate(gpu_name)
    print(f"=== BENCHMARK PRECYZJI (FP16 / BF16 / FP8 / INT4) I KOSZTU 1M TOKENÓW ===")
    print(f"GPU: {gpu_name} | Szacowany koszt chmury: ${hourly_rate:.2f}/h | Batch={B}, Seq={seq_len}\n")

    q_fp16 = torch.randn((B, Hq, 1, D), dtype=torch.float16, device=device)
    k_fp16 = torch.randn((B, Hkv, seq_len, D), dtype=torch.float16, device=device)
    v_fp16 = torch.randn((B, Hkv, seq_len, D), dtype=torch.float16, device=device)

    results = []

    # 1. FP16 oraz BF16 (SDPA)
    for name, dtype in [("FP16 (SDPA)", torch.float16), ("BF16 (SDPA)", torch.bfloat16)]:
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print(f"  {name:16s} | Pominięto (brak wsparcia sprzętowego BF16 na tym GPU)")
            continue
        q_d, k_d, v_d = q_fp16.to(dtype), k_fp16.to(dtype), v_fp16.to(dtype)
        kv_mb = round((k_d.numel() + v_d.numel()) * 2 / (1024 ** 2), 2)

        for _ in range(5):
            torch.nn.functional.scaled_dot_product_attention(q_d, k_d, v_d, enable_gqa=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            torch.nn.functional.scaled_dot_product_attention(q_d, k_d, v_d, enable_gqa=True)
        torch.cuda.synchronize()
        lat_ms = ((time.perf_counter() - t0) / iters) * 1000
        tps = round((B * 1000.0) / lat_ms, 1)
        cost_1m = round((1_000_000 / tps / 3600.0) * hourly_rate, 4)

        print(f"  {name:16s} | KV-VRAM: {kv_mb:6.1f} MB | Latency: {lat_ms:6.2f} ms | Speed: {tps:7.1f} tok/s | Cost/1M: ${cost_1m:.4f}")
        results.append({"format": name, "kv_mb": kv_mb, "latency_ms": round(lat_ms, 2), "tok_s": tps, "cost_per_1m_usd": cost_1m}); del q_d, k_d, v_d; torch.cuda.empty_cache()

    # 2. Symulacja pamięci FP8 (1 bajt/element) vs Paged-K4V4 (0.5 bajta/element)
    fp8_kv_mb = round((k_fp16.numel() + v_fp16.numel()) * 1 / (1024 ** 2), 2)
    print(f"  {'FP8 KV-Cache':16s} | KV-VRAM: {fp8_kv_mb:6.1f} MB | (Wymaga Hopper H100/B200 do sprzętowego FP8)")

    # 3. Paged-K4V4 (INT4)
    max_blks = (seq_len + BLK - 1) // BLK
    total_pages = B * max_blks + 8
    Lens = torch.full((B,), seq_len, dtype=torch.int32, device=device)
    Kp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device=device)
    Ksc = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Kzr = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Vp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device=device)
    Vsc = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device=device)
    Vzr = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device=device)
    Kmean = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Krad = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    BT = torch.randperm(total_pages, dtype=torch.int32, device=device)[: B * max_blks].view(B, max_blks)

    quantize_and_append_kv_kernel[(B, Hkv, max_blks)](
        k_fp16, v_fp16, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
        k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3),
        v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1), Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        D=D, BLK=BLK, STORE_REP=True,
    )

    k4v4_mb = round(sum(t.numel() * t.element_size() for t in (Kp, Ksc, Kzr, Vp, Vsc, Vzr)) / (1024 ** 2), 2)
    qd = q_fp16.squeeze(2)
    for _ in range(5):
        paged_k4v4_forward(qd, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        paged_k4v4_forward(qd, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
    torch.cuda.synchronize()
    lat_ms = ((time.perf_counter() - t0) / 30) * 1000
    tps = round((B * 1000.0) / lat_ms, 1)
    cost_1m = round((1_000_000 / tps / 3600.0) * hourly_rate, 4)

    print(f"  {'Paged-K4V4 INT4':16s} | KV-VRAM: {k4v4_mb:6.1f} MB | Latency: {lat_ms:6.2f} ms | Speed: {tps:7.1f} tok/s | Cost/1M: ${cost_1m:.4f}")
    results.append({"format": "Paged-K4V4 INT4", "kv_mb": k4v4_mb, "latency_ms": round(lat_ms, 2), "tok_s": tps, "cost_per_1m_usd": cost_1m})

    with open("benchmarks/cost_precision_results.json", "w") as f:
        json.dump({"gpu": gpu_name, "hourly_rate_usd": hourly_rate, "results": results}, f, indent=2)

if __name__ == "__main__":
    run_precision_and_cost_benchmark()
