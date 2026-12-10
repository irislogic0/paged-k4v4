import json
import time
import numpy as np
import torch
from k4v4_attention import paged_k4v4_forward, quantize_and_append_kv_kernel

GPU_RATES_USD = {"T4": 0.35, "L4": 0.80, "A100": 1.60, "H100": 2.50, "H200": 3.50, "B200": 5.00}

def get_rate(gpu_name: str) -> float:
    for k, v in GPU_RATES_USD.items():
        if k in gpu_name.upper():
            return v
    return 1.00

def run_full_publication_suite(batch_size: int = 16, prefill_len: int = 4096, decode_steps: int = 64, BLK: int = 16, Hq: int = 32, Hkv: int = 8, D: int = 128):
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    rate = get_rate(gpu_name)
    print(f"=== PUBLICATION BENCHMARK SUITE ON: {gpu_name} (${rate:.2f}/h) ===")
    print(f"Config: batch_size={batch_size}, prefill_len={prefill_len}, decode_steps={decode_steps}\n")

    has_flash = False
    try:
        from flash_attn import flash_attn_func
        has_flash = True
    except ImportError:
        pass

    results = []

    # 1. Baseline: PyTorch SDPA (FP16) oraz FlashAttention (jeśli dostępne na H100/B200)
    engines = [("SDPA (FP16)", "sdpa")]
    if has_flash:
        engines.append(("FlashAttention-2/3 (FP16)", "flash"))

    for label, mode in engines:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        q_prefill = torch.randn((batch_size, prefill_len, Hq, D), dtype=torch.float16, device=device)
        k_cache = torch.randn((batch_size, prefill_len, Hkv, D), dtype=torch.float16, device=device)
        v_cache = torch.randn((batch_size, prefill_len, Hkv, D), dtype=torch.float16, device=device)
        q_dec = torch.randn((batch_size, 1, Hq, D), dtype=torch.float16, device=device)

        # Pomiar TTFT (Time To First Token - prefill)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "flash":
            flash_attn_func(q_prefill, k_cache, v_cache, causal=True)
        else:
            torch.nn.functional.scaled_dot_product_attention(
                q_prefill.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2), is_causal=True, enable_gqa=True
            )
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Pomiar fazy Decode (p50, p95, p99 latency oraz throughput tok/s)
        step_latencies = []
        for _ in range(decode_steps):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            if mode == "flash":
                flash_attn_func(q_dec, k_cache, v_cache, causal=False)
            else:
                torch.nn.functional.scaled_dot_product_attention(
                    q_dec.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2), enable_gqa=True
                )
            torch.cuda.synchronize()
            step_latencies.append((time.perf_counter() - ts) * 1000.0)

        mean_ms = float(np.mean(step_latencies))
        p95_ms = float(np.percentile(step_latencies, 95))
        p99_ms = float(np.percentile(step_latencies, 99))
        throughput_tps = (batch_size * 1000.0) / mean_ms
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        cost_1m = (1_000_000.0 / throughput_tps / 3600.0) * rate

        row = {
            "engine": label,
            "ttft_ms": round(ttft_ms, 2),
            "decode_mean_ms": round(mean_ms, 2),
            "p95_latency_ms": round(p95_ms, 2),
            "p99_latency_ms": round(p99_ms, 2),
            "throughput_tok_s": round(throughput_tps, 1),
            "peak_vram_mb": round(vram_mb, 1),
            "cost_per_1m_tokens_usd": round(cost_1m, 4),
        }
        results.append(row)
        del q_prefill, k_cache, v_cache, q_dec

    # 2. Paged-K4V4 (4-bit Paged KV-Cache)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    max_blks = (prefill_len + BLK - 1) // BLK
    total_pages = batch_size * max_blks + 8
    Lens = torch.full((batch_size,), prefill_len, dtype=torch.int32, device=device)
    Kp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device=device)
    Ksc = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Kzr = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Vp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device=device)
    Vsc = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device=device)
    Vzr = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device=device)
    Kmean = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    Krad = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device)
    BT = torch.randperm(total_pages, dtype=torch.int32, device=device)[: batch_size * max_blks].view(batch_size, max_blks)

    k_in = torch.randn((batch_size, Hkv, prefill_len, D), dtype=torch.float16, device=device)
    v_in = torch.randn((batch_size, Hkv, prefill_len, D), dtype=torch.float16, device=device)
    q_dec = torch.randn((batch_size, Hq, D), dtype=torch.float16, device=device)

    # TTFT = kwantyzacja stron KV + pierwszy krok uwagi
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    quantize_and_append_kv_kernel[(batch_size, Hkv, max_blks)](
        k_in, v_in, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
        k_in.stride(0), k_in.stride(1), k_in.stride(2), k_in.stride(3),
        v_in.stride(0), v_in.stride(1), v_in.stride(2), v_in.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1), Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        D=D, BLK=BLK, STORE_REP=True,
    )
    paged_k4v4_forward(q_dec, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
    torch.cuda.synchronize()
    ttft_k4 = (time.perf_counter() - t0) * 1000.0
    del k_in, v_in  # Zwalniamy bufor wejściowy FP16 po spakowaniu do 4-bit!
    torch.cuda.empty_cache()

    step_latencies_k4 = []
    for _ in range(decode_steps):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        paged_k4v4_forward(q_dec, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        step_latencies_k4.append((time.perf_counter() - ts) * 1000.0)

    mean_k4 = float(np.mean(step_latencies_k4))
    p95_k4 = float(np.percentile(step_latencies_k4, 95))
    p99_k4 = float(np.percentile(step_latencies_k4, 99))
    tps_k4 = (batch_size * 1000.0) / mean_k4
    kv_only_mb = sum(t.numel() * t.element_size() for t in (Kp, Ksc, Kzr, Vp, Vsc, Vzr)) / (1024 ** 2)
    cost_k4 = (1_000_000.0 / tps_k4 / 3600.0) * rate

    results.append({
        "engine": "Paged-K4V4 (INT4)",
        "ttft_ms": round(ttft_k4, 2),
        "decode_mean_ms": round(mean_k4, 2),
        "p95_latency_ms": round(p95_k4, 2),
        "p99_latency_ms": round(p99_k4, 2),
        "throughput_tok_s": round(tps_k4, 1),
        "kv_cache_vram_mb": round(kv_only_mb, 1),
        "cost_per_1m_tokens_usd": round(cost_k4, 4),
    })

    for r in results:
        print(json.dumps(r))

    with open("benchmarks/publication_results.json", "w") as f:
        json.dump({"gpu": gpu_name, "results": results}, f, indent=2)

if __name__ == "__main__":
    run_full_publication_suite()
