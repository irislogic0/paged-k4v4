import json
import time
import torch
from k4v4_attention import paged_k4v4_forward, quantize_and_append_kv_kernel

def run_hopper_comparison(batch_sizes=(1, 16, 32), seq_len=8192, BLK=16, Hq=32, Hkv=8, D=128):
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"=== BENCHMARK PORÓWNAWCZY NA: {gpu} (seq_len={seq_len}) ===")

    has_flash = False
    try:
        from flash_attn import flash_attn_func
        has_flash = True
    except ImportError:
        pass

    has_flashinfer = False
    try:
        import flashinfer
        has_flashinfer = True
    except ImportError:
        pass

    print(f"Wykryte silniki: Paged-K4V4=TAK | SDPA=TAK | FlashAttention={has_flash} | FlashInfer={has_flashinfer}\n")
    report = []

    for B in batch_sizes:
        torch.cuda.empty_cache()
        q = torch.randn((B, 1, Hq, D), dtype=torch.float16, device=device)
        k = torch.randn((B, seq_len, Hkv, D), dtype=torch.float16, device=device)
        v = torch.randn((B, seq_len, Hkv, D), dtype=torch.float16, device=device)

        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        for _ in range(5):
            torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True)
        torch.cuda.synchronize()
        sdpa_tps = round((B * 30) / (time.perf_counter() - t0), 1)

        fa_tps = None
        if has_flash:
            for _ in range(5):
                flash_attn_func(q, k, v, causal=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                flash_attn_func(q, k, v, causal=True)
            torch.cuda.synchronize()
            fa_tps = round((B * 30) / (time.perf_counter() - t0), 1)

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
            kt, vt, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
            kt.stride(0), kt.stride(1), kt.stride(2), kt.stride(3),
            vt.stride(0), vt.stride(1), vt.stride(2), vt.stride(3),
            Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
            Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
            Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
            Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
            BT.stride(0), BT.stride(1), Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
            D=D, BLK=BLK, STORE_REP=True,
        )
        qd = q.squeeze(1)
        for _ in range(5):
            paged_k4v4_forward(qd, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            paged_k4v4_forward(qd, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        k4v4_tps = round((B * 30) / (time.perf_counter() - t0), 1)

        row = {"batch": B, "sdpa_tok_s": sdpa_tps, "flash_attn_tok_s": fa_tps, "k4v4_tok_s": k4v4_tps}
        print(f"  Batch={B:2d} | SDPA={sdpa_tps} tok/s | FlashAttn={fa_tps} tok/s | Paged-K4V4={k4v4_tps} tok/s")
        report.append(row)

    with open("benchmarks/hopper_results.json", "w") as f:
        json.dump({"gpu": gpu, "results": report}, f, indent=2)

if __name__ == "__main__":
    run_hopper_comparison()
