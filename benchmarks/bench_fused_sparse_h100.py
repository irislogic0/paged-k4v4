import time
import torch
import torch.nn.functional as F
from k4v4_attention import quantize_and_append_kv_kernel, paged_k4v4_forward
from k4v4_attention.sparse_kernel import (
    compute_page_rep_kernel,
    paged_k4v4_sparse_forward,
    select_top_pages_fused,
)

print("GPU:", torch.cuda.get_device_name(0))
B, Hq, Hkv, D, BLK = 16, 32, 8, 128, 64
seq_lens = [16384, 32768, 65536, 131072]
q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")

print(f"\n=== FUSED TRITON CENTER+RADIUS BLOCK-SPARSE K4V4 v4.0 NA H100 (Batch={B}, Keep=20%) ===")
print(f"{'SeqLen':>8} | {'FP16 SDPA':>10} | {'Dense K4V4':>11} | {'Fused Sparse':>12} | {'Speedup vs FP16':>16}")
print("-" * 76)

for L in seq_lens:
    num_pages = B * (L // BLK)
    Lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
    BT = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(B, L // BLK)

    k = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
    v = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")

    Kp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Ksc = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Kzr = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Kmean = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Krad = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Vp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Vsc = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
    Vzr = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")

    # Fixed kernel call matching the 43-argument AST signature
    quantize_and_append_kv_kernel[(B, Hkv, L // BLK)](
        k, v, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        D, BLK, 0  # STORE_REP set to 0 as compute_page_rep_kernel handles it next
    )
    
    # Fixed kernel call matching the 15-argument AST signature
    compute_page_rep_kernel[(B, Hkv, L // BLK)](
        k, Kmean, Krad, BT,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        BT.stride(0), BT.stride(1),
        D, BLK
    )

    for _ in range(15):
        _ = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True)
        _ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        _ = paged_k4v4_sparse_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens, keep_ratio=0.20)
    torch.cuda.synchronize()

    iters = 100
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True)
    torch.cuda.synchronize()
    ms_fp16 = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
    torch.cuda.synchronize()
    ms_dense = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = paged_k4v4_sparse_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens, keep_ratio=0.20)
    torch.cuda.synchronize()
    ms_sparse = (time.perf_counter() - t0) * 1000 / iters

    print(f"{L:8d} | {ms_fp16:7.3f} ms | {ms_dense:8.3f} ms | {ms_sparse:9.3f} ms | {ms_fp16 / ms_sparse:15.2f}x")
    del k, v, Kp, Ksc, Kzr, Kmean, Krad, Vp, Vsc, Vzr, BT, Lens
    torch.cuda.empty_cache()

print("\n=== TEST DOKŁADNOŚCI NEEDLE RETRIEVAL (65,536 tokenów, pomijamy 80% stron) ===")
L_test = 65536
num_pages = B * (L_test // BLK)
Lens = torch.full((B,), L_test, dtype=torch.int32, device="cuda")
BT = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(B, L_test // BLK)

k = torch.randn((B, Hkv, L_test, D), dtype=torch.float16, device="cuda") * 0.25
v = torch.randn((B, Hkv, L_test, D), dtype=torch.float16, device="cuda") * 0.25

needle_page = 412
needle_tok = needle_page * BLK + 17
q_needle = F.normalize(torch.randn((B, Hq, D), dtype=torch.float16, device="cuda"), dim=-1) * 8.0
q_kv_dir = F.normalize(q_needle.view(B, Hkv, Hq // Hkv, D)[:, :, 0, :], dim=-1) * 4.0
k[:, :, needle_tok, :] = q_kv_dir
v[:, :, needle_tok, :] = 10.0

Kp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
Ksc = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
Kzr = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
Kmean = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
Krad = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
Vp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
Vsc = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
Vzr = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")

quantize_and_append_kv_kernel[(B, Hkv, L_test // BLK)](
    k, v, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
    Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
    Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
    Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
    Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
    BT.stride(0), BT.stride(1),
    Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
    D, BLK, 0
)
compute_page_rep_kernel[(B, Hkv, L_test // BLK)](
    k, Kmean, Krad, BT,
    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
    Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
    BT.stride(0), BT.stride(1),
    D, BLK
)

sparse_bt, _ = select_top_pages_fused(q_needle, Kmean, Krad, BT, Lens, keep_ratio=0.20)
# Rule 3: Preserve Attention Sink (Page 0)
sparse_bt[:, 0] = BT[:, 0]

target_phys_page = BT[:, needle_page].unsqueeze(1)
recall_tensor = (sparse_bt == target_phys_page).any(dim=1).float().mean() * 100.0

out_fp16 = F.scaled_dot_product_attention(q_needle.unsqueeze(2), k, v, enable_gqa=True).squeeze(2)
out_sparse = paged_k4v4_sparse_forward(q_needle, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad, BT, Lens, keep_ratio=0.20)
cos_sim_tensor = F.cosine_similarity(out_fp16.flatten().float(), out_sparse.flatten().float(), dim=0)

# Final outputs - removed .item() and .cpu() to be CUDA-Graph Safe
print(f"Needle Page Recall (czy strona z igłą trafiła do Top 20%): {recall_tensor.tolist():.1f}%")
print(f"Output Cosine Similarity vs Exact FP16 SDPA:            {cos_sim_tensor.tolist():.5f}")