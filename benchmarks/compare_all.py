import json
import os
import subprocess
import sys
import time
import urllib.request
import torch
from k4v4_attention import paged_k4v4_forward, quantize_and_append_kv_kernel
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.monitor.guard_proxy import NeuralGuardProxy

def benchmark_kernel_throughput(batch_sizes=(1, 8, 16, 32), seq_len=4096, BLK=16, Hq=32, Hkv=8, D=128):
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== BENCHMARK WYDAJNOŚCI KERNELA NA: {gpu_name} (seq_len={seq_len}) ===")
    kernel_results = []

    for B in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        max_blks = (seq_len + BLK - 1) // BLK
        total_pages = B * max_blks + 8

        # 1. Alokacja FP16 (baseline SDPA)
        k_fp16 = torch.randn((B, Hkv, seq_len, D), dtype=torch.float16, device=device)
        v_fp16 = torch.randn((B, Hkv, seq_len, D), dtype=torch.float16, device=device)
        q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device=device)
        fp16_cache_mb = round((k_fp16.numel() + v_fp16.numel()) * 2 / (1024 ** 2), 2)

        # Warmup & pomiar SDPA FP16
        for _ in range(5):
            torch.nn.functional.scaled_dot_product_attention(q, k_fp16, v_fp16, enable_gqa=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            torch.nn.functional.scaled_dot_product_attention(q, k_fp16, v_fp16, enable_gqa=True)
        torch.cuda.synchronize()
        sdpa_ms = ((time.perf_counter() - t0) / iters) * 1000
        sdpa_tps = round((B * 1000.0) / sdpa_ms, 1)

        # 2. Alokacja Paged-K4V4 (4-bit)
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

        k4v4_bytes = sum(t.numel() * t.element_size() for t in (Kp, Ksc, Kzr, Vp, Vsc, Vzr))
        k4v4_cache_mb = round(k4v4_bytes / (1024 ** 2), 2)

        quantize_and_append_kv_kernel[(B, Hkv, max_blks)](
            k_fp16, v_fp16, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
            Kmean, Krad,
            k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3),
            v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
            Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
            Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
            Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
            Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
            BT.stride(0), BT.stride(1),
            Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
            D=D, BLK=BLK, STORE_REP=True,
        )

        q_decode = q.squeeze(2)
        for _ in range(5):
            paged_k4v4_forward(q_decode, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            paged_k4v4_forward(q_decode, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        torch.cuda.synchronize()
        k4v4_ms = ((time.perf_counter() - t0) / iters) * 1000
        k4v4_tps = round((B * 1000.0) / k4v4_ms, 1)

        vram_saving = round((1.0 - (k4v4_cache_mb / fp16_cache_mb)) * 100, 1)
        print(
            f"  Batch={B:2d} | KV-Cache: FP16={fp16_cache_mb:6.1f}MB vs K4V4={k4v4_cache_mb:5.1f}MB (-{vram_saving}%) | "
            f"Decode: SDPA={sdpa_tps:7.1f} tok/s vs K4V4={k4v4_tps:7.1f} tok/s"
        )
        kernel_results.append({
            "batch_size": B,
            "fp16_kv_mb": fp16_cache_mb,
            "k4v4_kv_mb": k4v4_cache_mb,
            "vram_saving_pct": vram_saving,
            "sdpa_ms": round(sdpa_ms, 3),
            "k4v4_ms": round(k4v4_ms, 3),
            "sdpa_tok_s": sdpa_tps,
            "k4v4_tok_s": k4v4_tps,
        })

    return gpu_name, kernel_results

def benchmark_neuralguard_overhead(iterations=200):
    # Uruchamiamy lokalny serwer decyzyjny OPA w tle
    srv = """
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers()
        self.wfile.write(b'{"result":{"allow":true,"require_human":false,"reason":"ok"}}')
HTTPServer(('127.0.0.1', 8181), H).serve_forever()
"""
    with open("_bench_opa.py", "w") as f:
        f.write(srv)
    proc = subprocess.Popen([sys.executable, "_bench_opa.py"])
    time.sleep(0.5)

    try:
        log_f = "_bench_bb.jsonl"
        if os.path.exists(log_f):
            os.remove(log_f)
        ledger = BlackBoxLedger(log_f)
        proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8181, interactive_human_approval=False)
        proxy.register_tool("read_file", lambda path: "ok")

        # Warmup
        for _ in range(10):
            proxy.execute_tool("bench_agent", "read_file", {"path": "/workspace/a.txt"})

        t0 = time.perf_counter()
        for _ in range(iterations):
            proxy.execute_tool("bench_agent", "read_file", {"path": "/workspace/a.txt"})
        avg_ms = round(((time.perf_counter() - t0) / iterations) * 1000, 3)
        print(f"\n=== NARZUT BEZPIECZEŃSTWA NEURALGUARD (OPA + SHA-256 BLACK BOX) ===")
        print(f"  Średni czas pełnej weryfikacji i zapisu kryptograficznego: {avg_ms} ms / wywołanie")
        return avg_ms
    finally:
        proc.terminate()
        for p in ("_bench_opa.py", "_bench_bb.jsonl"):
            if os.path.exists(p):
                os.remove(p)

if __name__ == "__main__":
    gpu, k_res = benchmark_kernel_throughput()
    ng_ms = benchmark_neuralguard_overhead()
    with open("benchmarks/performance_results.json", "w", encoding="utf-8") as f:
        json.dump({"gpu": gpu, "kernel": k_res, "neuralguard_overhead_ms": ng_ms}, f, indent=2)
    print("\n[SAVED] Wyniki zapisane do benchmarks/performance_results.json")
