import subprocess
import modal

image = (
	modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
	.pip_install("torch", "triton", "ninja", "transformers", "numpy")
	.add_local_dir(".", remote_path="/root/repo")
)

app = modal.App("paged-k4v4-cuda-h100", image=image)

@app.function(gpu="H100", timeout=900)
def bench_cuda_h100():
	script = """
import time, torch
import torch.nn.functional as F
from k4v4_attention import quantize_and_append_kv_kernel, paged_k4v4_forward
from k4v4_attention.cuda_ext import paged_k4v4_cuda_forward

print("GPU:", torch.cuda.get_device_name(0))
B, Hq, Hkv, D, BLK = 16, 32, 8, 128, 64
seq_lens = [4096, 8192, 16384, 32768, 65536]
q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")

print(f"{'SeqLen':>8} | {'FP16 SDPA':>11} | {'Triton K4V4':>11} | {'CUDA lop3':>11} | {'Speedup vs FP16':>15}")
print("-" * 72)

for L in seq_lens:
    num_pages = B * (L // BLK)
    Lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
    BT = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(B, L // BLK)

    k = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
    v = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")

    Kp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Ksc = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Kzr = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Vp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Vsc = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
    Vzr = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")

    quantize_and_append_kv_kernel[(B, Hkv, L // BLK)](
        k, v, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1), D=D, BLK=BLK,
    )

    for _ in range(15):
        _ = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True)
        _ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
        _ = paged_k4v4_cuda_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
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
    ms_triton = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = paged_k4v4_cuda_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
    torch.cuda.synchronize()
    ms_cuda = (time.perf_counter() - t0) * 1000 / iters

    print(f"{L:8d} | {ms_fp16:8.3f} ms | {ms_triton:8.3f} ms | {ms_cuda:8.3f} ms | {ms_fp16 / ms_cuda:14.2f}x")
    del k, v, Kp, Ksc, Kzr, Vp, Vsc, Vzr
    torch.cuda.empty_cache()
"""
	subprocess.run(
		["python3", "-c", script],
		cwd="/root/repo",
		env={"PYTHONPATH": "/root/repo", "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"},
		check=True,
	)

@app.local_entrypoint()
def main():
	bench_cuda_h100.remote()
