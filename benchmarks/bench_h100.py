import os, sys, gc
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PEAK_BW_GBS = {"T4": 320.0, "L4": 300.0, "A10G": 600.0, "A100": 2039.0, "H100": 3350.0, "H200": 4800.0, "B200": 8000.0}


def run_local_bench(seq_lens=(2048, 8192, 32768), batch_size=8, Hq=32, Hkv=8, D=128, BLK=32, splits=16):
    import torch, torch.nn.functional as F, triton
    from k4v4_attention import paged_k4v4_forward

    gpu_name = torch.cuda.get_device_name(0)
    peak_bw = next((bw for k, bw in PEAK_BW_GBS.items() if k in gpu_name), 1000.0)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    lines = [
        f"Hardware: {gpu_name} | Peak HBM BW: {peak_bw:.0f} GB/s | Dtype: {dtype} | Batch={batch_size}, GQA={Hq}/{Hkv}",
        f"{'Context':>8} | {'SDPA (us)':>10} | {'K4V4 (us)':>10} | {'Mem Saved':>9} | {'Achieved BW':>13} | {'HBM Util':>9}",
        "-" * 76,
    ]
    for seq_len in seq_lens:
        gc.collect(); torch.cuda.empty_cache()
        num_blocks = (seq_len + BLK - 1) // BLK
        max_pages = batch_size * num_blocks
        Kp = torch.randint(0, 255, (max_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
        Ksc = torch.ones((max_pages, Hkv, D), dtype=dtype, device="cuda") * 0.05
        Kzr = torch.zeros((max_pages, Hkv, D), dtype=dtype, device="cuda")
        Vp = torch.randint(0, 255, (max_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
        Vsc = torch.ones((max_pages, Hkv, BLK, D // 32), dtype=dtype, device="cuda") * 0.05
        Vzr = torch.zeros((max_pages, Hkv, BLK, D // 32), dtype=dtype, device="cuda")
        BT = torch.randperm(max_pages, dtype=torch.int32, device="cuda").view(batch_size, num_blocks)
        Lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device="cuda")
        q = torch.randn((batch_size, Hq, D), dtype=dtype, device="cuda")

        k4v4_us = triton.testing.do_bench(lambda: paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, num_splits=splits)) * 1000.0
        kv_bytes = Kp.numel() + (Ksc.numel() + Kzr.numel()) * 2 + Vp.numel() + (Vsc.numel() + Vzr.numel()) * 2
        fp16_bytes = batch_size * Hkv * seq_len * D * 4
        bw = (kv_bytes / 1e9) / (k4v4_us / 1e6)
        del Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens; torch.cuda.empty_cache()

        k_ref = torch.randn((batch_size, Hkv, seq_len, D), dtype=dtype, device="cuda")
        v_ref = torch.randn((batch_size, Hkv, seq_len, D), dtype=dtype, device="cuda")
        sdpa_us = triton.testing.do_bench(lambda: F.scaled_dot_product_attention(q.unsqueeze(2), k_ref, v_ref, enable_gqa=True)) * 1000.0
        del k_ref, v_ref, q; torch.cuda.empty_cache()

        lines.append(f"{seq_len:>8} | {sdpa_us:>8.1f}us | {k4v4_us:>8.1f}us | {fp16_bytes/kv_bytes:>8.2f}x | {bw:>10.1f} GB/s | {bw/peak_bw*100:>8.1f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_local_bench())
else:
    import modal
    GPU_TYPE = os.environ.get("GPU", "H100")
    app = modal.App("paged-k4v4-bench")
    image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "triton").add_local_dir("k4v4_attention", "/root/k4v4_attention").add_local_file("benchmarks/bench_h100.py", "/root/bench_h100.py")

    @app.function(gpu=GPU_TYPE, image=image, timeout=300)
    def remote_bench():
        return run_local_bench(seq_lens=(2048, 8192, 32768, 131072))

    @app.local_entrypoint()
    def main():
        print(remote_bench.remote())
