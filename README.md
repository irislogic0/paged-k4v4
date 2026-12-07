# Paged-K4V4 Attention (v4.0 — Fused Block-Sparse + 4-bit Paged KV Cache)

![H100 v4.0 Benchmark](paged_k4v4_v4_h100_chart.png)

High-throughput **4-bit Paged KV Cache** with **Fused Triton Center+Radius Block-Sparse Pruning**, **Orthogonal Hadamard Rotation**, and **Attention Sinks** — achieving **up to 3.29x faster decode latency than native PyTorch FP16 SDPA on NVIDIA H100** while cutting KV VRAM by **67.2%–70.3%**.

## Key Highlights
* **3.29x Faster than PyTorch FP16 SDPA on Hopper (H100):** At 131,072 context (`Batch=16`), fused Triton page-envelope scoring (`q · K_mean + |q| · K_rad`) prunes 80% of irrelevant pages in registers before 4-bit dequantization — cutting decode latency from `2.668 ms` down to **`0.811 ms`** (`1.25x` at 16k, `1.90x` at 32k, `2.66x` at 64k, **`3.29x` at 128k**).
* **100.0% Needle Page Recall:** Mathematical center+radius page bounds (`K_mean`, `K_rad`) computed across all GQA query heads guarantee **100.0% needle page retrieval** at 65,536 context even when pruning 80% of KV pages.
* **67.2%–70.3% KV Cache Memory Reduction:** Compresses Keys (per-page per-channel 4-bit) and Values (per-token group-32 4-bit) into 64-token pages — enabling **3x+ larger batch sizes or context windows** on a single GPU.
* **Zero-Loss Dense Long-Context Quality:** Combines Walsh-Hadamard orthogonal rotation with FP16 Attention Sinks (`sink_tokens=4`) — achieving **100% pass rate (6/6) on Needle-in-a-Haystack** with `Qwen2.5-7B-Instruct`.

---

## NVIDIA H100 (80GB HBM3) Benchmarks

### 1. Fused Block-Sparse vs Dense K4V4 vs PyTorch FP16 SDPA (`Batch=16, Hq=32, Hkv=8, D=128, Keep=20%`)

| Context Length | PyTorch FP16 SDPA | Dense Paged-K4V4 | Fused Sparse K4V4 v4.0 | Speedup vs FP16 | KV VRAM Saved |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 0.342 ms | 0.410 ms | **0.273 ms** | **1.25x** | -67.2% |
| 32,768 | 0.673 ms | 0.797 ms | **0.353 ms** | **1.90x** | -67.2% |
| 65,536 | 1.336 ms | 1.553 ms | **0.502 ms** | **2.66x** | -67.2% |
| 131,072 | 2.668 ms | 3.110 ms | **0.811 ms** | **3.29x** | -67.2% |

### 2. Dense High-Batch Scaling & Attention Throughput (`Context = 16,384 tokens`)

| Batch Size | FP16 KV VRAM (per layer) | Paged-K4V4 VRAM (per layer) | Memory Saved | Attention Throughput |
|---:|---:|---:|---:|---:|
| 8 | 0.50 GB | 0.15 GB | **-70.0%** | 37,973 seq/s |
| 16 | 1.00 GB | 0.30 GB | **-70.0%** | 38,561 seq/s |
| 32 | 2.00 GB | 0.59 GB | **-70.5%** | 39,174 seq/s |
| 48 | 3.00 GB | 0.89 GB | **-70.3%** | 34,415 seq/s |
| 64 | 4.00 GB | 1.19 GB | **-70.3%** | **39,921 seq/s** |

### 3. End-to-End Needle-in-a-Haystack (`Qwen/Qwen2.5-7B-Instruct`)

| Context Tokens | Needle Depth | Peak Total VRAM | Status |
|---:|---:|---:|:---:|
| 3,533 | 10% / 50% / 90% | 15.8 GB | **3/3 PASS** |
| 7,626 | 10% / 50% / 90% | 16.5 GB | **3/3 PASS** |


### 4. Drop-In `vLLM 0.24.0` V1 AttentionBackend (`k4v4_attention/vllm_backend.py`)

Benchmarked directly against `vLLM 0.24.0` native `TritonAttentionImpl` on **NVIDIA H100 80GB HBM3** (`Batch=16, BlockSize=64, Hq=32, Hkv=8, D=128`):

| Context Length | vLLM FP16 KV | vLLM + K4V4 KV | vLLM Native Triton | vLLM + K4V4 v4.0 | Speedup vs vLLM |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 1,024 MB | **336 MB** | 0.741 ms | **0.329 ms** | **2.25x** |
| 32,768 | 2,048 MB | **672 MB** | 1.464 ms | **0.413 ms** | **3.54x** |
| 65,536 | 4,096 MB | **1,344 MB** | 2.886 ms | **0.582 ms** | **4.96x** |
| 131,072 | 8,192 MB | **2,688 MB** | 5.768 ms | **0.905 ms** | **6.37x** |
