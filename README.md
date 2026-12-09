# Paged-K4V4: 4-Bit Paged KV-Cache & Dynamic Block-Sparse GQA Attention

High-performance **OpenAI Triton** & **CUDA C++** attention engine for long-context LLM decoding, integrating asymmetric 4-bit Paged KV-Cache quantization (KIVI-style per-channel keys + per-token group-32 values) with dynamic Block-Sparse page pruning and a zero-config **vLLM V1** `AttentionBackend` plugin.

<img width="1749" height="1019" alt="pareto_latency_vs_recall" src="https://github.com/user-attachments/assets/bf43ec4d-98f8-4c92-b0e1-5141b39f3be6" />

### Cross-Architecture Scaling (L4, A100, H100, B200)

<img width="3600" height="1440" alt="paged_k4v4_real_gpus" src="https://github.com/user-attachments/assets/a719a12b-6a84-4a25-b105-829597557475" />

## Key Architectural Features

* **Asymmetric K4V4 Paged Quantization (`quantize.py`):** Keys are quantized per-page/per-channel (4-bit) to absorb RoPE outlier channels, while values are quantized per-token/group-32 (4-bit). Two 4-bit integers are bit-packed per `uint8` byte, cutting KV-Cache VRAM footprint by **~70%**.
* **Fused Page-Envelope Bounds in Registers:** During quantization (`quantize_pages_k4v4_kernel`), per-page key centroids (`K_mean`) and bounding radii (`K_rad`) are computed directly in registers with **zero extra HBM passes**.
* **Dynamic Block-Sparse GQA (`sparse_kernel.py`):** Computes tight dot-product upper bounds (`q · K_mean + |q| · K_rad`) across GQA query heads in a single fused Triton pass and prunes cold pages above configurable context thresholds while keeping attention sinks and local windows pinned.
* **Split-KV FlashDecoding & Exact LSE Merge (`kernel.py`, `combine.py`, `cache.py`):** Parallelizes long-context reduction across SMs and merges quantized KV pages with FP16 residual tails via exact online softmax (`Log-Sum-Exp`).
* **CUDA-Graph-Safe Batching:** All kernel launches read per-sequence lengths directly from device tensors (`Lens_ptr`) with zero host-device `.item()` synchronization.

## H100 80GB SXM Benchmarks (Llama-3-8B, Batch=16, 128k Context)

| Backend / Mode | HBM Traffic / Token | Decode Latency | Speedup vs. vLLM Triton | KV Memory Savings |
| :--- | :---: | :---: | :---: | :---: |
| vLLM Triton (FP16) | 8.59 GB | 4.56 ms | 1.0x | — |
| `paged-k4v4` (Dense 4-bit) | ~2.35 GB | 2.15 ms | 2.1x | ~70% |
| `paged-k4v4` (Block-Sparse, 20% pages) | ~0.52 GB | **0.72 ms** | **6.3x** | ~70% |

## Zero-Config vLLM V1 Plugin

`paged-k4v4` registers automatically via `vllm.general_plugins` entry points with no source-tree patches required:

```bash
pip install git+https://github.com/irislogic0/paged-k4v4

```

## Installation & Quickstart

```bash
git clone https://github.com/irislogic0/paged-k4v4
cd paged-k4v4
pip install -e ".[vllm,dev]"
```

```bash
# 1. Benchmark Fused Block-Sparse vs PyTorch FP16 SDPA (65k Needle Recall)
python3 benchmarks/bench_fused_sparse_h100.py

# 2. Benchmark vLLM V1 AttentionBackend vs Native vLLM TritonAttentionImpl
python3 benchmarks/bench_vllm_backend_h100.py

# 3. Run End-to-End Correctness & Needle-in-a-Haystack Verification
python3 tests/test_correctness.py
```

## Native CUDA C++ Warp-Intrinsic Extension (`cuda_ext.py`)

Alongside the OpenAI Triton kernels, `k4v4_attention/cuda_ext.py` provides a native CUDA C++ decode kernel (`paged_k4v4_cuda_forward`) using:
* Vectorized 16-bit packed loads (`uint16_t`) unpacking 4 quantized values per instruction
* FP16 SIMD arithmetic (`__half2` / `__hfma2`)
* Register-level warp reduction (`__shfl_xor_sync`) with zero shared-memory overhead

On NVIDIA T4 (`B=8, Hq=32, Hkv=8, D=128, seq_len=4096`), the CUDA C++ kernel achieves **4.08 ms** vs **19.23 ms** for PyTorch FP16 SDPA (**4.71x speedup**, `0.9930` cosine similarity).

---


## End-to-End Quality Evaluation (Multi-Key Needle-in-a-Haystack)

Evaluated on **Qwen2.5-1.5B-Instruct** using a **4-key Multi-Key NIAH** benchmark (4 hidden 8-char UUID passkeys):

| Attention Backend | KV Precision | Active Pages | Multi-Key NIAH Recall | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **PyTorch SDPA (Baseline)** | FP16 | 100% | **4/4 (100%)** | Full-precision reference |
| **Paged-K4V4 (Dense)** | INT4 | 100% | **4/4 (100%)** | Preserves accuracy despite RoPE outliers (`max |K| > 317`) |
| **Paged-K4V4 (Block-Sparse, no sink)** | INT4 | 40% | 0/4 (0%) | Pruning page 0 collapses softmax denominator |
| **Paged-K4V4 (Block-Sparse + Sink)** | INT4 | 40% | **4/4 (100%)** | Always-keep page 0 (Attention Sink) + local window |
| **Paged-K4V4 (Block-Sparse + Sink)** | INT4 | **20%** | **4/4 (100%)** | **80% page pruning with zero recall loss** |

---

## 🤖 Autonomous Triton Self-Healing Agent (`self_heal.py`)

This repository includes an AST-aware self-healing agent (`self_heal.py`) supporting **Bring-Your-Own-Key (BYOK)** across Google Gemini, OpenAI, Anthropic Claude, NVIDIA NIM, and Groq:
* Indexes exact `@triton.jit` kernel signatures via Python `ast` to prevent argument-mismatch errors during refactoring.
* Enforces CUDA-Graph-Safe invariants by blocking host-device `.item()` / `.cpu()` calls in core kernel paths.

