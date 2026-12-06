# paged-k4v4

End-to-end 4-bit KV-Cache inference engine written in OpenAI Triton featuring on-the-fly quantization (`quantize.py`), vLLM-style non-contiguous page tables (`kernel.py`), Split-K online softmax reduction (`combine.py`), `torch.library.custom_op` CUDA Graph support (`custom_op.py`), and KIVI-style residual buffering (`cache.py`).

<img width="4200" height="1680" alt="paged_k4v4_h100_v21" src="https://github.com/user-attachments/assets/50fc0e16-6324-46ca-80b4-f870a68062f8" />


## Benchmarks & Memory Savings (Verified on NVIDIA H100 80GB HBM3)

Tested on **NVIDIA H100 80GB HBM3** (`Batch=16`, `GQA 32/8`, `D=128`, `BlockSize=64`, Fused GQA + Tensor Cores):

| Context Len | FP16 KV VRAM | **Paged K4V4 v2.1** | VRAM Saved | PyTorch FP16 SDPA | **H100 Latency** | **Est. HBM BW** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | 256.0 MB | **76.0 MB** | **-70.3%** | 0.091 ms | **0.129 ms** | **617 GB/s** |
| **16,384** | 1,024.0 MB | **304.0 MB** | **-70.3%** | 0.349 ms | **0.486 ms** | **656 GB/s** |
| **32,768** | 2,048.0 MB | **608.0 MB** | **-70.3%** | 0.687 ms | **0.952 ms** | **669 GB/s** |
| **65,536** | 4,096.0 MB | **1,216.0 MB** | **-70.3%** | 1.371 ms | **1.872 ms** | **681 GB/s** |

* **Real Model Activation Check (`Qwen/Qwen2.5-1.5B-Instruct`):** **0.9978 Cosine Similarity** vs FP16 reference on live model KV activations.
* **32-Layer 64k Context Footprint (`Batch=16`):** Reduced from **128.0 GB** (OOM on single H100) down to **38.0 GB** (fits comfortably on a single H100 80GB).
* **CUDA Graphs & `torch.compile`:** Registered via `torch.library.custom_op("k4v4::paged_attention")` with verified `torch.cuda.CUDAGraph` replay (`0.9928` cosine similarity vs FP16).

## Architecture Highlights (v2.1)

* **Fused GQA Tensor Core Kernel (`(B, Hkv, SPLITS)`):** Loads compressed 4-bit Keys and Values once per KV head group and computes attention scores via `tl.dot` on Tensor Cores without in-loop register interleaving.
* **Asymmetric Mixed-Granularity Quantization:** Per-channel 4-bit quantization for Keys (preserving outlier channels) and group-32 4-bit quantization for Values, packed 2 elements per `uint8` byte.
* **Dynamic Split-K FlashDecoding:** Automatically scales `SPLITS` based on GPU SM count and sequence length to saturate HBM3 bandwidth during single-token decode.

## Repository Structure

```text
paged-k4v4/
├── k4v4_attention/
│   ├── __init__.py
│   ├── quantize.py      # On-the-fly 4-bit K/V packing into paged block tables
│   ├── kernel.py        # Fused GQA (B, Hkv, SPLITS) Tensor Core decode kernel
│   ├── combine.py       # Dynamic Split-K launcher & log-sum-exp reduction
│   ├── custom_op.py     # PyTorch 2.4+ custom_op registration for CUDA Graphs
│   └── cache.py         # KIVI-style layer cache with FP16 residual buffer
├── benchmarks/
│   └── bench_h100_v21.py
└── tests/
```

## Quickstart

```bash
git clone https://github.com/irislogic0/paged-k4v4.git
cd paged-k4v4
PYTHONPATH=. pytest -v
PYTHONPATH=. python benchmarks/bench_h100_v21.py
```
