# paged-k4v4

End-to-end 4-bit KV-Cache inference engine written in OpenAI Triton featuring on-the-fly quantization (`quantize.py`), vLLM-style non-contiguous page tables (`kernel.py`), Split-K online softmax reduction (`combine.py`), `torch.library.custom_op` CUDA Graph support (`custom_op.py`), and KIVI-style residual buffering (`cache.py`).

<img width="5400" height="1620" alt="paged_k4v4_v3_enterprise" src="https://github.com/user-attachments/assets/62da0bf5-6600-4c0a-adbe-24f2faade671" />


## Benchmarks & Memory Savings (Verified on NVIDIA H100 80GB HBM3)

Tested on **NVIDIA H100 80GB HBM3** (`Batch=16`, `GQA 32/8`, `D=128`, `BlockSize=64`, Fused GQA + Tensor Cores + Per-Page V4):

| Context Len | FP16 KV VRAM | **Paged K4V4 v3.0** | VRAM Saved | PyTorch FP16 SDPA | **H100 Latency** | **Speedup vs SDPA** | **Est. HBM BW** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | 256.0 MB | **68.1 MB** | **-73.4%** | 0.093 ms | **0.127 ms** | **0.73x** | **564 GB/s** |
| **16,384** | 1,024.0 MB | **272.5 MB** | **-73.4%** | 0.349 ms | **0.412 ms** | **0.85x** | **693 GB/s** |
| **32,768** | 2,048.0 MB | **545.0 MB** | **-73.4%** | 0.688 ms | **0.804 ms** | **0.86x** | **710 GB/s** |
| **65,536** | 4,096.0 MB | **1,090.0 MB** | **-73.4%** | 1.373 ms | **1.576 ms** | **0.87x** | **725 GB/s** |

* **32-Layer 64k Context Footprint (`Batch=16`):** Reduced from **128.0 GB** (OOM on single H100) down to **34.1 GB** (fits comfortably on a single H100 80GB).
* **Long-Context Retrieval & Live Model Fidelity:** **100% Needle-in-a-Haystack recall** across 4k–64k contexts and **0.9978 Cosine Similarity** vs FP16 verified on live `Qwen/Qwen2.5-1.5B-Instruct` KV activations.
* **CUDA Graphs & HuggingFace Plug-and-Play:** Registered via `torch.library.custom_op("k4v4::paged_attention")` (`0.9928` cosine similarity under `CUDAGraph` replay) with drop-in `K4V4DynamicCache` (`hf_cache.py`).
  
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
