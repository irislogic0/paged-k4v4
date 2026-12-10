# Technical Report: Paged-K4V4 & NeuralGuard
**High-Throughput 4-Bit Paged KV-Cache Attention with Cryptographically Audited Zero-Trust Control for Autonomous Agents**

> **“AI can evolve. Humans must stay in control.”**  
> *“We don’t need to know everything AI thinks. We need to know what it does and have the ability to stop its actions.”*

---

## 1. Abstract & Motivation
Deploying autonomous AI agents in production faces two fundamental bottlenecks:
1. **Memory Wall (VRAM Bottleneck):** Long-context reasoning and multi-agent concurrency rapidly exhaust GPU HBM due to uncompressed FP16 Key-Value (KV) caches.
2. **Control & Auditability Gap:** Autonomous agents connected to external tools (via Model Context Protocol, shell, or file systems) lack deterministic policy enforcement, human-in-the-loop gates, and tamper-evident audit trails.

This report evaluates the integration of **Paged-K4V4** (a 4-bit paged KV-cache attention engine implemented in OpenAI Triton) with **NeuralGuard** (an independent Zero-Trust supervision layer combining Open Policy Agent, stateful risk budgeting, vector state probing, and a SHA-256 cryptographic Black Box).

---

## 2. System Architecture
* **Paged-K4V4 Attention Engine (`k4v4_attention/`):** Compresses KV-cache pages into 4-bit packed integers (`Kp`, `Vp`) with per-page channel scales (`Ksc`, `Kzr`) and per-token group scales (`Vsc`, `Vzr`), alongside page-level geometric centroids (`Kmean`, `Krad`).
* **NeuralGuard Policy Proxy (`neuralguard/monitor/`):** Intercepts every tool call before execution, queries an isolated **Open Policy Agent (OPA / Rego)** daemon in **Fail-Closed** mode, enforces stateful rate/exfiltration limits (`RiskBudgetController`), and requires human approval for high-risk actions.
* **NeuralGuard Black Box (`neuralguard/blackbox/` & `audit/`):** Records all agent actions and vector probes into an append-only JSONL ledger linked by a **SHA-256** cryptographic hash-chain (`BlackBoxLedger`), verifiable via `BlackBoxReplayer`.

---

## 3. Experimental Methodology & Hardware Setup
* **Hardware:** NVIDIA Tesla T4 (16 GB GDDR6, Turing architecture)
* **Software:** Python 3.13, PyTorch (CUDA), OpenAI Triton, Transformers (`Qwen/Qwen2.5-1.5B-Instruct`)
* **Reproducibility:**
  ```bash
  git clone -b neuralguard-integration https://github.com
  cd paged-k4v4 && pip install -e .
  python3 -m pytest -v
  PYTHONPATH=. python3 benchmarks/eval_niah.py
  PYTHONPATH=. python3 benchmarks/compare_all.py
  ```

---

## 4. Empirical Results

### 4.1 Long-Context Retrieval Quality (Needle-in-a-Haystack)
Evaluated on `Qwen/Qwen2.5-1.5B-Instruct` across context lengths (`1015`, `2004`, `3959` tokens) and needle depths (`0.1`, `0.5`, `0.9`):

| Backend | Precision | Context Lengths | Depths Tested | Retrieval Accuracy | Peak VRAM (4k ctx) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Paged-K4V4** | **INT4 (4-bit)** | **1k – 4k tokens** | **0.1, 0.5, 0.9** | **100.0% (9/9 PASS)** | **3588.2 MB** |

*(Increasing context length 4x from 1015 to 3959 tokens added only **83.0 MB** of peak VRAM).*

### 4.2 KV-Cache Memory Savings & Kernel Throughput (`seq_len = 4096`)

| Batch Size | FP16 KV-Cache | Paged-K4V4 KV-Cache | VRAM Reduction | SDPA (FP16) Decode | Paged-K4V4 Decode |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 16.0 MB | **5.7 MB** | **-64.6%** | 2334.7 tok/s | 1236.0 tok/s |
| **8** | 128.0 MB | **44.2 MB** | **-65.5%** | 6092.3 tok/s | 1254.6 tok/s |
| **16** | 256.0 MB | **88.2 MB** | **-65.6%** | 7804.6 tok/s | 1250.5 tok/s |
| **32** | 512.0 MB | **176.2 MB** | **-65.6%** | 5392.0 tok/s | 1435.9 tok/s |

### 4.3 Security Gate Latency Overhead & Red-Team Verification
* **Full Policy + Cryptographic Audit Overhead:** **`4.387 ms`** per tool invocation (OPA HTTP evaluation + SHA-256 hash-chain append).
* **Automated Security & Correctness Suite:** **29/29 tests passing** (`tests/test_correctness.py` + `tests/test_neuralguard.py`), blocking 100% of simulated Garak red-team probes, path traversal attempts, and post-read network exfiltration.

---

## 5. Limitations & Future Work (H100 / H200 & vLLM Serving)
1. **Compute vs. Memory Bound on Turing (T4):** While Paged-K4V4 reduces KV-cache memory footprint by **~65.6%** on T4, on-the-fly INT4 dequantization is compute-bound at `seq_len = 4096` compared to C++ SDPA kernels. Full decode throughput speedups require Hopper/Blackwell GPUs (**H100 / H200**) at long sequence lengths (`32k–128k` tokens) where HBM bandwidth dominates.
2. **Production Serving:** Next milestones include full vLLM V1 Custom Attention Backend integration and hardware-enforced sandbox isolation (`gVisor` / `eBPF`).
