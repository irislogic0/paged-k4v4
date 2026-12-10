# Paged-K4V4 + NeuralGuard 🛡️

> **“AI can evolve. Humans must stay in control.”**  
> *“We don’t need to know everything AI thinks. We need to know what it does and have the ability to stop its actions.”*

**Paged-K4V4 + NeuralGuard** combines a high-throughput **4-bit Paged KV-Cache Attention** engine (`k4v4_attention`) with an independent, cryptographically audited **Zero-Trust Supervision & Control Framework** (`neuralguard`) for autonomous AI agents.

📄 **Technical Report:** [`TECHNICAL_REPORT.md`](./TECHNICAL_REPORT.md) | 🔒 **Security & Red-Team Policy:** [`SECURITY.md`](./SECURITY.md)

---

## 📊 Key Empirical & Security Results

Evaluated on NVIDIA Tesla T4 (`Qwen/Qwen2.5-1.5B-Instruct`):
* **KV-Cache Memory Savings:** **-65.6% VRAM** (`176.2 MB` vs `512.0 MB` FP16 at `batch_size=32, seq_len=4096`)
* **Long-Context Retrieval Quality (Needle-in-a-Haystack):** **100.0% accuracy (9/9 PASS)** across 1k–4k context lengths and depths `0.1, 0.5, 0.9`
* **Security Gate Latency Overhead:** **`4.387 ms`** per tool call (OPA policy evaluation + SHA-256 hash-chain append)
* **Automated Test Suite:** **`29/29 passed`** in a clean-room environment (`tests/test_correctness.py` + `tests/test_neuralguard.py`)

---

## 🏗️ System Architecture

```text
AGENT AI (LLM / MCP) ──▶ NEURALESE PROBE & THREAT DETECTOR ──▶ OPA POLICY GATE (Rego) ──▶ [HUMAN APPROVAL] ──▶ TOOL
                                      │                                   │
                                      ▼                                   ▼
                        BLACK BOX LEDGER (SHA-256) ◀────────────── KILL-SWITCH (ISOLATION)
```

### Core Modules
1. **Paged-K4V4 Attention Engine (`k4v4_attention/`):**
   * 4-bit quantized paged KV-cache kernels written in **OpenAI Triton** (`quantize.py`, `kernel.py`, `sparse_kernel.py`).
   * Native integration with Hugging Face `transformers` (`attn_implementation="paged_k4v4"`, `K4V4DynamicCache`) and vLLM V1 backend support.
2. **NeuralGuard Black Box (`neuralguard/blackbox/` & `neuralguard/audit/`):**
   * Immutable, append-only event ledger secured by a **SHA-256 cryptographic hash-chain** (`BlackBoxLedger`).
   * Deterministic incident reconstruction and tamper verification via `BlackBoxReplayer`.
3. **Zero-Trust Policy Gate & Risk Budgeting (`neuralguard/policies/` & `neuralguard/monitor/`):**
   * Fail-closed policy enforcement powered by **Open Policy Agent (OPA / Rego)** (`agent_policy.rego`).
   * Mandatory **Human-in-the-Loop** approval for high-risk operations, instant agent isolation (**Kill-Switch**), and stateful **Data Exfiltration Guard** (`RiskBudgetController`).
4. **Neuralese Vector Probe & Garak Red-Teaming (`neuralguard/communication/` & `neuralguard/detector/`):**
   * Captures and monitors vector representations directly from KV-cache pages and hidden states to detect covert multi-agent coordination.
   * Built-in red-team vulnerability scanner inspired by **Garak** (`redteam_garak.py`).
5. **MCP Wrapper & Container Sandbox (`mcp_adapter.py` & `neuralguard/isolation/`):**
   * Drop-in middleware for **Model Context Protocol (MCP)** JSON-RPC tool calls.
   * Ready-to-deploy **Docker Compose** setup isolating OPA, **Langfuse** observability, and a read-only agent sandbox.

---

## 🚀 Quick Start & Reproduction

### 1. Installation
```bash
git clone -b neuralguard-integration https://github.com
cd paged-k4v4
pip install -e .
```

### 2. Run Automated Correctness & Security Tests
```bash
python3 -m pytest -v
```

### 3. Run Benchmarks (Quality & Performance)
```bash
PYTHONPATH=. python3 benchmarks/eval_niah.py
PYTHONPATH=. python3 benchmarks/compare_all.py
```

### 4. Inspect & Replay Black Box Audit Logs
```bash
neuralguard audit --log neuralguard_blackbox.jsonl
```

---

## 🤝 Contributing & Security Testing
We welcome security researchers, QA engineers, and AI developers to test our guardrails and submit red-team findings. Please refer to [`SECURITY.md`](./SECURITY.md) for scope and reporting guidelines.
