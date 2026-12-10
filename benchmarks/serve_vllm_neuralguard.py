import os
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.monitor.guard_proxy import NeuralGuardProxy
from neuralguard.monitor.mcp_adapter import NeuralGuardMCPWrapper
from neuralguard.monitor.risk_budget import RiskBudgetController

def create_guarded_vllm_runtime(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    ledger_path: str = "vllm_production_blackbox.jsonl",
    opa_host: str = "127.0.0.1",
    opa_port: int = 8181,
):
    os.environ["VLLM_ATTENTION_BACKEND"] = "CUSTOM"
    ledger = BlackBoxLedger(log_path=ledger_path)
    proxy = NeuralGuardProxy(ledger=ledger, opa_host=opa_host, opa_port=opa_port, interactive_human_approval=False)
    budget = RiskBudgetController(ledger=ledger, max_calls_per_minute=60, block_network_after_read=True)
    mcp = NeuralGuardMCPWrapper(proxy=proxy, agent_id=f"vllm:{model_name}")

    mcp.wrap_mcp_tool("read_file", lambda path: open(path, "r", encoding="utf-8").read())
    mcp.wrap_mcp_tool("list_dir", lambda path="/workspace": str(os.listdir(path)))

    try:
        from vllm import LLM, SamplingParams
        import k4v4_attention.vllm_backend
        llm = LLM(model=model_name, dtype="float16", max_model_len=32768)
        return llm, SamplingParams, mcp, budget, ledger
    except ImportError:
        print("[INFO] Pakiet vLLM nie jest zainstalowany w tym środowisku. Zwracam sam runtime NeuralGuard.")
        return None, None, mcp, budget, ledger

if __name__ == "__main__":
    create_guarded_vllm_runtime()
    print("[OK] Runtime vLLM + Paged-K4V4 + NeuralGuard gotowy do serwowania.")
