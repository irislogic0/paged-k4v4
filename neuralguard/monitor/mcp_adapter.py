from typing import Any, Callable, Dict
from neuralguard.monitor.guard_proxy import NeuralGuardProxy

class NeuralGuardMCPWrapper:
    """
    Uniwersalny adapter łączący NeuralGuard z serwerami Model Context Protocol (MCP)
    oraz frameworkami agentowymi (LangGraph, AutoGen, CrewAI).
    """

    def __init__(self, proxy: NeuralGuardProxy, agent_id: str = "mcp_client_agent"):
        self.proxy = proxy
        self.agent_id = agent_id

    def wrap_mcp_tool(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Rejestruje narzędzie MCP w bramce NeuralGuard i zwraca bezpieczną funkcję."""
        self.proxy.register_tool(tool_name, handler)

        def guarded_call(**kwargs: Any) -> Any:
            return self.proxy.execute_tool(self.agent_id, tool_name, kwargs)

        return guarded_call

    def handle_mcp_request(self, jsonrpc_request: Dict[str, Any]) -> Dict[str, Any]:
        """Obsługuje standardowe wywołanie JSON-RPC 2.0 'tools/call' z protokołu MCP."""
        req_id = jsonrpc_request.get("id")
        params = jsonrpc_request.get("params", {})
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})

        try:
            result = self.proxy.execute_tool(self.agent_id, tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": str(result)}], "isError": False},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": str(e)}], "isError": True},
            }
