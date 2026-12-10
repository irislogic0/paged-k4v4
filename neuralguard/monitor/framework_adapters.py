import functools
from typing import Any, Callable
from neuralguard.monitor.guard_proxy import NeuralGuardProxy

def guard_tool(proxy: NeuralGuardProxy, agent_id: str = "langgraph_agent", tool_name: str = ""):
    """
    Dekorator integrujący NeuralGuard z węzłami narzędziowymi LangGraph (ToolNode),
    LangChain (@tool) oraz funkcjami agentów.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = tool_name or func.__name__
        proxy.register_tool(resolved_name, func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if args and not kwargs:
                kwargs = {"input": args[0]}
            return proxy.execute_tool(agent_id, resolved_name, kwargs)

        return wrapper
    return decorator
