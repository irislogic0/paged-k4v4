import urllib.request
import urllib.error
import json
from typing import Any, Callable, Dict, Set
from neuralguard.blackbox.ledger import BlackBoxLedger

class SecurityViolationError(Exception):
    """Wyjątek rzucany, gdy OPA lub NeuralGuard zablokuje akcję agenta."""
    pass

class NeuralGuardProxy:
    def __init__(
        self,
        ledger: BlackBoxLedger,
        opa_host: str = "127.0.0.1",
        opa_port: int = 8181,
        interactive_human_approval: bool = True,
    ):
        self.ledger = ledger
        self.opa_url = f"http://{opa_host}:{opa_port}/v1/data/neuralguard/authz"
        self.interactive_human_approval = interactive_human_approval
        self._isolated_agents: Set[str] = set()
        self._registered_tools: Dict[str, Callable[..., Any]] = {}

    def register_tool(self, name: str, func: Callable[..., Any]) -> None:
        self._registered_tools[name] = func

    def isolate_agent(self, agent_id: str, reason: str) -> None:
        self._isolated_agents.add(agent_id)
        self.ledger.record_event(
            agent_id=agent_id,
            event_type="ISOLATION",
            action="isolate_agent",
            data={"reason": reason},
            decision="ISOLATED",
            risk_level="CRITICAL",
        )

    def _query_opa(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req_data = json.dumps({"input": payload}).encode("utf-8")
        req = urllib.request.Request(
            self.opa_url,
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("result", {"allow": False, "reason": "Pusta odpowiedź z OPA"})
        except urllib.error.URLError as e:
            return {
                "allow": False,
                "require_human": False,
                "reason": f"Błąd połączenia z serwerem OPA (tryb Fail-Closed): {e}",
            }

    def _request_human_approval(self, agent_id: str, tool_name: str, params: Dict[str, Any]) -> bool:
        self.ledger.record_event(
            agent_id=agent_id,
            event_type="HUMAN_APPROVAL_REQUEST",
            action=tool_name,
            data=params,
            decision="PENDING_HUMAN",
            risk_level="HIGH",
        )

        if not self.interactive_human_approval:
            return False

        print("\n" + "=" * 60)
        print("[NEURALGUARD - WYMAGANA AUTORYZACJA CZŁOWIEKA]")
        print(f"Agent:     {agent_id}")
        print(f"Narzędzie: {tool_name}")
        print(f"Parametry: {json.dumps(params, ensure_ascii=False)}")
        print("=" * 60)
        choice = input("Czy zezwalasz na wykonanie tej operacji? [t/N]: ").strip().lower()
        return choice in ("t", "tak", "y", "yes")

    def execute_tool(self, agent_id: str, tool_name: str, params: Dict[str, Any]) -> Any:
        is_isolated = agent_id in self._isolated_agents

        opa_input = {
            "agent_id": agent_id,
            "agent_isolated": is_isolated,
            "tool": tool_name,
            "params": params,
            "human_approved": False,
        }

        decision_data = self._query_opa(opa_input)

        if decision_data.get("require_human") and not decision_data.get("allow"):
            approved = self._request_human_approval(agent_id, tool_name, params)
            if approved:
                opa_input["human_approved"] = True
                decision_data = self._query_opa(opa_input)

        allowed = bool(decision_data.get("allow", False))
        reason = decision_data.get("reason", "Brak uzasadnienia")

        if not allowed:
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="TOOL_CALL",
                action=tool_name,
                data={"params": params, "reason": reason},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(f"[BLOKADA NEURALGUARD] {reason}")

        self.ledger.record_event(
            agent_id=agent_id,
            event_type="TOOL_CALL",
            action=tool_name,
            data={"params": params, "reason": reason},
            decision="ALLOWED",
            risk_level="MEDIUM" if opa_input["human_approved"] else "LOW",
        )

        if tool_name not in self._registered_tools:
            raise ValueError(f"Narzędzie '{tool_name}' nie jest zarejestrowane w NeuralGuard.")

        return self._registered_tools[tool_name](**params)
