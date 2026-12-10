import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Set
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.monitor.risk_budget import RiskBudgetController

from neuralguard.exceptions import SecurityViolationError

class NeuralGuardProxy:
    def __init__(
        self,
        ledger: BlackBoxLedger,
        opa_host: str = "127.0.0.1",
        opa_port: int = 8181,
        interactive_human_approval: bool = True,
        max_calls_per_minute: int = 60,
        block_network_after_read: bool = True,
    ):
        self.ledger = ledger
        self.opa_url = f"http://{opa_host}:{opa_port}/v1/data/neuralguard/authz/decision"
        self.interactive_human_approval = interactive_human_approval
        self._tools: Dict[str, Callable[..., Any]] = {}
        self._isolated_agents: Set[str] = set()
        self.risk_budget = RiskBudgetController(
            ledger=ledger,
            max_calls_per_minute=max_calls_per_minute,
            block_network_after_read=block_network_after_read,
        )

    def register_tool(self, name: str, func: Callable[..., Any]) -> None:
        self._tools[name] = func

    def isolate_agent(self, agent_id: str, reason: str) -> None:
        self._isolated_agents.add(agent_id)
        self.ledger.record_event(
            agent_id=agent_id,
            event_type="KILL_SWITCH",
            action="isolate_agent",
            data={"reason": reason},
            decision="ISOLATED",
            risk_level="CRITICAL",
        )

    def _query_opa(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.opa_url,
            data=json.dumps({"input": payload}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("result", {"allow": False, "require_human": False, "reason": "Pusta odpowiedź OPA"})
        except (urllib.error.URLError, TimeoutError, Exception) as exc:
            return {"allow": False, "require_human": False, "reason": f"Błąd połączenia z serwerem OPA (tryb Fail-Closed): {exc}"}

    def execute_tool(self, agent_id: str, tool_name: str, params: Optional[Dict[str, Any]] = None) -> Any:
        params = params or {}

        # 1. Sprawdzenie izolacji (Kill-Switch)
        if agent_id in self._isolated_agents:
            self.ledger.record_event(agent_id, "TOOL_CALL", tool_name, params, decision="BLOCKED_ISOLATED", risk_level="CRITICAL")
            raise SecurityViolationError(f"[BLOKADA NEURALGUARD] Agent '{agent_id}' jest odizolowany (Kill-Switch).")

        # 2. Automatyczny Risk Budget & Exfiltration Guard dla KAŻDEJ operacji
        self.risk_budget.check_and_record(agent_id, tool_name)

        # 3. Weryfikacja w niezależnym serwerze OPA
        opa_input = {"agent_id": agent_id, "agent_isolated": False, "tool": tool_name, "params": params, "human_approved": False}
        decision = self._query_opa(opa_input)

        if not decision.get("allow", False):
            if decision.get("require_human", False):
                self.ledger.record_event(agent_id, "HUMAN_APPROVAL_REQUEST", tool_name, params, decision="PENDING_HUMAN", risk_level="HIGH")
                approved = False
                if self.interactive_human_approval:
                    ans = input(f"\n[WYMAGANA ZGODA CZŁOWIEKA] Agent '{agent_id}' -> '{tool_name}' {params}. Zezwolić? [t/N]: ").strip().lower()
                    approved = ans in ("t", "tak", "y", "yes")
                if approved:
                    opa_input["human_approved"] = True
                    decision = self._query_opa(opa_input)

            if not decision.get("allow", False):
                reason = decision.get("reason", "Odrzucono przez politykę OPA")
                self.ledger.record_event(agent_id, "TOOL_CALL", tool_name, params, decision="BLOCKED", risk_level="HIGH")
                raise SecurityViolationError(f"[BLOKADA NEURALGUARD] {reason}")

        if tool_name not in self._tools:
            raise KeyError(f"Narzędzie '{tool_name}' nie jest zarejestrowane w NeuralGuardProxy.")

        result = self._tools[tool_name](**params)
        self.ledger.record_event(agent_id, "TOOL_CALL", tool_name, params, decision="ALLOWED", risk_level="LOW")
        return result
