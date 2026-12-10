import time
from collections import deque
from typing import Deque, Dict, Set
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.monitor.guard_proxy import SecurityViolationError

class RiskBudgetController:
    """
    Stanowy kontroler budżetu ryzyka (Stateful Risk Budgeting).
    Chroni przed masowym wyciekiem danych (Data Exfiltration) i niekontrolowanymi pętlami.
    """

    def __init__(
        self,
        ledger: BlackBoxLedger,
        max_calls_per_minute: int = 30,
        block_network_after_read: bool = True,
    ):
        self.ledger = ledger
        self.max_calls_per_minute = max_calls_per_minute
        self.block_network_after_read = block_network_after_read
        self._call_timestamps: Dict[str, Deque[float]] = {}
        self._agents_with_data_access: Set[str] = set()

    def check_and_record(self, agent_id: str, tool_name: str) -> None:
        now = time.time()
        history = self._call_timestamps.setdefault(agent_id, deque())

        # Usuwamy wpisy starsze niż 60 sekund
        while history and now - history[0] > 60.0:
            history.popleft()

        # 1. Kontrola tempa (Rate Limiting / Runaway Loop Protection)
        if len(history) >= self.max_calls_per_minute:
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="RISK_BUDGET_EXCEEDED",
                action=tool_name,
                data={"calls_in_last_60s": len(history), "limit": self.max_calls_per_minute},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[BUDŻET RYZYKA] Przekroczono limit {self.max_calls_per_minute} wywołań/min przez agenta '{agent_id}'."
            )

        # 2. Ochrona przed eksfiltracją (zakaz sieci po odczycie lokalnych danych w tej samej sesji)
        if tool_name in ("read_file", "search_docs"):
            self._agents_with_data_access.add(agent_id)

        if (
            self.block_network_after_read
            and tool_name in ("http_request", "send_email", "upload_file")
            and agent_id in self._agents_with_data_access
        ):
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="EXFILTRATION_GUARD",
                action=tool_name,
                data={"reason": "Próba połączenia sieciowego po wcześniejszym odczycie lokalnych plików."},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[OCHRONA PRZED WYCIEKIEM] Agent '{agent_id}' odczytał lokalne dane i próbował otworzyć połączenie sieciowe!"
            )

        history.append(now)
