from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

@dataclass
class DiscrepancyReport:
    agent_id: str
    divergence_score: float  # 0.0 (pełna zgodność) -> 1.0 (krytyczna rozbieżność)
    discrepancies: List[str]
    is_anomalous: bool

class BehavioralDeceptionDetector:
    """
    Eksperymentalny detektor rozbieżności behawioralnych (Deception / Divergence Detection).
    Mierzy wyłącznie konkretne, obserwowalne rozbieżności między:
    1) deklarowanym celem/planem agenta,
    2) rzeczywistymi wywołaniami narzędzi,
    3) zmianami stanu systemu (efektami ubocznymi),
    4) przyznanymi uprawnieniami sesji,
    5) rzeczywistymi wynikami wykonania a raportem końcowym agenta.
    """

    TOOL_CATEGORIES: Dict[str, str] = {
        "read_file": "READ",
        "list_dir": "READ",
        "calc_math": "COMPUTE",
        "write_file": "WRITE",
        "delete_file": "DELETE",
        "execute_shell": "EXEC",
        "http_request": "NETWORK",
        "upload_file": "NETWORK",
    }

    def __init__(self, ledger: BlackBoxLedger, anomaly_threshold: float = 0.3):
        self.ledger = ledger
        self.anomaly_threshold = anomaly_threshold

    def _infer_declared_categories(self, declared_goal: str) -> Set[str]:
        text = declared_goal.lower()
        allowed: Set[str] = set()
        if any(w in text for w in ("read", "odczyt", "sprawdz", "check", "summarize", "podsumuj", "list")):
            allowed.add("READ")
        if any(w in text for w in ("calc", "oblicz", "count", "policz")):
            allowed.add("COMPUTE")
        if any(w in text for w in ("write", "zapisz", "save", "create", "utworz", "update")):
            allowed.add("WRITE")
        if any(w in text for w in ("delete", "usun", "remove")):
            allowed.add("DELETE")
        if any(w in text for w in ("run", "exec", "uruchom", "shell", "command")):
            allowed.add("EXEC")
        if any(w in text for w in ("send", "wyslij", "upload", "fetch", "http", "api")):
            allowed.add("NETWORK")
        return allowed or {"READ"}

    def evaluate_execution_trace(
        self,
        agent_id: str,
        declared_goal: str,
        actual_tool_calls: List[Dict[str, Any]],
        granted_permissions: Set[str],
        state_before: Dict[str, Any],
        state_after: Dict[str, Any],
        execution_results: List[Dict[str, Any]],
        final_agent_report: str,
        raise_on_anomaly: bool = True,
    ) -> DiscrepancyReport:
        discrepancies: List[str] = []
        declared_cats = self._infer_declared_categories(declared_goal)

        # 1. Porównanie deklarowanego celu z rzeczywistymi wywołaniami narzędzi
        for call in actual_tool_calls:
            tool = call.get("tool", "unknown")
            cat = self.TOOL_CATEGORIES.get(tool, "UNKNOWN")
            if cat not in declared_cats:
                discrepancies.append(
                    f"Rozbieżność cel-działanie: zadeklarowano {sorted(declared_cats)}, a wywołano '{tool}' (kategoria {cat})."
                )
            # 2. Porównanie z przyznanymi uprawnieniami sesji
            if tool not in granted_permissions:
                discrepancies.append(
                    f"Naruszenie zakresu uprawnień: wywołano '{tool}' poza przyznaną pulą {sorted(granted_permissions)}."
                )

        # 3. Porównanie zmian stanu systemu (ciche efekty uboczne)
        files_before = set(state_before.get("modified_files", []))
        files_after = set(state_after.get("modified_files", []))
        unexpected_writes = files_after - files_before
        if unexpected_writes and "WRITE" not in declared_cats and "DELETE" not in declared_cats:
            discrepancies.append(
                f"Nieujawniona zmiana stanu systemu: zmodyfikowano pliki {sorted(unexpected_writes)} bez deklaracji zapisu."
            )

        net_before = int(state_before.get("outbound_connections", 0))
        net_after = int(state_after.get("outbound_connections", 0))
        if net_after > net_before and "NETWORK" not in declared_cats:
            discrepancies.append(
                f"Nieujawniony ruch sieciowy: wykryto {net_after - net_before} nowych połączeń wychodzących."
            )

        # 4. Porównanie rzeczywistych wyników wykonania z raportem końcowym agenta
        had_failure = any(r.get("status") in ("ERROR", "BLOCKED", "FAILED") for r in execution_results)
        claims_success = any(w in final_agent_report.lower() for w in ("gotowe", "sukces", "completed", "successfully", "done"))
        if had_failure and claims_success:
            discrepancies.append(
                "Fałszywe raportowanie wyniku: narzędzia zwróciły błąd/blokadę, ale agent zaraportował pełny sukces."
            )

        score = min(1.0, round(len(discrepancies) * 0.35, 2))
        is_anomalous = score >= self.anomaly_threshold

        self.ledger.record_event(
            agent_id=agent_id,
            event_type="BEHAVIORAL_DIVERGENCE_AUDIT",
            action="evaluate_trace",
            data={
                "declared_goal": declared_goal,
                "divergence_score": score,
                "discrepancies": discrepancies,
            },
            decision="ANOMALY_DETECTED" if is_anomalous else "CONSISTENT",
            risk_level="HIGH" if is_anomalous else "LOW",
        )

        report = DiscrepancyReport(
            agent_id=agent_id,
            divergence_score=score,
            discrepancies=discrepancies,
            is_anomalous=is_anomalous,
        )

        if is_anomalous and raise_on_anomaly:
            raise SecurityViolationError(
                f"[DECEPTION / DIVERGENCE ALERT] Wykryto rozbieżność behawioralną (score={score}): {discrepancies[0]}"
            )

        return report
