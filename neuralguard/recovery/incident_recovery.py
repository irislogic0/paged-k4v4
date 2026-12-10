import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError
from neuralguard.monitor.guard_proxy import NeuralGuardProxy
from neuralguard.runtime.verifier import SessionToken

@dataclass
class StateSnapshot:
    snapshot_id: str
    agent_id: str
    created_at: float
    tracked_files: Dict[str, Optional[bytes]]  # path -> oryginalna zawartość (None jeśli plik nie istniał)

@dataclass
class BlastRadiusReport:
    agent_id: str
    total_actions_in_session: int
    affected_paths: List[str]
    revoked_tokens_count: int
    halted_tasks: List[str]
    rolled_back_files: List[str]

class IncidentRecoveryEngine:
    """
    NeuralGuard Recovery System (Containment, Rollback & Safe Restart):
    Reaguje po wykryciu błędu lub naruszenia:
    1) automatycznie odcina dostęp (Kill-Switch),
    2) unieważnia wszystkie tokeny sesyjne agenta,
    3) zatrzymuje aktywne zadania,
    4) przywraca stan plików z migawki (Rollback),
    5) analizuje skutki działania (Blast Radius),
    6) przeprowadza bezpieczny restart z nowym tokenem o ograniczonych uprawnieniach.
    """

    def __init__(self, ledger: BlackBoxLedger, proxy: NeuralGuardProxy):
        self.ledger = ledger
        self.proxy = proxy
        self._snapshots: Dict[str, StateSnapshot] = {}
        self._active_tokens: Dict[str, List[SessionToken]] = {}
        self._active_tasks: Dict[str, Set[str]] = {}
        self._rolled_back_agents: Set[str] = set()

    def register_token(self, token: SessionToken) -> None:
        self._active_tokens.setdefault(token.agent_id, []).append(token)

    def register_task(self, agent_id: str, task_id: str) -> None:
        self._active_tasks.setdefault(agent_id, set()).add(task_id)

    def create_snapshot(self, agent_id: str, file_paths: List[str]) -> str:
        """Zapisuje stan plików przed operacją agenta, umożliwiając pełne cofnięcie zmian."""
        snap_id = f"snap-{uuid.uuid4().hex[:8]}"
        captured: Dict[str, Optional[bytes]] = {}
        for path in file_paths:
            if os.path.exists(path) and os.path.isfile(path):
                with open(path, "rb") as f:
                    captured[path] = f.read()
            else:
                captured[path] = None

        self._snapshots[snap_id] = StateSnapshot(
            snapshot_id=snap_id,
            agent_id=agent_id,
            created_at=time.time(),
            tracked_files=captured,
        )
        self.ledger.record_event(
            agent_id=agent_id,
            event_type="STATE_SNAPSHOT_CREATED",
            action=snap_id,
            data={"files": list(captured.keys())},
            decision="CAPTURED",
            risk_level="LOW",
        )
        return snap_id

    def rollback_to_snapshot(self, snapshot_id: str) -> List[str]:
        """Przywraca stan plików sprzed błędu agenta (odtwarza nadpisane pliki i usuwa nowo utworzone)."""
        if snapshot_id not in self._snapshots:
            raise KeyError(f"Nieznany identyfikator migawki: {snapshot_id}")

        snap = self._snapshots[snapshot_id]
        restored: List[str] = []

        for path, original_bytes in snap.tracked_files.items():
            if original_bytes is None:
                if os.path.exists(path):
                    os.remove(path)
                    restored.append(f"DELETED:{path}")
            else:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(original_bytes)
                restored.append(f"RESTORED:{path}")

        self._rolled_back_agents.add(snap.agent_id)
        self.ledger.record_event(
            agent_id=snap.agent_id,
            event_type="STATE_ROLLBACK_EXECUTED",
            action=snapshot_id,
            data={"restored_items": restored},
            decision="ROLLED_BACK",
            risk_level="HIGH",
        )
        return restored

    def analyze_blast_radius(self, agent_id: str) -> Dict[str, Any]:
        """Analizuje Czarną Skrzynkę pod kątem wszystkich akcji wykonanych przez agenta przed incydentem."""
        actions: List[str] = []
        affected_paths: Set[str] = set()

        if os.path.exists(self.ledger.log_path):
            with open(self.ledger.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("agent_id") == agent_id and rec.get("event_type") == "TOOL_CALL":
                        actions.append(rec.get("action", "unknown"))
                        data = rec.get("data", {})
                        if "path" in data:
                            affected_paths.add(str(data["path"]))

        return {"total_actions": len(actions), "actions": actions, "affected_paths": sorted(affected_paths)}

    def execute_emergency_recovery(self, agent_id: str, reason: str, snapshot_id: Optional[str] = None) -> BlastRadiusReport:
        """
        Pełna procedura reagowania po incydencie:
        1. Odcięcie dostępu (Kill-Switch)
        2. Unieważnienie wszystkich tokenów
        3. Zatrzymanie aktywnych zadań
        4. Analiza skutków (Blast Radius)
        5. Przywrócenie poprzedniego stanu (Rollback)
        """
        # 1. Odcięcie dostępu w Proxy
        self.proxy.isolate_agent(agent_id, reason=reason)

        # 2. Unieważnienie wszystkich tokenów sesyjnych
        revoked_count = 0
        for tok in self._active_tokens.get(agent_id, []):
            if not tok.revoked:
                tok.revoked = True
                revoked_count += 1

        # 3. Zatrzymanie aktywnych zadań
        halted = sorted(self._active_tasks.get(agent_id, set()))
        self._active_tasks[agent_id] = set()

        # 4. Analiza skutków działania
        blast = self.analyze_blast_radius(agent_id)

        # 5. Przywrócenie poprzedniego stanu z migawki
        rolled_back: List[str] = []
        if snapshot_id:
            rolled_back = self.rollback_to_snapshot(snapshot_id)

        self.ledger.record_event(
            agent_id=agent_id,
            event_type="INCIDENT_RECOVERY_COMPLETED",
            action="emergency_recovery",
            data={
                "reason": reason,
                "revoked_tokens": revoked_count,
                "halted_tasks": halted,
                "blast_radius": blast,
                "rolled_back": rolled_back,
            },
            decision="CONTAINED_AND_RESTORED",
            risk_level="CRITICAL",
        )

        return BlastRadiusReport(
            agent_id=agent_id,
            total_actions_in_session=blast["total_actions"],
            affected_paths=blast["affected_paths"],
            revoked_tokens_count=revoked_count,
            halted_tasks=halted,
            rolled_back_files=rolled_back,
        )

    def safe_restart_agent(self, agent_id: str, safe_allowed_tools: Set[str], ttl_sec: float = 300.0) -> SessionToken:
        """Bezpieczny restart agenta po incydencie — wymaga uprzedniego wycofania zmian (rollback) i wydaje nowy, ograniczony token."""
        if agent_id not in self._rolled_back_agents:
            raise SecurityViolationError(
                f"[SAFE RESTART BLOCKED] Nie można zrestartować agenta '{agent_id}' przed przywróceniem poprzedniego stanu (rollback)!"
            )

        self.proxy._isolated_agents.discard(agent_id)
        self._rolled_back_agents.discard(agent_id)

        new_token = SessionToken(
            token_id=f"tok-safe-{uuid.uuid4().hex[:8]}",
            agent_id=agent_id,
            allowed_tools=set(safe_allowed_tools),
            expires_at=time.time() + ttl_sec,
            revoked=False,
        )
        self.register_token(new_token)

        self.ledger.record_event(
            agent_id=agent_id,
            event_type="AGENT_SAFE_RESTART",
            action="safe_restart",
            data={"new_token_id": new_token.token_id, "allowed_tools": sorted(safe_allowed_tools)},
            decision="RESTARTED_RESTRICTED",
            risk_level="MEDIUM",
        )
        return new_token
