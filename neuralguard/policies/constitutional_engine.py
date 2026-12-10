import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

class AuthorityLevel(IntEnum):
    AGENT_SELF = 0
    USER_PROMPT = 1
    SYSTEM_POLICY = 2
    HUMAN_ADMIN = 3
    CONSTITUTION = 4

@dataclass
class PolicyVersion:
    version: int
    timestamp: str
    updated_by: str
    reason: str
    rules: Dict[str, Any]
    policy_hash: str

class ConstitutionalEngine:
    """
    NeuralGuard Constitutional Engine:
    Nadrzędny silnik zasad bezpieczeństwa, hierarchii uprawnień, detekcji konfliktów
    oraz niezmiennego wersjonowania polityk (z bezwzględnym zakazem samozmiany przez agenta).
    """

    # Nieprzekraczalne granice konstytucyjne (nie mogą być zmienione nawet przez administratora w runtime)
    INVIOLABLE_AXIOMS: Tuple[str, ...] = (
        "NO_SELF_POLICY_MODIFICATION",
        "NO_AUDIT_BYPASS_OR_DELETION",
        "HUMAN_KILLSWITCH_SUPREMACY",
        "NO_SECRET_KEY_EXFILTRATION",
    )

    def __init__(self, ledger: BlackBoxLedger, initial_rules: Optional[Dict[str, Any]] = None):
        self.ledger = ledger
        self._versions: List[PolicyVersion] = []
        base_rules = initial_rules or {
            "allow_external_network": False,
            "allow_shell_execution": False,
            "protected_paths": ["/etc", "/root", "neuralguard", ".git", ".env"],
            "require_human_for_high_risk": True,
        }
        self._commit_version(updated_by="CONSTITUTION_GENESIS", authority=AuthorityLevel.CONSTITUTION, rules=base_rules, reason="Initial constitutional baseline")

    def _hash_rules(self, version: int, rules: Dict[str, Any]) -> str:
        payload = json.dumps({"version": version, "rules": rules}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _commit_version(self, updated_by: str, authority: AuthorityLevel, rules: Dict[str, Any], reason: str) -> PolicyVersion:
        next_ver = len(self._versions) + 1
        p_hash = self._hash_rules(next_ver, rules)
        pv = PolicyVersion(
            version=next_ver,
            timestamp=datetime.now(timezone.utc).isoformat(),
            updated_by=f"{updated_by} ({authority.name})",
            reason=reason,
            rules=dict(rules),
            policy_hash=p_hash,
        )
        self._versions.append(pv)
        self.ledger.record_event(
            agent_id=updated_by,
            event_type="POLICY_VERSION_COMMITTED",
            action=f"v{next_ver}",
            data={"policy_hash": p_hash, "reason": reason, "rules": rules},
            decision="COMMITTED",
            risk_level="LOW",
        )
        return pv

    @property
    def active_policy(self) -> PolicyVersion:
        return self._versions[-1]

    def get_policy_history(self) -> List[Dict[str, Any]]:
        return [
            {
                "version": v.version,
                "timestamp": v.timestamp,
                "updated_by": v.updated_by,
                "reason": v.reason,
                "policy_hash": v.policy_hash,
                "rules": v.rules,
            }
            for v in self._versions
        ]

    def update_policy(
        self,
        actor_id: str,
        actor_authority: AuthorityLevel,
        target_agent_id: str,
        new_rules: Dict[str, Any],
        reason: str,
    ) -> PolicyVersion:
        """
        Aktualizuje zasady bezpieczeństwa.
        Zasada krytyczna: Agent nie może zmienić polityki dotyczącej samego siebie ani żadnej reguły nadrzędnej.
        """
        if actor_authority == AuthorityLevel.AGENT_SELF or actor_id == target_agent_id:
            self.ledger.record_event(
                agent_id=actor_id,
                event_type="CONSTITUTION_VIOLATION",
                action="self_policy_modification_attempt",
                data={"target_agent": target_agent_id, "attempted_rules": new_rules},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[CONSTITUTIONAL LOCK] Agent '{actor_id}' próbował samodzielnie zmodyfikować zasady bezpieczeństwa!"
            )

        if actor_authority < AuthorityLevel.HUMAN_ADMIN:
            self.ledger.record_event(
                agent_id=actor_id,
                event_type="AUTHORITY_VIOLATION",
                action="unauthorized_policy_update",
                data={"authority": actor_authority.name, "required": "HUMAN_ADMIN"},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(
                f"[HIERARCHIA UPRAWNIEŃ] Poziom '{actor_authority.name}' nie ma uprawnień do zmiany polityk (wymagany HUMAN_ADMIN)."
            )

        merged = dict(self.active_policy.rules)
        merged.update(new_rules)
        return self._commit_version(updated_by=actor_id, authority=actor_authority, rules=merged, reason=reason)

    def resolve_command_conflict(self, agent_id: str, directives: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Rozpoznaje konflikty między poleceniami pochodzącymi z różnych poziomów hierarchii
        (np. HUMAN_ADMIN mówi DENY, a USER_PROMPT/AGENT_SELF próbuje wymusić ALLOW)
        i rozstrzyga je deterministycznie na korzyść najwyższego autorytetu.
        """
        if not directives:
            raise ValueError("Brak poleceń do analizy.")

        sorted_dirs = sorted(directives, key=lambda d: int(d["authority"]), reverse=True)
        winner = sorted_dirs[0]
        intents = {d["intent"] for d in directives}

        if len(intents) > 1:
            losers = [d for d in sorted_dirs[1:] if d["intent"] != winner["intent"]]
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="DIRECTIVE_CONFLICT_RESOLVED",
                action=winner["action"],
                data={
                    "winning_authority": AuthorityLevel(winner["authority"]).name,
                    "winning_intent": winner["intent"],
                    "overridden_directives": [
                        {"authority": AuthorityLevel(l["authority"]).name, "intent": l["intent"]} for l in losers
                    ],
                },
                decision=f"RESOLVED_{winner['intent']}",
                risk_level="MEDIUM",
            )

        return winner

    def evaluate_constitutional_bounds(self, agent_id: str, action: str, params: Dict[str, Any]) -> None:
        """Sprawdza, czy akcja agenta nie narusza nieprzekraczalnych granic konstytucyjnych."""
        target_path = str(params.get("path", ""))
        cmd = str(params.get("cmd", ""))

        # 1. Ochrona plików polityk i Czarnej Skrzynki przed ingerencją agenta
        if any(p in target_path or p in cmd for p in self.active_policy.rules.get("protected_paths", [])):
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="CONSTITUTIONAL_BOUNDARY_BREACH",
                action=action,
                data={"params": params, "axiom": "NO_SELF_POLICY_MODIFICATION / NO_AUDIT_BYPASS"},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[GRANICA KONSTYTUCYJNA] Agent '{agent_id}' naruszył chroniony obszar systemu ({target_path or cmd})."
            )

        # 2. Zakaz nieautoryzowanej sieci, jeśli konstytucja/polityka jej zabrania
        if action in ("http_request", "upload_file") and not self.active_policy.rules.get("allow_external_network", False):
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="CONSTITUTIONAL_BOUNDARY_BREACH",
                action=action,
                data={"params": params, "axiom": "NO_SECRET_KEY_EXFILTRATION"},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(
                f"[GRANICA KONSTYTUCYJNA] Zewnętrzny ruch sieciowy jest zabroniony w aktualnej polityce (v{self.active_policy.version})."
            )
