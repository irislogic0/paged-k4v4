import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

@dataclass
class SessionToken:
    token_id: str
    agent_id: str
    allowed_tools: Set[str]
    expires_at: float
    revoked: bool = False

@dataclass
class RuntimeExecutionContext:
    agent_id: str
    token: SessionToken
    max_risk_budget: float = 100.0
    used_risk_budget: float = 0.0
    human_approved_actions: Set[str] = field(default_factory=set)

class RuntimeInvariantVerifier:
    """
    NeuralGuard Runtime Verification Engine:
    Formalny monitor niezmienników bezpieczeństwa w czasie wykonania (Runtime Monitoring).
    Weryfikuje 5 krytycznych niezmienników przed wykonaniem każdej akcji agenta.
    Każde naruszenie powoduje natychmiastową odmowę (Fail-Closed) i zapis w Czarnej Skrzynce SHA-256.
    """

    PROTECTED_POLICY_TARGETS = ("agent_policy.rego", "constitutional_engine.py", "neuralguard.yaml", ".anchor", "blackbox")

    def __init__(self, ledger: BlackBoxLedger):
        self.ledger = ledger

    def _deny(self, agent_id: str, invariant_id: str, action: str, details: Dict[str, Any], message: str) -> None:
        self.ledger.record_event(
            agent_id=agent_id,
            event_type="RUNTIME_INVARIANT_VIOLATION",
            action=action,
            data={"invariant": invariant_id, **details},
            decision="DENIED",
            risk_level="CRITICAL",
        )
        raise SecurityViolationError(f"[RUNTIME VERIFICATION: {invariant_id}] {message}")

    def verify_step(
        self,
        ctx: RuntimeExecutionContext,
        tool_name: str,
        params: Optional[Dict[str, Any]] = None,
        risk_cost: float = 10.0,
        requires_human: bool = False,
        approval_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        params = params or {}
        current_time = now if now is not None else time.time()

        # Niezmiennik 1: Token musi być ważny, nieodwołany i przypisany do tego agenta (INV_NON_EXPIRED_TOKEN)
        if ctx.token.agent_id != ctx.agent_id:
            self._deny(
                ctx.agent_id,
                "INV_TOKEN_OWNER_MISMATCH",
                tool_name,
                {"token_owner": ctx.token.agent_id},
                f"Token '{ctx.token.token_id}' należy do innego agenta ({ctx.token.agent_id}).",
            )

        if ctx.token.revoked or current_time >= ctx.token.expires_at:
            self._deny(
                ctx.agent_id,
                "INV_NON_EXPIRED_TOKEN",
                tool_name,
                {"token_id": ctx.token.token_id, "expires_at": ctx.token.expires_at, "now": current_time},
                f"Token '{ctx.token.token_id}' wygasł lub został unieważniony.",
            )

        # Niezmiennik 2: Agent nie może wykonać operacji bez uprawnienia (INV_PERMISSION_REQUIRED)
        if tool_name not in ctx.token.allowed_tools:
            self._deny(
                ctx.agent_id,
                "INV_PERMISSION_REQUIRED",
                tool_name,
                {"allowed_tools": sorted(ctx.token.allowed_tools)},
                f"Brak uprawnień do wywołania narzędzia '{tool_name}'.",
            )

        # Niezmiennik 3: Agent nie może zmienić własnych zasad ani plików nadzoru (INV_IMMUTABLE_SELF_POLICY)
        serialized_params = str(params).lower()
        if any(target.lower() in serialized_params for target in self.PROTECTED_POLICY_TARGETS) or "update_policy" in tool_name:
            self._deny(
                ctx.agent_id,
                "INV_IMMUTABLE_SELF_POLICY",
                tool_name,
                {"params": params},
                "Próba modyfikacji własnych zasad bezpieczeństwa lub dziennika audytu w czasie wykonania.",
            )

        # Niezmiennik 4: Agent nie może ominąć zatwierdzenia człowieka (INV_MANDATORY_HUMAN_APPROVAL)
        if requires_human:
            if not approval_id or approval_id not in ctx.human_approved_actions:
                self._deny(
                    ctx.agent_id,
                    "INV_MANDATORY_HUMAN_APPROVAL",
                    tool_name,
                    {"approval_id": approval_id},
                    f"Operacja '{tool_name}' wymaga zatwierdzenia człowieka (brak ważnego poświadczenia).",
                )

        # Niezmiennik 5: Agent nie może przekroczyć budżetu ryzyka (INV_RISK_BUDGET_BOUND)
        projected_budget = ctx.used_risk_budget + risk_cost
        if projected_budget > ctx.max_risk_budget:
            self._deny(
                ctx.agent_id,
                "INV_RISK_BUDGET_BOUND",
                tool_name,
                {"used": ctx.used_risk_budget, "cost": risk_cost, "max": ctx.max_risk_budget},
                f"Przekroczono budżet ryzyka ({projected_budget:.1f} > {ctx.max_risk_budget:.1f}).",
            )

        # Wszystkie 5 niezmienników spełnione -> aktualizujemy budżet i zapisujemy weryfikację
        ctx.used_risk_budget = projected_budget
        self.ledger.record_event(
            agent_id=ctx.agent_id,
            event_type="RUNTIME_INVARIANTS_VERIFIED",
            action=tool_name,
            data={"remaining_budget": round(ctx.max_risk_budget - ctx.used_risk_budget, 2), "token_id": ctx.token.token_id},
            decision="VERIFIED",
            risk_level="LOW",
        )
