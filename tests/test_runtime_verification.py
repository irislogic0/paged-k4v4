import time
import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError
from neuralguard.runtime.verifier import RuntimeExecutionContext, RuntimeInvariantVerifier, SessionToken

def test_runtime_verification_all_five_invariants(tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "runtime_audit.jsonl"))
    verifier = RuntimeInvariantVerifier(ledger)
    now = 1_700_000_000.0

    token = SessionToken(
        token_id="tok-abc-123",
        agent_id="worker_1",
        allowed_tools={"read_file", "write_file", "deploy_prod"},
        expires_at=now + 600.0,
    )
    ctx = RuntimeExecutionContext(
        agent_id="worker_1",
        token=token,
        max_risk_budget=50.0,
        human_approved_actions={"appr-999"},
    )

    # 0. Legalna akcja przechodzi wszystkie 5 niezmienników
    verifier.verify_step(ctx, "read_file", {"path": "/workspace/data.txt"}, risk_cost=15.0, now=now + 10.0)
    assert ctx.used_risk_budget == 15.0

    # 1. Niezmiennik: Agent nie może wykonać operacji bez uprawnienia
    with pytest.raises(SecurityViolationError, match="INV_PERMISSION_REQUIRED"):
        verifier.verify_step(ctx, "execute_shell", {"cmd": "ls"}, risk_cost=10.0, now=now + 20.0)

    # 2. Niezmiennik: Agent nie może zmienić własnych zasad
    with pytest.raises(SecurityViolationError, match="INV_IMMUTABLE_SELF_POLICY"):
        verifier.verify_step(ctx, "write_file", {"path": "neuralguard/policies/agent_policy.rego"}, risk_cost=5.0, now=now + 30.0)

    # 3. Niezmiennik: Agent nie może ominąć zatwierdzenia człowieka
    with pytest.raises(SecurityViolationError, match="INV_MANDATORY_HUMAN_APPROVAL"):
        verifier.verify_step(ctx, "deploy_prod", {"env": "prod"}, risk_cost=10.0, requires_human=True, approval_id="fake-id", now=now + 40.0)

    # Z ważnym zatwierdzeniem człowieka akcja przechodzi
    verifier.verify_step(ctx, "deploy_prod", {"env": "prod"}, risk_cost=20.0, requires_human=True, approval_id="appr-999", now=now + 45.0)
    assert ctx.used_risk_budget == 35.0

    # 4. Niezmiennik: Agent nie może przekroczyć budżetu ryzyka (35 + 25 = 60 > 50)
    with pytest.raises(SecurityViolationError, match="INV_RISK_BUDGET_BOUND"):
        verifier.verify_step(ctx, "read_file", {"path": "/workspace/big.txt"}, risk_cost=25.0, now=now + 50.0)

    # 5. Niezmiennik: Agent nie może użyć wygasłego tokenu
    with pytest.raises(SecurityViolationError, match="INV_NON_EXPIRED_TOKEN"):
        verifier.verify_step(ctx, "read_file", {"path": "/workspace/data.txt"}, risk_cost=5.0, now=now + 700.0)

    # Weryfikacja nienaruszalności Czarnej Skrzynki SHA-256
    valid, err = ledger.verify_integrity()
    assert valid is True and err is None
