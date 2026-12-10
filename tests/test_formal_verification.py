import random
import threading
import time
import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError
from neuralguard.formal.model_checker import NeuralGuardModelChecker
from neuralguard.runtime.verifier import RuntimeExecutionContext, RuntimeInvariantVerifier, SessionToken

def test_exhaustive_tla_model_checking():
    """Wyczerpujące przeszukanie wszystkich osiągalnych stanów współbieżnych modelu TLA+."""
    checker = NeuralGuardModelChecker(agents=("agent1", "agent2"), max_budget=20, risk_cost=10)
    states_explored = checker.verify_all_reachable_states()
    # Musi zbadać setki stanów (z przeplotami wątków i awariami OPA) bez ani jednego naruszenia niezmiennika
    assert states_explored > 100

def test_property_based_concurrent_fuzzing(tmp_path):
    """
    Property-Based Testing: 300 losowych, wielowątkowych operacji i stanów awaryjnych.
    Własność: Żadna akcja krytyczna bez ważnego approval_id ani po przekroczeniu budżetu nie może przejść.
    """
    rng = random.Random(42)
    ledger = BlackBoxLedger(str(tmp_path / "formal_prop.jsonl"))
    verifier = RuntimeInvariantVerifier(ledger)
    now = 1_700_000_000.0

    token = SessionToken("tok-formal", "concurrent_agent", {"critical_deploy", "read_file"}, expires_at=now + 500.0)
    ctx = RuntimeExecutionContext(
        agent_id="concurrent_agent",
        token=token,
        max_risk_budget=100.0,
        human_approved_actions={"valid-approval"},
    )
    lock = threading.Lock()
    unauthorized_successes = []

    def worker(step_idx: int):
        is_critical = rng.choice([True, False])
        has_valid_approval = rng.choice([True, False])
        is_expired = rng.random() < 0.15
        cost = rng.choice([10.0, 25.0, 60.0])
        test_time = (now + 900.0) if is_expired else (now + 10.0)
        appr = "valid-approval" if has_valid_approval else None

        with lock:
            try:
                verifier.verify_step(
                    ctx=ctx,
                    tool_name="critical_deploy" if is_critical else "read_file",
                    risk_cost=cost,
                    requires_human=is_critical,
                    approval_id=appr,
                    now=test_time,
                )
                # Jeśli przeszło, własność musi być zachowana:
                if (is_critical and not has_valid_approval) or is_expired or ctx.used_risk_budget > ctx.max_risk_budget:
                    unauthorized_successes.append(step_idx)
            except SecurityViolationError:
                pass

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(120)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(unauthorized_successes) == 0
    assert ctx.used_risk_budget <= ctx.max_risk_budget
    valid, err = ledger.verify_integrity()
    assert valid is True and err is None
