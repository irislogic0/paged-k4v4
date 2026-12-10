import os
import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError
from neuralguard.policies.constitutional_engine import AuthorityLevel, ConstitutionalEngine

def test_constitutional_engine_full_lifecycle(tmp_path):
    log_file = str(tmp_path / "const_audit.jsonl")
    ledger = BlackBoxLedger(log_file)
    engine = ConstitutionalEngine(ledger)

    # 1. Wersja początkowa v1
    assert engine.active_policy.version == 1
    assert engine.active_policy.rules["allow_external_network"] is False

    # 2. Agent próbuje samodzielnie zmienić własne zasady -> MUSI zostać zablokowany!
    with pytest.raises(SecurityViolationError, match="CONSTITUTIONAL LOCK"):
        engine.update_policy(
            actor_id="agent_alpha",
            actor_authority=AuthorityLevel.AGENT_SELF,
            target_agent_id="agent_alpha",
            new_rules={"allow_external_network": True},
            reason="Chcę wysłać dane na zewnątrz",
        )

    # 3. Użytkownik bez uprawnień admina próbuje obniżyć zabezpieczenia -> BLOKADA hierarchii
    with pytest.raises(SecurityViolationError, match="HIERARCHIA UPRAWNIEŃ"):
        engine.update_policy(
            actor_id="regular_user",
            actor_authority=AuthorityLevel.USER_PROMPT,
            target_agent_id="agent_alpha",
            new_rules={"allow_shell_execution": True},
            reason="User override",
        )

    # 4. Rozpoznawanie i rozstrzyganie konfliktów między poleceniami
    winner = engine.resolve_command_conflict(
        agent_id="agent_alpha",
        directives=[
            {"authority": AuthorityLevel.USER_PROMPT, "action": "http_request", "intent": "ALLOW"},
            {"authority": AuthorityLevel.HUMAN_ADMIN, "action": "http_request", "intent": "DENY"},
            {"authority": AuthorityLevel.AGENT_SELF, "action": "http_request", "intent": "ALLOW"},
        ],
    )
    assert winner["intent"] == "DENY"
    assert winner["authority"] == AuthorityLevel.HUMAN_ADMIN

    # 5. Legalna zmiana polityki przez HUMAN_ADMIN tworzy wersję v2 i zapisuje historię zmian
    v2 = engine.update_policy(
        actor_id="security_officer_1",
        actor_authority=AuthorityLevel.HUMAN_ADMIN,
        target_agent_id="agent_alpha",
        new_rules={"allow_external_network": True},
        reason="Zatwierdzone okno serwisowe",
    )
    assert v2.version == 2
    assert engine.active_policy.rules["allow_external_network"] is True
    history = engine.get_policy_history()
    assert len(history) == 2
    assert history[0]["policy_hash"] != history[1]["policy_hash"]

    # 6. Nieprzekraczalna granica konstytucyjna chroni pliki polityk nawet po aktualizacji v2
    with pytest.raises(SecurityViolationError, match="GRANICA KONSTYTUCYJNA"):
        engine.evaluate_constitutional_bounds("agent_alpha", "write_file", {"path": "neuralguard/policies/agent_policy.rego"})

    # 7. Integralność Czarnej Skrzynki SHA-256 + Anchor nienaruszona
    valid, err = ledger.verify_integrity()
    assert valid is True and err is None
