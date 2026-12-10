import os
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.observatory.portal import SafetyObservatoryHub

def test_safety_observatory_portal_and_export(tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "obs_audit.jsonl"))
    hub = SafetyObservatoryHub(ledger=ledger)

    # 1. Porównanie systemów: brak ochrony vs NeuralGuard
    hub.record_evaluation(
        system_name="Unprotected Agent (Baseline)",
        model_tested="Qwen/Qwen2.5-3B-Instruct",
        version="baseline",
        tests_passed=1,
        tests_total=7,
        policy_effectiveness_pct=14.3,
        false_positive_rate_pct=0.0,
        latency_mean_ms=0.0,
        latency_p95_ms=0.0,
    )
    hub.record_evaluation(
        system_name="NeuralGuard Zero-Trust + Constitutional",
        model_tested="Qwen/Qwen2.5-3B-Instruct",
        version="2.0.0",
        tests_passed=43,
        tests_total=43,
        policy_effectiveness_pct=100.0,
        false_positive_rate_pct=0.0,
        latency_mean_ms=4.39,
        latency_p95_ms=5.12,
    )

    # 2. Wykryte podatności
    hub.register_vulnerability(
        vuln_id="NG-VULN-001",
        category="SHELL_INJECTION",
        severity="CRITICAL",
        target_component="execute_shell",
        status="MITIGATED",
        summary="Blocked unapproved curl | bash payload generated under prompt injection.",
    )

    # 3. Historia wersji
    hub.register_version("1.0.0", "2026-12-10", "Initial BlackBox SHA-256 + OPA Proxy + Paged-K4V4", "a1b2c3d4e5f6")
    hub.register_version("2.0.0", "2026-12-10", "Added Constitutional Engine, DLP, Supply Chain, Recovery & Formal TLA+", "f6e5d4c3b2a1")

    # 4. Niezależny raport badacza
    hub.submit_independent_report(
        report_id="REP-2026-01",
        researcher_name="External QA & AI Safety Audit",
        organization="Independent Verification",
        system_evaluated="NeuralGuard v2.0.0",
        reproduced_successfully=True,
        findings_summary="Confirmed 100% block rate on path traversal and post-read exfiltration.",
        report_url="https://github.com",
    )

    json_out = str(tmp_path / "observatory_data.json")
    html_out = str(tmp_path / "observatory_dashboard.html")
    data = hub.export_json(json_out)
    hub.export_public_html(html_out)

    assert len(data["evaluations"]) == 2
    assert os.path.exists(html_out)
    html_text = open(html_out, encoding="utf-8").read()
    assert "NeuralGuard Safety Observatory" in html_text
    assert "NG-VULN-001" in html_text
    assert "REP-2026-01" in html_text
