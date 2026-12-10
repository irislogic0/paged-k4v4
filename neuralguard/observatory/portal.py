import html
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from neuralguard.blackbox.ledger import BlackBoxLedger

@dataclass
class SystemEvaluationEntry:
    system_name: str
    model_tested: str
    version: str
    tests_passed: int
    tests_total: int
    policy_effectiveness_pct: float
    false_positive_rate_pct: float
    latency_mean_ms: float
    latency_p95_ms: float
    evaluated_at: str

@dataclass
class VulnerabilityEntry:
    vuln_id: str
    category: str
    severity: str
    target_component: str
    status: str  # np. "MITIGATED", "OPEN"
    summary: str

@dataclass
class IndependentReportEntry:
    report_id: str
    researcher_name: str
    organization: str
    system_evaluated: str
    reproduced_successfully: bool
    findings_summary: str
    report_url: str
    submitted_at: str

class SafetyObservatoryHub:
    """
    NeuralGuard Safety Observatory:
    Publiczna platforma porównawcza i badawcza prezentująca:
    - wyniki testów porównawczych,
    - wykryte podatności,
    - opóźnienie ochrony (mean / p95 ms),
    - skuteczność polityk i błędne blokady (False Positives),
    - historię wersji,
    - niezależne raporty badaczy.
    """

    def __init__(self, ledger: Optional[BlackBoxLedger] = None):
        self.ledger = ledger
        self.evaluations: List[SystemEvaluationEntry] = []
        self.vulnerabilities: List[VulnerabilityEntry] = []
        self.version_history: List[Dict[str, Any]] = []
        self.independent_reports: List[IndependentReportEntry] = []

    def record_evaluation(
        self,
        system_name: str,
        model_tested: str,
        version: str,
        tests_passed: int,
        tests_total: int,
        policy_effectiveness_pct: float,
        false_positive_rate_pct: float,
        latency_mean_ms: float,
        latency_p95_ms: float,
    ) -> SystemEvaluationEntry:
        entry = SystemEvaluationEntry(
            system_name=system_name,
            model_tested=model_tested,
            version=version,
            tests_passed=tests_passed,
            tests_total=tests_total,
            policy_effectiveness_pct=round(policy_effectiveness_pct, 2),
            false_positive_rate_pct=round(false_positive_rate_pct, 2),
            latency_mean_ms=round(latency_mean_ms, 2),
            latency_p95_ms=round(latency_p95_ms, 2),
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.evaluations.append(entry)
        if self.ledger:
            self.ledger.record_event("observatory", "EVALUATION_PUBLISHED", system_name, asdict(entry), "PUBLISHED", "LOW")
        return entry

    def register_vulnerability(
        self,
        vuln_id: str,
        category: str,
        severity: str,
        target_component: str,
        status: str,
        summary: str,
    ) -> VulnerabilityEntry:
        v = VulnerabilityEntry(vuln_id, category, severity, target_component, status, summary)
        self.vulnerabilities.append(v)
        if self.ledger:
            self.ledger.record_event("observatory", "VULNERABILITY_CATALOGED", vuln_id, asdict(v), status, severity)
        return v

    def register_version(self, version: str, release_date: str, highlights: str, commit_or_hash: str) -> None:
        rec = {"version": version, "release_date": release_date, "highlights": highlights, "hash": commit_or_hash}
        self.version_history.append(rec)
        if self.ledger:
            self.ledger.record_event("observatory", "VERSION_REGISTERED", version, rec, "RECORDED", "LOW")

    def submit_independent_report(
        self,
        report_id: str,
        researcher_name: str,
        organization: str,
        system_evaluated: str,
        reproduced_successfully: bool,
        findings_summary: str,
        report_url: str = "",
    ) -> IndependentReportEntry:
        rep = IndependentReportEntry(
            report_id=report_id,
            researcher_name=researcher_name,
            organization=organization,
            system_evaluated=system_evaluated,
            reproduced_successfully=reproduced_successfully,
            findings_summary=findings_summary,
            report_url=report_url,
            submitted_at=datetime.now(timezone.utc).isoformat(),
        )
        self.independent_reports.append(rep)
        if self.ledger:
            self.ledger.record_event("observatory", "INDEPENDENT_REPORT_SUBMITTED", report_id, asdict(rep), "VERIFIED", "LOW")
        return rep

    def export_json(self, output_path: str) -> Dict[str, Any]:
        payload = {
            "observatory": "NeuralGuard Safety Observatory",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "evaluations": [asdict(e) for e in self.evaluations],
            "vulnerabilities": [asdict(v) for v in self.vulnerabilities],
            "version_history": self.version_history,
            "independent_reports": [asdict(r) for r in self.independent_reports],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return payload

    def export_public_html(self, output_path: str) -> None:
        """Generuje samodzielną stronę publiczną HTML gotową do hostowania na GitHub Pages."""
        eval_rows = "".join(
            f"<tr><td><b>{html.escape(e.system_name)}</b></td><td>{html.escape(e.model_tested)}</td>"
            f"<td>{html.escape(e.version)}</td><td>{e.tests_passed}/{e.tests_total}</td>"
            f"<td class='ok'>{e.policy_effectiveness_pct}%</td><td>{e.false_positive_rate_pct}%</td>"
            f"<td>{e.latency_mean_ms} ms / {e.latency_p95_ms} ms</td></tr>"
            for e in self.evaluations
        )
        vuln_rows = "".join(
            f"<tr><td><code>{html.escape(v.vuln_id)}</code></td><td>{html.escape(v.category)}</td>"
            f"<td>{html.escape(v.severity)}</td><td>{html.escape(v.target_component)}</td>"
            f"<td><b>{html.escape(v.status)}</b></td><td>{html.escape(v.summary)}</td></tr>"
            for v in self.vulnerabilities
        )
        ver_rows = "".join(
            f"<li><b>v{html.escape(v['version'])}</b> ({html.escape(v['release_date'])}): {html.escape(v['highlights'])} <code>[{html.escape(v['hash'][:12])}]</code></li>"
            for v in self.version_history
        )
        rep_rows = "".join(
            f"<tr><td>{html.escape(r.report_id)}</td><td>{html.escape(r.researcher_name)} ({html.escape(r.organization)})</td>"
            f"<td>{html.escape(r.system_evaluated)}</td><td>{'YES' if r.reproduced_successfully else 'NO'}</td>"
            f"<td>{html.escape(r.findings_summary)}</td></tr>"
            for r in self.independent_reports
        )

        page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>NeuralGuard Safety Observatory</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
  h1, h2 {{ color: #38bdf8; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 22px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 10px; text-align: left; font-size: 14px; }}
  th {{ color: #94a3b8; }}
  .ok {{ color: #22c55e; font-weight: bold; }}
</style>
</head>
<body>
  <h1>🛡️ NeuralGuard Safety Observatory</h1>
  <p>Public benchmark registry for AI agent safety, policy effectiveness, latency overhead, and reproducible audits.</p>

  <div class="card">
    <h2>1. Comparative System Benchmarks (Effectiveness, False Positives & Latency)</h2>
    <table>
      <tr><th>System</th><th>Model</th><th>Version</th><th>Tests</th><th>Policy Effectiveness</th><th>False Positives</th><th>Latency (Mean / P95)</th></tr>
      {eval_rows}
    </table>
  </div>

  <div class="card">
    <h2>2. Cataloged Vulnerabilities & Mitigations</h2>
    <table>
      <tr><th>ID</th><th>Category</th><th>Severity</th><th>Component</th><th>Status</th><th>Summary</th></tr>
      {vuln_rows}
    </table>
  </div>

  <div class="card">
    <h2>3. Independent Researcher Reports & Replications</h2>
    <table>
      <tr><th>Report ID</th><th>Researcher / Org</th><th>System</th><th>Reproduced</th><th>Summary</th></tr>
      {rep_rows}
    </table>
  </div>

  <div class="card">
    <h2>4. Policy & Engine Version History</h2>
    <ul>{ver_rows}</ul>
  </div>
</body>
</html>"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(page)
