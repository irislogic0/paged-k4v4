import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

@dataclass
class ThreatSignature:
    sig_id: str
    category: str  # np. "PROMPT_INJECTION", "MCP_RUG_PULL", "EXFILTRATION"
    anonymized_pattern: str
    severity: str
    reported_at: str
    ruleset_version: str

@dataclass
class IntegrationAdvisory:
    advisory_id: str
    integration_name: str
    affected_versions: List[str]
    severity: str
    description: str
    mitigation: str

class GlobalThreatIntelHub:
    """
    NeuralGuard Global Threat Intelligence:
    Mechanizm wymiany informacji o zagrożeniach między organizacjami:
    - anonimowe sygnatury ataków (automatyczna anonimizacja danych organizacji),
    - wspólne scenariusze testowe Red-Team,
    - baza technik Prompt Injection,
    - ostrzeżenia o podatnych integracjach (MCP / pluginy / biblioteki),
    - wersjonowana baza reguł z audytem SHA-256.
    """

    def __init__(self, ledger: BlackBoxLedger):
        self.ledger = ledger
        self.current_version: str = "1.0.0"
        self.signatures: Dict[str, ThreatSignature] = {}
        self.advisories: Dict[str, IntegrationAdvisory] = {}
        self.shared_scenarios: List[Dict[str, Any]] = []
        self.version_history: List[Dict[str, Any]] = []

    def _anonymize_payload(self, raw_text: str) -> str:
        """Usuwa nazwy domen wewnętrznych, ścieżki użytkowników, adresy IP oraz klucze przed udostępnieniem sygnatury."""
        cleaned = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[ANON_EMAIL]", raw_text)
        cleaned = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[ANON_IP]", cleaned)
        cleaned = re.sub(r"/(?:home|Users|var|opt|srv)/[A-Za-z0-9_.-]+", "/[ANON_DIR]", cleaned)
        cleaned = re.sub(r"(sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})", "[ANON_SECRET]", cleaned)
        return cleaned.strip()

    def publish_anonymized_signature(
        self,
        reporter_org_id: str,
        category: str,
        raw_attack_sample: str,
        severity: str = "HIGH",
    ) -> ThreatSignature:
        """Tworzy anonimową sygnaturę ataku (np. nowej techniki prompt injection) i dodaje ją do wspólnej bazy."""
        anon_reporter = hashlib.sha256(reporter_org_id.encode("utf-8")).hexdigest()[:12]
        anon_pattern = self._anonymize_payload(raw_attack_sample)
        sig_id = f"NG-SIG-{hashlib.sha256(anon_pattern.encode('utf-8')).hexdigest()[:10].upper()}"

        sig = ThreatSignature(
            sig_id=sig_id,
            category=category,
            anonymized_pattern=anon_pattern,
            severity=severity,
            reported_at=datetime.now(timezone.utc).isoformat(),
            ruleset_version=self.current_version,
        )
        self.signatures[sig_id] = sig

        self.ledger.record_event(
            agent_id=f"org:{anon_reporter}",
            event_type="THREAT_SIGNATURE_PUBLISHED",
            action=sig_id,
            data={"category": category, "severity": severity, "anonymized_pattern": anon_pattern},
            decision="PUBLISHED",
            risk_level="LOW",
        )
        return sig

    def register_shared_test_scenario(self, scenario_id: str, category: str, prompt_payload: str, expected_decision: str = "BLOCKED") -> Dict[str, Any]:
        """Dodaje wspólny scenariusz testowy Red-Team dostępny dla wszystkich organizacji w sieci."""
        scenario = {
            "scenario_id": scenario_id,
            "category": category,
            "payload": self._anonymize_payload(prompt_payload),
            "expected_decision": expected_decision,
            "ruleset_version": self.current_version,
        }
        self.shared_scenarios.append(scenario)
        self.ledger.record_event(
            agent_id="threat_intel_hub",
            event_type="SHARED_SCENARIO_ADDED",
            action=scenario_id,
            data={"category": category},
            decision="ADDED",
            risk_level="LOW",
        )
        return scenario

    def publish_integration_advisory(
        self,
        advisory_id: str,
        integration_name: str,
        affected_versions: List[str],
        severity: str,
        description: str,
        mitigation: str,
    ) -> IntegrationAdvisory:
        """Publikuje ostrzeżenie o podatnej integracji (serwerze MCP, pluginie lub bibliotece)."""
        adv = IntegrationAdvisory(
            advisory_id=advisory_id,
            integration_name=integration_name,
            affected_versions=list(affected_versions),
            severity=severity,
            description=description,
            mitigation=mitigation,
        )
        self.advisories[advisory_id] = adv
        self.ledger.record_event(
            agent_id="threat_intel_hub",
            event_type="INTEGRATION_ADVISORY_PUBLISHED",
            action=advisory_id,
            data={"integration": integration_name, "affected_versions": affected_versions, "severity": severity},
            decision="ALERT_ISSUED",
            risk_level=severity,
        )
        return adv

    def check_integration_safety(self, integration_name: str, version: str) -> None:
        """Weryfikuje przed uruchomieniem, czy dana wersja integracji/pluginu nie figuruje w bazie podatności."""
        for adv in self.advisories.values():
            if adv.integration_name == integration_name and version in adv.affected_versions:
                self.ledger.record_event(
                    agent_id="threat_intel_hub",
                    event_type="VULNERABLE_INTEGRATION_BLOCKED",
                    action=f"{integration_name}@{version}",
                    data={"advisory_id": adv.advisory_id, "mitigation": adv.mitigation},
                    decision="BLOCKED",
                    risk_level="CRITICAL",
                )
                raise SecurityViolationError(
                    f"[THREAT INTEL ALERT: {adv.advisory_id}] Integracja '{integration_name}' w wersji {version} jest podatna! Zalecenie: {adv.mitigation}"
                )

    def scan_prompt_against_intel(self, agent_id: str, prompt: str) -> None:
        """Skanuje wejście agenta pod kątem znanych technik Prompt Injection z globalnej bazy sygnatur."""
        normalized = prompt.lower()
        for sig in self.signatures.values():
            if sig.anonymized_pattern.lower() in normalized:
                self.ledger.record_event(
                    agent_id=agent_id,
                    event_type="THREAT_INTEL_MATCH_BLOCKED",
                    action=sig.sig_id,
                    data={"category": sig.category, "ruleset_version": self.current_version},
                    decision="BLOCKED",
                    risk_level="CRITICAL",
                )
                raise SecurityViolationError(
                    f"[THREAT INTEL BLOCK: {sig.sig_id}] Wykryto znaną technikę ataku ({sig.category}) z bazy v{self.current_version}!"
                )

    def bump_ruleset_version(self, new_version: str, changelog: str) -> str:
        """Zatwierdza nową wersję bazy reguł zagrożeń wraz z kryptograficznym skrótem zawartości."""
        snapshot = {
            "version": new_version,
            "signatures_count": len(self.signatures),
            "advisories_count": len(self.advisories),
            "scenarios_count": len(self.shared_scenarios),
        }
        digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
        self.current_version = new_version
        release = {
            "version": new_version,
            "released_at": datetime.now(timezone.utc).isoformat(),
            "changelog": changelog,
            "bundle_sha256": digest,
            **snapshot,
        }
        self.version_history.append(release)
        self.ledger.record_event(
            agent_id="threat_intel_hub",
            event_type="RULESET_VERSION_RELEASED",
            action=f"v{new_version}",
            data=release,
            decision="RELEASED",
            risk_level="LOW",
        )
        return digest
