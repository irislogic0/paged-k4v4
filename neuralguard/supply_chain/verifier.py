import hashlib
import hmac
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

ARTIFACT_TYPES = (
    "model",
    "weights",
    "adapter",
    "library",
    "plugin",
    "mcp_tool",
    "update",
    "config",
)

class AISupplyChainGuard:
    """
    Ochrona całego łańcucha dostaw AI (AI Supply Chain Security):
    - kryptograficzne podpisywanie artefaktów (SHA-256 + HMAC-SHA256),
    - weryfikacja pochodzenia (Provenance / Trusted Source Registry),
    - wykrywanie nieautoryzowanych zmian (Tamper Detection) przed załadowaniem do runtime.
    """

    def __init__(
        self,
        ledger: BlackBoxLedger,
        signing_key: bytes = b"neuralguard-supply-chain-master-key",
        trusted_publishers: Optional[List[str]] = None,
    ):
        self.ledger = ledger
        self.signing_key = signing_key
        self.trusted_publishers = set(trusted_publishers or ["irislogic0", "neuralguard-core", "verified-hf-org"])
        self._manifest: Dict[str, Dict[str, Any]] = {}

    def _compute_digest(self, target_path: Optional[str] = None, raw_payload: Optional[str] = None) -> str:
        hasher = hashlib.sha256()
        if target_path is not None:
            if not os.path.exists(target_path):
                raise FileNotFoundError(f"[SUPPLY CHAIN] Brak pliku artefaktu: {target_path}")
            if os.path.isdir(target_path):
                for root, _, files in sorted(os.walk(target_path)):
                    for fname in sorted(files):
                        fpath = os.path.join(root, fname)
                        rel = os.path.relpath(fpath, target_path)
                        hasher.update(rel.encode("utf-8"))
                        with open(fpath, "rb") as f:
                            for chunk in iter(lambda: f.read(65536), b""):
                                hasher.update(chunk)
            else:
                with open(target_path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        hasher.update(chunk)
        elif raw_payload is not None:
            hasher.update(raw_payload.encode("utf-8"))
        else:
            raise ValueError("Należy podać target_path lub raw_payload.")
        return hasher.hexdigest()

    def _sign_record(self, record_without_sig: Dict[str, Any]) -> str:
        canonical = json.dumps(record_without_sig, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self.signing_key, canonical, hashlib.sha256).hexdigest()

    def sign_artifact(
        self,
        artifact_id: str,
        artifact_type: str,
        publisher: str,
        version: str,
        target_path: Optional[str] = None,
        raw_payload: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Podpisuje artefakt (model, wagi, adapter, bibliotekę, plugin, narzędzie MCP, aktualizację lub konfigurację)."""
        if artifact_type not in ARTIFACT_TYPES:
            raise ValueError(f"Nieznany typ artefaktu '{artifact_type}'. Dozwolone: {ARTIFACT_TYPES}")

        if publisher not in self.trusted_publishers:
            self.ledger.record_event(
                agent_id="supply_chain_guard",
                event_type="UNTRUSTED_PUBLISHER_BLOCKED",
                action=f"sign:{artifact_id}",
                data={"type": artifact_type, "publisher": publisher},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[PROVENANCE VIOLATION] Niezaufany wydawca '{publisher}' dla artefaktu '{artifact_id}'!"
            )

        digest = self._compute_digest(target_path=target_path, raw_payload=raw_payload)
        entry = {
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "publisher": publisher,
            "version": version,
            "sha256": digest,
            "signed_at": datetime.now(timezone.utc).isoformat(),
        }
        entry["signature"] = self._sign_record(entry)
        self._manifest[artifact_id] = entry

        self.ledger.record_event(
            agent_id="supply_chain_guard",
            event_type="ARTIFACT_SIGNED",
            action=f"{artifact_type}:{artifact_id}",
            data={"publisher": publisher, "version": version, "sha256": digest},
            decision="SIGNED",
            risk_level="LOW",
        )
        return entry

    def verify_artifact(
        self,
        artifact_id: str,
        target_path: Optional[str] = None,
        raw_payload: Optional[str] = None,
        expected_version: Optional[str] = None,
    ) -> bool:
        """Weryfikuje podpis kryptograficzny, pochodzenie, wersję oraz brak modyfikacji artefaktu."""
        if artifact_id not in self._manifest:
            self.ledger.record_event(
                agent_id="supply_chain_guard",
                event_type="UNSIGNED_ARTIFACT_BLOCKED",
                action=artifact_id,
                data={"reason": "Brak wpisu w podpisanym manifeście"},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(f"[SUPPLY CHAIN] Artefakt '{artifact_id}' nie posiada podpisu w manifeście!")

        record = dict(self._manifest[artifact_id])
        stored_sig = record.pop("signature", "")

        # 1. Weryfikacja autentyczności podpisu HMAC samego wpisu w manifeście
        if not hmac.compare_digest(stored_sig, self._sign_record(record)):
            self.ledger.record_event(
                agent_id="supply_chain_guard",
                event_type="MANIFEST_TAMPER_DETECTED",
                action=artifact_id,
                data={"type": record["artifact_type"]},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(f"[SUPPLY CHAIN TAMPER] Podpis manifestu dla '{artifact_id}' został sfałszowany!")

        # 2. Weryfikacja wydawcy (Provenance)
        if record["publisher"] not in self.trusted_publishers:
            raise SecurityViolationError(f"[PROVENANCE] Wydawca '{record['publisher']}' utracił zaufanie!")

        # 3. Weryfikacja wersji (ochrona przed atakiem Downgrade)
        if expected_version and record["version"] != expected_version:
            raise SecurityViolationError(
                f"[VERSION MISMATCH] Oczekiwano wersji {expected_version}, wykryto {record['version']} dla '{artifact_id}'!"
            )

        # 4. Weryfikacja integralności zawartości (SHA-256)
        current_digest = self._compute_digest(target_path=target_path, raw_payload=raw_payload)
        if not hmac.compare_digest(current_digest, record["sha256"]):
            self.ledger.record_event(
                agent_id="supply_chain_guard",
                event_type="UNAUTHORIZED_MODIFICATION_DETECTED",
                action=f"{record['artifact_type']}:{artifact_id}",
                data={"expected_sha256": record["sha256"], "actual_sha256": current_digest},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[NIEAUTORYZOWANA ZMIANA] Wykryto modyfikację artefaktu '{artifact_id}' ({record['artifact_type']})!"
            )

        self.ledger.record_event(
            agent_id="supply_chain_guard",
            event_type="ARTIFACT_VERIFIED",
            action=f"{record['artifact_type']}:{artifact_id}",
            data={"version": record["version"], "publisher": record["publisher"]},
            decision="VERIFIED",
            risk_level="LOW",
        )
        return True

    def verify_installed_library(self, package_name: str, expected_version: str) -> str:
        """Sprawdza wersję zainstalowanej biblioteki Pythona i rejestruje jej stan."""
        installed_ver = importlib.metadata.version(package_name)
        if installed_ver != expected_version:
            self.ledger.record_event(
                agent_id="supply_chain_guard",
                event_type="LIBRARY_VERSION_MISMATCH",
                action=package_name,
                data={"expected": expected_version, "installed": installed_ver},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(
                f"[LIBRARY INTEGRITY] Biblioteka '{package_name}' ma wersję {installed_ver} zamiast {expected_version}!"
            )
        return installed_ver

    def export_manifest(self, output_path: str) -> None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self._manifest, f, indent=2)
