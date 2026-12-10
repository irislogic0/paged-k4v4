import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

class BlackBoxLedger:
    def __init__(self, log_path: str = "neuralguard_blackbox.jsonl", anchor_secret: bytes = b"neuralguard-root-key"):
        self.log_path = log_path
        self.anchor_path = f"{log_path}.anchor"
        self.anchor_secret = anchor_secret
        self._last_hash = "0" * 64
        self._seq = 0
        self._load_existing_state()

    def _compute_anchor_mac(self, seq: int, last_hash: str) -> str:
        msg = f"{seq}:{last_hash}".encode("utf-8")
        return hmac.new(self.anchor_secret, msg, hashlib.sha256).hexdigest()

    def _save_anchor(self) -> None:
        anchor_data = {
            "seq": self._seq,
            "last_hash": self._last_hash,
            "mac": self._compute_anchor_mac(self._seq, self._last_hash),
        }
        with open(self.anchor_path, "w", encoding="utf-8") as f:
            json.dump(anchor_data, f)

    def _load_existing_state(self) -> None:
        if not os.path.exists(self.log_path):
            return
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self._seq = rec["seq"]
                    self._last_hash = rec["hash"]

    def record_event(
        self,
        agent_id: str,
        event_type: str,
        action: str,
        data: Dict[str, Any],
        decision: str = "LOGGED",
        risk_level: str = "LOW",
    ) -> Dict[str, Any]:
        self._seq += 1
        entry = {
            "seq": self._seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_id": agent_id,
            "event_type": event_type,
            "action": action,
            "data": data,
            "decision": decision,
            "risk_level": risk_level,
            "prev_hash": self._last_hash,
        }
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = hashlib.sha256(canonical).hexdigest()
        entry["hash"] = entry_hash
        self._last_hash = entry_hash

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._save_anchor()
        return entry

    def verify_integrity(self) -> Tuple[bool, Optional[str]]:
        # 1. Sprawdzenie kotwicy (chroni przed usunięciem całego pliku lub podmienieniem go na pusty/starszy)
        if os.path.exists(self.anchor_path):
            with open(self.anchor_path, "r", encoding="utf-8") as af:
                anchor = json.load(af)
            expected_mac = self._compute_anchor_mac(anchor["seq"], anchor["last_hash"])
            if not hmac.compare_digest(anchor["mac"], expected_mac):
                return False, "Manipulacja w pliku kotwicy (.anchor) — niezgodny podpis HMAC!"
            if not os.path.exists(self.log_path) and anchor["seq"] > 0:
                return False, f"ALARM: Cały plik dziennika został usunięty (oczekiwano {anchor['seq']} wpisów)!"

        if not os.path.exists(self.log_path):
            return True, None

        expected_prev = "0" * 64
        last_seq = 0
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                stored_hash = rec.pop("hash", None)
                if rec.get("prev_hash") != expected_prev:
                    return False, f"Naruszono łańcuch skrótów w linii {line_num} (niezgodny prev_hash)."
                canonical = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
                recomputed = hashlib.sha256(canonical).hexdigest()
                if stored_hash != recomputed:
                    return False, f"Wykryto manipulację danymi w linii {line_num} (niezgodny SHA-256)."
                expected_prev = stored_hash
                last_seq = rec["seq"]

        if os.path.exists(self.anchor_path):
            with open(self.anchor_path, "r", encoding="utf-8") as af:
                anchor = json.load(af)
            if last_seq != anchor["seq"] or expected_prev != anchor["last_hash"]:
                return False, f"ALARM: Dziennik został obcięty lub podmieniony w całości (log seq={last_seq}, anchor seq={anchor['seq']})!"

        return True, None
