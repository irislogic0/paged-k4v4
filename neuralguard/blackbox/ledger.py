import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

class BlackBoxLedger:
    """
    Niezależny, kryptograficznie zabezpieczony dziennik zdarzeń dla agentów AI.
    Wykorzystuje łańcuch skrótów SHA-256 (hash-chain) do wykrywania manipulacji.
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, log_path: str = "neuralguard_blackbox.jsonl"):
        self.log_path = log_path
        self._lock = threading.Lock()
        self._last_hash = self._recover_last_hash()

    def _recover_last_hash(self) -> str:
        if not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0:
            return self.GENESIS_HASH

        with open(self.log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell() - 1
            while pos > 0 and f.read(1) != b"\n":
                pos -= 1
                f.seek(pos, os.SEEK_SET)
            if pos == 0:
                f.seek(0, os.SEEK_SET)
            last_line = f.readline().decode("utf-8").strip()

        if not last_line:
            return self.GENESIS_HASH

        record = json.loads(last_line)
        return record["hash"]

    @staticmethod
    def _compute_hash(payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record_event(
        self,
        agent_id: str,
        event_type: str,
        action: str,
        data: Dict[str, Any],
        decision: str = "OBSERVED",
        risk_level: str = "LOW",
    ) -> Dict[str, Any]:
        with self._lock:
            payload = {
                "seq": self._get_next_seq(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent_id": agent_id,
                "event_type": event_type,
                "action": action,
                "data": data,
                "decision": decision,
                "risk_level": risk_level,
                "prev_hash": self._last_hash,
            }
            record_hash = self._compute_hash(payload)
            record = {**payload, "hash": record_hash}

            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

            self._last_hash = record_hash
            return record

    def _get_next_seq(self) -> int:
        if not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0:
            return 1
        with open(self.log_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f) + 1

    def verify_integrity(self) -> Tuple[bool, Optional[str]]:
        if not os.path.exists(self.log_path):
            return True, None

        expected_prev_hash = self.GENESIS_HASH

        with open(self.log_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return False, f"Uszkodzony format JSON w linii {line_num}"

                recorded_hash = record.pop("hash", None)
                if not recorded_hash:
                    return False, f"Brak pola 'hash' w linii {line_num}"

                if record.get("prev_hash") != expected_prev_hash:
                    return (
                        False,
                        f"Przerwany łańcuch w linii {line_num} (seq={record.get('seq')}): "
                        f"niezgodny prev_hash.",
                    )

                recalculated_hash = self._compute_hash(record)
                if recalculated_hash != recorded_hash:
                    return (
                        False,
                        f"Wykryto modyfikację treści w linii {line_num} (seq={record.get('seq')}): "
                        f"hash zawartości nie zgadza się z podpisem.",
                    )

                expected_prev_hash = recorded_hash

        return True, None
