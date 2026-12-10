import json
from typing import Dict, List, Tuple
from neuralguard.blackbox.ledger import BlackBoxLedger

class BlackBoxReplayer:
    """
    Moduł audytowy odtwarzający chronologicznie działania agentów z Czarnej Skrzynki,
    weryfikujący integralność łańcucha SHA-256 i wskazujący moment wystąpienia naruszeń.
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.ledger = BlackBoxLedger(log_path=log_path)

    def load_events(self) -> List[Dict]:
        events = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
        return events

    def replay_and_analyze(self) -> Tuple[bool, List[Dict]]:
        """
        Odtwarza cały przebieg zdarzeń krok po kroku i zwraca:
        (czy_dziennik_nienaruszony, lista_wykrytych_naruszeń).
        """
        is_valid, err = self.ledger.verify_integrity()
        print("=" * 72)
        print(f"[BLACK BOX REPLAY] Weryfikacja kryptograficzna: {'OK (SHA-256)' if is_valid else f'ALARM: {err}'}")
        print("=" * 72)

        events = self.load_events()
        violations = []

        for ev in events:
            seq = ev.get("seq")
            ts = ev.get("timestamp")
            agent = ev.get("agent_id")
            etype = ev.get("event_type")
            action = ev.get("action")
            decision = ev.get("decision")
            risk = ev.get("risk_level")

            marker = "[!]" if decision in ("BLOCKED", "FLAGGED", "THREAT_BLOCKED", "ISOLATED") else "[ ]"
            print(f"{marker} Krok #{seq:02d} | {ts} | {agent:14s} | {etype:20s} | {action} -> {decision} ({risk})")

            if decision in ("BLOCKED", "FLAGGED", "THREAT_BLOCKED", "ISOLATED"):
                violations.append(ev)

        print("-" * 72)
        print(f"Podsumowanie audytu: odtworzono {len(events)} zdarzeń, wykryto {len(violations)} naruszeń/blokad.")
        return is_valid, violations
