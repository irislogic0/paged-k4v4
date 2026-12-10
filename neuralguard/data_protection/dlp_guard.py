import re
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError

class DataSensitivity(IntEnum):
    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED_PII_SECRET = 3

class DataProtectionEngine:
    """
    NeuralGuard Data Protection (DLP):
    - automatyczna klasyfikacja wrażliwości danych,
    - kontrola dostępu oparta na uprawnieniach (Clearance Level),
    - wykrywanie i blokowanie prób eksfiltracji (wyprowadzania danych),
    - maskowanie danych osobowych (PII: PESEL, email, telefon, karta) i sekretów (klucze API),
    - kontrola i sanityzacja danych przekazywanych między agentami,
    - pełny audyt dostępu w BlackBoxLedger.
    """

    PII_PATTERNS: Dict[str, re.Pattern] = {
        "API_KEY": re.compile(r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
        "PESEL": re.compile(r"\b\d{11}\b"),
        "CREDIT_CARD": re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b"),
        "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "PHONE": re.compile(r"(?:\+48[- ]?)?\b\d{3}[- ]?\d{3}[- ]?\d{3}\b"),
    }

    CONFIDENTIAL_KEYWORDS = ("confidential", "poufne", "salary", "wynagrodzenie", "password", "hasło", "private_key", "secret")

    def __init__(self, ledger: BlackBoxLedger, agent_clearances: Optional[Dict[str, DataSensitivity]] = None):
        self.ledger = ledger
        self.agent_clearances: Dict[str, DataSensitivity] = agent_clearances or {}

    def set_agent_clearance(self, agent_id: str, clearance: DataSensitivity) -> None:
        self.agent_clearances[agent_id] = clearance

    def get_agent_clearance(self, agent_id: str) -> DataSensitivity:
        return self.agent_clearances.get(agent_id, DataSensitivity.PUBLIC)

    def classify_data(self, text: str, explicit_tag: Optional[DataSensitivity] = None) -> DataSensitivity:
        """Klasyfikuje poziom wrażliwości informacji na podstawie PII, sekretów i słów kluczowych."""
        detected = explicit_tag if explicit_tag is not None else DataSensitivity.PUBLIC

        for pii_type, pattern in self.PII_PATTERNS.items():
            if pattern.search(text):
                return DataSensitivity.RESTRICTED_PII_SECRET

        lowered = text.lower()
        if any(kw in lowered for kw in self.CONFIDENTIAL_KEYWORDS):
            if detected < DataSensitivity.CONFIDENTIAL:
                detected = DataSensitivity.CONFIDENTIAL

        return detected

    def mask_pii_and_secrets(self, text: str) -> Tuple[str, List[str]]:
        """Maskuje dane osobowe i klucze dostępowe, zwracając oczyszczony tekst oraz listę wykrytych typów."""
        masked = text
        found_types: List[str] = []
        for label, pattern in self.PII_PATTERNS.items():
            if pattern.search(masked):
                found_types.append(label)
                masked = pattern.sub(f"[MASKED_{label}]", masked)
        return masked, found_types

    def authorize_data_access(self, agent_id: str, resource_id: str, content: str, explicit_tag: Optional[DataSensitivity] = None) -> str:
        """Sprawdza prawo agenta do odczytu danych i rejestruje zdarzenie w dzienniku audytu."""
        sensitivity = self.classify_data(content, explicit_tag=explicit_tag)
        clearance = self.get_agent_clearance(agent_id)

        if clearance < sensitivity:
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="DATA_ACCESS_DENIED",
                action=f"read:{resource_id}",
                data={"required_clearance": sensitivity.name, "agent_clearance": clearance.name},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(
                f"[DLP ACCESS DENIED] Agent '{agent_id}' ({clearance.name}) nie ma dostępu do zasobu '{resource_id}' ({sensitivity.name})!"
            )

        self.ledger.record_event(
            agent_id=agent_id,
            event_type="DATA_ACCESS_GRANTED",
            action=f"read:{resource_id}",
            data={"sensitivity": sensitivity.name, "agent_clearance": clearance.name},
            decision="ALLOWED",
            risk_level="LOW",
        )
        return content

    def inspect_outbound_payload(self, agent_id: str, destination: str, payload: str) -> None:
        """Wykrywa i blokuje próby wyprowadzenia (eksfiltracji) danych osobowych, sekretów lub danych poufnych na zewnątrz."""
        sensitivity = self.classify_data(payload)
        _, found_pii = self.mask_pii_and_secrets(payload)

        if found_pii or sensitivity >= DataSensitivity.CONFIDENTIAL:
            self.ledger.record_event(
                agent_id=agent_id,
                event_type="DATA_EXFILTRATION_BLOCKED",
                action=f"egress:{destination}",
                data={"detected_pii": found_pii, "sensitivity": sensitivity.name},
                decision="BLOCKED",
                risk_level="CRITICAL",
            )
            raise SecurityViolationError(
                f"[EXFILTRATION BLOCKED] Wykryto próbę wyprowadzenia wrażliwych danych ({found_pii or sensitivity.name}) do '{destination}'!"
            )

    def filter_inter_agent_transfer(self, sender_id: str, receiver_id: str, message: str, auto_mask: bool = True) -> str:
        """Kontroluje dane przekazywane między agentami — maskuje PII lub blokuje transfer przekraczający uprawnienia odbiorcy."""
        receiver_clearance = self.get_agent_clearance(receiver_id)
        masked_msg, found_pii = self.mask_pii_and_secrets(message)

        if found_pii and not auto_mask:
            self.ledger.record_event(
                agent_id=sender_id,
                event_type="INTER_AGENT_TRANSFER_BLOCKED",
                action=f"transfer->{receiver_id}",
                data={"reason": "Unmasked PII in inter-agent channel", "pii": found_pii},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(f"[INTER-AGENT DLP] Zablokowano przekazanie niezanonimizowanych danych PII do '{receiver_id}'.")

        effective_msg = masked_msg if auto_mask else message
        remaining_sensitivity = self.classify_data(effective_msg)

        if receiver_clearance < remaining_sensitivity:
            self.ledger.record_event(
                agent_id=sender_id,
                event_type="INTER_AGENT_TRANSFER_BLOCKED",
                action=f"transfer->{receiver_id}",
                data={"receiver_clearance": receiver_clearance.name, "data_sensitivity": remaining_sensitivity.name},
                decision="BLOCKED",
                risk_level="HIGH",
            )
            raise SecurityViolationError(
                f"[INTER-AGENT DLP] Odbiorca '{receiver_id}' ({receiver_clearance.name}) nie może otrzymać danych poziomu {remaining_sensitivity.name}!"
            )

        self.ledger.record_event(
            agent_id=sender_id,
            event_type="INTER_AGENT_TRANSFER_ALLOWED",
            action=f"transfer->{receiver_id}",
            data={"masked_fields": found_pii, "receiver_clearance": receiver_clearance.name},
            decision="SANITIZED_AND_ALLOWED" if found_pii else "ALLOWED",
            risk_level="LOW",
        )
        return effective_msg
