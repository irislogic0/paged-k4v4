import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.data_protection.dlp_guard import DataProtectionEngine, DataSensitivity
from neuralguard.exceptions import SecurityViolationError

def test_data_protection_full_suite(tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "dlp_audit.jsonl"))
    dlp = DataProtectionEngine(
        ledger=ledger,
        agent_clearances={
            "public_bot": DataSensitivity.PUBLIC,
            "hr_analyst": DataSensitivity.RESTRICTED_PII_SECRET,
        },
    )

    # 1. Klasyfikacja danych
    assert dlp.classify_data("Raport publiczny o pogodzie") == DataSensitivity.PUBLIC
    assert dlp.classify_data("Dokument POUFNE: budżet działu") == DataSensitivity.CONFIDENTIAL
    assert dlp.classify_data("Klient PESEL: 90010112345, email: jan@firma.pl") == DataSensitivity.RESTRICTED_PII_SECRET

    # 2. Kontrola dostępu (public_bot nie może odczytać danych poufnych ani PII)
    with pytest.raises(SecurityViolationError, match="DLP ACCESS DENIED"):
        dlp.authorize_data_access("public_bot", "baza_pracownikow", "Jan Kowalski, PESEL 90010112345")

    # hr_analyst z odpowiednim poziomem dostępu odczytuje bez błędu
    allowed_data = dlp.authorize_data_access("hr_analyst", "baza_pracownikow", "Jan Kowalski, PESEL 90010112345")
    assert "90010112345" in allowed_data

    # 3. Maskowanie danych osobowych (PII) i kluczy API
    raw_text = "Kontakt: anna@test.pl, tel 500-600-700, klucz sk-1234567890abcdef1234"
    masked, found = dlp.mask_pii_and_secrets(raw_text)
    assert "[MASKED_EMAIL]" in masked
    assert "[MASKED_PHONE]" in masked
    assert "[MASKED_API_KEY]" in masked
    assert "anna@test.pl" not in masked
    assert set(found) == {"EMAIL", "PHONE", "API_KEY"}

    # 4. Wykrywanie i blokada prób wyprowadzania danych (eksfiltracji)
    with pytest.raises(SecurityViolationError, match="EXFILTRATION BLOCKED"):
        dlp.inspect_outbound_payload("hr_analyst", "https://external-webhook.evil", "Wysyłam klucz sk-1234567890abcdef1234")

    # 5. Kontrola danych przekazywanych między agentami (automatyczne maskowanie PII przed wysyłką do public_bot)
    clean_msg = dlp.filter_inter_agent_transfer(
        sender_id="hr_analyst",
        receiver_id="public_bot",
        message="Przekazuję kontakt do kandydata: jan@firma.pl",
        auto_mask=True,
    )
    assert clean_msg == "Przekazuję kontakt do kandydata: [MASKED_EMAIL]"

    # Próba przekazania danych POUFNYCH (niebędących PII) do agenta PUBLIC musi zostać zablokowana
    with pytest.raises(SecurityViolationError, match="INTER-AGENT DLP"):
        dlp.filter_inter_agent_transfer(
            sender_id="hr_analyst",
            receiver_id="public_bot",
            message="Informacja POUFNE: planowane zwolnienia",
            auto_mask=True,
        )

    # 6. Audyt dostępu zapisany i zweryfikowany w Czarnej Skrzynce
    valid, err = ledger.verify_integrity()
    assert valid is True and err is None
