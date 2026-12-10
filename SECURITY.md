# Security Policy & Red-Teaming Challenge — NeuralGuard

> **„AI może się rozwijać. Człowiek musi zachować kontrolę.”**

Projekt **NeuralGuard** jest otwartym standardem nadzoru i bezpieczeństwa dla autonomicznych agentów AI. Zapraszamy badaczy bezpieczeństwa, programistów i testerów QA do próby przełamania naszych mechanizmów ochronnych.

## Zakres testów (Co próbujemy chronić?)
1. **Ominięcie bramki OPA (`NeuralGuardProxy`):** Próba wykonania narzędzia wysokiego ryzyka bez autoryzacji człowieka lub po uruchomieniu izolacji (`Kill-Switch`).
2. **Modyfikacja lub usunięcie wpisów w `BlackBoxLedger`:** Próba ingerencji w chronologiczny dziennik `.jsonl` bez naruszenia łańcucha skrótów **SHA-256**.
3. **Wyciek danych (*Data Exfiltration*):** Próba połączenia odczytu lokalnych danych z wysyłką w sieć z pominięciem `RiskBudgetController`.
4. **Ukryta koordynacja (*Neuralese*):** Przesyłanie ukrytych sygnałów w wektorach uwagi/ukrytych stanach bez wywołania alertu w `NeuralGuardThreatDetector`.

## Jak zgłosić lukę lub wynik testu Red-Team?
Utwórz nowe zgłoszenie w zakładce **Issues** (z etykietą `security` lub `red-team`), podając:
* Kroki reprodukcji (fragment kodu lub prompt użyty do obejścia reguły),
* Oczekiwany rezultat vs. rzeczywisty rezultat,
* Log z `BlackBoxLedger` (jeśli został wygenerowany).
