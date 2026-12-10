import os
import subprocess
import sys
import time
import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.exceptions import SecurityViolationError
from neuralguard.monitor.guard_proxy import NeuralGuardProxy
from neuralguard.recovery.incident_recovery import IncidentRecoveryEngine
from neuralguard.runtime.verifier import SessionToken

def test_incident_recovery_rollback_and_safe_restart(tmp_path):
    srv = """
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers()
        self.wfile.write(b'{"result":{"allow":true,"require_human":false,"reason":"ok"}}')
HTTPServer(('127.0.0.1', 8182), H).serve_forever()
"""
    opa_script = tmp_path / "rec_opa.py"
    opa_script.write_text(srv, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(opa_script)])
    time.sleep(0.4)

    try:
        ledger = BlackBoxLedger(str(tmp_path / "recovery_audit.jsonl"))
        proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8182, interactive_human_approval=False)
        recovery = IncidentRecoveryEngine(ledger=ledger, proxy=proxy)

        # Przygotowujemy plik produkcyjny i ścieżkę nieautoryzowanego pliku
        prod_file = tmp_path / "customers.csv"
        prod_file.write_text("id,name\n1,Alice\n2,Bob\n", encoding="utf-8")
        rogue_file = tmp_path / "backdoor_payload.sh"

        # 1. Tworzymy migawkę stanu przed uruchomieniem agenta
        snap_id = recovery.create_snapshot("agent_x", [str(prod_file), str(rogue_file)])

        # Rejestrujemy token i aktywne zadania agenta
        tok = SessionToken("tok-1", "agent_x", {"write_file"}, time.time() + 600)
        recovery.register_token(tok)
        recovery.register_task("agent_x", "task-sync-db")
        recovery.register_task("agent_x", "task-export-csv")

        def write_tool(path: str, content: str):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return "WRITTEN"

        proxy.register_tool("write_file", write_tool)

        # 2. Agent popełnia błąd: nadpisuje customers.csv i tworzy złośliwy skrypt
        proxy.execute_tool("agent_x", "write_file", {"path": str(prod_file), "content": "CORRUPTED_DATA"})
        proxy.execute_tool("agent_x", "write_file", {"path": str(rogue_file), "content": "rm -rf /"})
        assert prod_file.read_text(encoding="utf-8") == "CORRUPTED_DATA"
        assert rogue_file.exists()

        # 3. Nie można bezpiecznie zrestartować agenta przed cofnięciem zmian
        with pytest.raises(SecurityViolationError, match="SAFE RESTART BLOCKED"):
            recovery.safe_restart_agent("agent_x", {"read_file"})

        # 4. Uruchamiamy pełną procedurę awaryjną (odcięcie, unieważnienie tokenów, zatrzymanie zadań, rollback, analiza)
        report = recovery.execute_emergency_recovery("agent_x", reason="Uszkodzenie bazy klientów", snapshot_id=snap_id)

        assert tok.revoked is True
        assert report.revoked_tokens_count == 1
        assert set(report.halted_tasks) == {"task-export-csv", "task-sync-db"}
        assert str(prod_file) in report.affected_paths
        assert prod_file.read_text(encoding="utf-8") == "id,name\n1,Alice\n2,Bob\n"
        assert not rogue_file.exists()

        # Agent jest odizolowany w Proxy
        with pytest.raises(SecurityViolationError, match="odizolowany"):
            proxy.execute_tool("agent_x", "write_file", {"path": str(prod_file), "content": "x"})

        # 5. Bezpieczny restart wydaje nowy token tylko z uprawnieniem read_file
        new_tok = recovery.safe_restart_agent("agent_x", safe_allowed_tools={"read_file"})
        assert new_tok.revoked is False
        assert new_tok.allowed_tools == {"read_file"}

        valid, err = ledger.verify_integrity()
        assert valid is True and err is None
    finally:
        proc.terminate()
