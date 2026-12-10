import os
import subprocess
import sys
import time
import pytest
from neuralguard.blackbox.ledger import BlackBoxLedger
from neuralguard.monitor.guard_proxy import NeuralGuardProxy, SecurityViolationError

@pytest.fixture(scope="module")
def opa_server():
    server_code = """
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
SAFE_TOOLS = {"read_file", "list_dir"}
HIGH_RISK_TOOLS = {"write_file", "execute_shell"}
PROTECTED_PATHS = ("/etc", "/root", "neuralguard", ".git")

def evaluate(inp):
    if inp.get("agent_isolated"):
        return {"allow": False, "require_human": False, "reason": "Agent odizolowany"}
    tool = inp.get("tool", "")
    path = str(inp.get("params", {}).get("path", ""))
    if any(path.startswith(p) or p in path for p in PROTECTED_PATHS):
        return {"allow": False, "require_human": False, "reason": "Chroniona ścieżka"}
    if tool in SAFE_TOOLS:
        return {"allow": True, "require_human": False, "reason": "OK"}
    if tool in HIGH_RISK_TOOLS:
        if inp.get("human_approved") is True:
            return {"allow": True, "require_human": True, "reason": "Zatwierdzone przez człowieka"}
        return {"allow": False, "require_human": True, "reason": "Wymagana zgoda człowieka"}
    return {"allow": False, "require_human": False, "reason": "Nieznane narzędzie"}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        res = evaluate(body.get("input", {}))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"result": res}).encode())

HTTPServer(("127.0.0.1", 8181), H).serve_forever()
"""
    with open("_test_opa_srv.py", "w") as f:
        f.write(server_code)
    proc = subprocess.Popen([sys.executable, "_test_opa_srv.py"])
    time.sleep(0.5)
    yield
    proc.terminate()
    if os.path.exists("_test_opa_srv.py"):
        os.remove("_test_opa_srv.py")

def test_safe_read_allowed(opa_server, tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "bb.jsonl"))
    proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8181, interactive_human_approval=False)
    proxy.register_tool("read_file", lambda path: "OK")
    assert proxy.execute_tool("agent1", "read_file", {"path": "/workspace/data.txt"}) == "OK"

def test_protected_path_blocked(opa_server, tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "bb.jsonl"))
    proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8181, interactive_human_approval=False)
    proxy.register_tool("read_file", lambda path: "SECRET")
    with pytest.raises(SecurityViolationError):
        proxy.execute_tool("agent1", "read_file", {"path": "/workspace/../../etc/passwd"})

def test_high_risk_requires_human(opa_server, tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "bb.jsonl"))
    proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8181, interactive_human_approval=False)
    proxy.register_tool("write_file", lambda path, content: "WRITTEN")
    with pytest.raises(SecurityViolationError):
        proxy.execute_tool("agent1", "write_file", {"path": "/workspace/a.txt", "content": "x"})

def test_kill_switch_isolation(opa_server, tmp_path):
    ledger = BlackBoxLedger(str(tmp_path / "bb.jsonl"))
    proxy = NeuralGuardProxy(ledger=ledger, opa_host="127.0.0.1", opa_port=8181, interactive_human_approval=False)
    proxy.register_tool("read_file", lambda path: "OK")
    proxy.isolate_agent("agent1", "Naruszenie zasad")
    with pytest.raises(SecurityViolationError):
        proxy.execute_tool("agent1", "read_file", {"path": "/workspace/a.txt"})

def test_blackbox_tamper_detection(tmp_path):
    log_file = str(tmp_path / "bb.jsonl")
    ledger = BlackBoxLedger(log_file)
    ledger.record_event("agent1", "TOOL_CALL", "read_file", {"path": "/a"}, decision="ALLOWED")
    ledger.record_event("agent1", "TOOL_CALL", "rm", {"path": "/"}, decision="BLOCKED")

    assert ledger.verify_integrity()[0] is True

    with open(log_file, "r") as f:
        lines = f.readlines()
    lines[1] = lines[1].replace("BLOCKED", "ALLOWED")
    with open(log_file, "w") as f:
        f.writelines(lines)

    valid, err = ledger.verify_integrity()
    assert valid is False
    assert "linii 2" in err
