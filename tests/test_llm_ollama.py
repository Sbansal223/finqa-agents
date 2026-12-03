"""Tests call_llm's Ollama path against a fake local server (no Ollama install needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from finqa_agents import llm

SEEN = []


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        if body["model"] == "missing-model":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error": "model \'missing-model\' not found"}')
            return
        reply = {"message": {"role": "assistant", "content": '{"answer": 94.0}'},
                 "prompt_eval_count": 120, "eval_count": 7}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_server(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    SEEN.clear()
    yield
    server.shutdown()


def test_ollama_call_counts_usage(fake_server):
    u = llm.Usage()
    text = llm.call_llm("sys", "q", u, model="qwen2.5:7b")
    assert llm.parse_json(text) == {"answer": 94.0}
    assert (u.calls, u.input_tokens, u.output_tokens) == (1, 120, 7)
    sent = SEEN[0]
    assert sent["format"] == "json" and sent["options"]["temperature"] == 0.0
    assert sent["options"]["num_ctx"] >= 8192
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_ollama_free_text_and_temperature(fake_server):
    llm.call_llm("s", "u", llm.Usage(), model="qwen2.5:7b", json_mode=False, temperature=1.0)
    assert "format" not in SEEN[0] and SEEN[0]["options"]["temperature"] == 1.0


def test_missing_model_message(fake_server):
    with pytest.raises(llm.LLMError, match="ollama pull missing-model"):
        llm.call_llm("s", "u", llm.Usage(), model="missing-model")


def test_ollama_not_running(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(llm.LLMError, match="Is the Ollama app running"):
        llm.call_llm("s", "u", llm.Usage(), retries=2)
