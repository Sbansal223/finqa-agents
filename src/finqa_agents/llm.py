"""Single entry point for every LLM call. All agents and baselines MUST use call_llm()
so that calls and tokens are counted the same way for every system.

Two backends, picked by LLM_PROVIDER in .env:
  - "ollama"    (default, free): a local model served by Ollama on this laptop
  - "anthropic" (paid API key):  Claude models through the Anthropic API
"""
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if PROVIDER == "ollama":
    WORKER_MODEL = os.getenv("WORKER_MODEL", "qwen2.5:7b")
    STRONG_MODEL = os.getenv("STRONG_MODEL", "qwen2.5:14b")
elif PROVIDER == "anthropic":
    WORKER_MODEL = os.getenv("WORKER_MODEL", "claude-haiku-5-5")
    STRONG_MODEL = os.getenv("STRONG_MODEL", "claude-sonnet-5-5")
else:
    raise ValueError(f"LLM_PROVIDER must be 'ollama' or 'anthropic', got {PROVIDER!r}")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))  # Ollama's default window is too small for our reports


@dataclass
class Usage:
    """One Usage object per question per system. Pass it into every call_llm()."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------- Ollama (local, free)
def _ollama_chat(system, user, model, max_tokens, temperature, json_mode):
    body = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        # temperature 0 by default so runs are repeatable (Ollama's own default is 0.8)
        "options": {"num_ctx": OLLAMA_NUM_CTX, "num_predict": max_tokens,
                    "temperature": 0.0 if temperature is None else temperature},
    }
    if json_mode:
        body["format"] = "json"  # forces syntactically valid JSON from small models
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.load(resp)
    return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def _ollama_call(system, user, model, max_tokens, temperature, json_mode, retries):
    for attempt in range(retries):
        try:
            return _ollama_chat(system, user, model, max_tokens, temperature, json_mode)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code == 404 or "not found" in detail:
                raise LLMError(f"Model {model!r} is not downloaded. Run:  ollama pull {model}") from e
            if e.code < 500:
                raise LLMError(f"Ollama error {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            if attempt == retries - 1:
                raise LLMError(f"Cannot reach Ollama at {OLLAMA_URL}. Is the Ollama app running?") from e
        time.sleep(min(30, 2 ** attempt + random.random()))
    raise LLMError(f"Ollama call failed after {retries} tries")


# ---------------------------------------------------------------- Anthropic (paid API)
_client = None
_lock = threading.Lock()
_RETRY_STATUS = {429, 500, 502, 503, 504, 529}


def _anthropic_call(system, user, model, max_tokens, temperature, retries):
    import anthropic  # only needed when LLM_PROVIDER=anthropic

    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(max_retries=0)  # we retry ourselves below
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
    if temperature is not None:
        kwargs["temperature"] = temperature
    for attempt in range(retries):
        try:
            resp = _client.messages.create(**kwargs)
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, resp.usage.input_tokens, resp.usage.output_tokens
        except anthropic.APIConnectionError:
            pass
        except anthropic.APIStatusError as e:
            if e.status_code not in _RETRY_STATUS:
                raise
        time.sleep(min(60, 2 ** attempt + random.random()))
    raise LLMError(f"Anthropic call failed after {retries} tries")


# ---------------------------------------------------------------- public API
def call_llm(system: str, user: str, usage: Usage, model: str | None = None,
             max_tokens: int = 1500, temperature: float | None = None,
             json_mode: bool = True, retries: int = 6) -> str:
    """Send one system+user message and return the model's text.
    json_mode=True (default) asks the backend for a JSON reply; every prompt in this
    project expects JSON. Pass json_mode=False only if you want free text.
    temperature=None means deterministic (0) on Ollama and the API default on Anthropic."""
    model = model or WORKER_MODEL
    if PROVIDER == "ollama":
        text, tin, tout = _ollama_call(system, user, model, max_tokens, temperature, json_mode, retries)
    else:
        text, tin, tout = _anthropic_call(system, user, model, max_tokens, temperature, retries)
    usage.calls += 1
    usage.input_tokens += tin
    usage.output_tokens += tout
    return text


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences and extra prose).
    Raises ValueError if none is found."""
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON object in reply: {text[:200]!r}")
