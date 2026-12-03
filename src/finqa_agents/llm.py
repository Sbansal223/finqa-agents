"""Single entry point for every LLM call. All agents and baselines MUST use call_llm()
so that calls and tokens are counted the same way for every system."""
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

load_dotenv()

WORKER_MODEL = os.getenv("WORKER_MODEL", "claude-haiku-5-5")
STRONG_MODEL = os.getenv("STRONG_MODEL", "claude-sonnet-5-5")

_client = None
_lock = threading.Lock()
_RETRY_STATUS = {429, 500, 502, 503, 504, 529}


def get_client():
    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(max_retries=0)  # we retry ourselves below
    return _client


@dataclass
class Usage:
    """One Usage object per question per system. Pass it into every call_llm()."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def call_llm(system: str, user: str, usage: Usage, model: str | None = None,
             max_tokens: int = 1500, temperature: float | None = None, retries: int = 6) -> str:
    """Send one message to the Anthropic API and return its text. Retries on rate limits/overload."""
    kwargs = dict(model=model or WORKER_MODEL, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
    if temperature is not None:
        kwargs["temperature"] = temperature
    for attempt in range(retries):
        try:
            resp = get_client().messages.create(**kwargs)
            usage.calls += 1
            usage.input_tokens += resp.usage.input_tokens
            usage.output_tokens += resp.usage.output_tokens
            return "".join(b.text for b in resp.content if b.type == "text")
        except anthropic.APIConnectionError:
            pass
        except anthropic.APIStatusError as e:
            if e.status_code not in _RETRY_STATUS:
                raise
        time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"call_llm failed after {retries} retries")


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
