"""Data Extractor: finds the numbers the question needs, with sources. Never computes the answer."""
from ..common import ask_json
from ..llm import Usage
from ..prompts import EXTRACTOR_SYSTEM, extractor_user
from ..schemas import Example


def extract(ex: Example, usage: Usage, model: str | None = None, feedback=None, previous=None) -> tuple[dict, str]:
    """Returns (parsed_json, raw_text). Raises JSONReplyError if the reply is not JSON after one retry."""
    out, raw = ask_json(EXTRACTOR_SYSTEM, extractor_user(ex, feedback, previous), usage, model=model)
    if not isinstance(out.get("facts"), list):
        out["facts"] = []
    return out, raw
