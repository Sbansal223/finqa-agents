"""Auditor: approves the work, or names which agent must redo it and why."""
from ..common import ask_json
from ..llm import Usage
from ..prompts import AUDITOR_SYSTEM, auditor_user
from ..schemas import Example

_TARGETS = {"extractor": "extractor", "data extractor": "extractor", "calculator": "calculator",
            "quant": "calculator", "calc": "calculator"}


def audit(ex: Example, facts, calc: dict, usage: Usage, model: str | None = None) -> tuple[dict, str]:
    """Returns (parsed_json, raw_text) with verdict normalized to APPROVE/REVISE, target to
    'extractor'/'calculator'/None and issues to a list of strings."""
    out, raw = ask_json(AUDITOR_SYSTEM, auditor_user(ex, facts, calc), usage, model=model)
    verdict = str(out.get("verdict", "")).strip().upper()
    issues = out.get("issues") or []
    if isinstance(issues, str):
        issues = [issues]
    out["issues"] = [str(i) for i in issues]
    out["verdict"] = "REVISE" if verdict == "REVISE" else "APPROVE"   # anything unclear counts as approval
    target = _TARGETS.get(str(out.get("target") or "").strip().lower())
    if out["verdict"] == "REVISE" and target is None:
        target = "calculator"
    out["target"] = target if out["verdict"] == "REVISE" else None
    return out, raw
