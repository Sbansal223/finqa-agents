"""Quant: turns the facts into Python (or, with use_code=False, does the arithmetic in words)."""
from ..common import ask_json, clean_code, normalize, step
from ..llm import Usage
from ..prompts import (QUANT_SYSTEM, QUANT_SYSTEM_NO_CODE, QUANT_SYSTEM_NO_CODE_NO_EXTRACTOR,
                       QUANT_SYSTEM_NO_EXTRACTOR, quant_user)
from ..sandbox import run_python
from ..schemas import Example


def _system(facts, use_code: bool) -> str:
    if use_code:
        return QUANT_SYSTEM if facts is not None else QUANT_SYSTEM_NO_EXTRACTOR
    return QUANT_SYSTEM_NO_CODE if facts is not None else QUANT_SYSTEM_NO_CODE_NO_EXTRACTOR


def calculate(ex: Example, facts, usage: Usage, model: str | None = None, feedback=None, previous=None,
              sandbox_error=None, use_code: bool = True) -> tuple[dict, str]:
    """One Quant call. Returns (parsed_json, raw_text)."""
    user = quant_user(ex, facts, feedback, previous, sandbox_error)
    return ask_json(_system(facts, use_code), user, usage, model=model)


def quant_step(ex: Example, facts, usage: Usage, model: str | None = None, feedback=None, previous=None,
               use_code: bool = True, round_: int = 0) -> tuple[dict, list[dict]]:
    """Call the Quant, run its code, and on a sandbox error give the error back once.
    Returns ({"answer", "code", "reasoning", "sandbox_error"}, trace_steps)."""
    steps = []
    out, raw = calculate(ex, facts, usage, model, feedback, previous, use_code=use_code)
    steps.append(step("calculator", round_, out, raw))
    if not use_code:
        return {"answer": normalize(out.get("answer")), "code": None,
                "reasoning": out.get("reasoning"), "sandbox_error": None}, steps

    def run(code):
        res = run_python(code)
        steps.append(step("sandbox", round_, {"code": code, "answer": res["answer"], "error": res["error"]}))
        return res

    code = clean_code(out.get("code"))
    res = run(code)
    if not res["ok"]:
        out2, raw2 = calculate(ex, facts, usage, model, feedback=feedback, previous={"code": code},
                               sandbox_error=res["error"], use_code=True)
        steps.append(step("calculator", round_, out2, raw2))
        out, code = out2, clean_code(out2.get("code"))
        res = run(code)
    return {"answer": normalize(res["answer"]) if res["ok"] else None, "code": code,
            "reasoning": out.get("reasoning"), "sandbox_error": None if res["ok"] else res["error"]}, steps
