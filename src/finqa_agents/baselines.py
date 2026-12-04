"""Single-agent baselines (PROJECT_PLAN §3 and §7.2). Every function: (ex, cfg) -> Prediction, never raises."""
import json

from .common import CONVENTIONS, ask_json, normalize, question_block, safe, step
from .sandbox import run_python
from .scoring import is_correct

ANALYST = "You are a financial analyst. Answer the question using the report."

DIRECT_SYSTEM = f"""{ANALYST}
{CONVENTIONS}
Return ONLY a JSON object: {{"answer": <number or "yes"/"no">}}"""

COT_SYSTEM = f"""{ANALYST}
Think step by step: find the numbers, write the formula, compute.
{CONVENTIONS}
Return ONLY a JSON object: {{"reasoning": "<your steps>", "answer": <number or "yes"/"no">}}"""

POT_SYSTEM = f"""{ANALYST}
Write Python that computes the answer from numbers in the report.
Rules: assign the final result to a variable named `answer`; if the question asks for a percentage,
give the percentage as a number (14.46 means 14.46%) and do not round to fewer than 4 significant digits;
percent change = (new - old) / old * 100; for yes/no questions set answer = "yes" or "no";
no imports other than math.
Return ONLY a JSON object: {{"reasoning": "1-2 sentences", "code": "<python code>"}}"""

REFINE_USER = """{block}

Your earlier code:
{code}

It produced: {result}

Check your work: the numbers (right row, right year, right sign, right units), the formula (change vs
percent change, which year is the base) and the scale of the result.
If it is correct, return {{"verdict": "OK"}}.
Otherwise return {{"verdict": "FIX", "reasoning": "what was wrong", "code": "<corrected python code>"}}."""


def _sandbox(run, code: str, round_: int) -> dict:
    res = run_python(code or "")
    run.trace.append(step("sandbox", round_, {"code": code, "answer": res["answer"], "error": res["error"]}))
    return res


def _pot(run, round_: int = 0) -> tuple[str, dict]:
    """Write code from the full report, run it, one retry on error. Returns (code, sandbox result)."""
    block = question_block(run.ex)
    out, raw = ask_json(POT_SYSTEM, block, run.usage)
    run.trace.append(step("single", round_, out, raw))
    code = str(out.get("code") or "")
    res = _sandbox(run, code, round_)
    if not res["ok"]:
        user = (f"{block}\n\nYour previous code:\n{code}\n\nIt failed with: {res['error']}\n"
                "Fix it and return the full corrected JSON.")
        out, raw = ask_json(POT_SYSTEM, user, run.usage)
        run.trace.append(step("single", round_, out, raw))
        code = str(out.get("code") or "")
        res = _sandbox(run, code, round_)
    if res["ok"]:
        run.answer = normalize(res["answer"])
    elif not run.error:
        run.error = f"sandbox: {res['error']}"
    return code, res


@safe("single_direct")
def single_direct(run, cfg):
    out, raw = ask_json(DIRECT_SYSTEM, question_block(run.ex), run.usage)
    run.trace.append(step("single", 0, out, raw))
    run.answer = normalize(out.get("answer"))
    run.round_answers = [run.answer]


@safe("single_cot")
def single_cot(run, cfg):
    out, raw = ask_json(COT_SYSTEM, question_block(run.ex), run.usage)
    run.trace.append(step("single", 0, out, raw))
    run.answer = normalize(out.get("answer"))
    run.round_answers = [run.answer]


@safe("single_pot")
def single_pot(run, cfg):
    _pot(run)
    run.round_answers = [run.answer]


@safe("single_sc5")
def single_sc(run, cfg):
    """cfg['samples'] CoT answers at temperature 1.0; majority vote (answers that is_correct-match
    each other share a vote); ties go to the answer seen first."""
    block = question_block(run.ex)
    groups: list[list] = []          # [representative answer, votes]
    for i in range(int(cfg.get("samples", 5))):
        try:
            out, raw = ask_json(COT_SYSTEM, block, run.usage, temperature=1.0)
        except ValueError as e:      # one bad sample shouldn't sink the vote
            run.trace.append(step("single", i, {"error": str(e)}))
            continue
        run.trace.append(step("single", i, out, raw))
        a = normalize(out.get("answer"))
        if a is None:
            continue
        for g in groups:
            if is_correct(a, g[0]):
                g[1] += 1
                break
        else:
            groups.append([a, 1])
    if groups:
        run.answer = max(groups, key=lambda g: g[1])[0]   # max keeps the first on ties
    run.round_answers = [run.answer]


@safe("single_selfrefine")
def single_selfrefine(run, cfg):
    """single_pot, then up to cfg['max_rounds'] self-reviews by the same agent."""
    code, res = _pot(run)
    run.round_answers = [run.answer]
    block = question_block(run.ex)
    for r in range(1, int(cfg.get("max_rounds", 2)) + 1):
        result = json.dumps(res["answer"]) if res["ok"] else f"an error: {res['error']}"
        out, raw = ask_json(POT_SYSTEM, REFINE_USER.format(block=block, code=code, result=result), run.usage)
        run.trace.append(step("single", r, out, raw))
        if str(out.get("verdict", "")).upper() != "FIX" or not out.get("code"):
            break
        code = str(out["code"])
        res = _sandbox(run, code, r)
        if res["ok"]:
            run.answer = normalize(res["answer"])
        run.round_answers.append(run.answer)
