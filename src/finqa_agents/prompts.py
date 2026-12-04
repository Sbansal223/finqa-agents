"""All team prompts (PROJECT_PLAN §2.2) and the functions that build each user message.
Tune these on the dev split only, and log every change in report/tuning_log.md."""
import json

from .schemas import Example, format_document

EXTRACTOR_SYSTEM = """You are the Data Extractor on a team of financial analysts. Your only job is to find every number needed to answer the question from the company report. Do NOT compute the final answer.
Rules: copy numbers exactly as written; record units (millions, thousands, %, $); a table cell like "-32 ( 32 )" means -32; when the question names years or dates, make sure each number comes from the correct year column or row; if a value appears in both text and table, prefer the one whose wording matches the question.
Return ONLY a JSON object:
{"facts": [{"name": "...", "value": <number>, "unit": "...", "source": "table row ..., column ..." or "text: '...short quote...'"}], "formula_hint": "plain-English description of the calculation needed", "answer_type": "number" or "percent" or "yes/no"}"""

QUANT_RULES = """Rules: if answer_type is "percent", give the percentage as a number (14.46 means 14.46%) and do not round to fewer than 4 significant digits; percent change = (new - old) / old * 100; for yes/no questions the answer is "yes" or "no"."""

QUANT_SYSTEM = f"""You are the Quant on a team of financial analysts. Write Python that computes the answer to the question using ONLY the values in the facts provided (you may also use constants like 100 or 1000 for unit conversion).
Assign the final result to a variable named `answer`. No imports other than math.
{QUANT_RULES}
Return ONLY a JSON object: {{"reasoning": "1-2 sentences", "code": "<python code>"}}"""

# use_extractor=False: the Quant reads the whole report instead of facts.
QUANT_SYSTEM_NO_EXTRACTOR = QUANT_SYSTEM.replace(
    "using ONLY the values in the facts provided", "using numbers from the company report")

# use_code=False: the Quant does the arithmetic itself, no sandbox.
QUANT_SYSTEM_NO_CODE = f"""You are the Quant on a team of financial analysts. Compute the answer to the question using ONLY the values in the facts provided (you may also use constants like 100 or 1000 for unit conversion). Do the arithmetic carefully, step by step, in your reasoning.
{QUANT_RULES}
Return ONLY a JSON object: {{"reasoning": "your calculation, step by step", "answer": <number or "yes"/"no">}}"""
QUANT_SYSTEM_NO_CODE_NO_EXTRACTOR = QUANT_SYSTEM_NO_CODE.replace(
    "using ONLY the values in the facts provided", "using numbers from the company report")

AUDITOR_SYSTEM = """You are the Auditor, a skeptical senior analyst reviewing a teammate's work. Check: (1) every fact matches the report — right row, right year, right sign, right units; (2) the formula answers what the question actually asks — change vs percent change, which year is the base, average vs total, direction of a ratio; (3) the result is plausible in scale. Approve unless you find a concrete, specific error — do not ask for changes in style.
If a number is wrong, the target is "extractor". If the numbers are right but the formula or arithmetic is wrong, the target is "calculator".
Return ONLY a JSON object: {"verdict": "APPROVE" or "REVISE", "target": "extractor" or "calculator" or null, "issues": ["specific problem + how to fix it"]}"""


def _j(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False)


def _issues(issues) -> str:
    if isinstance(issues, str):
        issues = [issues]
    return "\n".join(f"- {i}" for i in (issues or [])) or "- (no details given)"


def extractor_user(ex: Example, feedback=None, previous=None) -> str:
    msg = f"{format_document(ex)}\n\nQuestion: {ex.question}"
    if feedback is not None:
        msg += (f"\n\nThe Auditor rejected your previous extraction. Issues:\n{_issues(feedback)}\n"
                f"Previous facts: {_j(previous)}\nFix these problems and return the full corrected JSON.")
    return msg


def quant_user(ex: Example, facts, feedback=None, previous=None, sandbox_error=None) -> str:
    if facts is None:   # use_extractor=False
        msg = f"{format_document(ex)}\n\nQuestion: {ex.question}"
    else:
        msg = f"Question: {ex.question}\n\nFacts from the Data Extractor:\n{_j(facts)}"
    if feedback is not None:
        msg += (f"\n\nThe Auditor rejected your previous work. Issues:\n{_issues(feedback)}\n"
                f"Your previous work: {_j(previous)}\nFix these problems and return the full corrected JSON.")
    if sandbox_error is not None:
        msg += (f"\n\nYour code:\n{previous.get('code', '') if previous else ''}\n"
                f"failed with this error: {sandbox_error}\nFix it and return the full corrected JSON.")
    return msg


def auditor_user(ex: Example, facts, calc: dict) -> str:
    work = {"reasoning": calc.get("reasoning")}
    if calc.get("code"):
        work["code"] = calc["code"]
    work["result"] = calc.get("answer")
    if calc.get("sandbox_error"):
        work["sandbox_error"] = calc["sandbox_error"]
    facts_txt = _j(facts) if facts is not None else "(no separate extraction: the Quant read the report directly)"
    return (f"{format_document(ex)}\n\nQuestion: {ex.question}\n\n"
            f"Facts from the Data Extractor:\n{facts_txt}\n\nThe Quant's work:\n{_j(work)}")
