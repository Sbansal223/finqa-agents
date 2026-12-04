"""Write fake results/fake_<system>.jsonl (100 rows each) so analyze.py can be built before real runs exist.
Uses the real 100-question test sample (same ids for every system), so step counts and gold answers line up.

    python scripts/make_fake_results.py
"""
import json
import random
import re
from pathlib import Path

from finqa_agents.data import load_split, sample
from finqa_agents.schemas import Prediction
from finqa_agents.scoring import is_correct, parse_answer

RESULTS = Path(__file__).resolve().parents[1] / "results"

# system -> (base accuracy, calls per question, input tokens per call, seconds per call, team?, max_rounds)
PROFILES = {
    "single_direct":       (0.38, 1.0, 1700, 9, False, 0),
    "single_cot":          (0.50, 1.0, 1750, 18, False, 0),
    "single_pot":          (0.55, 1.2, 1750, 14, False, 0),
    "single_sc5":          (0.56, 5.0, 1750, 18, False, 0),
    "single_selfrefine":   (0.57, 2.4, 1900, 14, False, 2),
    "team_full":           (0.64, 4.6, 1500, 15, True, 2),
    "team_no_extractor":   (0.56, 3.4, 1900, 15, True, 2),
    "team_no_code":        (0.47, 4.4, 1500, 16, True, 2),
    "team_strong_auditor": (0.67, 4.5, 1500, 22, True, 2),
    "team_r3":             (0.645, 5.2, 1500, 15, True, 3),
}


def wrong(gold, rng):
    g = parse_answer(gold)
    if isinstance(g, str):
        return "no" if g == "yes" else "yes"
    return round((g or 1.0) * rng.choice([1.3, 0.7, -1, 100, 2.0]) + rng.choice([0, 1.0]), 4)


def right(gold):
    g = parse_answer(gold)
    return g if isinstance(g, str) else round(g * 100, 4) if abs(g) < 1 else g   # percents as 14.46


OPS = {"subtract": "-", "add": "+", "multiply": "*", "divide": "/"}
ISSUES = {
    "extractor": ["The 2015 value was taken from the 2014 column; use the 2015 column of the same row.",
                  "The value used is from the wrong row; the question asks about the total, not one segment.",
                  "The table shows this number in millions but it was copied as thousands."],
    "calculator": ["The question asks for a percent change; divide the change by the earlier year's value.",
                   "The subtraction is reversed: the change is the new value minus the old value.",
                   "This should be the average of the values, not their sum."],
}


def _arg(a: str) -> str:
    a = a.strip()
    if a.startswith("#"):
        return f"step{a[1:]}"
    if a.startswith("const_"):
        v = a[6:]
        return "-1" if v == "m1" else v
    return a.replace("%", "")


def _num(text: str):
    t = text.replace("$", "").replace(",", "").replace("%", "").strip()
    t = t.split("(")[0].strip()
    try:
        return float(t)
    except ValueError:
        return None


def _locate(value: float, table) -> tuple[str, str]:
    """Find a table cell holding this value; return (name, source) like the Extractor would."""
    header = table[0] if table else []
    for row in table[1:] if table else []:
        for j, cell in enumerate(row[1:], 1):
            v = _num(cell)
            if v is not None and abs(v - value) < 1e-9:
                col = header[j].strip() if j < len(header) and header[j].strip() else f"column {j}"
                return f"{row[0].strip()} ({col})", f"table row '{row[0].strip()}', column '{col}'"
    return "value from text", "text of the report"


def program_to_code(program: str, wrong: bool = False, table=None):
    """FinQA gold program -> (python code, facts). wrong=True swaps the first operation's operands,
    a typical formula mistake. Returns (None, facts) for table_* / unusual programs."""
    steps = re.findall(r"(\w+)\(([^)]*)\)", program)
    facts, lines = [], []
    for i, (op, args) in enumerate(steps):
        parts = [_arg(x) for x in args.split(",")]
        for x in parts:
            if not x.startswith("step") and x not in ("100", "1000", "-1") and len(facts) < 4:
                try:
                    name, source = _locate(float(x), table)
                    facts.append({"name": name, "value": float(x), "unit": "", "source": source})
                except ValueError:
                    return None, facts
        if op not in OPS and op != "greater" or len(parts) != 2:
            return None, facts
        a, b = parts
        if wrong and i == 0:
            a, b = b, a
        expr = f"{a} > {b}" if op == "greater" else f"{a} {OPS[op]} {b}"
        lines.append(f"step{i} = {expr}")
    lines.append(f"answer = step{len(steps) - 1}")
    return "\n".join(lines), facts


def _run(code):
    env = {}
    try:
        exec(code, {}, env)   # our own generated arithmetic, not model output
        a = env.get("answer")
        return ("yes" if a else "no") if isinstance(a, bool) else round(float(a), 5)
    except Exception:
        return None


def fake_team_row(ex, system, acc, rng, max_rounds, calls_per_q, tok, sec):
    """Round-by-round answers with some fixes and some breaks, plus a matching trace."""
    p_steps = {1: 0.0, 2: 0.08, 3: 0.16}[min(ex.num_steps, 3)]
    ok0 = rng.random() < acc - 0.06 - p_steps
    answers, trace, calls, t = [], [], 0, 0.0

    def add(agent, r, output):
        nonlocal calls, t
        if agent != "sandbox":
            calls += 1
            t += sec * rng.uniform(0.7, 1.3)
        trace.append({"agent": agent, "round": r, "output": output, "raw": json.dumps(output),
                      "cum_calls": calls, "cum_input_tokens": calls * tok, "cum_output_tokens": calls * 120,
                      "cum_latency_s": round(t, 2)})

    ok = ok0
    good_code, facts = program_to_code(ex.gold_program, table=ex.table)
    bad_code, _ = program_to_code(ex.gold_program, wrong=True, table=ex.table)

    def attempt(correct):
        code = good_code if correct else bad_code
        val = _run(code) if code else None
        if val is None or (not correct and is_correct(val, ex.gold)):   # fall back to a plain wrong/right number
            val = right(ex.gold) if correct else wrong(ex.gold, rng)
            code = f"answer = {val!r}"
        return code, val

    if system != "team_no_extractor":
        add("extractor", 0, {"facts": facts, "formula_hint": "compute from these values as the question asks", "answer_type": "number"})
    code, ans = attempt(ok)
    add("calculator", 0, {"reasoning": "Apply the formula the question asks for to the extracted values.", "code": code})
    add("sandbox", 0, {"code": code, "answer": ans, "error": None})
    answers.append(ans)
    for r in range(1, max_rounds + 1):
        revise = rng.random() < (0.55 if not ok else 0.12)
        if not revise:
            add("auditor", r, {"verdict": "APPROVE", "target": None, "issues": []})
            break
        target = rng.choice(["extractor", "calculator"])
        add("auditor", r, {"verdict": "REVISE", "target": target, "issues": [rng.choice(ISSUES[target])]})
        ok = rng.random() < (0.45 if not ok else 0.75)       # fixes some wrong answers, breaks a few right ones
        if target == "extractor" and system != "team_no_extractor":
            add("extractor", r, {"facts": facts, "formula_hint": "corrected per the Auditor", "answer_type": "number"})
        code, ans = attempt(ok)
        add("calculator", r, {"reasoning": "Revised per the Auditor's issue.", "code": code})
        add("sandbox", r, {"code": code, "answer": ans, "error": None})
        answers.append(ans)
    return ans, answers, trace, calls, t


def main():
    RESULTS.mkdir(exist_ok=True)
    exs = sample(load_split("test"), 100, 448)
    for system, (acc, calls_q, tok, sec, is_team, rounds) in PROFILES.items():
        rng = random.Random(f"fake-{system}")
        path = RESULTS / f"fake_{system}.jsonl"
        with open(path, "w") as f:
            for ex in exs:
                if is_team:
                    ans, answers, trace, calls, t = fake_team_row(ex, system, acc, rng, rounds, calls_q, tok, sec)
                else:
                    p = acc - {1: 0.0, 2: 0.08, 3: 0.16}[min(ex.num_steps, 3)] + 0.04
                    ans = right(ex.gold) if rng.random() < p else wrong(ex.gold, rng)
                    calls = max(1, round(rng.gauss(calls_q, 0.3)))
                    t = calls * sec * rng.uniform(0.7, 1.3)
                    answers = [ans]
                    trace = [{"agent": "single", "round": 0, "output": {"answer": ans}, "raw": ""}]
                error = "JSONReplyError: fake" if rng.random() < 0.02 else None
                pred = Prediction(example_id=ex.id, system=system, answer=ans, round_answers=answers, trace=trace,
                                  llm_calls=calls, input_tokens=calls * tok, output_tokens=calls * 120,
                                  latency_s=round(t, 2), error=error)
                pred.correct = is_correct(pred.answer, ex.gold)
                f.write(json.dumps(pred.to_dict()) + "\n")
        print(f"wrote {path.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
