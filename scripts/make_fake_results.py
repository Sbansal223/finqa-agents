"""Write fake results/fake_<system>.jsonl (100 rows each) so analyze.py can be built before real runs exist.
Uses the real 100-question test sample (same ids for every system), so step counts and gold answers line up.

    python scripts/make_fake_results.py
"""
import json
import random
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
    if system != "team_no_extractor":
        add("extractor", 0, {"facts": [{"name": "value", "value": 1, "unit": "millions", "source": "table"}],
                             "formula_hint": "fake", "answer_type": "number"})
    ans = right(ex.gold) if ok else wrong(ex.gold, rng)
    add("calculator", 0, {"reasoning": "fake", "code": f"answer = {ans!r}"})
    add("sandbox", 0, {"code": f"answer = {ans!r}", "answer": ans, "error": None})
    answers.append(ans)
    for r in range(1, max_rounds + 1):
        revise = rng.random() < (0.55 if not ok else 0.12)
        if not revise:
            add("auditor", r, {"verdict": "APPROVE", "target": None, "issues": []})
            break
        target = rng.choice(["extractor", "calculator"])
        add("auditor", r, {"verdict": "REVISE", "target": target, "issues": ["fake issue"]})
        ok = rng.random() < (0.45 if not ok else 0.75)       # fixes some wrong answers, breaks a few right ones
        ans = right(ex.gold) if ok else wrong(ex.gold, rng)
        if target == "extractor" and system != "team_no_extractor":
            add("extractor", r, {"facts": [], "formula_hint": "fake", "answer_type": "number"})
        add("calculator", r, {"reasoning": "fake", "code": f"answer = {ans!r}"})
        add("sandbox", r, {"code": f"answer = {ans!r}", "answer": ans, "error": None})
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
