"""Rank the best demo examples from the stored results (Friday morning, after the test runs).

    python scripts/pick_demo_examples.py            # uses results/test_*.jsonl
    python scripts/pick_demo_examples.py --split dev

A good demo example: the team got it right, the Auditor caught a mistake on the way (wrong -> right),
single agents got it wrong, and the question is short enough to read aloud.
"""
import argparse
import json
from pathlib import Path

from finqa_agents.data import load_split
from finqa_agents.scoring import is_correct

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(split, system):
    path = RESULTS / f"{split}_{system}.jsonl"
    if not path.exists():
        return {}
    return {r["example_id"]: r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args(argv)
    team = load(a.split, "team_full")
    if not team:
        raise SystemExit(f"results/{a.split}_team_full.jsonl not found")
    exs = {e.id: e for e in load_split(a.split)}
    singles = {s: load(a.split, s) for s in ["single_direct", "single_cot", "single_pot", "single_sc5", "single_selfrefine"]}
    scored = []
    for i, r in team.items():
        ex = exs.get(i)
        if ex is None or not is_correct(r.get("answer"), ex.gold):
            continue
        ra = r.get("round_answers") or []
        fixed = len(ra) > 1 and not is_correct(ra[0], ex.gold)
        wrong_singles = [s for s, res in singles.items() if i in res and not is_correct(res[i].get("answer"), ex.gold)]
        score = 3 * fixed + len(wrong_singles) + (ex.num_steps >= 2) - len(ex.question) / 200
        scored.append((score, i, ex, fixed, wrong_singles, ra))
    scored.sort(key=lambda t: -t[0])
    print(f"{len(scored)} questions the team got right; best demo candidates:\n")
    for score, i, ex, fixed, wrong, ra in scored[:a.top]:
        print(f"{i}  ({ex.num_steps}-step)  {'AUDITOR FIXED IT  ' if fixed else ''}round answers: {ra}  gold: {ex.gold}")
        print(f"   Q: {ex.question}")
        print(f"   single agents wrong: {', '.join(wrong) or 'none'}\n")
    print("Open them in the demo: streamlit run app/demo.py → Start analysis → pick the report and question in Step 1.")


if __name__ == "__main__":
    main()
