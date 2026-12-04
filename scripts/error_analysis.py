"""Error analysis of team_full failures (PROJECT_PLAN §3 Table 4 and §7.4 task 6).

Step 1:  python scripts/error_analysis.py --prefix test
         -> report/tables/failures_for_labeling.md (40 random failures, seed 448)
Step 2:  label each case (by hand, or with an LLM chat); save the labels as report/tables/error_analysis.csv
         with columns id,category,one_line_reason. Optional: add a column hand_category for the 15 you
         check by hand with Anurga.
Step 3:  run the same command again -> report/tables/table4_error_analysis.md/.csv (+ agreement rate)
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from finqa_agents.data import load_split
from finqa_agents.scoring import is_correct

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "report" / "tables"
CATEGORIES = ["wrong number extracted", "wrong formula or base year", "percent/scale error", "sign error",
              "gold label looks wrong", "other"]

HEADER = """# team_full failures for labeling

Labeling instructions (also usable as a prompt for an LLM chat):

> Below are {n} questions our multi-agent system got wrong on the FinQA financial QA benchmark. For each case,
> give exactly one category from this list: {cats}. Compare the team's answer, the gold answer and the gold
> program, and read the trace to see where it went wrong. Reply ONLY with a CSV with the header
> `id,category,one_line_reason` and one row per case, in the same order. Quote any field that contains a comma.

"""


def summarize_trace(trace: list[dict]) -> list[str]:
    lines = []
    for s in trace or []:
        out, r = s.get("output") or {}, s.get("round", 0)
        if not isinstance(out, dict):
            continue
        a = s.get("agent")
        if a == "extractor":
            facts = "; ".join(f"{f.get('name')}={f.get('value')} {f.get('unit', '')}".strip()
                              for f in out.get("facts") or [] if isinstance(f, dict))
            lines.append(f"- r{r} Extractor: {facts or '(no facts)'}"
                         + (f" · hint: {out['formula_hint']}" if out.get("formula_hint") else ""))
        elif a == "calculator":
            body = out.get("code") or f"answer = {out.get('answer')}"
            lines.append(f"- r{r} Quant: `{' '.join(str(body).split())[:220]}`")
        elif a == "sandbox" and out.get("error"):
            lines.append(f"- r{r} sandbox error: {str(out['error']).splitlines()[-1][:160]}")
        elif a == "auditor":
            issues = "; ".join(out.get("issues") or [])
            lines.append(f"- r{r} Auditor: {out.get('verdict')}"
                         + (f" → {out.get('target')}: {issues[:220]}" if out.get("verdict") == "REVISE" else ""))
        elif a == "error":
            lines.append(f"- error: {out.get('error')}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="test")
    ap.add_argument("--system", default="team_full")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(argv)

    path = ROOT / "results" / f"{a.prefix}_{a.system}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    exs = {e.id: e for e in load_split("dev" if a.prefix.startswith("dev") else "test")}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    fails = sorted((r for r in rows if r["example_id"] in exs and not is_correct(r.get("answer"), exs[r["example_id"]].gold)),
                   key=lambda r: r["example_id"])
    picked = random.Random(448).sample(fails, min(a.n, len(fails)))
    print(f"{len(fails)} failures out of {len(rows)}; picked {len(picked)}")

    TABLES.mkdir(parents=True, exist_ok=True)
    md = [HEADER.format(n=len(picked), cats=", ".join(f'"{c}"' for c in CATEGORIES))]
    for i, r in enumerate(picked, 1):
        ex = exs[r["example_id"]]
        md += [f"## {i}. id: {ex.id}", f"**Question:** {ex.question}", "",
               f"- Gold answer: {ex.gold} · gold program: `{ex.gold_program}`",
               f"- Team answer: {r.get('answer')} · answer after each round: {r.get('round_answers')}"
               + (f" · error: {r['error']}" if r.get("error") else ""), "", "Trace:", *summarize_trace(r.get("trace")), ""]
    out = TABLES / "failures_for_labeling.md"
    out.write_text("\n".join(md))
    print("wrote", out.relative_to(ROOT))

    labels = TABLES / "error_analysis.csv"
    if not labels.exists():
        print(f"next: label it and save the CSV as {labels.relative_to(ROOT)}, then rerun")
        return
    with open(labels, newline="") as f:
        lab = [r for r in csv.DictReader(f)]
    norm = {c.lower(): c for c in CATEGORIES}
    counts = Counter(norm.get((r.get("category") or "").strip().lower(), "other") for r in lab)
    total = sum(counts.values()) or 1
    table = [[c, counts[c], f"{100 * counts[c] / total:.0f}%"] for c in CATEGORIES]
    hand = [r for r in lab if (r.get("hand_category") or "").strip()]
    agree = sum(r["hand_category"].strip().lower() == (r.get("category") or "").strip().lower() for r in hand)
    note = f"{total} labeled failures of {a.system}."
    if hand:
        note += f" Hand check: the second labeler agreed with the first on {agree} of {len(hand)} ({100 * agree / len(hand):.0f}%)."
    lines = ["| Category | Count | Share |", "|---|---|---|"] + [f"| {c} | {n} | {p} |" for c, n, p in table]
    (TABLES / "table4_error_analysis.md").write_text("\n".join(lines) + f"\n\n{note}\n")
    with open(TABLES / "table4_error_analysis.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "count", "share"])
        w.writerows(table)
    print("wrote report/tables/table4_error_analysis.md\n" + note)


if __name__ == "__main__":
    main()
