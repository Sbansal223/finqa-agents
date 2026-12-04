"""Every table and figure in PROJECT_PLAN §3, from results/<prefix>_*.jsonl.

    python scripts/analyze.py --prefix fake     # build against fake results
    python scripts/analyze.py --prefix test     # the real thing

Writes report/figures/*.png and report/tables/*.md + *.csv (+ headline.md).
team_no_auditor and team_r1 are derived from team_full's round_answers when they were not run.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from finqa_agents.registry import SYSTEMS  # noqa: E402
from finqa_agents.scoring import is_correct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS, TABLES = ROOT / "results", ROOT / "report" / "figures", ROOT / "report" / "tables"

BASELINES = ["single_direct", "single_cot", "single_pot", "single_sc5", "single_selfrefine"]
TEAM = ["team_full", "team_no_auditor", "team_r1", "team_r3", "team_no_extractor", "team_no_code",
        "team_strong_auditor"]
ORDER = BASELINES + TEAM
MAIN = BASELINES + ["team_full"]
ABLATIONS = ["team_no_auditor", "team_r1", "team_r3", "team_no_extractor", "team_no_code", "team_strong_auditor"]
LABEL = {"single_direct": "Direct", "single_cot": "CoT", "single_pot": "PoT", "single_sc5": "Self-consistency (5)",
         "single_selfrefine": "Self-refine", "team_full": "Team (full)", "team_no_auditor": "Team − Auditor",
         "team_r1": "Team, 1 round", "team_r3": "Team, 3 rounds", "team_no_extractor": "Team − Extractor",
         "team_no_code": "Team − code", "team_strong_auditor": "Team + 14B Auditor"}
# Team systems in blues, baselines in oranges/browns.
COLOR = {"single_direct": "#f4b183", "single_cot": "#ed7d31", "single_pot": "#c55a11", "single_sc5": "#a0522d",
         "single_selfrefine": "#7f3f0f", "team_full": "#1f4e9e", "team_no_auditor": "#9dc3e6",
         "team_r1": "#6fa8dc", "team_r3": "#0b2e66", "team_no_extractor": "#5b9bd5", "team_no_code": "#8faadc",
         "team_strong_auditor": "#2e75b6"}
MARKER = {"team_full": "o", "team_no_auditor": "v", "team_r1": "^", "team_r3": "^", "team_no_extractor": "D",
          "team_no_code": "P", "team_strong_auditor": "*"}
SEED, BOOT = 448, 1000
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------------ loading
def load_gold(prefix: str) -> dict:
    """id -> (gold, num_steps). Tries data.load_split, falls back to reading the JSON directly."""
    split = "dev" if prefix.startswith("dev") else "test"
    try:
        from finqa_agents.data import load_split
        return {e.id: (e.gold, e.num_steps) for e in load_split(split)}
    except Exception:
        import re
        raw = json.loads((ROOT / "data" / f"{split}.json").read_text())
        return {e["id"]: (e["qa"]["exe_ans"], len(re.findall(r"\w+\(", e["qa"].get("program", "")))) for e in raw}


def load_results(prefix: str) -> dict[str, list[dict]]:
    out = {}
    for path in sorted(RESULTS.glob(f"{prefix}_*.jsonl")):
        system = path.stem[len(prefix) + 1:]
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if rows:
            out[system] = rows
    return out


def answer_after_round(row: dict, k: int):
    ra = row.get("round_answers") or [row.get("answer")]
    return ra[min(k, len(ra) - 1)]


def cost_through_round(row: dict, k: int) -> dict:
    """Calls/tokens/seconds the team would have spent with max_rounds=k (from trace running totals)."""
    steps = [s for s in row.get("trace") or [] if s.get("round", 0) <= k]
    if steps and "cum_calls" in steps[-1]:
        last = steps[-1]
        return {"llm_calls": last["cum_calls"], "input_tokens": last["cum_input_tokens"],
                "output_tokens": last["cum_output_tokens"], "latency_s": last.get("cum_latency_s", np.nan)}
    calls = sum(1 for s in steps if s.get("agent") not in ("sandbox", "error"))
    return {"llm_calls": calls, "input_tokens": np.nan, "output_tokens": np.nan, "latency_s": np.nan}


def derive_rounds(results: dict, gold: dict):
    """Add team_no_auditor (round 0) and team_r1 (after round 1) from team_full, unless they were run."""
    if "team_full" not in results:
        return
    for name, k in [("team_no_auditor", 0), ("team_r1", 1)]:
        if name in results:
            continue
        rows = []
        for r in results["team_full"]:
            a = answer_after_round(r, k)
            g = gold.get(r["example_id"], (None, 0))[0]
            rows.append({"example_id": r["example_id"], "system": name, "answer": a, "correct": is_correct(a, g),
                         "round_answers": (r.get("round_answers") or [a])[:k + 1], "error": r.get("error"),
                         **cost_through_round(r, k), "derived": True})
        results[name] = rows


def rescore(results: dict, gold: dict):
    for rows in results.values():
        for r in rows:
            if r["example_id"] in gold:
                r["correct"] = is_correct(r.get("answer"), gold[r["example_id"]][0])


# ------------------------------------------------------------------ statistics
def bootstrap_ci(correct: np.ndarray, rng) -> tuple[float, float]:
    if len(correct) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(correct), size=(BOOT, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    """Exact McNemar on shared ids. a, b: id -> correct. Returns (a only right, b only right, p)."""
    ids = set(a) & set(b)
    n01 = sum(1 for i in ids if a[i] and not b[i])
    n10 = sum(1 for i in ids if b[i] and not a[i])
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def mean(rows, key):
    vals = [r.get(key) for r in rows if r.get(key) is not None and not (isinstance(r.get(key), float) and np.isnan(r[key]))]
    return float(np.mean(vals)) if vals else np.nan


def summarize(results: dict) -> dict[str, dict]:
    rng = np.random.default_rng(SEED)
    team = {r["example_id"]: r["correct"] for r in results.get("team_full", [])}
    out = {}
    for s in [s for s in ORDER if s in results] + sorted(set(results) - set(ORDER)):
        rows = results[s]
        c = np.array([bool(r["correct"]) for r in rows], dtype=float)
        lo, hi = bootstrap_ci(c, rng)
        tok = mean(rows, "input_tokens") + mean(rows, "output_tokens")
        row = {"system": s, "n": len(rows), "accuracy": c.mean() if len(c) else np.nan, "ci_low": lo, "ci_high": hi,
               "calls": mean(rows, "llm_calls"), "tokens": tok, "seconds": mean(rows, "latency_s"),
               "errors": sum(1 for r in rows if r.get("error")), "derived": any(r.get("derived") for r in rows)}
        if team and s != "team_full":
            mine = {r["example_id"]: r["correct"] for r in rows}
            row["team_only"], row["other_only"], row["p_vs_team"] = mcnemar(team, mine)
        else:
            row["team_only"] = row["other_only"] = row["p_vs_team"] = np.nan
        out[s] = row
    return out


# ------------------------------------------------------------------ table writers
def f(x, kind="num"):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if kind == "pct":
        return f"{100 * x:.1f}%"
    if kind == "p":
        return "<0.001" if x < 0.001 else f"{x:.3f}"
    if kind == "int":
        return f"{x:,.0f}"
    return f"{x:.1f}"


def write_table(name: str, header: list[str], rows: list[list], note: str = ""):
    TABLES.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text("\n".join(md) + ("\n\n" + note if note else "") + "\n")
    with open(TABLES / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return TABLES / f"{name}.md"


def table1(summ: dict):
    rows = []
    for s, r in summ.items():
        name = LABEL.get(s, s) + (" *" if r["derived"] else "")
        rows.append([name, r["n"], f"{f(r['accuracy'], 'pct')} [{f(r['ci_low'], 'pct')}, {f(r['ci_high'], 'pct')}]",
                     f(r["calls"]), f(r["tokens"], "int"), f(r["seconds"]), r["errors"],
                     "—" if s == "team_full" else f(r["p_vs_team"], "p")])
    note = ("Accuracy with 95% bootstrap CI (1,000 resamples). p: exact McNemar test vs Team (full) on the same "
            "questions. * derived from Team (full)'s answer after that round, not run separately.")
    return write_table("table1_main_results", ["System", "n", "Accuracy [95% CI]", "Calls/q", "Tokens/q", "Seconds/q",
                                               "Errors", "p vs team"], rows, note)


def table2(summ: dict):
    if "team_full" not in summ:
        return None
    base = summ["team_full"]["accuracy"]
    rows = [[LABEL.get(s, s), f(summ[s]["accuracy"], "pct"), f"{100 * (summ[s]['accuracy'] - base):+.1f} pts",
             f(summ[s]["calls"]), f(summ[s]["tokens"], "int"), f(summ[s]["p_vs_team"], "p")]
            for s in ABLATIONS if s in summ]
    rows.insert(0, ["Team (full)", f(base, "pct"), "—", f(summ["team_full"]["calls"]),
                    f(summ["team_full"]["tokens"], "int"), "—"])
    return write_table("table2_ablations", ["System", "Accuracy", "Δ vs team", "Calls/q", "Tokens/q", "p vs team"], rows,
                       "Δ: accuracy difference from Team (full), in percentage points.")


def auditor_effect(rows: list[dict], gold: dict) -> dict:
    fixed = broke = same = revise = 0
    for r in rows:
        g = gold.get(r["example_id"], (None,))[0]
        ra = r.get("round_answers") or [r.get("answer")]
        first, last = is_correct(ra[0], g), is_correct(r.get("answer"), g)
        fixed += (not first) and last
        broke += first and not last
        same += first == last
        revise += any(s.get("agent") == "auditor" and str((s.get("output") or {}).get("verdict", "")).upper() == "REVISE"
                      for s in r.get("trace") or [])
    n = len(rows) or 1
    return {"n": len(rows), "fixed": fixed, "broke": broke, "no_effect": same, "revise_rate": revise / n}


def table3(results: dict, gold: dict):
    rows, eff = [], {}
    for s in ["team_full", "team_strong_auditor", "team_r3"]:
        if s in results:
            e = eff[s] = auditor_effect(results[s], gold)
            rows.append([LABEL[s], e["n"], e["fixed"], e["broke"], e["no_effect"], f"{e['fixed'] - e['broke']:+d}",
                         f(e["revise_rate"], "pct")])
    if not rows:
        return None, eff
    return write_table("table3_auditor", ["System", "n", "Fixed (wrong→right)", "Broke (right→wrong)", "No effect",
                                          "Net", "REVISE rate"], rows,
                       "Compares the answer before the first audit (round 0) with the final answer. "
                       "REVISE rate: share of questions where the Auditor asked for at least one revision."), eff


# ------------------------------------------------------------------ figures
def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name)
    plt.close(fig)
    return FIGS / name


def fig2(summ):
    systems = [s for s in MAIN if s in summ]
    if not systems:
        return None
    acc = np.array([summ[s]["accuracy"] for s in systems]) * 100
    err = np.array([[summ[s]["accuracy"] - summ[s]["ci_low"], summ[s]["ci_high"] - summ[s]["accuracy"]]
                    for s in systems]).T * 100
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(len(systems)), acc, yerr=err, capsize=4, color=[COLOR.get(s, "grey") for s in systems])
    for i, a in enumerate(acc):
        ax.text(i, 2, f"{a:.0f}%", ha="center", va="bottom", fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(range(len(systems)), [LABEL[s] for s in systems], rotation=20, ha="right")
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(0, 100)
    return save(fig, "fig2_accuracy.png")


def fig3(summ):
    systems = [s for s in ORDER if s in summ]
    if not systems:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, key, xl in [(axes[0], "tokens", "Tokens per question (input + output)"),
                        (axes[1], "seconds", "Seconds per question")]:
        for s in systems:
            x, y = summ[s][key], summ[s]["accuracy"] * 100
            if not np.isnan(x):
                ax.scatter(x, y, s=130 if s == "team_strong_auditor" else 70, color=COLOR.get(s, "grey"), marker=MARKER.get(s, "s"),
                           zorder=3, label=LABEL.get(s, s), edgecolor="white", linewidth=0.8)
        ax.margins(x=0.08, y=0.08)
        ax.set_xlabel(xl)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Execution accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    return save(fig, "fig3_cost_vs_accuracy.png")


def fig4(results, gold):
    systems = [s for s in MAIN if s in results]
    if not systems:
        return None, {}
    buckets = ["1", "2", "3+"]
    data = {}
    for s in systems:
        by = {b: [] for b in buckets}
        for r in results[s]:
            steps = gold.get(r["example_id"], (None, 0))[1]
            if steps >= 1:
                by[buckets[min(steps, 3) - 1]].append(bool(r["correct"]))
        data[s] = {b: (np.mean(v) * 100 if v else np.nan, len(v)) for b, v in by.items()}
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(systems)
    for i, s in enumerate(systems):
        ax.bar(np.arange(3) + (i - (len(systems) - 1) / 2) * w, [data[s][b][0] for b in buckets], w,
               color=COLOR.get(s, "grey"), label=LABEL[s])
    ns = [data[systems[0]][b][1] for b in buckets]
    ax.set_xticks(range(3), [f"{b} step{'s' if b != '1' else ''}\n(n={n})" for b, n in zip(buckets, ns)])
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return save(fig, "fig4_accuracy_by_steps.png"), data


def rounds_curve(results, gold):
    if "team_full" not in results:
        return []
    rows = results["team_full"]
    pts = []
    for k in [0, 1, 2]:
        acc = np.mean([is_correct(answer_after_round(r, k), gold.get(r["example_id"], (None,))[0]) for r in rows])
        cost = [cost_through_round(r, k) for r in rows]
        tok = np.nanmean([c["input_tokens"] + c["output_tokens"] for c in cost])
        pts.append((k, acc * 100, tok, np.mean([c["llm_calls"] for c in cost])))
    if "team_r3" in results:
        r3 = results["team_r3"]
        pts.append((3, np.mean([bool(r["correct"]) for r in r3]) * 100, mean(r3, "input_tokens") + mean(r3, "output_tokens"),
                    mean(r3, "llm_calls")))
    return pts


def fig5(pts):
    if not pts:
        return None
    ks, acc, tok, calls = zip(*pts)
    use_calls = any(np.isnan(t) for t in tok)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, acc, "o-", color=COLOR["team_full"], label="Accuracy")
    ax.set_xlabel("Maximum Auditor rounds")
    ax.set_ylabel("Execution accuracy (%)", color=COLOR["team_full"])
    ax.set_xticks(ks)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(ks, calls if use_calls else tok, "s--", color="#c55a11", label="Cost")
    ax2.set_ylabel("LLM calls per question" if use_calls else "Tokens per question", color="#c55a11")
    return save(fig, "fig5_rounds.png")


# ------------------------------------------------------------------ main
def headline(summ, eff, pts, by_steps):
    b = []
    if "team_full" in summ:
        t = summ["team_full"]
        b.append(f"- **Team (full)** reaches **{f(t['accuracy'], 'pct')}** accuracy "
                 f"(95% CI {f(t['ci_low'], 'pct')}–{f(t['ci_high'], 'pct')}, n={t['n']}), using "
                 f"{f(t['calls'])} LLM calls and {f(t['tokens'], 'int')} tokens per question.")
        base = [s for s in BASELINES if s in summ]
        if base:
            best = max(base, key=lambda s: summ[s]["accuracy"])
            bb = summ[best]
            b.append(f"- Best single agent: **{LABEL[best]}** at {f(bb['accuracy'], 'pct')}; the team is "
                     f"{100 * (t['accuracy'] - bb['accuracy']):+.1f} points vs it (McNemar p = {f(bb['p_vs_team'], 'p')}).")
        for s in ["team_no_extractor", "team_no_code", "team_strong_auditor"]:
            if s in summ:
                b.append(f"- {LABEL[s]}: {f(summ[s]['accuracy'], 'pct')} "
                         f"({100 * (summ[s]['accuracy'] - t['accuracy']):+.1f} points vs full team).")
    if pts:
        b.append("- Accuracy by Auditor rounds: " + ", ".join(f"{k} → {a:.1f}%" for k, a, *_ in pts) + ".")
    if "team_full" in eff:
        e = eff["team_full"]
        b.append(f"- The Auditor asked for a revision on {f(e['revise_rate'], 'pct')} of questions; it **fixed "
                 f"{e['fixed']}** wrong answers and **broke {e['broke']}** correct ones (net {e['fixed'] - e['broke']:+d}).")
    if "team_full" in by_steps:
        d = by_steps["team_full"]
        b.append("- Team (full) by reasoning steps: " + ", ".join(f"{k} steps {f(v[0] / 100, 'pct')} (n={v[1]})"
                                                                for k, v in d.items()) + ".")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "headline.md").write_text("\n".join(b) + "\n")
    return TABLES / "headline.md"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="test", help="results/<prefix>_<system>.jsonl, e.g. test, dev or fake")
    a = ap.parse_args(argv)
    results = load_results(a.prefix)
    if not results:
        raise SystemExit(f"no results/{a.prefix}_*.jsonl files found")
    gold = load_gold(a.prefix)
    rescore(results, gold)
    derive_rounds(results, gold)
    unknown = set(results) - set(SYSTEMS)
    if unknown:
        print(f"note: not in registry, included anyway: {sorted(unknown)}")
    summ = summarize(results)
    written = [table1(summ), table2(summ)]
    t3, eff = table3(results, gold)
    written.append(t3)
    pts = rounds_curve(results, gold)
    f4, by_steps = fig4(results, gold)
    written += [fig2(summ), fig3(summ), f4, fig5(pts), headline(summ, eff, pts, by_steps)]
    print("systems:", ", ".join(f"{s}{'*' if summ[s]['derived'] else ''}" for s in summ))
    for p in written:
        if p:
            print("wrote", p.relative_to(ROOT))
    print("\n" + (TABLES / "headline.md").read_text())


if __name__ == "__main__":
    main()
