"""Run one system (or all) on a fixed sample and write results/<split>_<system>.jsonl.

    python scripts/run_eval.py --system team_full --split test --n 100 --seed 448 --workers 2

Resumable: ids already in the results file are skipped, and every finished question is
appended and flushed immediately. Also updates results/summary.csv (one row per split + system).
"""
import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from finqa_agents.data import load_split, sample
from finqa_agents.registry import SYSTEMS, get_system
from finqa_agents.schemas import Prediction
from finqa_agents.scoring import is_correct

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUMMARY_FIELDS = ["split", "system", "n", "accuracy", "errors", "avg_calls", "avg_input_tokens",
                  "avg_output_tokens", "avg_latency_s"]


def read_results(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                rows[r["example_id"]] = r
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return rows


def update_summary(split: str, system: str, rows: list[dict], path: Path):
    n = len(rows)
    row = {"split": split, "system": system, "n": n,
           "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else 0,
           "errors": sum(1 for r in rows if r.get("error")),
           **{f"avg_{k}": round(sum(r.get(src, 0) or 0 for r in rows) / n, 2) if n else 0
              for k, src in [("calls", "llm_calls"), ("input_tokens", "input_tokens"),
                             ("output_tokens", "output_tokens"), ("latency_s", "latency_s")]}}
    existing = []
    if path.exists():
        with open(path) as f:
            existing = [r for r in csv.DictReader(f) if (r["split"], r["system"]) != (split, system)]
    existing.append(row)
    existing.sort(key=lambda r: (r["split"], r["system"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(existing)


def run_system(system: str, split: str, n: int, seed: int, workers: int, results_dir: Path = RESULTS) -> list[dict]:
    results_dir.mkdir(exist_ok=True)
    examples = sample(load_split(split), n, seed)
    path = results_dir / f"{split}_{system}.jsonl"
    done = read_results(path)
    todo = [ex for ex in examples if ex.id not in done]
    print(f"\n== {system} on {split}: {len(examples)} questions, {len(examples) - len(todo)} already done, "
          f"{len(todo)} to run")
    solve = get_system(system)
    lock = threading.Lock()
    t0 = time.perf_counter()

    def one(ex):
        try:
            pred = solve(ex)
        except Exception as e:  # systems should never raise; keep the run going if one does
            pred = Prediction(example_id=ex.id, system=system, answer=None, error=f"{type(e).__name__}: {e}")
        pred.system = system
        pred.correct = is_correct(pred.answer, ex.gold)
        return pred.to_dict()

    if todo:
        with open(path, "a") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(one, ex) for ex in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=system):
                row = fut.result()
                with lock:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    done[row["example_id"]] = row
    elapsed = time.perf_counter() - t0

    ids = {ex.id for ex in examples}
    rows = [done[i] for i in ids if i in done]
    n_rows = len(rows) or 1
    acc = sum(r["correct"] for r in rows) / n_rows
    print(f"accuracy {acc:.1%} ({sum(r['correct'] for r in rows)}/{len(rows)}) · "
          f"errors {sum(1 for r in rows if r.get('error'))}")
    print(f"per question: {sum(r['llm_calls'] for r in rows) / n_rows:.1f} calls, "
          f"{sum(r['input_tokens'] for r in rows) / n_rows:,.0f} input tokens, "
          f"{sum(r['output_tokens'] for r in rows) / n_rows:,.0f} output tokens, "
          f"{sum(r['latency_s'] for r in rows) / n_rows:.1f} s latency")
    if todo:
        print(f"this run: {len(todo)} questions in {elapsed / 60:.1f} min = "
              f"{elapsed / len(todo):.1f} s per question (wall clock, {workers} workers)")
    update_summary(split, system, rows, results_dir / "summary.csv")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, help="a name from registry.SYSTEMS, or 'all'")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=448)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    systems = list(SYSTEMS) if a.system == "all" else [a.system]
    for s in systems:
        if s not in SYSTEMS:
            sys.exit(f"unknown system {s!r}; choose from: {', '.join(SYSTEMS)}")
    for s in systems:
        run_system(s, a.split, a.n, a.seed, a.workers)


if __name__ == "__main__":
    main()
