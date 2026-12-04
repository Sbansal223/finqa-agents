"""FinTeam demo (Streamlit). Run from the repo root:

    streamlit run app/demo.py

Replay mode reads stored traces from results/<split>_<system>.jsonl and needs no model.
Live mode calls get_system(name)(ex) and needs Ollama running (about a minute per team question).
"""
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

from finqa_agents.registry import SYSTEMS, get_system
from finqa_agents.schemas import Example, Prediction, format_document  # noqa: F401  (format_document: same view the models get)
from finqa_agents.scoring import is_correct

# FINQA_DEMO_ROOT lets the tests point the demo at a temporary folder.
ROOT = Path(os.getenv("FINQA_DEMO_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
TABLES_DIR = ROOT / "report" / "tables"

SAMPLE_N = {"test": 100, "dev": 30}
# "practice" shows fake results (scripts/make_fake_results.py) on the real test questions, for rehearsing the demo.
RESULT_PREFIX = {"practice": "fake"}
DATA_SPLIT = {"practice": "test"}  # §3: 100 test questions, 30 dev questions, seed 448
SEED = 448
ICONS = {"extractor": "📊", "calculator": "🧮", "auditor": "🔍", "sandbox": "⚙️", "single": "🤖"}
NAMES = {"extractor": "Data Extractor", "calculator": "Quant", "auditor": "Auditor",
         "sandbox": "Python sandbox", "single": "Single agent"}


# ------------------------------------------------------------------ data helpers (no Streamlit)
def load_split_raw(split: str, data_dir: Path = DATA_DIR) -> list[Example]:
    """Read data/<split>.json with the field mapping in PROJECT_PLAN §7.2."""
    with open(data_dir / f"{split}.json") as f:
        raw = json.load(f)
    out = []
    for e in raw:
        qa = e["qa"]
        program = qa.get("program", "")
        out.append(Example(id=e["id"], question=qa["question"], pre_text=e["pre_text"],
                           table=e["table"], post_text=e["post_text"], gold=qa["exe_ans"],
                           gold_program=program, num_steps=len(re.findall(r"\w+\(", program))))
    return out


def sample_examples(examples: list[Example], n: int, seed: int = SEED) -> list[Example]:
    """Use Alvin's data.sample when it exists; otherwise the same rule from §5.1."""
    try:
        from finqa_agents.data import sample
        return sample(examples, min(n, len(examples)), seed)
    except ImportError:
        ordered = sorted(examples, key=lambda e: e.id)
        return random.Random(seed).sample(ordered, min(n, len(ordered)))


def load_results(split: str, system: str, results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    """id -> Prediction dict from results/<split>_<system>.jsonl (bad lines are skipped)."""
    path = results_dir / f"{split}_{system}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            out[row["example_id"]] = row
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return out


def auditor_outcome(pred: dict, gold) -> str | None:
    """'fixed' (wrong→right), 'broke' (right→wrong), 'no effect', or None if not scorable."""
    ra = pred.get("round_answers") or []
    if gold is None or len(ra) < 1:
        return None
    first, last = is_correct(ra[0], gold), is_correct(pred.get("answer"), gold)
    if not first and last:
        return "fixed"
    if first and not last:
        return "broke"
    return "no effect"


def parse_table(text: str) -> list[list[str]]:
    """Pipe-separated rows -> table rows, for the Custom question tab."""
    return [[c.strip() for c in line.split("|")] for line in text.splitlines() if line.strip()]


def make_custom_example(question: str, table_text: str, before: str = "", after: str = "") -> Example:
    return Example(id="custom", question=question.strip(),
                   pre_text=[l for l in before.splitlines() if l.strip()],
                   table=parse_table(table_text),
                   post_text=[l for l in after.splitlines() if l.strip()],
                   gold=None, gold_program="", num_steps=0)


def ollama_problem() -> str | None:
    """None if the live model is reachable, else a message saying what to do."""
    from finqa_agents import llm
    if llm.PROVIDER != "ollama":
        return None
    try:
        urllib.request.urlopen(f"{llm.OLLAMA_URL}/api/tags", timeout=2).read()
        return None
    except Exception:
        return (f"Can't reach Ollama at {llm.OLLAMA_URL}. Open the Ollama app (llama icon in the menu bar) "
                "and try again, or use Replay mode.")


def run_live(system: str, ex: Example) -> dict:
    """Run one system on one example; never raises (an error comes back in the dict)."""
    t0 = time.perf_counter()
    try:
        return get_system(system)(ex).to_dict()
    except ImportError as e:
        err = f"{system} isn't available yet ({e}). Its module hasn't been merged into this branch."
    except Exception as e:  # the system itself should never raise, but the demo must not crash
        err = f"{type(e).__name__}: {e}"
    return Prediction(example_id=ex.id, system=system, answer=None, error=err,
                      latency_s=time.perf_counter() - t0).to_dict()


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner=False)
def _cached_split(split: str, mtime: float) -> list[Example]:
    return load_split_raw(split)


def get_split(split: str) -> list[Example] | None:
    path = DATA_DIR / f"{split}.json"
    return _cached_split(split, path.stat().st_mtime) if path.exists() else None


@st.cache_data(show_spinner=False)
def _cached_results(split: str, system: str, mtime: float) -> dict[str, dict]:
    return load_results(split, system)


def get_results(split: str, system: str) -> dict[str, dict]:
    path = RESULTS_DIR / f"{split}_{system}.jsonl"
    return _cached_results(split, system, path.stat().st_mtime) if path.exists() else {}


# ------------------------------------------------------------------ rendering
def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return "—" if v is None else str(v)


def show_report(ex: Example):
    with st.expander("📄 Earnings report (what the agents see)"):
        if ex.pre_text:
            st.markdown("**Text before the table**")
            st.write("\n\n".join(ex.pre_text))
        if ex.table:
            st.markdown("**Table**")
            st.table(pd.DataFrame(ex.table).astype(str))
        if ex.post_text:
            st.markdown("**Text after the table**")
            st.write("\n\n".join(ex.post_text))


def show_step(step: dict):
    agent = step.get("agent", "?")
    out = step.get("output") or {}
    with st.chat_message(NAMES.get(agent, agent), avatar=ICONS.get(agent, "💬")):
        st.markdown(f"**{NAMES.get(agent, agent)}** · round {step.get('round', 0)}")
        if not isinstance(out, dict):
            st.write(out)
        elif agent == "auditor":
            issues = out.get("issues") or []
            if str(out.get("verdict", "")).upper() == "APPROVE":
                st.success("APPROVE")
            else:
                target = out.get("target")
                st.error(f"REVISE → {NAMES.get(target, target or 'no target')}"
                         + "".join(f"\n- {i}" for i in issues))
        elif agent == "extractor":
            facts = out.get("facts") or []
            if facts:
                st.dataframe(pd.DataFrame(facts).astype(str), hide_index=True, width="stretch")
            if out.get("formula_hint"):
                st.markdown(f"*Formula hint:* {out['formula_hint']}")
            if out.get("answer_type"):
                st.caption(f"Answer type: {out['answer_type']}")
        elif agent == "sandbox":
            if out.get("error"):
                st.warning(f"Error: {out['error']}")
            else:
                st.markdown(f"Result: **{fmt(out.get('answer'))}**")
        else:  # calculator, single, or anything new
            if out.get("reasoning"):
                st.write(out["reasoning"])
            if out.get("code"):
                st.code(out["code"], language="python")
            if "verdict" in out:
                st.markdown(f"Self-check verdict: **{out['verdict']}**")
            if "answer" in out:
                st.markdown(f"Answer: **{fmt(out['answer'])}**")
            shown = {"reasoning", "code", "verdict", "answer"}
            if not shown & set(out):
                st.json(out)
        if step.get("raw"):
            with st.expander("Raw model text"):
                st.text(step["raw"])


def show_prediction(pred: dict, gold):
    trace = pred.get("trace") or []
    if trace:
        st.subheader("Conversation")
        for step in trace:
            show_step(step)
    else:
        st.info("This prediction has no trace.")
    if pred.get("error"):
        st.warning(f"Error recorded for this question: {pred['error']}")

    st.subheader("Final answer")
    c1, c2 = st.columns(2)
    if gold is None:
        c1.metric("Answer", fmt(pred.get("answer")))
        c2.metric("Gold", "none (custom question)")
    else:
        ok = is_correct(pred.get("answer"), gold)
        c1.metric("Answer", f"{fmt(pred.get('answer'))} {'✅' if ok else '❌'}")
        c2.metric("Gold", fmt(gold))
    ra = pred.get("round_answers") or []
    if len(ra) > 1:
        marks = [f"{fmt(a)}{'' if gold is None else (' ✅' if is_correct(a, gold) else ' ❌')}" for a in ra]
        outcome = auditor_outcome(pred, gold)
        st.markdown("Answer after each round: " + " → ".join(marks)
                    + (f"  ·  Auditor effect: **{outcome}**" if outcome else ""))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LLM calls", pred.get("llm_calls", 0))
    m2.metric("Input tokens", f"{pred.get('input_tokens', 0):,}")
    m3.metric("Output tokens", f"{pred.get('output_tokens', 0):,}")
    m4.metric("Time", f"{pred.get('latency_s', 0.0):.1f} s")


def comparison_rows(split: str, ex: Example) -> list[dict]:
    """How every system with stored results answered this question."""
    rows = []
    for s in SYSTEMS:
        p = get_results(split, s).get(ex.id)
        if p is not None:
            rows.append({"System": s, "Answer": fmt(p.get("answer")),
                         "Correct": "✅" if is_correct(p.get("answer"), ex.gold) else "❌",
                         "LLM calls": p.get("llm_calls", 0), "Seconds": round(p.get("latency_s", 0.0), 1)})
    return rows


def show_comparison(split: str, ex: Example):
    rows = comparison_rows(split, ex)
    if len(rows) > 1:
        st.subheader("Every system on this question")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ------------------------------------------------------------------ tabs
def example_tab(split: str, system: str, mode: str):
    prefix = RESULT_PREFIX.get(split, split)      # practice -> results/fake_*.jsonl
    data_split = DATA_SPLIT.get(split, split)     # practice -> the test questions
    examples = get_split(data_split)
    if examples is None:
        st.error(f"data/{data_split}.json is missing. Run `python scripts/download_data.py` first.")
        return
    by_id = {e.id: e for e in examples}
    results = get_results(prefix, system)
    ids = [e.id for e in sample_examples(examples, SAMPLE_N[data_split])]
    ids += [i for i in results if i not in set(ids) and i in by_id]  # e.g. dev runs with a different --n

    if mode == "Replay":
        if not results:
            st.warning(f"No stored results for **{system}** yet (`results/{prefix}_{system}.jsonl`). "
                       "Run `scripts/run_eval.py`, pick another system, or switch to Live mode.")
        only = st.sidebar.selectbox("Show examples", ["all", "with stored results", "Auditor fixed (wrong→right)",
                                                      "Auditor broke (right→wrong)", "team got it right",
                                                      "team got it wrong",
                                                      "this system right, a single agent wrong"])
        singles = [get_results(prefix, s) for s in SYSTEMS if s.startswith("single_") and s != system]
        if only != "all":
            def keep(i):
                p = results.get(i)
                if p is None:
                    return False
                g = by_id[i].gold
                return {"with stored results": True,
                        "Auditor fixed (wrong→right)": auditor_outcome(p, g) == "fixed",
                        "Auditor broke (right→wrong)": auditor_outcome(p, g) == "broke",
                        "team got it right": is_correct(p.get("answer"), g),
                        "team got it wrong": not is_correct(p.get("answer"), g),
                        "this system right, a single agent wrong":
                            is_correct(p.get("answer"), g) and any(
                                i in other and not is_correct(other[i].get("answer"), g) for other in singles)}[only]
            ids = [i for i in ids if keep(i)]
            if not ids:
                st.info("No examples match that filter.")
                return

    if st.sidebar.button("🎲 Random example"):
        st.session_state["example_id"] = random.choice(ids)
    if st.session_state.get("example_id") not in ids:
        st.session_state["example_id"] = ids[0]

    def label(i):
        p = results.get(i)
        if p is None:
            return i
        return f"{'✅' if is_correct(p.get('answer'), by_id[i].gold) else '❌'} {i}"

    ex_id = st.sidebar.selectbox(f"Example ({len(ids)})", ids, format_func=label, key="example_id")
    ex = by_id[ex_id]

    st.markdown(f"### {ex.question}")
    st.caption(f"{ex.id} · {ex.num_steps}-step question · gold program: `{ex.gold_program}`")
    show_report(ex)

    if mode == "Replay":
        if ex_id in results:
            show_prediction(results[ex_id], ex.gold)
            show_comparison(prefix, ex)
        else:
            st.info(f"No stored result for this example in `results/{prefix}_{system}.jsonl`.")
        return

    key = f"live::{system}::{ex_id}"
    if st.button(f"▶ Run {system} live", type="primary"):
        problem = ollama_problem()
        if problem:
            st.error(problem)
        else:
            with st.spinner(f"Running {system} on the local model (a team question takes about a minute)…"):
                st.session_state[key] = run_live(system, ex)
    if key in st.session_state:
        show_prediction(st.session_state[key], ex.gold)


def custom_tab(system: str):
    st.markdown("Ask your own question about a small table. This always runs **live** on the local model.")
    question = st.text_input("Question", "What was the percentage change in revenue from 2022 to 2023?")
    table_text = st.text_area("Table (one row per line, cells separated by |)",
                              "item | 2023 | 2022\nrevenue | $ 1,250 | $ 1,100\nnet income | 210 | 180", height=140)
    with st.expander("Optional text before / after the table"):
        before = st.text_area("Text before the table", "")
        after = st.text_area("Text after the table", "")
    ex = make_custom_example(question, table_text, before, after)
    if ex.table:
        st.table(pd.DataFrame(ex.table).astype(str))
    if st.button(f"▶ Run {system} on this question", type="primary", disabled=not ex.question):
        problem = ollama_problem()
        if problem:
            st.error(problem)
        else:
            with st.spinner(f"Running {system} on the local model…"):
                st.session_state["custom_pred"] = run_live(system, ex)
    if "custom_pred" in st.session_state:
        show_prediction(st.session_state["custom_pred"], None)


def results_tab():
    summary = RESULTS_DIR / "summary.csv"
    if summary.exists():
        st.subheader("Summary")
        st.dataframe(pd.read_csv(summary), hide_index=True, width="stretch")
    else:
        st.info("`results/summary.csv` doesn't exist yet; `scripts/run_eval.py` writes it.")
    headline = TABLES_DIR / "headline.md"
    if headline.exists():
        st.subheader("Headline numbers")
        st.markdown(headline.read_text())
    figs = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if figs:
        st.subheader("Figures")
        for p in figs:
            st.image(str(p), caption=p.name, width="stretch")
    else:
        st.info("No figures yet; `scripts/analyze.py` writes them to `report/figures/`.")


def main():
    st.set_page_config(page_title="FinTeam demo", page_icon="📊", layout="wide")
    st.title("FinTeam: a multi-agent financial analyst")
    st.caption("📊 Data Extractor finds the numbers → 🧮 Quant writes Python → ⚙️ sandbox runs it → "
               "🔍 Auditor approves or sends it back.")

    st.sidebar.header("Settings")
    names = list(SYSTEMS)
    system = st.sidebar.selectbox("System", names, index=names.index("team_full"))
    mode = st.sidebar.radio("Mode", ["Replay", "Live"], horizontal=True,
                            help="Replay shows stored runs and needs no model. Live calls the local model.")
    split = st.sidebar.radio("Results", ["test", "dev", "practice"], horizontal=True,
                             help="test: the final results. dev: development runs. practice: FAKE results "
                                  "for rehearsing the demo (make them with scripts/make_fake_results.py).")
    if split == "practice":
        st.warning("Practice mode: these answers and conversations are FAKE, for rehearsing only.")

    t_example, t_custom, t_results = st.tabs(["Example", "Custom question", "Results"])
    with t_example:
        example_tab(split, system, mode)
    with t_custom:
        custom_tab(system)
    with t_results:
        results_tab()


if __name__ == "__main__":
    main()
