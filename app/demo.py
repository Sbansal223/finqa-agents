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


# ------------------------------------------------------------------ display helpers
SYS_LABEL = {"single_direct": "Single agent: direct answer", "single_cot": "Single agent: step by step",
             "single_pot": "Single agent: writes Python", "single_sc5": "Single agent: 5 votes",
             "single_selfrefine": "Single agent: checks itself", "team_full": "FinTeam (full team)",
             "team_no_auditor": "FinTeam without Auditor", "team_r1": "FinTeam, 1 review round",
             "team_r3": "FinTeam, 3 review rounds", "team_no_extractor": "FinTeam without Extractor",
             "team_no_code": "FinTeam without code", "team_strong_auditor": "FinTeam with 14B Auditor"}
# label -> (results file prefix, data split)
RESULT_SETS = {"Final results": ("test", "test"), "Development runs": ("dev", "dev"),
               "Sample runs (not real results)": ("fake", "test")}
FILTERS = ["All questions", "Auditor fixed a mistake", "Team right, a single agent wrong", "Team right", "Team wrong",
           "Auditor broke a right answer"]
FIG_CAPTIONS = {"fig1": "Architecture", "fig2": "Accuracy by system", "fig3": "Accuracy vs cost",
                "fig4": "Accuracy by number of steps", "fig5": "Accuracy and cost by review rounds"}


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return "—" if v is None else str(v)


def available_sets() -> list[str]:
    return [label for label, (prefix, _) in RESULT_SETS.items() if any(RESULTS_DIR.glob(f"{prefix}_*.jsonl"))]


@st.cache_data(ttl=15, show_spinner=False)
def model_problem() -> str | None:
    return ollama_problem()


def show_report(ex: Example):
    with st.expander("📄 Earnings report the agents read"):
        if ex.pre_text:
            st.write(" ".join(ex.pre_text))
        if ex.table:
            st.table(pd.DataFrame(ex.table).astype(str))
        if ex.post_text:
            st.write(" ".join(ex.post_text))


def show_step(step: dict, show_raw: bool):
    agent = step.get("agent", "?")
    out = step.get("output") or {}
    name = NAMES.get(agent, agent.title())
    with st.chat_message(name, avatar=ICONS.get(agent, "💬")):
        round_txt = f" · review round {step['round']}" if step.get("round") else ""
        st.markdown(f"**{name}**{round_txt}")
        if not isinstance(out, dict):
            st.write(out)
        elif agent == "auditor":
            if str(out.get("verdict", "")).upper() == "APPROVE":
                st.success("Approved")
            else:
                target = NAMES.get(out.get("target"), "the team")
                st.error(f"Sent back to the {target}:" + "".join(f"\n- {i}" for i in out.get("issues") or []))
        elif agent == "extractor":
            facts = [f for f in out.get("facts") or [] if isinstance(f, dict)]
            if facts:
                df = pd.DataFrame(facts).rename(columns=str.capitalize)
                st.dataframe(df.astype(str), hide_index=True, width="stretch")
            else:
                st.write("No numbers found.")
            if out.get("formula_hint"):
                st.caption(f"Plan: {out['formula_hint']}")
        elif agent == "sandbox":
            if out.get("error"):
                st.warning(f"The code failed: {str(out['error']).strip().splitlines()[-1]}")
            else:
                st.markdown(f"Result: **{fmt(out.get('answer'))}**")
        elif agent == "error":
            st.warning(out.get("error", "error"))
        else:  # calculator, single agent
            if out.get("reasoning"):
                st.write(out["reasoning"])
            if out.get("code"):
                st.code(out["code"], language="python")
            if "verdict" in out:
                st.markdown(f"Self-check: **{out['verdict']}**")
            if "answer" in out and not out.get("code"):
                st.markdown(f"Answer: **{fmt(out['answer'])}**")
        if show_raw and step.get("raw"):
            st.caption("Raw model reply")
            st.text(step["raw"])


def show_prediction(pred: dict, gold, show_raw: bool = False):
    ans = pred.get("answer")
    ra = pred.get("round_answers") or []
    c1, c2, c3, c4 = st.columns(4)
    if gold is None:
        c1.metric("Answer", fmt(ans))
        c2.metric("Correct answer", "—")
    else:
        c1.metric("Answer", f"{fmt(ans)} {'✅' if is_correct(ans, gold) else '❌'}")
        c2.metric("Correct answer", fmt(gold))
    c3.metric("Model calls", pred.get("llm_calls", 0))
    c4.metric("Time", f"{pred.get('latency_s', 0.0):.0f} s")
    if len(ra) > 1:
        marks = [f"{fmt(a)}{'' if gold is None else (' ✅' if is_correct(a, gold) else ' ❌')}" for a in ra]
        note = {"fixed": "The Auditor caught a mistake and the team fixed it.",
                "broke": "The review changed a right answer into a wrong one."}.get(auditor_outcome(pred, gold), "")
        st.info("Answer after each review round: " + " → ".join(marks) + (f"  \n{note}" if note else ""))
    if pred.get("error"):
        st.warning(f"Something went wrong on this question: {pred['error']}")
    trace = pred.get("trace") or []
    if trace:
        st.markdown("#### How the agents got there")
        for step in trace:
            show_step(step, show_raw)


def comparison_rows(prefix: str, ex: Example) -> list[dict]:
    """How every system with stored results answered this question."""
    rows = []
    for s in SYSTEMS:
        p = get_results(prefix, s).get(ex.id)
        if p is not None:
            rows.append({"System": SYS_LABEL.get(s, s), "Answer": fmt(p.get("answer")),
                         "Correct": "✅" if is_correct(p.get("answer"), ex.gold) else "❌",
                         "Model calls": p.get("llm_calls", 0), "Seconds": round(p.get("latency_s", 0.0))})
    return rows


def show_comparison(prefix: str, ex: Example):
    rows = comparison_rows(prefix, ex)
    if len(rows) > 1:
        with st.expander(f"How all {len(rows)} systems did on this question", expanded=True):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def run_button(label: str, system: str, ex: Example, key: str, gold, show_raw: bool):
    problem = model_problem()
    if problem:
        st.caption("Live runs need the local model (Ollama), which isn't running on this computer.")
        return
    if st.button(label, type="primary", key=f"btn::{key}"):
        with st.spinner("The agents are working… (about a minute on the local model)"):
            st.session_state[key] = run_live(system, ex)
    if key in st.session_state:
        show_prediction(st.session_state[key], gold, show_raw)


# ------------------------------------------------------------------ pages
def questions_page(system: str, set_label: str | None, filt: str, live: bool, show_raw: bool, picker):
    prefix, data_split = RESULT_SETS.get(set_label, ("test", "test"))
    examples = get_split(data_split)
    if examples is None:
        st.error("The FinQA questions aren't downloaded yet. Run `python scripts/download_data.py`.")
        return
    by_id = {e.id: e for e in examples}
    results = get_results(prefix, system) if set_label else {}
    ids = [e.id for e in sample_examples(examples, SAMPLE_N.get(data_split, 100))]
    ids += [i for i in results if i not in set(ids) and i in by_id]

    if filt != FILTERS[0] and results:
        singles = [get_results(prefix, s) for s in SYSTEMS if s.startswith("single_") and s != system]

        def keep(i):
            p = results.get(i)
            if p is None:
                return False
            g = by_id[i].gold
            right = is_correct(p.get("answer"), g)
            return {"Auditor fixed a mistake": auditor_outcome(p, g) == "fixed",
                    "Auditor broke a right answer": auditor_outcome(p, g) == "broke",
                    "Team right": right, "Team wrong": not right,
                    "Team right, a single agent wrong": right and any(
                        i in o and not is_correct(o[i].get("answer"), g) for o in singles)}[filt]
        ids = [i for i in ids if keep(i)] or ids
    elif results:
        ids = [i for i in ids if i in results] + [i for i in ids if i not in results]

    with picker:
        if st.button("🎲 Random question", width="stretch"):
            st.session_state["example_id"] = random.choice(ids)
        if st.session_state.get("example_id") not in ids:
            st.session_state["example_id"] = ids[0]

        def label(i):
            p = results.get(i)
            q = by_id[i].question
            q = q[:1].upper() + q[1:]
            mark = "" if p is None else ("✅ " if is_correct(p.get("answer"), by_id[i].gold) else "❌ ")
            return mark + (q if len(q) < 70 else q[:67] + "…")

        ex_id = st.selectbox(f"Question ({len(ids)})", ids, format_func=label, key="example_id")
    ex = by_id[ex_id]

    q = ex.question[:1].upper() + ex.question[1:]
    st.markdown(f"### {q}")
    st.caption(f"{ex.num_steps}-step calculation · company report {ex.id.split('/')[0]} {ex.id.split('/')[1]}")
    show_report(ex)

    if live:
        run_button(f"▶ Run {SYS_LABEL.get(system, system)} on this question", system, ex,
                   f"live::{system}::{ex_id}", ex.gold, show_raw)
        return
    if ex_id in results:
        show_prediction(results[ex_id], ex.gold, show_raw)
        show_comparison(prefix, ex)
    elif not set_label:
        st.info("No saved runs yet. Results appear here once the experiments have run.")
    else:
        st.info(f"{SYS_LABEL.get(system, system)} has no saved run for this question.")


def custom_page(system: str, show_raw: bool):
    st.markdown("Ask your own question about a small table.")
    question = st.text_input("Question", "What was the percentage change in revenue from 2022 to 2023?")
    table_text = st.text_area("Table (one row per line, cells separated by |)",
                              "item | 2023 | 2022\nrevenue | $ 1,250 | $ 1,100\nnet income | 210 | 180", height=120)
    ex = make_custom_example(question, table_text)
    if ex.table:
        st.table(pd.DataFrame(ex.table).astype(str))
    if ex.question:
        run_button(f"▶ Run {SYS_LABEL.get(system, system)}", system, ex, f"custom::{system}", None, show_raw)


def results_page():
    summary = RESULTS_DIR / "summary.csv"
    figs = sorted(FIGURES_DIR.glob("fig*.png")) if FIGURES_DIR.exists() else []
    if not summary.exists() and not figs:
        st.info("Results appear here once the experiments have run.")
        return
    if summary.exists():
        df = pd.read_csv(summary)
        df = df[df["split"] == "test"] if (df["split"] == "test").any() else df
        df = df.assign(system=df["system"].map(lambda s: SYS_LABEL.get(s, s)),
                       accuracy=(df["accuracy"] * 100).round(1))
        df = df.rename(columns={"system": "System", "n": "Questions", "accuracy": "Accuracy (%)",
                                "avg_calls": "Calls per question", "avg_latency_s": "Seconds per question"})
        cols = ["System", "Questions", "Accuracy (%)", "Calls per question", "Seconds per question"]
        st.dataframe(df[cols].sort_values("Accuracy (%)", ascending=False), hide_index=True, width="stretch")
    headline = TABLES_DIR / "headline.md"
    if headline.exists():
        st.markdown(headline.read_text())
    for p in figs:
        st.image(str(p), caption=FIG_CAPTIONS.get(p.stem.split("_")[0], p.stem), width="stretch")


def main():
    st.set_page_config(page_title="FinTeam", page_icon="📊", layout="wide")
    st.title("📊 FinTeam")
    st.caption("Three AI agents answer questions about company earnings reports: the **Data Extractor** finds the "
               "numbers, the **Quant** writes Python to compute the answer, and the **Auditor** checks the work "
               "and sends it back if something is wrong.")

    sets = available_sets()
    with st.sidebar:
        names = list(SYSTEMS)
        system = st.selectbox("System", names, index=names.index("team_full"),
                              format_func=lambda s: SYS_LABEL.get(s, s), key="system")
        picker = st.container()
        with st.expander("Options"):
            set_label = st.radio("Saved runs", sets, key="result_set") if sets else None
            filt = st.selectbox("Show", FILTERS, key="filter")
            live = st.toggle("Run live instead of showing saved runs", key="live")
            show_raw = st.toggle("Show raw model replies", key="raw")
        if set_label == "Sample runs (not real results)":
            st.caption("⚠️ Sample runs are made-up examples, not real results.")

    t_q, t_custom, t_results = st.tabs(["Questions", "Ask your own", "Results"])
    with t_q:
        questions_page(system, set_label, filt, live, show_raw, picker)
    with t_custom:
        custom_page(system, show_raw)
    with t_results:
        results_page()


if __name__ == "__main__":
    main()
