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
import html

SYS_LABEL = {"single_direct": "Single agent · direct", "single_cot": "Single agent · step by step",
             "single_pot": "Single agent · Python", "single_sc5": "Single agent · 5-vote",
             "single_selfrefine": "Single agent · self-check", "team_full": "FinTeam",
             "team_no_auditor": "FinTeam · no Auditor", "team_r1": "FinTeam · 1 review round",
             "team_r3": "FinTeam · 3 review rounds", "team_no_extractor": "FinTeam · no Extractor",
             "team_no_code": "FinTeam · no code", "team_strong_auditor": "FinTeam · 14B Auditor"}
# label -> (results file prefix, data split)
RESULT_SETS = {"Final results": ("test", "test"), "Development runs": ("dev", "dev"),
               "Sample runs (illustrative)": ("fake", "test")}
FILTERS = ["All questions", "Auditor caught a mistake", "FinTeam right, single agent wrong", "FinTeam right",
           "FinTeam wrong", "Auditor broke a right answer"]
FIG_CAPTIONS = {"fig1": "System architecture", "fig2": "Accuracy by system (95% CI)", "fig3": "Accuracy vs cost",
                "fig4": "Accuracy by number of reasoning steps", "fig5": "Accuracy and cost by review rounds"}
AVATAR = {"extractor": ":material/table_view:", "calculator": ":material/calculate:", "auditor": ":material/fact_check:",
          "sandbox": ":material/terminal:", "single": ":material/smart_toy:", "error": ":material/error:"}
ROLE = {"extractor": "finds the numbers", "calculator": "writes the calculation", "auditor": "reviews the work",
        "sandbox": "runs the code", "single": "answers alone"}

CSS = """
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none !important;}
.block-container {padding-top: 1.6rem; max-width: 1180px;}
.ft-brand {display: flex; align-items: center; gap: .75rem; margin-bottom: .15rem;}
.ft-logo {width: 40px; height: 40px; border-radius: 10px; background: linear-gradient(135deg,#1F4E9E,#3A7BD5);
          color: #fff; font-weight: 700; font-size: 1.05rem; display: flex; align-items: center; justify-content: center;}
.ft-name {font-size: 1.55rem; font-weight: 700; letter-spacing: -.02em; color: #1A1F2B; line-height: 1.1;}
.ft-tag {color: #5B6472; font-size: .92rem;}
.ft-flow {display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; margin: .6rem 0 1.1rem 0;
          color: #5B6472; font-size: .85rem;}
.ft-chip {background: #F4F6FA; border: 1px solid #E3E8F0; border-radius: 999px; padding: .2rem .7rem; color: #1A1F2B;}
.ft-q {font-size: 1.3rem; font-weight: 600; line-height: 1.4; color: #1A1F2B; margin: .1rem 0 .4rem 0;}
.ft-kpi-l {color: #5B6472; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em;}
.ft-kpi-v {font-size: 1.55rem; font-weight: 700; color: #1A1F2B; line-height: 1.25;}
.ft-ok {color: #1E7B34;} .ft-bad {color: #B42318;}
.ft-journey {font-size: .92rem; color: #1A1F2B;}
.ft-muted {color: #5B6472; font-size: .85rem;}
</style>
"""


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return "—" if v is None else str(v)


def cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def available_sets() -> list[str]:
    return [label for label, (prefix, _) in RESULT_SETS.items() if any(RESULTS_DIR.glob(f"{prefix}_*.jsonl"))]


@st.cache_data(ttl=15, show_spinner=False)
def model_problem() -> str | None:
    return ollama_problem()


def kpi(col, label: str, value: str, cls: str = ""):
    col.markdown(f"<div class='ft-kpi-l'>{html.escape(label)}</div>"
                 f"<div class='ft-kpi-v {cls}'>{html.escape(value)}</div>", unsafe_allow_html=True)


def show_report(ex: Example):
    with st.expander("Source document · earnings report excerpt", icon=":material/description:"):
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
    with st.chat_message(name, avatar=AVATAR.get(agent, ":material/chat:")):
        head = f"**{name}** <span class='ft-muted'>· {ROLE.get(agent, '')}"
        head += f" · review round {step['round']}</span>" if step.get("round") else "</span>"
        st.markdown(head, unsafe_allow_html=True)
        if not isinstance(out, dict):
            st.write(out)
        elif agent == "auditor":
            if str(out.get("verdict", "")).upper() == "APPROVE":
                st.success("Approved — no errors found.", icon=":material/check_circle:")
            else:
                target = NAMES.get(out.get("target"), "the team")
                st.error(f"Sent back to the {target}:" + "".join(f"\n- {i}" for i in out.get("issues") or []),
                         icon=":material/undo:")
        elif agent == "extractor":
            facts = [f for f in out.get("facts") or [] if isinstance(f, dict)]
            if facts:
                df = pd.DataFrame(facts)
                if "value" in df:
                    df["value"] = df["value"].map(lambda v: fmt(float(v)) if isinstance(v, (int, float)) else str(v))
                df = df.loc[:, [c for c in df.columns if df[c].astype(str).str.strip().ne("").any()]]
                df = df.rename(columns=str.capitalize)
                st.dataframe(df.astype(str), hide_index=True, width="stretch")
            else:
                st.write("No numbers found.")
            if out.get("formula_hint"):
                st.caption(f"Plan: {out['formula_hint']}")
        elif agent == "sandbox":
            if out.get("error"):
                st.warning(f"The code failed: {str(out['error']).strip().splitlines()[-1]}", icon=":material/warning:")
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
    ok = None if gold is None else is_correct(ans, gold)
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1, 1, 1])
        kpi(c1, "Answer", fmt(ans), "" if ok is None else ("ft-ok" if ok else "ft-bad"))
        kpi(c2, "Correct answer", "—" if gold is None else fmt(gold))
        with c3:
            st.markdown("<div class='ft-kpi-l'>Verdict</div>", unsafe_allow_html=True)
            if ok is None:
                st.badge("No answer key", color="gray")
            elif ok:
                st.badge("Correct", icon=":material/check:", color="green")
            else:
                st.badge("Incorrect", icon=":material/close:", color="red")
        kpi(c4, "Model calls", str(pred.get("llm_calls", 0)))
        kpi(c5, "Time", f"{pred.get('latency_s', 0.0):.0f} s")
        if len(ra) > 1:
            parts = []
            for i, a in enumerate(ra):
                mark = "" if gold is None else (" ✓" if is_correct(a, gold) else " ✗")
                parts.append(f"<span class='ft-chip'>{'Initial' if i == 0 else f'After review {i}'}: "
                             f"{html.escape(fmt(a))}{mark}</span>")
            st.markdown("<div class='ft-journey'>" + " → ".join(parts) + "</div>", unsafe_allow_html=True)
            outcome = auditor_outcome(pred, gold)
            if outcome == "fixed":
                st.badge("Auditor caught and fixed a mistake", icon=":material/verified:", color="blue")
            elif outcome == "broke":
                st.badge("Review changed a correct answer", icon=":material/report:", color="orange")
    if pred.get("error"):
        st.warning(f"Something went wrong on this question: {pred['error']}")
    trace = pred.get("trace") or []
    if trace:
        st.markdown("##### Agent workflow")
        for step in trace:
            show_step(step, show_raw)


def comparison_rows(prefix: str, ex: Example) -> list[dict]:
    """How every system with stored results answered this question."""
    rows = []
    for s in SYSTEMS:
        p = get_results(prefix, s).get(ex.id)
        if p is not None:
            rows.append({"System": SYS_LABEL.get(s, s), "Answer": fmt(p.get("answer")),
                         "Correct": bool(is_correct(p.get("answer"), ex.gold)),
                         "Model calls": p.get("llm_calls", 0), "Seconds": round(p.get("latency_s", 0.0))})
    return rows


def show_comparison(prefix: str, ex: Example):
    rows = comparison_rows(prefix, ex)
    if len(rows) > 1:
        st.markdown("##### All systems on this question")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Correct": st.column_config.CheckboxColumn("Correct")})


def run_button(label: str, system: str, ex: Example, key: str, gold, show_raw: bool):
    if model_problem():
        st.info("Live runs need the local model (Ollama), which isn't running on this computer. "
                "Saved runs are shown on the Questions tab.", icon=":material/cloud_off:")
        return
    if st.button(label, type="primary", key=f"btn::{key}", icon=":material/play_arrow:"):
        with st.spinner("The agents are working… about a minute on the local model."):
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
            return {"Auditor caught a mistake": auditor_outcome(p, g) == "fixed",
                    "Auditor broke a right answer": auditor_outcome(p, g) == "broke",
                    "FinTeam right": right, "FinTeam wrong": not right,
                    "FinTeam right, single agent wrong": right and any(
                        i in o and not is_correct(o[i].get("answer"), g) for o in singles)}[filt]
        ids = [i for i in ids if keep(i)] or ids
    elif results:
        ids = [i for i in ids if i in results] + [i for i in ids if i not in results]

    with picker:
        if st.session_state.get("example_id") not in ids:
            st.session_state["example_id"] = ids[0]

        def label(i):
            p = results.get(i)
            q = cap(by_id[i].question)
            mark = "" if p is None else ("✓ " if is_correct(p.get("answer"), by_id[i].gold) else "✗ ")
            return mark + (q if len(q) < 64 else q[:61] + "…")

        ex_id = st.selectbox(f"Question · {len(ids)} available", ids, format_func=label, key="example_id")
        st.button("Random question", icon=":material/shuffle:", width="stretch",
                  on_click=lambda: st.session_state.update(example_id=random.choice(ids)))
    ex = by_id[ex_id]

    with st.container(border=True):
        st.markdown(f"<div class='ft-q'>{html.escape(cap(ex.question))}</div>", unsafe_allow_html=True)
        company, year = (ex.id.split("/") + ["", ""])[:2]
        b1, b2, _ = st.columns([1, 1, 4])
        with b1:
            st.badge(f"{ex.num_steps}-step calculation", icon=":material/functions:", color="gray")
        with b2:
            st.badge(f"{company} · {year} report", icon=":material/apartment:", color="gray")
        show_report(ex)

    if live:
        run_button(f"Run {SYS_LABEL.get(system, system)} on this question", system, ex,
                   f"live::{system}::{ex_id}", ex.gold, show_raw)
        return
    if ex_id in results:
        show_prediction(results[ex_id], ex.gold, show_raw)
        show_comparison(prefix, ex)
    elif not set_label:
        st.info("No saved runs yet. Results appear here once the experiments have run.", icon=":material/hourglass_empty:")
    else:
        st.info(f"{SYS_LABEL.get(system, system)} has no saved run for this question.", icon=":material/info:")


def custom_page(system: str, show_raw: bool):
    with st.container(border=True):
        st.markdown("<div class='ft-q'>Ask your own question</div>", unsafe_allow_html=True)
        st.caption("Paste a small table and ask a numerical question about it.")
        question = st.text_input("Question", "What was the percentage change in revenue from 2022 to 2023?")
        table_text = st.text_area("Table · one row per line, cells separated by |",
                                  "item | 2023 | 2022\nrevenue | $ 1,250 | $ 1,100\nnet income | 210 | 180", height=110)
        ex = make_custom_example(question, table_text)
        if ex.table:
            st.table(pd.DataFrame(ex.table).astype(str))
    if ex.question:
        run_button(f"Run {SYS_LABEL.get(system, system)}", system, ex, f"custom::{system}", None, show_raw)


def results_page():
    summary = RESULTS_DIR / "summary.csv"
    figs = sorted(FIGURES_DIR.glob("fig*.png")) if FIGURES_DIR.exists() else []
    if not summary.exists() and not figs:
        st.info("Results appear here once the experiments have run.", icon=":material/hourglass_empty:")
        return
    if summary.exists():
        df = pd.read_csv(summary)
        df = df[df["split"] == "test"] if (df["split"] == "test").any() else df
        team = df[df["system"] == "team_full"]
        base = df[df["system"].str.startswith("single_")]
        if len(team) and len(base):
            best = base.loc[base["accuracy"].idxmax()]
            k1, k2, k3 = st.columns(3)
            with k1.container(border=True):
                kpi(st, "FinTeam accuracy", f"{100 * team['accuracy'].iloc[0]:.1f}%")
            with k2.container(border=True):
                kpi(st, "Best single agent", f"{100 * best['accuracy']:.1f}%")
            with k3.container(border=True):
                kpi(st, "Difference", f"{100 * (team['accuracy'].iloc[0] - best['accuracy']):+.1f} pts")
        df = df.assign(system=df["system"].map(lambda s: SYS_LABEL.get(s, s)), accuracy=df["accuracy"] * 100)
        df = df.rename(columns={"system": "System", "n": "Questions", "accuracy": "Accuracy",
                                "avg_calls": "Calls / question", "avg_latency_s": "Seconds / question"})
        st.dataframe(df[["System", "Accuracy", "Questions", "Calls / question", "Seconds / question"]]
                     .sort_values("Accuracy", ascending=False), hide_index=True, width="stretch",
                     column_config={"Accuracy": st.column_config.ProgressColumn("Accuracy", format="%.1f%%",
                                                                                min_value=0, max_value=100)})
    cols = st.columns(2)
    for i, p in enumerate(figs):
        with cols[i % 2]:
            st.image(str(p), caption=FIG_CAPTIONS.get(p.stem.split("_")[0], p.stem), width="stretch")


def header(set_label: str | None):
    left, right = st.columns([3, 1.3])
    with left:
        st.markdown("<div class='ft-brand'><div class='ft-logo'>FT</div><div><div class='ft-name'>FinTeam</div>"
                    "<div class='ft-tag'>Multi-agent financial analyst for earnings-report questions</div></div></div>",
                    unsafe_allow_html=True)
    with right:
        live = (":gray-badge[:material/cloud_off: Live model offline]" if model_problem()
                else ":green-badge[:material/bolt: Live model ready]")
        runs = ""
        if set_label:
            color = "orange" if "illustrative" in set_label else "blue"
            runs = f" :{color}-badge[:material/folder_open: {set_label}]"
        st.markdown(f"<div style='text-align:right;padding-top:.5rem'>\n\n{live}{runs}\n\n</div>",
                    unsafe_allow_html=True)
    st.markdown("<div class='ft-flow'><span class='ft-chip'>Earnings report</span>→<span class='ft-chip'>Data Extractor</span>"
                "→<span class='ft-chip'>Quant</span>→<span class='ft-chip'>Python sandbox</span>→"
                "<span class='ft-chip'>Auditor</span>→<span class='ft-chip'>Answer</span></div>",
                unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="FinTeam · Multi-agent financial analyst", page_icon="📊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    sets = available_sets()
    with st.sidebar:
        st.markdown("**Workspace**")
        names = list(SYSTEMS)
        system = st.selectbox("System", names, index=names.index("team_full"),
                              format_func=lambda s: SYS_LABEL.get(s, s), key="system")
        picker = st.container()
        st.divider()
        with st.expander("Options", icon=":material/tune:"):
            set_label = st.radio("Saved runs", sets, key="result_set") if sets else None
            filt = st.selectbox("Show", FILTERS, key="filter")
            live = st.toggle("Run live instead of showing saved runs", key="live")
            show_raw = st.toggle("Show raw model replies", key="raw")
        st.caption("Model: Qwen 2.5 7B (local) · Data: FinQA test set")

    header(set_label)
    t_q, t_custom, t_results = st.tabs(["Questions", "Ask your own", "Results"])
    with t_q:
        questions_page(system, set_label, filt, live, show_raw, picker)
    with t_custom:
        custom_page(system, show_raw)
    with t_results:
        results_page()


if __name__ == "__main__":
    main()
