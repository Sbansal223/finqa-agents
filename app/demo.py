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
DATA_SPLIT = {"practice": "test"}  # 100 test questions, 30 dev questions, seed 448
SEED = 448
STEP_DELAY = float(os.getenv("FINQA_DEMO_STEP_DELAY", "0.9"))  # seconds per agent step when replaying
ICONS = {"extractor": "📊", "calculator": "🧮", "auditor": "🔍", "sandbox": "⚙️", "single": "🤖"}
NAMES = {"extractor": "Data Extractor", "calculator": "Quant", "auditor": "Auditor",
         "sandbox": "Python sandbox", "single": "Single agent"}


# ------------------------------------------------------------------ data helpers (no Streamlit)
def load_split_raw(split: str, data_dir: Path = DATA_DIR) -> list[Example]:
    """Read data/<split>.json into Examples (same field mapping as finqa_agents.data)."""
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
    """Use finqa_agents.data.sample when it exists; otherwise the same rule (sort by id, seeded sample)."""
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
        tags = json.loads(urllib.request.urlopen(f"{llm.OLLAMA_URL}/api/tags", timeout=2).read())
    except Exception:
        return "Ollama isn't running. Open the Ollama app (llama icon in the menu bar)."
    names = {m.get("name", "") for m in tags.get("models") or []}
    want = llm.WORKER_MODEL
    if want not in names and f"{want}:latest" not in names:
        return f"Ollama is running, but the model isn't downloaded. In a terminal run:  ollama pull {want}"
    return None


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
# results file prefix -> (data split, badge shown to the audience)
RESULT_SETS = [("test", "test", None), ("dev", "dev", "Development runs"), ("fake", "test", "Sample data")]
FIG_CAPTIONS = {"fig1": "System architecture", "fig2": "Accuracy by system (95% CI)", "fig3": "Accuracy vs cost",
                "fig4": "Accuracy by number of reasoning steps", "fig5": "Accuracy and cost by review rounds"}
AGENTS = {
    "extractor": ("Data Extractor", ":material/table_view:", "Reads the report and pulls out exactly the numbers the "
                  "question needs, with where each one came from."),
    "calculator": ("Quant", ":material/calculate:", "Turns those numbers into a short Python program, so the "
                   "arithmetic is exact."),
    "sandbox": ("Python sandbox", ":material/terminal:", "Runs the Quant's program safely and returns the result."),
    "auditor": ("Auditor", ":material/fact_check:", "Double-checks the numbers and the formula. Approves the answer "
                "or sends the work back to whoever made the mistake."),
    "single": ("Single agent", ":material/smart_toy:", "One model doing everything alone."),
    "error": ("Error", ":material/error:", ""),
}

CSS = """
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"] {display: none !important;}
.block-container {padding-top: 1.4rem; max-width: 1040px;}
.ft-brand {display: flex; align-items: center; gap: .7rem;}
.ft-logo {width: 38px; height: 38px; border-radius: 10px; background: linear-gradient(135deg,#1F4E9E,#3A7BD5);
          color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center;}
.ft-name {font-size: 1.35rem; font-weight: 700; letter-spacing: -.02em;}
.ft-hero {text-align: center; padding: 2.2rem 0 1.2rem 0;}
.ft-hero-logo {width: 72px; height: 72px; border-radius: 18px; margin: 0 auto 1rem auto; font-size: 1.7rem;
               background: linear-gradient(135deg,#1F4E9E,#3A7BD5); color: #fff; font-weight: 700;
               display: flex; align-items: center; justify-content: center;}
.ft-hero h1 {font-size: 2.4rem; font-weight: 800; letter-spacing: -.03em; margin: 0; padding: 0;}
.ft-hero p {font-size: 1.15rem; color: #4A5260; max-width: 640px; margin: .6rem auto 0 auto; line-height: 1.5;}
.ft-card-t {font-weight: 700; font-size: 1.05rem; margin: .2rem 0 .3rem 0;}
.ft-card-d {color: #4A5260; font-size: .93rem; line-height: 1.45;}
.ft-step {color: #1F4E9E; font-weight: 700; font-size: .8rem; letter-spacing: .06em; text-transform: uppercase;}
.ft-q {font-size: 1.3rem; font-weight: 600; line-height: 1.4;}
.ft-meaning {background: #F4F6FA; border-left: 3px solid #1F4E9E; padding: .55rem .8rem; border-radius: 6px;
             color: #2B3240; font-size: .93rem; margin-top: .5rem;}
.ft-final {text-align: center; padding: .6rem 0;}
.ft-final-l {color: #4A5260; font-size: .85rem; text-transform: uppercase; letter-spacing: .06em;}
.ft-final-v {font-size: 2.6rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15;}
.ft-ok {color: #1E7B34;} .ft-bad {color: #B42318;}
.ft-sum {font-size: 1.05rem; color: #2B3240; text-align: center; max-width: 720px; margin: .3rem auto 0 auto;}
.ft-muted {color: #5B6472; font-size: .85rem;}
</style>
"""


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    return "—" if v is None else str(v)


def cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


PCT_WORDS = ("percent", "%", "percentage", "growth rate", "rate of", "return on", "portion", "proportion", "ratio")


def as_percent(question: str) -> bool:
    q = (question or "").lower()
    return any(w in q for w in PCT_WORDS[:5])


def show_value(v, pct: bool, gold=None) -> str:
    """Display a number; for percent questions show it as a percentage (FinQA stores 14.46% as 0.1446)."""
    if not pct or not isinstance(v, (int, float)) or isinstance(v, bool):
        return fmt(v)
    v = float(v)
    try:
        g = float(gold) if gold is not None else None
    except (TypeError, ValueError):
        g = None
    if g is not None and abs(v - g) <= max(0.01 * abs(g), 1e-6) and abs(g) < 1.5:
        v = 100 * v                      # the value is a fraction like the gold answer
    elif g is None and abs(v) < 1:
        v = 100 * v
    return f"{v:,.2f}%" if abs(v) < 1000 else f"{v:,.0f}%"


def active_set():
    """The first results set that has files: real test results, then dev runs, then sample data."""
    for prefix, split, badge in RESULT_SETS:
        if any(RESULTS_DIR.glob(f"{prefix}_*.jsonl")):
            return prefix, split, badge
    return None, "test", None


@st.cache_data(ttl=15, show_spinner=False)
def model_problem() -> str | None:
    return ollama_problem()


def doc_label(ex: Example) -> str:
    parts = ex.id.split("/")
    company = parts[0]
    year = parts[1] if len(parts) > 1 else ""
    page = re.search(r"page_(\d+)", ex.id)
    return f"{company} · {year} annual report" + (f" · page {page.group(1)}" if page else "")


def meaning(step: dict, gold=None, pct=False) -> str:
    """One plain-English sentence explaining what this step did."""
    agent, out = step.get("agent"), step.get("output") or {}
    if not isinstance(out, dict):
        return ""
    if agent == "extractor":
        facts = [f for f in out.get("facts") or [] if isinstance(f, dict)]
        if not facts:
            return "It couldn't find the numbers it needed."
        names = ", ".join(f"{f.get('name')} = {fmt(f.get('value')) if isinstance(f.get('value'), (int, float)) else f.get('value')}"
                          for f in facts[:3])
        return (f"Found {len(facts)} number{'s' if len(facts) != 1 else ''} in the report: {names}"
                + ("…" if len(facts) > 3 else "."))
    if agent == "calculator":
        if out.get("code"):
            return "Wrote a small program for the calculation, so there are no arithmetic slips."
        return f"Worked out the answer in words: {fmt(out.get('answer'))}."
    if agent == "sandbox":
        if out.get("error"):
            return "The program crashed, so the Quant gets one chance to fix it."
        return f"The program ran and produced {show_value(out.get('answer'), pct, gold)}."
    if agent == "auditor":
        if str(out.get("verdict", "")).upper() == "APPROVE":
            return "Checked the numbers and the formula and found no errors, so the answer is final."
        who = AGENTS.get(out.get("target"), ("the team",))[0]
        return f"Found a specific problem and sent the work back to the {who} to fix it."
    if agent == "single":
        return "A single model answered on its own."
    return ""


def render_step(step: dict, pct: bool, show_raw: bool, gold=None):
    agent = step.get("agent", "?")
    out = step.get("output") or {}
    name, icon, _ = AGENTS.get(agent, (agent.title(), ":material/chat:", ""))
    with st.chat_message(name, avatar=icon):
        r = step.get("round")
        st.markdown(f"**{name}**" + (f" <span class='ft-muted'>· review round {r}</span>" if r else ""),
                    unsafe_allow_html=True)
        if not isinstance(out, dict):
            st.write(out)
        elif agent == "auditor":
            if str(out.get("verdict", "")).upper() == "APPROVE":
                st.success("Approved", icon=":material/check_circle:")
            else:
                who = AGENTS.get(out.get("target"), ("the team",))[0]
                st.error(f"Sent back to the {who}:" + "".join(f"\n- {i}" for i in out.get("issues") or []),
                         icon=":material/undo:")
        elif agent == "extractor":
            facts = [f for f in out.get("facts") or [] if isinstance(f, dict)]
            if facts:
                df = pd.DataFrame(facts)
                if "value" in df:
                    df["value"] = df["value"].map(lambda v: fmt(float(v)) if isinstance(v, (int, float)) else str(v))
                df = df.loc[:, [c for c in df.columns if df[c].astype(str).str.strip().ne("").any()]]
                st.dataframe(df.rename(columns=str.capitalize).astype(str), hide_index=True, width="stretch")
        elif agent == "sandbox":
            if out.get("error"):
                st.warning(f"Error: {str(out['error']).strip().splitlines()[-1]}")
            else:
                st.markdown(f"Result: **{show_value(out.get('answer'), pct, gold)}**")
        elif agent == "error":
            st.warning(out.get("error", "error"))
        else:
            if out.get("code"):
                st.code(out["code"], language="python")
            elif out.get("reasoning"):
                st.write(out["reasoning"])
            if "answer" in out and not out.get("code"):
                st.markdown(f"Answer: **{fmt(out['answer'])}**")
        text = meaning(step, gold=gold, pct=pct)
        if text:
            st.markdown(f"<div class='ft-meaning'><b>What this means:</b> {html.escape(text)}</div>",
                        unsafe_allow_html=True)
        if show_raw and step.get("raw"):
            st.caption("Raw model reply")
            st.text(step["raw"])


def summary_sentence(pred: dict, gold, pct: bool) -> str:
    ans = pred.get("answer")
    ra = pred.get("round_answers") or []
    trace = pred.get("trace") or []
    revisions = sum(1 for s in trace if s.get("agent") == "auditor"
                    and str((s.get("output") or {}).get("verdict", "")).upper() == "REVISE")
    if ans is None:
        return "The team couldn't produce an answer for this question."
    s = f"FinTeam answered {show_value(ans, pct, gold)}"
    if gold is not None:
        ok = is_correct(ans, gold)
        s += (", which matches the correct answer." if ok
              else f", but the correct answer is {show_value(gold, pct, gold)}.")
    else:
        s += "."
    if revisions and gold is not None and len(ra) > 1 and not is_correct(ra[0], gold) and is_correct(ans, gold):
        s += f" The first attempt ({show_value(ra[0], pct, gold)}) was wrong; the Auditor caught it and the team fixed it."
    elif revisions:
        s += f" The Auditor sent the work back {revisions} time{'s' if revisions > 1 else ''} before approving."
    else:
        s += " The Auditor approved it on the first review."
    return s


def final_card(pred: dict, gold, question: str = ""):
    ans = pred.get("answer")
    pct = as_percent(question)
    ok = None if gold is None else is_correct(ans, gold)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"<div class='ft-final'><div class='ft-final-l'>FinTeam's answer</div>"
                    f"<div class='ft-final-v {'' if ok is None else ('ft-ok' if ok else 'ft-bad')}'>"
                    f"{html.escape(show_value(ans, pct, gold))}</div></div>", unsafe_allow_html=True)
        gold_txt = "—" if gold is None else show_value(gold, pct, gold)
        c2.markdown(f"<div class='ft-final'><div class='ft-final-l'>Correct answer</div>"
                    f"<div class='ft-final-v'>{html.escape(gold_txt)}</div></div>", unsafe_allow_html=True)
        verdict = "—" if ok is None else ("✓ Correct" if ok else "✗ Incorrect")
        c3.markdown(f"<div class='ft-final'><div class='ft-final-l'>Result</div>"
                    f"<div class='ft-final-v {'' if ok is None else ('ft-ok' if ok else 'ft-bad')}' "
                    f"style='font-size:1.9rem;padding-top:.35rem'>{verdict}</div></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='ft-sum'>{html.escape(summary_sentence(pred, gold, pct))}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='ft-muted' style='text-align:center;margin-top:.4rem'>"
                    f"{pred.get('llm_calls', 0)} model calls · {pred.get('latency_s', 0.0):.0f} seconds</div>",
                    unsafe_allow_html=True)
    return pct


def comparison(prefix: str, ex: Example):
    rows = []
    for s in SYSTEMS:
        p = get_results(prefix, s).get(ex.id)
        if p is not None:
            rows.append({"System": SYS_LABEL.get(s, s), "Answer": fmt(p.get("answer")),
                         "Correct": bool(is_correct(p.get("answer"), ex.gold))})
    if len(rows) > 1:
        with st.expander("How other approaches did on this question", icon=":material/compare_arrows:"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"Correct": st.column_config.CheckboxColumn("Correct")})


# ------------------------------------------------------------------ pages
def go(page: str, **state):
    st.session_state.update(page=page, **state)


def top_bar(badge: str | None):
    left, right = st.columns([3, 2])
    with left:
        st.markdown("<div class='ft-brand'><div class='ft-logo'>FT</div><div class='ft-name'>FinTeam</div></div>",
                    unsafe_allow_html=True)
    with right:
        st.segmented_control("Navigation", ["Home", "Analyze", "Results"], key="page", label_visibility="collapsed",
                             width="stretch")
    if badge:
        st.caption(f":orange-badge[:material/info: {badge}] Answers below come from {badge.lower()}, not the final runs.")


def home_page():
    st.markdown("<div class='ft-hero'><div class='ft-hero-logo'>FT</div><h1>FinTeam</h1>"
                "<p>A team of three AI agents that answers numerical questions about company earnings reports, "
                "checking its own work the way an analyst team would.</p></div>", unsafe_allow_html=True)
    cols = st.columns(3)
    for col, key, n in zip(cols, ["extractor", "calculator", "auditor"], [1, 2, 3]):
        name, icon, desc = AGENTS[key]
        with col.container(border=True, height="stretch"):
            st.markdown(f"<div class='ft-step'>Agent {n}</div>", unsafe_allow_html=True)
            st.markdown(f"#### {icon} {name}")
            st.markdown(f"<div class='ft-card-d'>{desc}</div>", unsafe_allow_html=True)
    st.write("")
    _, mid, _ = st.columns([1.3, 1, 1.3])
    mid.button("Start analysis", type="primary", icon=":material/arrow_forward:", width="stretch",
               key="start", on_click=go, args=("Analyze",), kwargs={"stage": "choose"})


def analyze_page(prefix, split):
    examples = get_split(split)
    if examples is None:
        st.error("The FinQA questions aren't downloaded yet. Run `python scripts/download_data.py`.")
        return
    by_id = {e.id: e for e in examples}
    results = get_results(prefix, "team_full") if prefix else {}
    sample_ids = [e.id for e in sample_examples(examples, SAMPLE_N.get(split, 100))]
    ids = [i for i in sample_ids if i in results] or sample_ids
    problem = model_problem()
    live_ok = problem is None
    live_on = live_ok and st.session_state.get("live", True)

    # ---- step 1: choose
    st.markdown("<div class='ft-step'>Step 1 · Choose a report and a question</div>", unsafe_allow_html=True)
    if live_on:
        st.caption(":green-badge[:material/bolt: Live: the agents run on the local model]")
    else:
        st.caption(":gray-badge[:material/history: Recorded runs]" + (f" · {problem}" if problem else ""))
    docs = {}
    for i in ids:
        docs.setdefault(doc_label(by_id[i]), []).append(i)
    doc_names = sorted(docs)
    if st.session_state.get("doc") not in doc_names:
        showcase = [i for i in ids if i in results and auditor_outcome(results[i], by_id[i].gold) == "fixed"]
        st.session_state["doc"] = doc_label(by_id[showcase[0]]) if showcase else doc_names[0]
    with st.container(border=True):
        c1, c2 = st.columns([1, 1.6])
        with c1:
            doc = st.selectbox("Earnings report", doc_names, key="doc")
        qids = docs[doc]
        if st.session_state.get("qid") not in qids:
            st.session_state["qid"] = qids[0]
        with c2:
            qid = st.selectbox("Question", qids, key="qid", format_func=lambda i: cap(by_id[i].question))
        ex = by_id[qid]
        with st.expander("Preview the report", icon=":material/description:"):
            if ex.pre_text:
                st.write(" ".join(ex.pre_text)[:1500] + ("…" if len(" ".join(ex.pre_text)) > 1500 else ""))
            if ex.table:
                st.table(pd.DataFrame(ex.table).astype(str))
        b1, b2 = st.columns([1, 3])
        b1.button("Run analysis", type="primary", icon=":material/play_arrow:", key="run", width="stretch",
                  on_click=go, args=("Analyze",), kwargs={"stage": "run", "ran": qid, "animate": True})
        b2.button("Surprise me", icon=":material/shuffle:", key="random",
                  on_click=lambda: st.session_state.update(qid=None, doc=doc_label(by_id[random.choice(ids)])))

    if st.session_state.get("stage") != "run" or st.session_state.get("ran") != qid:
        return

    # ---- step 2: the agents work
    st.write("")
    st.markdown("<div class='ft-step'>Step 2 · The agents work on it</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ft-q'>{html.escape(cap(ex.question))}</div>", unsafe_allow_html=True)
    animate = st.session_state.pop("animate", False)
    pred = None
    if live_on:
        key = f"live::{qid}"
        if key not in st.session_state:
            with st.status("The agents are working on the local model… usually 30–90 seconds.", expanded=False):
                st.session_state[key] = run_live("team_full", ex)
        pred = st.session_state[key]
        if pred.get("answer") is None and pred.get("error") and qid in results:
            st.warning("The live run hit a problem, so here is the recorded run of the same question.",
                       icon=":material/warning:")
            pred = results[qid]
            st.caption(":gray-badge[:material/history: Recorded run, replayed step by step]")
        else:
            st.caption(":green-badge[:material/bolt: Live run]")
    else:
        pred = results.get(qid)
        if pred is None:
            st.info("There's no recorded run for this question yet, and the live model isn't available on this "
                    "computer.", icon=":material/info:")
            return
        st.caption(":gray-badge[:material/history: Recorded run, replayed step by step]")
    pct = as_percent(ex.question)
    for step in pred.get("trace") or []:
        if animate:
            name = AGENTS.get(step.get("agent"), (step.get("agent", ""),))[0]
            with st.spinner(f"{name} is working…"):
                time.sleep(STEP_DELAY)
        render_step(step, pct, st.session_state.get("raw", False), ex.gold)

    # ---- step 3: the answer
    st.write("")
    st.markdown("<div class='ft-step'>Step 3 · The answer</div>", unsafe_allow_html=True)
    final_card(pred, ex.gold, ex.question)
    comparison(prefix, ex)
    st.button("Try another question", icon=":material/refresh:", key="again",
              on_click=go, args=("Analyze",), kwargs={"stage": "choose", "qid": None})


def results_page(prefix):
    summary = RESULTS_DIR / "summary.csv"
    rows = []
    if summary.exists():
        df = pd.read_csv(summary)
        df = df[df["split"] == "test"]
        rows = df.to_dict("records")
    if not rows:
        st.info("The overall results will appear here after the experiments have run.", icon=":material/hourglass_empty:")
        return
    df = pd.DataFrame(rows)
    team = df[df["system"] == "team_full"]
    base = df[df["system"].str.startswith("single_")]
    st.markdown("<div class='ft-step'>Overall results · 100 test questions</div>", unsafe_allow_html=True)
    if len(team) and len(base):
        best = base.loc[base["accuracy"].idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("FinTeam accuracy", f"{100 * team['accuracy'].iloc[0]:.0f}%", border=True)
        k2.metric(f"Best single agent ({SYS_LABEL.get(best['system'], best['system'])})", f"{100 * best['accuracy']:.0f}%",
                  border=True)
        k3.metric("FinTeam's advantage", f"{100 * (team['accuracy'].iloc[0] - best['accuracy']):+.0f} points", border=True)
    chart = df.assign(System=df["system"].map(lambda s: SYS_LABEL.get(s, s)), Accuracy=df["accuracy"] * 100)
    st.bar_chart(chart.sort_values("Accuracy"), x="System", y="Accuracy", horizontal=True, height=320,
                 color="#1F4E9E", y_label="Accuracy (%)", x_label="")
    figs = sorted(FIGURES_DIR.glob("fig*.png")) if FIGURES_DIR.exists() else []
    if figs:
        with st.expander("Detailed figures", icon=":material/insert_chart:"):
            for p in figs:
                st.image(str(p), caption=FIG_CAPTIONS.get(p.stem.split("_")[0], p.stem), width="stretch")


def main():
    st.set_page_config(page_title="FinTeam · AI financial analyst team", page_icon="📊", layout="centered",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    if not st.session_state.get("page"):   # also covers deselecting the nav control
        st.session_state["page"] = "Home"
    prefix, split, badge = active_set()
    top_bar(badge if st.session_state["page"] == "Analyze" else None)
    page = st.session_state["page"]
    if page == "Home":
        home_page()
    elif page == "Analyze":
        analyze_page(prefix, split)
    else:
        results_page(prefix)
    with st.expander("Settings", icon=":material/settings:"):
        st.toggle("Run live when the local model is available", value=True, key="live")
        st.toggle("Show raw model replies", key="raw")


if __name__ == "__main__":
    main()
