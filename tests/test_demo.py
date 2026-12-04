"""Tests for app/demo.py: helpers plus a headless run of the Streamlit app (no model needed)."""
import importlib.util
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DEMO = Path(__file__).resolve().parents[1] / "app" / "demo.py"


def _raw(id_, question, gold, program):
    return {"id": id_, "pre_text": ["net revenue was reported in millions ."],
            "table": [["", "amount ( in millions )"], ["2014 net revenue", "$ 5735"], ["2015 net revenue", "$ 5829"]],
            "post_text": ["the increase was due to retail sales ."],
            "qa": {"question": question, "exe_ans": gold, "program": program}}


TRACE = [
    {"agent": "extractor", "round": 0, "raw": "{...}",
     "output": {"facts": [{"name": "2015 net revenue", "value": 5829, "unit": "millions", "source": "table row 3"},
                          {"name": "2014 net revenue", "value": 5375, "unit": "millions", "source": "table row 2"}],
                "formula_hint": "2015 minus 2014", "answer_type": "number"}},
    {"agent": "calculator", "round": 0, "raw": "", "output": {"reasoning": "Subtract.", "code": "answer = 5829 - 5375"}},
    {"agent": "sandbox", "round": 0, "raw": "", "output": {"code": "answer = 5829 - 5375", "answer": 454.0, "error": None}},
    {"agent": "auditor", "round": 1, "raw": "",
     "output": {"verdict": "REVISE", "target": "extractor", "issues": ["2014 revenue is 5735, not 5375"]}},
    {"agent": "extractor", "round": 1, "raw": "",
     "output": {"facts": [{"name": "2015 net revenue", "value": 5829, "unit": "millions", "source": "table row 3"},
                          {"name": "2014 net revenue", "value": 5735, "unit": "millions", "source": "table row 2"}]}},
    {"agent": "calculator", "round": 1, "raw": "", "output": {"reasoning": "Subtract.", "code": "answer = 5829 - 5735"}},
    {"agent": "sandbox", "round": 1, "raw": "", "output": {"code": "answer = 5829 - 5735", "answer": 94.0, "error": None}},
    {"agent": "auditor", "round": 2, "raw": "", "output": {"verdict": "APPROVE", "target": None, "issues": []}},
]


@pytest.fixture()
def demo_root(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "results").mkdir()
    raw = [_raw("A/2015/page_1.pdf-1", "what is the net change in net revenue during 2015?", 94.0, "subtract(5829, 5735)"),
           _raw("B/2015/page_2.pdf-1", "what is the growth rate of net revenue in 2015?", 0.01639,
                "subtract(5829, 5735), divide(#0, 5735)")]
    (tmp_path / "data" / "test.json").write_text(json.dumps(raw))
    pred = {"example_id": "A/2015/page_1.pdf-1", "system": "team_full", "answer": 94.0, "correct": True,
            "round_answers": [454.0, 94.0], "trace": TRACE, "llm_calls": 7, "input_tokens": 9000,
            "output_tokens": 800, "latency_s": 61.2, "error": None}
    lines = [json.dumps(pred), "not json"]
    (tmp_path / "results" / "test_team_full.jsonl").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("FINQA_DEMO_ROOT", str(tmp_path))
    return tmp_path


def _load_module(monkeypatch, root):
    monkeypatch.setenv("FINQA_DEMO_ROOT", str(root))
    spec = importlib.util.spec_from_file_location("demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_helpers(demo_root, monkeypatch):
    demo = _load_module(monkeypatch, demo_root)
    exs = demo.load_split_raw("test")
    assert [e.num_steps for e in exs] == [1, 2] and exs[0].gold == 94.0
    s1, s2 = demo.sample_examples(exs, 100), demo.sample_examples(exs, 100)
    assert [e.id for e in s1] == [e.id for e in s2] and len(s1) == 2
    res = demo.load_results("test", "team_full")
    assert list(res) == ["A/2015/page_1.pdf-1"]          # the bad line is skipped
    assert demo.auditor_outcome(res["A/2015/page_1.pdf-1"], 94.0) == "fixed"
    assert demo.auditor_outcome({"round_answers": [94.0], "answer": 5.0}, 94.0) == "broke"
    assert demo.auditor_outcome({"round_answers": [94.0], "answer": 94.0}, None) is None
    ex = demo.make_custom_example("q?", "item | 2023\nrev | 5\n\n")
    assert ex.table == [["item", "2023"], ["rev", "5"]] and ex.gold is None


def test_run_live_never_raises(demo_root, monkeypatch):
    demo = _load_module(monkeypatch, demo_root)
    monkeypatch.setattr(demo, "get_system", lambda name: (_ for _ in ()).throw(ImportError("no team.py")))
    out = demo.run_live("team_full", demo.make_custom_example("q", "a | 1"))
    assert out["answer"] is None and "isn't available yet" in out["error"]


def test_replay_renders_trace(demo_root):
    at = AppTest.from_file(str(DEMO), default_timeout=60)
    at.run()
    assert not at.exception
    at.selectbox(key="filter").set_value("Auditor caught a mistake").run()
    assert not at.exception
    assert len(at.chat_message) == len(TRACE)
    assert any("Sent back to the Data Extractor" in e.value for e in at.error)
    assert any(s.value.startswith("Approved") for s in at.success)
    assert any("Correct]" in m.value for m in at.markdown)
    assert any("caught and fixed" in m.value for m in at.markdown)


def test_other_system_without_results_and_results_tab(demo_root):
    at = AppTest.from_file(str(DEMO), default_timeout=60)
    at.run()
    at.selectbox(key="system").set_value("single_direct").run()
    assert not at.exception
    assert any("no saved run" in i.value for i in at.info)
    assert any("once the experiments have run" in i.value for i in at.info)   # results tab, nothing generated yet


def test_no_saved_runs_at_all(demo_root):
    (demo_root / "results" / "test_team_full.jsonl").unlink()
    at = AppTest.from_file(str(DEMO), default_timeout=60)
    at.run()
    assert not at.exception and not at.warning
    assert any("No saved runs yet" in i.value for i in at.info)


def test_live_mode_without_ollama(demo_root, monkeypatch):
    from finqa_agents import llm
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens here
    at = AppTest.from_file(str(DEMO), default_timeout=60)
    at.run()
    at.toggle(key="live").set_value(True).run()
    assert not at.exception
    assert any("isn't running on this computer" in i.value for i in at.info)


def test_comparison_and_single_wrong_filter(demo_root):
    # a single_pot result that got question A wrong -> the team's question qualifies for the filter
    row = {"example_id": "A/2015/page_1.pdf-1", "system": "single_pot", "answer": 454.0, "round_answers": [454.0],
           "trace": [], "llm_calls": 1, "input_tokens": 1, "output_tokens": 1, "latency_s": 9.0, "error": None}
    (demo_root / "results" / "test_single_pot.jsonl").write_text(json.dumps(row) + "\n")
    at = AppTest.from_file(str(DEMO), default_timeout=60)
    at.run()
    at.selectbox(key="filter").set_value("FinTeam right, single agent wrong").run()
    assert not at.exception
    df = at.dataframe[-1].value
    assert set(df["Correct"]) == {True, False} and len(df) == 2
