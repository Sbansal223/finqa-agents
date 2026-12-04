"""Team and baseline tests with a scripted fake model (no Ollama, no API)."""
import json

import pytest

from finqa_agents import baselines, common, team
from finqa_agents.registry import get_system
from finqa_agents.schemas import Example

EX = Example(id="ETR/2016/page_23.pdf-2", question="what is the net change in net revenue during 2015?",
             pre_text=["net revenue in millions ."], table=[["", "amount"], ["2014 net revenue", "$ 5735"],
                                                            ["2015 net revenue", "$ 5829"]],
             post_text=[], gold=94.0, gold_program="subtract(5829, 5735)", num_steps=1)

FACTS_BAD = {"facts": [{"name": "2015", "value": 5829, "unit": "m", "source": "table"},
                       {"name": "2014", "value": 5375, "unit": "m", "source": "table"}],
             "formula_hint": "2015 - 2014", "answer_type": "number"}
FACTS_OK = {**FACTS_BAD, "facts": [FACTS_BAD["facts"][0], {**FACTS_BAD["facts"][1], "value": 5735}]}
CODE_BAD = {"reasoning": "subtract", "code": "answer = 5829 - 5375"}
CODE_OK = {"reasoning": "subtract", "code": "answer = 5829 - 5735"}
APPROVE = {"verdict": "APPROVE", "target": None, "issues": []}
REVISE_EX = {"verdict": "REVISE", "target": "extractor", "issues": ["2014 is 5735, not 5375"]}
REVISE_CALC = {"verdict": "REVISE", "target": "calculator", "issues": ["recheck the arithmetic"]}


def role(system: str) -> str:
    for key, name in [("Data Extractor", "extractor"), ("the Quant", "calculator"), ("Auditor", "auditor")]:
        if key in system:
            return name
    return "single"


class FakeLLM:
    """Scripted replies per role. A reply can be a dict (sent as JSON) or a raw string."""

    def __init__(self, monkeypatch, **script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []
        monkeypatch.setattr(common, "call_llm", self)

    def __call__(self, system, user, usage, model=None, **kw):
        r = role(system)
        self.calls.append((r, user, model, kw))
        usage.calls += 1
        usage.input_tokens += 100
        usage.output_tokens += 10
        queue = self.script[r]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return reply if isinstance(reply, str) else json.dumps(reply)

    def roles(self):
        return [c[0] for c in self.calls]


def test_approve_stops_loop(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[CODE_OK], auditor=[APPROVE])
    p = team.run_team(EX, {"max_rounds": 2})
    assert p.answer == 94.0 and p.error is None
    assert fake.roles() == ["extractor", "calculator", "auditor"]
    assert p.round_answers == [94.0] and p.llm_calls == 3 and p.input_tokens == 300
    assert [s["agent"] for s in p.trace] == ["extractor", "calculator", "sandbox", "auditor"]


def test_revise_extractor_reruns_extractor_and_quant(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_BAD, FACTS_OK], calculator=[CODE_BAD, CODE_OK],
                   auditor=[REVISE_EX, APPROVE])
    p = team.run_team(EX, {"max_rounds": 2})
    assert fake.roles() == ["extractor", "calculator", "auditor", "extractor", "calculator", "auditor"]
    assert p.round_answers == [454.0, 94.0] and p.answer == 94.0
    # running totals on each step let analyze.py cost "stop after round k"
    assert [s["cum_calls"] for s in p.trace if s["round"] == 0][-1] == 2
    assert p.trace[-1]["cum_calls"] == p.llm_calls == 6 and p.trace[-1]["cum_input_tokens"] == 600
    assert "5735, not 5375" in fake.calls[3][1] and "Previous facts" in fake.calls[3][1]
    assert "5735" in fake.calls[4][1]                          # Quant sees the corrected facts


def test_revise_calculator_skips_extractor(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[CODE_BAD, CODE_OK], auditor=[REVISE_CALC, APPROVE])
    p = team.run_team(EX, {"max_rounds": 2})
    assert fake.roles().count("extractor") == 1 and p.answer == 94.0


def test_max_rounds_respected(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_BAD], calculator=[CODE_BAD], auditor=[REVISE_CALC])
    p = team.run_team(EX, {"max_rounds": 2})
    assert fake.roles().count("auditor") == 2 and len(p.round_answers) == 3
    p0 = team.run_team(EX, {"max_rounds": 0})
    assert all(s["agent"] != "auditor" for s in p0.trace) and p0.round_answers == [454.0]


def test_sandbox_error_retried_once(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[{"code": "answer = 1/0"}, CODE_OK],
                   auditor=[APPROVE])
    p = team.run_team(EX, {"max_rounds": 1})
    assert p.answer == 94.0 and fake.roles() == ["extractor", "calculator", "calculator", "auditor"]
    assert "ZeroDivisionError" in fake.calls[2][1]


def test_ablation_flags(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[CODE_OK], auditor=[APPROVE])
    p = team.run_team(EX, {"use_extractor": False, "auditor_model": "big", "worker_model": "small"})
    assert "extractor" not in fake.roles() and p.answer == 94.0
    assert "=== TABLE ===" in fake.calls[0][1]                   # Quant read the report itself
    assert [c[2] for c in fake.calls] == ["small", "big"]
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[{"reasoning": "5829-5735", "answer": "94"}],
                   auditor=[APPROVE])
    p = team.run_team(EX, {"use_code": False})
    assert p.answer == 94.0 and all(s["agent"] != "sandbox" for s in p.trace)


def test_bad_json_retried_then_recorded(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=["not json", FACTS_OK], calculator=[CODE_OK], auditor=[APPROVE])
    p = team.run_team(EX, {})
    assert p.answer == 94.0 and fake.calls[1][1].endswith("Return valid JSON only.")
    FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[CODE_OK], auditor=["nope"])
    p = team.run_team(EX, {})
    assert p.answer == 94.0 and "JSONReplyError" in p.error          # answer kept, error recorded


def test_baselines(monkeypatch):
    FakeLLM(monkeypatch, single=[{"answer": "94"}])
    assert baselines.single_direct(EX, {}).answer == 94.0
    FakeLLM(monkeypatch, single=[{"answer": 90}, {"answer": 94.0}, {"answer": 94.2}, {"answer": 90.0}, {"answer": 94}])
    p = baselines.single_sc(EX, {"samples": 5})
    assert p.answer == 94.0 and p.llm_calls == 5
    FakeLLM(monkeypatch, single=[{"code": "answer = 1/0"}, CODE_OK])
    p = baselines.single_pot(EX, {})
    assert p.answer == 94.0 and [s["agent"] for s in p.trace] == ["single", "sandbox", "single", "sandbox"]
    FakeLLM(monkeypatch, single=[CODE_BAD, {"verdict": "FIX", "code": "answer = 5829 - 5735"}, {"verdict": "OK"}])
    p = baselines.single_selfrefine(EX, {"max_rounds": 2})
    assert p.round_answers == [454.0, 94.0] and p.answer == 94.0


@pytest.mark.parametrize("name", ["single_direct", "single_cot", "single_pot", "single_sc5", "single_selfrefine",
                                  "team_full", "team_no_extractor", "team_no_code", "team_strong_auditor", "team_r3"])
def test_every_registered_system_runs(monkeypatch, name):
    FakeLLM(monkeypatch, single=[{"answer": 94, "code": "answer = 94", "verdict": "OK"}],
            extractor=[FACTS_OK], calculator=[{**CODE_OK, "answer": 94}], auditor=[APPROVE])
    p = get_system(name)(EX)
    assert p.system == name and p.answer == 94.0 and p.error is None and p.llm_calls >= 1


def test_system_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Ollama down")
    monkeypatch.setattr(common, "call_llm", boom)
    p = team.run_team(EX, {})
    assert p.answer is None and "Ollama down" in p.error


def test_clean_code_handles_fences_and_indentation():
    from finqa_agents.common import clean_code
    from finqa_agents.sandbox import run_python
    for raw in ["```python\nanswer = 5829 - 5735\n```", "python\nanswer = 94", "  x = 94\n  answer = x", "```\nanswer=94\n```"]:
        assert run_python(clean_code(raw))["answer"] == 94.0


def test_fenced_code_from_quant_runs_first_time(monkeypatch):
    fake = FakeLLM(monkeypatch, extractor=[FACTS_OK], calculator=[{"code": "```python\nanswer = 5829 - 5735\n```"}],
                   auditor=[APPROVE])
    p = team.run_team(EX, {})
    assert p.answer == 94.0 and fake.roles().count("calculator") == 1
