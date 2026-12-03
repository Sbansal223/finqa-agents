from finqa_agents.sandbox import run_python
from finqa_agents.scoring import is_correct, parse_answer
from finqa_agents.llm import parse_json


def test_scoring_percent_forms():
    gold = 0.14464                       # FinQA stores 14.46% as a fraction
    assert is_correct(14.46, gold)
    assert is_correct("14.464%", gold)
    assert is_correct(0.1446, gold)
    assert not is_correct(15.2, gold)


def test_scoring_misc():
    assert is_correct("$1,234.5", 1234.5)
    assert is_correct("(32)", -32.0)
    assert is_correct("Yes", "yes")
    assert not is_correct("no", "yes")
    assert not is_correct(None, 3.0)
    assert parse_answer("about 7.5 million") == 7.5


def test_sandbox():
    assert run_python("answer = (5829 - 5735)")["answer"] == 94.0
    assert run_python("answer = 3 > 2")["answer"] == "yes"
    assert run_python("x = 1/0")["ok"] is False
    assert run_python("while True: pass", timeout_s=1)["ok"] is False


def test_parse_json():
    assert parse_json('ok ```json\n{"verdict": "APPROVE"}\n```')["verdict"] == "APPROVE"
