"""data.py tests. The first two need the real data: python scripts/download_data.py"""
from pathlib import Path

import pytest

from finqa_agents.data import load_split, sample

HAVE_TEST = (Path(__file__).resolve().parents[1] / "data" / "test.json").exists()
needs_data = pytest.mark.skipif(not HAVE_TEST, reason="run scripts/download_data.py first")


@needs_data
def test_load_test_split():
    exs = load_split("test")
    assert len(exs) == 1147
    ex = next(e for e in exs if e.id == "ETR/2016/page_23.pdf-2")
    assert ex.gold == 94.0 and ex.gold_program == "subtract(5829, 5735)" and ex.num_steps == 1
    assert sum(isinstance(e.gold, str) for e in exs) == 20          # the yes/no questions


@needs_data
def test_sample_is_deterministic():
    exs = load_split("test")
    a, b = sample(exs, 100), sample(list(reversed(exs)), 100)
    assert [e.id for e in a] == [e.id for e in b] and len(set(e.id for e in a)) == 100
    assert [e.id for e in sample(exs, 100, seed=1)] != [e.id for e in a]


def test_missing_split_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_split("dev", data_dir=tmp_path)
