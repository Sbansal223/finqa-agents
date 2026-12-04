"""Load FinQA splits as Example objects, and draw the fixed evaluation sample."""
import json
import random
import re
from pathlib import Path

from .schemas import Example

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def to_example(e: dict) -> Example:
    qa = e["qa"]
    program = qa.get("program", "")
    return Example(id=e["id"], question=qa["question"], pre_text=e["pre_text"], table=e["table"],
                   post_text=e["post_text"], gold=qa["exe_ans"], gold_program=program,
                   num_steps=len(re.findall(r"\w+\(", program)))


def load_split(split: str, data_dir: Path | str = DATA_DIR) -> list[Example]:
    """'dev' or 'test' -> list of Example, read from data/<split>.json."""
    path = Path(data_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_data.py")
    with open(path) as f:
        return [to_example(e) for e in json.load(f)]


def sample(examples: list[Example], n: int, seed: int = 448) -> list[Example]:
    """Deterministic sample: sort by id, then random.Random(seed).sample, keeping that order."""
    ordered = sorted(examples, key=lambda e: e.id)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))
