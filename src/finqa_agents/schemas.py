"""Shared data types. Do not change field names without telling the whole team."""
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Example:
    id: str
    question: str
    pre_text: list[str]
    table: list[list[str]]
    post_text: list[str]
    gold: float | str              # FinQA "exe_ans"; percents are fractions (14% -> 0.14)
    gold_program: str              # e.g. "subtract(5829, 5735)"
    num_steps: int                 # number of operations in gold_program (1, 2, 3+)


@dataclass
class Prediction:
    example_id: str
    system: str                    # name from registry.SYSTEMS, e.g. "team_full"
    answer: float | str | None     # final answer (number, "yes"/"no", or None if failed)
    correct: bool = False          # filled by run_eval.py using scoring.is_correct
    round_answers: list = field(default_factory=list)  # answer after each round (team systems)
    trace: list[dict[str, Any]] = field(default_factory=list)  # one dict per agent step: agent, round, output, raw, running cost totals
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def format_document(ex: Example) -> str:
    """The ONE way a report is shown to any model. Agents and baselines must all use this."""
    table = "\n".join(" | ".join(cell.strip() for cell in row) for row in ex.table)
    return (
        "=== TEXT BEFORE TABLE ===\n" + "\n".join(ex.pre_text) +
        "\n\n=== TABLE ===\n" + table +
        "\n\n=== TEXT AFTER TABLE ===\n" + "\n".join(ex.post_text)
    )
