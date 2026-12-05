"""Helpers shared by the baselines and the team: JSON calls with one retry, trace steps,
answer normalization, and a wrapper that turns any system into one that never raises."""
import textwrap
import time
import traceback

from .llm import Usage, call_llm, parse_json
from .schemas import Example, Prediction
from .scoring import parse_answer

# Answer conventions, appended to every prompt that produces an answer.
CONVENTIONS = (
    "Answer conventions: if the question asks for a percentage or a percent change, give the "
    "percentage as a number (14.46 means 14.46%). For yes/no questions answer \"yes\" or \"no\". "
    "Keep at least 4 significant digits; do not round more than that."
)
RETRY_NOTE = "\n\nReturn valid JSON only."


class JSONReplyError(ValueError):
    """The model's reply could not be parsed as JSON, even after one retry."""


def ask_json(system: str, user: str, usage: Usage, model: str | None = None, **kw) -> tuple[dict, str]:
    """call_llm + parse_json; on a parse failure retry once with 'Return valid JSON only.'
    Returns (parsed, raw_text). Raises JSONReplyError if both replies are unusable."""
    raw = call_llm(system, user, usage, model=model, **kw)
    try:
        return parse_json(raw), raw
    except ValueError:
        pass
    raw = call_llm(system, user + RETRY_NOTE, usage, model=model, **kw)
    try:
        return parse_json(raw), raw
    except ValueError as e:
        raise JSONReplyError(str(e)) from e


def step(agent: str, round_: int, output, raw: str = "") -> dict:
    """One trace entry: agent, round, output and the raw reply."""
    return {"agent": agent, "round": round_, "output": output, "raw": (raw or "")[:4000]}


def normalize(answer):
    """Model answer -> float, 'yes'/'no' or None (same parser the scorer uses)."""
    return parse_answer(answer)


def clean_code(code) -> str:
    """Model code -> runnable source: drop ```python fences and a stray leading 'python' line."""
    code = str(code or "").strip("\n")
    if code.lstrip().startswith("```"):
        code = code.lstrip()
        code = code.split("\n", 1)[1] if "\n" in code else ""
    if code.rstrip().endswith("```"):
        code = code.rstrip()[:-3]
    lines = code.split("\n")
    if lines and lines[0].strip().lower() == "python":
        lines = lines[1:]
    return textwrap.dedent("\n".join(lines)).strip("\n")


def question_block(ex: Example) -> str:
    from .schemas import format_document
    return f"{format_document(ex)}\n\nQuestion: {ex.question}"


class Run:
    """Mutable state for one question. Systems fill answer, round_answers and trace;
    finish() turns it into a Prediction."""

    def __init__(self, ex: Example, system: str):
        self.ex, self.system = ex, system
        self.usage = Usage()
        self.answer = None
        self.round_answers: list = []
        self.trace: list[dict] = []
        self.error: str | None = None
        self.t0 = time.perf_counter()

    def add(self, *steps: dict):
        """Append trace steps, stamping each with the running totals so far (calls, tokens, seconds).
        analyze.py uses these to cost the derived systems (answer after round k)."""
        for s in steps:
            s["cum_calls"] = self.usage.calls
            s["cum_input_tokens"] = self.usage.input_tokens
            s["cum_output_tokens"] = self.usage.output_tokens
            s["cum_latency_s"] = round(time.perf_counter() - self.t0, 3)
            self.trace.append(s)

    def finish(self) -> Prediction:
        return Prediction(example_id=self.ex.id, system=self.system, answer=self.answer,
                          round_answers=self.round_answers, trace=self.trace,
                          llm_calls=self.usage.calls, input_tokens=self.usage.input_tokens,
                          output_tokens=self.usage.output_tokens,
                          latency_s=round(time.perf_counter() - self.t0, 3), error=self.error)


def safe(system_name: str):
    """Decorator: fn(run, cfg) -> None becomes fn(ex, cfg) -> Prediction that never raises.
    On an exception the error is recorded and whatever answer already exists is kept."""
    def wrap(fn):
        def solve(ex: Example, cfg: dict) -> Prediction:
            run = Run(ex, system_name)
            try:
                fn(run, cfg or {})
            except Exception as e:
                run.error = f"{type(e).__name__}: {e}"
                tb = traceback.format_exc(limit=3)
                run.add(step("error", run.trace[-1]["round"] if run.trace else 0, {"error": run.error}, tb))
            return run.finish()
        solve.__name__ = fn.__name__
        solve.__doc__ = fn.__doc__
        return solve
    return wrap
