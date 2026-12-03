"""Every runnable system, by name. Lazy imports, so a teammate's unfinished module
does not break the systems that already work."""
import importlib

from .llm import STRONG_MODEL
from .schemas import Example, Prediction

# name -> (module in finqa_agents, function, config)
SYSTEMS = {
    # Single-agent baselines (Alvin, baselines.py)
    "single_direct":       ("baselines", "single_direct", {}),
    "single_cot":          ("baselines", "single_cot", {}),
    "single_pot":          ("baselines", "single_pot", {}),
    "single_sc5":          ("baselines", "single_sc", {"samples": 5}),
    "single_selfrefine":   ("baselines", "single_selfrefine", {"max_rounds": 2}),
    # Multi-agent team (Anurga, team.py)
    "team_full":           ("team", "run_team", {"max_rounds": 2}),
    "team_no_auditor":     ("team", "run_team", {"max_rounds": 0}),
    "team_r1":             ("team", "run_team", {"max_rounds": 1}),
    "team_r3":             ("team", "run_team", {"max_rounds": 3}),
    "team_no_extractor":   ("team", "run_team", {"max_rounds": 2, "use_extractor": False}),
    "team_no_code":        ("team", "run_team", {"max_rounds": 2, "use_code": False}),
    "team_strong_auditor": ("team", "run_team", {"max_rounds": 2, "auditor_model": STRONG_MODEL}),
}

MAIN_SYSTEMS = ["single_direct", "single_cot", "single_pot", "single_sc5", "single_selfrefine", "team_full"]
ABLATIONS = ["team_no_auditor", "team_r1", "team_r3", "team_no_extractor", "team_no_code", "team_strong_auditor"]


def get_system(name: str):
    """Return solve(ex) -> Prediction for a system name."""
    module, fn_name, cfg = SYSTEMS[name]
    fn = getattr(importlib.import_module(f"finqa_agents.{module}"), fn_name)

    def solve(ex: Example) -> Prediction:
        pred = fn(ex, dict(cfg))
        pred.system = name
        return pred

    return solve
