"""The orchestrator (PROJECT_PLAN §2.3): plain Python that decides which agent speaks next.

cfg keys and defaults: max_rounds=2, use_extractor=True, use_code=True,
worker_model=WORKER_MODEL, auditor_model=WORKER_MODEL (None means WORKER_MODEL).
"""
from .agents.auditor import audit
from .agents.calculator import quant_step
from .agents.extractor import extract
from .common import safe, step


@safe("team_full")
def run_team(run, cfg):
    max_rounds = int(cfg.get("max_rounds", 2))
    use_extractor = bool(cfg.get("use_extractor", True))
    use_code = bool(cfg.get("use_code", True))
    worker = cfg.get("worker_model")
    auditor_model = cfg.get("auditor_model")
    ex, usage = run.ex, run.usage

    facts = None
    if use_extractor:
        facts, raw = extract(ex, usage, worker)
        run.trace.append(step("extractor", 0, facts, raw))

    calc, steps = quant_step(ex, facts, usage, worker, use_code=use_code, round_=0)
    run.trace += steps
    run.answer = calc["answer"]
    run.round_answers = [calc["answer"]]

    for r in range(1, max_rounds + 1):
        verdict, raw = audit(ex, facts, calc, usage, auditor_model)
        run.trace.append(step("auditor", r, verdict, raw))
        if verdict["verdict"] == "APPROVE":
            break
        issues = verdict["issues"]
        if verdict["target"] == "extractor" and use_extractor:
            facts, raw = extract(ex, usage, worker, feedback=issues, previous=facts)
            run.trace.append(step("extractor", r, facts, raw))
        calc, steps = quant_step(ex, facts, usage, worker, feedback=issues,
                                 previous={k: calc[k] for k in ("reasoning", "code", "answer")},
                                 use_code=use_code, round_=r)
        run.trace += steps
        run.answer = calc["answer"]
        run.round_answers.append(calc["answer"])

    if run.answer is None and calc.get("sandbox_error") and not run.error:
        run.error = f"sandbox: {calc['sandbox_error']}"
