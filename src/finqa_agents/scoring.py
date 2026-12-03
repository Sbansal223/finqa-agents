"""Answer parsing and scoring for FinQA (execution accuracy with tolerance)."""
import re

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?|-?\.\d+")


def parse_answer(raw):
    """Turn a model answer into a float, 'yes'/'no', or None."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "yes" if raw else "no"
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().lower()
    if s in ("yes", "true"):
        return "yes"
    if s in ("no", "false"):
        return "no"
    neg = bool(re.match(r"^\(\s*[\d$]", s))  # accounting negatives like (32)
    s = s.replace("$", "").replace("%", "")
    m = _NUM.search(s)
    if not m:
        return None
    try:
        v = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    return -abs(v) if neg else v


def is_correct(pred, gold, rel_tol=0.01, abs_tol=1e-5):
    """FinQA gold stores percents as fractions (14% -> 0.1446), so also try pred/100 and pred*100.
    Correct if any scaled version is within 1% relative (or 1e-5 absolute, since gold is rounded to 5 decimals) of gold."""
    p = parse_answer(pred)
    g = parse_answer(gold)
    if p is None or g is None:
        return False
    if isinstance(g, str) or isinstance(p, str):
        return p == g
    for cand in (p, p / 100.0, p * 100.0):
        if abs(cand - g) <= max(rel_tol * abs(g), abs_tol):
            return True
    return False
