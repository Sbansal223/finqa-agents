"""Run model-written Python in a separate process with a timeout. The code must set a variable `answer`."""
import json
import subprocess
import sys
import tempfile
import textwrap

_WRAPPER = """
import json, math
{code}
try:
    _a = answer
except NameError:
    _a = None
if isinstance(_a, bool):
    _a = "yes" if _a else "no"
elif isinstance(_a, (int, float)):
    _a = float(_a)
elif _a is not None:
    _a = str(_a)
print("__ANSWER__" + json.dumps(_a))
"""


def run_python(code: str, timeout_s: float = 10.0) -> dict:
    """Returns {"ok": bool, "answer": float|str|None, "stdout": str, "error": str|None}."""
    src = _WRAPPER.format(code=textwrap.dedent(code))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "answer": None, "stdout": "", "error": f"timeout after {timeout_s}s"}
    out = r.stdout
    if r.returncode != 0 or "__ANSWER__" not in out:
        return {"ok": False, "answer": None, "stdout": out[-2000:], "error": (r.stderr or "no answer printed")[-2000:]}
    before, _, after = out.rpartition("__ANSWER__")
    ans = json.loads(after.strip().splitlines()[0])
    return {"ok": ans is not None, "answer": ans, "stdout": before[-2000:],
            "error": None if ans is not None else "code did not set `answer`"}
