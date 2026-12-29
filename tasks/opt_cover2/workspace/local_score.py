"""Score solver.py on the visible instances, the same way final grading scores hidden ones.

Usage: python local_score.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from problem import cost, valid

TIME_LIMIT = 4.0
GRACE = 1.0
HERE = Path(__file__).resolve().parent
RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from solver import solve
inst = json.load(open(sys.argv[2]))
inst = {k: v for k, v in inst.items() if k not in ("baseline", "best_known")}  # as in final grading
print("__RESULT__" + json.dumps(solve(inst, 4.0)))
"""

scores = []
for path in sorted((HERE / "instances").glob("*.json")):
    inst = json.loads(path.read_text())
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER, str(HERE), str(path)],
                           capture_output=True, text=True, timeout=TIME_LIMIT + GRACE)
        lines = [l for l in p.stdout.splitlines() if l.startswith("__RESULT__")]
        sol = json.loads(lines[-1][len("__RESULT__"):]) if lines else None
        err = None if lines else (p.stderr.strip().splitlines() or ["no result"])[-1]
    except subprocess.TimeoutExpired:
        sol, err = None, "timeout"
    if err is None and not valid(inst, sol):
        err = "invalid solution"
    if err:
        print(f"{path.name}: score 0 ({err})")
        scores.append(0.0)
        continue
    c = cost(inst, sol)
    s = 100.0 * (inst["baseline"] - c) / (inst["baseline"] - inst["best_known"])
    s = max(0.0, min(120.0, s))
    scores.append(s)
    print(f"{path.name}: cost {c:g} (baseline {inst['baseline']:g}, best known {inst['best_known']:g}) "
          f"-> score {s:.1f}  [{time.time() - t0:.1f}s]")
print(f"mean score: {sum(scores) / len(scores):.1f}")
