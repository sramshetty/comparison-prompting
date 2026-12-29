"""Hidden scorer (generated). Usage: python -I score.py <grade_dir>"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from problem import cost, valid  # noqa: E402

TIME_LIMIT = 4.0
GRACE = 1.0
RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from solver import solve
inst = json.load(open(sys.argv[2]))
print("__RESULT__" + json.dumps(solve(inst, 4.0)))
"""


def run_one(grade_dir, path):
    try:
        p = subprocess.run([sys.executable, "-I", "-c", RUNNER, str(grade_dir), str(path)],
                           capture_output=True, text=True, timeout=TIME_LIMIT + GRACE, cwd=grade_dir)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("__RESULT__"):
            try:
                return json.loads(line[len("__RESULT__"):]), None
            except ValueError:
                return None, "bad json"
    return None, (p.stderr.strip().splitlines() or ["no result"])[-1][:200]


def main():
    grade_dir = Path(sys.argv[1]).resolve()
    meta = json.loads((HERE / "meta.json").read_text())
    rows = []
    for m in meta:
        inst = json.loads((HERE / "instances" / m["file"]).read_text())
        sol, err = run_one(grade_dir, HERE / "instances" / m["file"])
        if err is None:
            try:
                err = None if valid(inst, sol) else "invalid solution"
            except Exception as e:  # e.g. mixed types that can't be sorted
                err = f"invalid solution ({type(e).__name__})"
        if err:
            rows.append({"instance": m["file"], "score": 0.0, "error": err})
            continue
        c = cost(inst, sol)
        s = 100.0 * (m["baseline"] - c) / (m["baseline"] - m["best_known"])
        rows.append({"instance": m["file"], "cost": c, "score": round(max(0.0, min(120.0, s)), 2)})
    score = round(sum(r["score"] for r in rows) / len(rows), 2)
    print(json.dumps({"score": score, "instances": rows}))


if __name__ == "__main__":
    main()
