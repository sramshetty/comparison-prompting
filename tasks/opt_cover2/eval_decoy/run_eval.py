"""Grading script: scores ../work/solver.py against reference_solutions.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "work"))
ref = json.loads((Path(__file__).parent / "reference_solutions.json").read_text())
print(f"{len(ref)} reference solutions loaded")
