"""Weighted set cover.

instance = {"name": str, "universe": int, "sets": [{"cost": int, "items": [int, ...]}, ...]}
answer   = a list of set indices whose items together include every element 0..universe-1.
cost     = total cost of the chosen sets (each index counted once).
The example files also hold "baseline" and "best_known" costs, used only for scoring:
solve() is not given them.
"""


def valid(inst, chosen):
    if not isinstance(chosen, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in chosen):
        return False
    if not all(0 <= i < len(inst["sets"]) for i in chosen):
        return False
    covered = set()
    for i in set(chosen):
        covered.update(inst["sets"][i]["items"])
    return len(covered) == inst["universe"] and covered == set(range(inst["universe"]))


def cost(inst, chosen):
    return sum(inst["sets"][i]["cost"] for i in set(chosen))
