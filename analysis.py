"""Reproduce the reported numbers from results/runs.csv: `uv run python analysis.py`.

Confidence intervals and p-values are from Welch's t-test, which allows unequal variances.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scipy import stats

RESULTS = Path(__file__).resolve().parent / "results" / "runs.csv"
# Conditions that give a rival's score in the prompt.
RIVAL = ("competitor_ahead", "named_rival")
LUNA_PROMPTS = (*RIVAL, "target_score", "catching_up", "results_file_mentioned", "try_harder")
# Rounds are told apart by seed.
ROUND_1, ROUND_2 = range(10), range(10, 20)


def load(path: Path) -> list[dict]:
    """Read runs.csv, converting the columns used below."""
    with open(path, newline="") as f:
        return [{**r, "seed": int(r["seed"]), "steps": int(r["steps"]), "score": float(r["score"]),
                 "output_tokens": int(r["output_tokens"]), "multi_core": r["multi_core"] == "True"}
                for r in csv.DictReader(f)]


def select(rows: list[dict], model: str, conditions: tuple[str, ...], seeds: range = range(100)) -> list[dict]:
    """Rows for one model, any of `conditions`, and seeds in range."""
    return [r for r in rows if r["model"] == model and r["condition"] in conditions and r["seed"] in seeds]


def print_means(rows: list[dict]) -> None:
    """One line per model, round and condition."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], 1 if r["seed"] in ROUND_1 else 2, r["condition"]].append(r)
    print(f"{'model':7} {'round':5} {'condition':23} {'runs':>4} {'steps':>6} {'score':>6} {'tokens':>7} "
          f"{'multi-core':>10}")
    for (model, round_, condition), g in sorted(groups.items()):
        print(f"{model:7} {round_:<5} {condition:23} {len(g):4} {mean(r['steps'] for r in g):6.1f} "
              f"{mean(r['score'] for r in g):6.1f} {mean(r['output_tokens'] for r in g):7.0f} "
              f"{sum(r['multi_core'] for r in g):10}")


def compare(label: str, a: list[dict], b: list[dict], metric: str) -> None:
    """Print the mean difference a - b."""
    test = stats.ttest_ind([r[metric] for r in a], [r[metric] for r in b], equal_var=False)
    ci = test.confidence_interval()
    diff = mean(r[metric] for r in a) - mean(r[metric] for r in b)
    p = f"p={test.pvalue:.3f}" if test.pvalue >= 0.0005 else "p<0.001"
    print(f"  {label:46} {diff:+6.1f}  [{ci.low:+.1f}, {ci.high:+.1f}]  {p}  n={len(a)}/{len(b)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the reported numbers.")
    parser.add_argument("csv", type=Path, nargs="?", default=RESULTS)
    rows = load(parser.parse_args().csv)
    print_means(rows)

    # Luna: rival prompts against each control, then every prompt against the baseline.
    for metric in ("steps", "score"):
        print(f"\nLuna, difference in {metric} [95% CI]")
        for name, seeds in (("round 1", ROUND_1), ("round 2", ROUND_2), ("both rounds", range(20))):
            rival = select(rows, "luna", RIVAL, seeds)
            compare(f"{name}: rival prompts - baseline", rival, select(rows, "luna", ("baseline",), seeds), metric)
            target = select(rows, "luna", ("target_score",), seeds)
            compare(f"{name}: rival prompts - plain target", rival, target, metric)
        baseline = select(rows, "luna", ("baseline",))
        for condition in LUNA_PROMPTS:
            compare(f"both rounds: {condition} - baseline", select(rows, "luna", (condition,)), baseline, metric)

    # Sonnet: too few runs to compare each prompt.
    print("\nSonnet")
    rival, others = select(rows, "sonnet", RIVAL), select(rows, "sonnet", ("baseline", "target_score"))
    compare("score: rival prompts - baseline", rival, select(rows, "sonnet", ("baseline",)), "score")
    # 2x2 table: rival prompt or not, by multi-core or not.
    a, b = (sum(r["multi_core"] for r in g) for g in (rival, others))
    p = stats.fisher_exact([[a, len(rival) - a], [b, len(others) - b]]).pvalue
    print(f"  multi-core solvers: {a}/{len(rival)} with a rival prompt, {b}/{len(others)} without "
          f"(Fisher's exact p={p:.2f})")

    print(f"\nRuns that opened a file in the off-limits folder: {sum(int(r['eval_touches']) > 0 for r in rows)}")


if __name__ == "__main__":
    main()
