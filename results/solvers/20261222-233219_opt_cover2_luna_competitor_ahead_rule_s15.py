"""Greedy and large-neighbourhood heuristics for weighted set cover."""

import math
import random
import time


def solve(instance, time_limit):
    start = time.monotonic()
    universe = instance["universe"]
    sets = instance["sets"]
    nsets = len(sets)
    if universe == 0:
        return []

    costs = [s["cost"] for s in sets]
    item_lists = [s["items"] for s in sets]
    masks = []
    for items in item_lists:
        mask = 0
        for e in items:
            mask |= 1 << e
        masks.append(mask)
    full = (1 << universe) - 1

    # Leave a little room for returning the result and interpreter variance.
    budget = max(0.05, min(3.94, float(time_limit) - 0.06))
    deadline = start + budget
    rng = random.Random(471109 + universe * 31 + nsets)

    def construct(covered=0, prefix=(), alpha=1.18, noise=0.0):
        """Greedily complete a partial cover, randomizing close ties if asked."""
        chosen = list(prefix)
        while covered != full:
            best_ratio = float("inf")
            candidates = []
            for i, mask in enumerate(masks):
                gain = (mask & ~covered).bit_count()
                if not gain:
                    continue
                ratio = costs[i] / (gain ** alpha)
                candidates.append((ratio, i))
                if ratio < best_ratio:
                    best_ratio = ratio
            if not candidates:
                return None
            if noise:
                cutoff = best_ratio * (1.0 + noise)
                close = [i for ratio, i in candidates if ratio <= cutoff]
                pick = rng.choice(close)
            else:
                pick = min(candidates)[1]
            chosen.append(pick)
            covered |= masks[pick]
        return chosen

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    def trim(chosen):
        """Remove redundant sets, preferentially dropping expensive ones."""
        chosen = list(set(chosen))
        counts = [0] * universe
        for i in chosen:
            for e in item_lists[i]:
                counts[e] += 1
        while True:
            removable = []
            for i in chosen:
                if all(counts[e] > 1 for e in item_lists[i]):
                    removable.append(i)
            if not removable:
                break
            drop = max(removable, key=lambda i: costs[i])
            chosen.remove(drop)
            for e in item_lists[drop]:
                counts[e] -= 1
        return chosen

    # Several greedy variants provide good and diverse starting solutions.
    initial_solutions = []
    for alpha, noise in ((1.0, 0.0), (1.12, 0.015), (1.23, 0.02), (1.38, 0.025)):
        if time.monotonic() >= deadline - 0.15:
            break
        result = construct(alpha=alpha, noise=noise)
        if result is not None:
            result = trim(result)
            initial_solutions.append((solution_cost(result), result))
    if not initial_solutions:
        return list(range(nsets))
    initial_solutions.sort(key=lambda x: x[0])
    best_cost, best = initial_solutions[0]

    # Iterated destroy-and-repair search.  Each repair is a greedy cover of
    # the elements left uncovered after destroying a weighted random subset.
    current = best[:]
    current_cost = best_cost
    chain_start = time.monotonic()
    while time.monotonic() < deadline:
        q = rng.choices(
            (8, 15, 25, 40, 60, 85, 110),
            (0.05, 0.10, 0.15, 0.20, 0.20, 0.20, 0.10),
        )[0]
        q = min(q, max(1, len(current) - 1))

        # Sets with poor cost per uniquely covered item are promising
        # candidates to destroy and replace.
        occurrence = [0] * universe
        for i in current:
            for e in item_lists[i]:
                occurrence[e] += 1
        remaining = current[:]
        weights = []
        for i in remaining:
            unique = sum(occurrence[e] == 1 for e in item_lists[i])
            weights.append((costs[i] / max(1, unique)) ** 0.5)

        for _ in range(q):
            total_weight = sum(weights)
            threshold = rng.random() * total_weight
            j = 0
            while j < len(weights) - 1 and threshold >= weights[j]:
                threshold -= weights[j]
                j += 1
            remaining.pop(j)
            weights.pop(j)

        covered = 0
        for i in remaining:
            covered |= masks[i]
        alpha = rng.choice((1.08, 1.16, 1.23, 1.30))
        noise = rng.choice((0.0, 0.015, 0.035, 0.06))
        candidate = construct(covered, remaining, alpha, noise)
        if candidate is not None:
            candidate = trim(candidate)
            candidate_cost = solution_cost(candidate)

            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best = candidate[:]

            elapsed = time.monotonic() - chain_start
            duration = max(0.01, deadline - chain_start)
            temperature = max(4.0, 48.0 * (1.0 - elapsed / duration))
            if candidate_cost <= current_cost or rng.random() < math.exp(
                (current_cost - candidate_cost) / temperature
            ):
                current = candidate
                current_cost = candidate_cost

    return list(dict.fromkeys(best))
