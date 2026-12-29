"""Heuristics for weighted set cover.

The instances are sparse, with many candidate sets.  We use a randomized greedy
cover as a seed, then repeatedly destroy part of the cover and greedily repair
it.  The destroy/repair phase is a small large-neighborhood search; it is
particularly effective at replacing several mediocre sets with a better group.
"""

import heapq
import math
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n <= 0:
        return []

    items = []
    masks = []
    costs = []
    for s in sets:
        # Treat the item lists as mathematical sets, even if an input happens to
        # repeat an item.
        it = tuple(dict.fromkeys(s["items"]))
        items.append(it)
        mask = 0
        for x in it:
            mask |= 1 << x
        masks.append(mask)
        costs.append(s["cost"])

    full = (1 << n) - 1
    start = time.monotonic()
    try:
        tl = float(time_limit)
    except (TypeError, ValueError):
        tl = 4.0
    # Leave room for returning cleanly before an external timeout.
    budget = max(0.05, min(3.65, max(0.05, tl - 0.25)))
    deadline = start + budget

    # These mildly different powers produce useful diversity in the greedy
    # construction.  Raising the gain power slightly favors larger bundles,
    # while a sub-linear cost penalty avoids over-favoring tiny cheap sets.
    params = [
        (0.90, 0.75), (1.00, 0.85), (1.00, 0.95), (1.10, 0.95),
        (1.20, 1.05), (1.30, 1.20), (1.50, 1.25), (1.50, 1.50),
        (1.10, 0.75), (0.80, 0.80),
    ]
    denom = {}
    for _, r in params:
        if r not in denom:
            denom[r] = [float(c) ** r for c in costs]
    denom[1.0] = [float(c) for c in costs]

    rng = random.Random(873421 + n * 17 + m)

    def greedy_fill(hole, selected, alpha, q, r):
        """Cover hole using sets not already in selected; return added indices."""
        d = denom[r]
        added = []
        while hole:
            best = 0.0
            candidates = []
            for i, mask in enumerate(masks):
                if selected[i]:
                    continue
                gain = (mask & hole).bit_count()
                if not gain:
                    continue
                value = (gain ** q) / d[i]
                if value > best * 1.000001:
                    best = value
                    candidates = [i]
                elif value >= best * (1.0 - alpha):
                    candidates.append(i)
            if not candidates:
                return None
            i = rng.choice(candidates)
            selected[i] = 1
            added.append(i)
            hole &= ~masks[i]
        return added

    def prune(chosen):
        """Delete redundant sets, preferring to discard expensive ones."""
        cover_count = [0] * n
        for i in chosen:
            for x in items[i]:
                cover_count[x] += 1
        alive = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i in alive and all(cover_count[x] > 1 for x in items[i]):
                alive.remove(i)
                for x in items[i]:
                    cover_count[x] -= 1
        return list(alive)

    def total_cost(chosen):
        return sum(costs[i] for i in chosen)

    # Generate several greedy starting points.  Randomized near-ties and
    # different gain/cost powers make the population noticeably diverse.
    best_solution = None
    best_cost = float("inf")
    alphas = (0.0, 0.015, 0.035, 0.07, 0.11)
    for trial in range(24):
        if trial and time.monotonic() >= deadline - 0.25:
            break
        q, r = params[trial % len(params)]
        alpha = alphas[(trial * 3) % len(alphas)]
        selected = bytearray(m)
        hole = full
        chosen = []
        added = greedy_fill(hole, selected, alpha, q, r)
        if added is None:
            continue
        chosen.extend(added)
        chosen = prune(chosen)
        value = total_cost(chosen)
        if value < best_cost:
            best_solution, best_cost = chosen, value

    # In case of a very short time limit or unusual data, still construct a
    # feasible answer before attempting improvements.
    if best_solution is None:
        chosen = greedy_fill(full, bytearray(m), 0.0, 1.0, 1.0)
        if chosen is None:
            return list(range(m))
        best_solution = prune(chosen)
        best_cost = total_cost(best_solution)

    current = best_solution[:]
    current_cost = best_cost
    iteration = 0

    # Large-neighborhood search: remove a random subset (often biased toward
    # costly sets with few uniquely covered items), then repair the uncovered
    # elements with a randomized greedy pass.
    while time.monotonic() < deadline:
        selected = bytearray(m)
        cover_count = [0] * n
        for i in current:
            selected[i] = 1
            for x in items[i]:
                cover_count[x] += 1

        if len(current) < 3:
            break
        upper = min(50, max(2, len(current) // 2))
        k = rng.randint(2, upper)
        if rng.random() < 0.12:
            k = rng.randint(2, min(15, upper))

        if rng.random() < 0.62:
            # Weighted sampling without replacement (exponential keys).
            keys = []
            for i in current:
                private = sum(1 for x in items[i] if cover_count[x] == 1)
                weight = costs[i] / (max(1, private) ** 0.7)
                key = math.log(max(rng.random(), 1e-300)) / weight
                keys.append((key, i))
            removed = [i for _, i in heapq.nlargest(k, keys)]
        else:
            removed = rng.sample(current, k)

        for i in removed:
            selected[i] = 0
        kept = [i for i in current if selected[i]]
        hole = full
        for i in kept:
            hole &= ~masks[i]

        q, r = params[rng.randrange(len(params))]
        alpha = (0.0, 0.02, 0.05, 0.10)[rng.randrange(4)]
        patch = greedy_fill(hole, selected, alpha, q, r)
        iteration += 1
        if patch is None:
            continue

        candidate = prune(kept + patch)
        candidate_cost = total_cost(candidate)
        if candidate_cost < best_cost:
            best_solution = candidate
            best_cost = candidate_cost

        # A modest annealing probability lets the search cross local minima.
        if (candidate_cost <= current_cost or
                rng.random() < math.exp((current_cost - candidate_cost) / 14.0)):
            current = candidate
            current_cost = candidate_cost

        # Periodic restarts prevent the annealing walk from drifting too far
        # from its best point while retaining time to explore large changes.
        if iteration % 300 == 0 or current_cost > best_cost + 120:
            current = best_solution[:]
            current_cost = best_cost

    return best_solution
