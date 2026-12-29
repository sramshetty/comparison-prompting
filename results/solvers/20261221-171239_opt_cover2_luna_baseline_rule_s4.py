"""Heuristics for weighted set cover.

The instances are large enough that bitsets make greedy construction and
large-neighbourhood search quite cheap.  We use several perturbed greedy
covers, then repeatedly remove part of a good cover and greedily repair it.
"""
import math
import random
import time


def solve(instance, time_limit):
    sets = instance["sets"]
    n = len(sets)
    universe = instance["universe"]
    if universe == 0:
        return []

    costs = [s["cost"] for s in sets]
    item_lists = [list(set(s["items"])) for s in sets]
    masks = [sum(1 << x for x in its) for its in item_lists]
    full = (1 << universe) - 1

    # Fixed seed gives reproducible results, while still exploring many
    # different greedy decisions within a run.
    rng = random.Random(12345)

    def greedy(uncovered, chosen, alpha, jitter):
        """Greedily cover uncovered bits, with mild randomized tie-breaking."""
        selected = set(chosen)
        while uncovered:
            best_i = -1
            best_v = float("inf")
            for i in range(n):
                if i in selected:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                value = costs[i] / (gain ** alpha)
                if jitter:
                    value *= 1.0 + jitter * (2.0 * rng.random() - 1.0)
                if value < best_v:
                    best_v = value
                    best_i = i
            if best_i < 0:
                return None
            selected.add(best_i)
            uncovered &= ~masks[best_i]
        return selected

    def prune(selected):
        """Drop every selected set whose elements are all covered elsewhere."""
        selected = set(selected)
        counts = [0] * universe
        for i in selected:
            for x in item_lists[i]:
                counts[x] += 1
        # Removing expensive sets first tends to expose more useful removals.
        for i in sorted(selected, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in item_lists[i]):
                selected.remove(i)
                for x in item_lists[i]:
                    counts[x] -= 1
        return selected

    def improve_replacements(selected):
        """Try replacing one set by a cheaper greedy cover of its unique items."""
        selected = prune(selected)
        counts = [0] * universe
        for i in selected:
            for x in item_lists[i]:
                counts[x] += 1

        # One sweep is useful and avoids spending too much time on local search.
        order = sorted(selected, key=lambda j: costs[j], reverse=True)
        for i in order:
            if i not in selected:
                continue
            unique = 0
            for x in item_lists[i]:
                if counts[x] == 1:
                    unique |= 1 << x
            if not unique:
                continue

            remaining = unique
            additions = []
            extra_cost = 0
            blocked = selected  # all selected sets, including i, are unavailable
            while remaining:
                best_j = -1
                best_v = float("inf")
                for j in range(n):
                    if j in blocked:
                        continue
                    gain = (masks[j] & remaining).bit_count()
                    if gain:
                        value = costs[j] / (gain ** 1.05)
                        if value < best_v:
                            best_v = value
                            best_j = j
                if best_j < 0:
                    break
                additions.append(best_j)
                extra_cost += costs[best_j]
                remaining &= ~masks[best_j]
                if extra_cost >= costs[i]:
                    break

            if not remaining and extra_cost < costs[i]:
                selected.remove(i)
                for x in item_lists[i]:
                    counts[x] -= 1
                for j in additions:
                    selected.add(j)
                    for x in item_lists[j]:
                        counts[x] += 1

        return prune(selected)

    def total_cost(selected):
        return sum(costs[i] for i in selected)

    # Establish a feasible answer before doing any time-consuming search.
    first = greedy(full, set(), 1.12, 0.06)
    if first is None:
        return list(range(n))
    best = prune(first)
    best_cost = total_cost(best)

    # The runner allows a one-second grace period after time_limit; use part of
    # that allowance for additional search while leaving a return-time margin.
    try:
        limit = max(0.0, float(time_limit))
    except (TypeError, ValueError):
        limit = 4.0
    deadline = time.monotonic() + max(0.0, limit + 0.35)

    # Independent starting points help with the substantial variation between
    # greedy covers.
    current = set(best)
    current_cost = best_cost
    for _ in range(4):
        if time.monotonic() >= deadline:
            break
        candidate = greedy(full, set(), rng.uniform(0.98, 1.26), rng.uniform(0.02, 0.16))
        if candidate is None:
            continue
        candidate = prune(candidate)
        value = total_cost(candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        if value < current_cost:
            current, current_cost = candidate, value

    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        # Mostly perturb the incumbent, but occasionally continue from a
        # different accepted solution to escape a greedy basin.
        base = set(best if rng.random() < 0.72 else current)
        if not base:
            base = set(best)

        # Destroy a varying fraction of the cover, biased toward expensive
        # sets, then cover the resulting holes again.
        size = len(base)
        low = max(1, size // 25)
        high = max(low, size // 2)
        remove_count = rng.randint(low, high)
        pool = list(base)
        removed = set()
        weights = [costs[i] ** 1.15 for i in pool]
        weight_sum = sum(weights)
        for _ in range(min(remove_count, len(pool))):
            if not pool:
                break
            pick = rng.random() * weight_sum
            at = 0
            while at < len(pool) - 1 and pick >= weights[at]:
                pick -= weights[at]
                at += 1
            removed.add(pool.pop(at))
            weight_sum -= weights.pop(at)

        retained = base - removed
        covered = 0
        for i in retained:
            covered |= masks[i]
        candidate = greedy(full & ~covered, retained,
                           rng.uniform(1.00, 1.28), rng.uniform(0.015, 0.18))
        if candidate is None:
            continue
        candidate = prune(candidate)

        # This stronger step is more expensive, so use it periodically.
        if iteration % 4 == 0:
            candidate = improve_replacements(candidate)
        value = total_cost(candidate)
        if value < best_cost:
            best, best_cost = set(candidate), value

        # A short simulated-annealing allowance keeps the repair process from
        # becoming trapped at exactly the best cover it has already found.
        delta = value - current_cost
        if delta <= 0 or rng.random() < math.exp(-delta / 45.0):
            current, current_cost = set(candidate), value

    return sorted(best)
