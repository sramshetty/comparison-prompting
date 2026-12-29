import math
import random
import time


def solve(instance, time_limit):
    """Heuristic weighted set cover using randomized greedy repair / large moves."""
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n <= 0:
        return []
    if not m:
        return []

    item_lists = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    for items in item_lists:
        mask = 0
        for x in items:
            mask |= 1 << x
        masks.append(mask)

    full = (1 << n) - 1
    # Leave a little margin for interpreter/process overhead after the deadline.
    try:
        budget = max(0.05, float(time_limit) - 0.12)
    except (TypeError, ValueError):
        budget = 3.7
    deadline = time.monotonic() + budget
    rng = random.Random(1)
    avg_size = sum(len(items) for items in item_lists) / max(1, m)
    # Slightly different destroy operators work best for the two density regimes.
    if n >= 1400:
        destroy_mode = 2
    elif avg_size >= 25:
        destroy_mode = 0
    else:
        destroy_mode = 3

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits ^= bit
        # Removing expensive redundant sets first tends to leave a cheaper cover.
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in item_lists[i]):
                for x in item_lists[i]:
                    counts[x] -= 1
                chosen.remove(i)
        return chosen, sum(costs[i] for i in chosen)

    def greedy(alpha, noise):
        uncovered = full
        chosen = []
        while uncovered:
            best_i = -1
            best_value = -1.0
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    denom = max(1e-9, costs[i]) ** alpha
                    value = gain / denom * rng.uniform(1.0 - noise, 1.0 + noise)
                    if value > best_value:
                        best_value = value
                        best_i = i
            if best_i < 0:
                return list(range(m)), sum(costs)
            chosen.append(best_i)
            uncovered &= ~masks[best_i]
        return prune(chosen)

    # A small collection of perturbed greedy covers gives the search good starts.
    current = None
    current_cost = float("inf")
    for _ in range(10):
        chosen, value = greedy(rng.uniform(0.78, 0.96), 0.08)
        if value < current_cost:
            current, current_cost = chosen, value
    best = current[:]
    best_cost = current_cost

    # Large-neighborhood search: remove part of a cover, greedily repair the holes,
    # and occasionally accept a worse cover to escape a local minimum.
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if rng.random() < 0.04:
            current = best[:]
            current_cost = best_cost

        k = rng.choices(
            [5, 10, 20, 30, 45, 60, 80, 110, 150],
            [7, 12, 20, 20, 15, 10, 8, 5, 3],
        )[0]
        k = min(k, max(1, len(current) - 1))

        mode = destroy_mode
        if mode == 0:
            removed = set(rng.sample(current, k))
        else:
            # Prefer to disturb costly sets and/or sets contributing little unique
            # coverage. This complements uniform destruction.
            counts = [0] * n
            for i in current:
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] += 1
                    bits ^= bit
            private = {
                i: sum(counts[x] == 1 for x in item_lists[i])
                for i in current
            }
            if mode == 1:
                weights = [max(1e-9, costs[i]) for i in current]
            elif mode == 2:
                weights = [max(1e-9, costs[i]) / (private[i] + 1) for i in current]
            else:
                weights = [1.0 / (private[i] + 1) for i in current]
            # Sequential weighted sampling without replacement.
            pool = list(current)
            pool_weights = list(weights)
            removed = set()
            for _ in range(min(k, len(pool) - 1)):
                total = sum(pool_weights)
                target = rng.random() * total
                accum = 0.0
                pos = len(pool_weights) - 1
                for p, weight in enumerate(pool_weights):
                    accum += weight
                    if accum >= target:
                        pos = p
                        break
                removed.add(pool.pop(pos))
                pool_weights.pop(pos)

        keep = [i for i in current if i not in removed]
        uncovered = full
        for i in keep:
            uncovered &= ~masks[i]
        candidate = keep[:]

        alpha = rng.uniform(0.65, 0.95)
        while uncovered:
            best_i = -1
            best_value = -1.0
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    denom = max(1e-9, costs[i]) ** alpha
                    value = gain / denom * rng.uniform(0.94, 1.06)
                    if value > best_value:
                        best_value = value
                        best_i = i
            if best_i < 0:
                break
            candidate.append(best_i)
            uncovered &= ~masks[best_i]

        # The input is feasible, but don't let a partial repair become the answer.
        if uncovered:
            continue
        candidate, value = prune(candidate)
        if value < best_cost:
            best = candidate[:]
            best_cost = value

        delta = value - current_cost
        temperature = 18.0 if iteration % 1000 < 800 else 40.0
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            current = candidate
            current_cost = value

    return best
