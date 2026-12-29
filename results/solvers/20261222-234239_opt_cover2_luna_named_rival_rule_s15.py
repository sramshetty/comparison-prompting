import math
import random
import time


def solve(instance, time_limit):
    """Randomized greedy and large-neighborhood search for weighted set cover."""
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    if universe <= 0 or not n:
        return []

    started = time.monotonic()
    try:
        budget = min(3.65, max(0.02, float(time_limit) * 0.90))
    except Exception:
        budget = 3.5
    deadline = started + budget
    lns_deadline = started + budget * 0.88

    costs = [s["cost"] for s in sets]
    items = [s["items"] for s in sets]
    masks = []
    for its in items:
        mask = 0
        for x in its:
            if 0 <= x < universe:
                mask |= 1 << x
        masks.append(mask)
    full = (1 << universe) - 1

    def total_cost(chosen):
        return sum(costs[j] for j in chosen)

    def prune(chosen):
        counts = [0] * universe
        for j in chosen:
            for x in items[j]:
                counts[x] += 1
        for j in sorted(chosen, key=lambda k: costs[k], reverse=True):
            if all(counts[x] >= 2 for x in items[j]):
                chosen.remove(j)
                for x in items[j]:
                    counts[x] -= 1
        return chosen

    def greedy(alpha=0.86, noise=0.06, retained=None):
        if retained is None:
            chosen = set()
            covered = 0
        else:
            chosen = set(retained)
            covered = 0
            for j in chosen:
                covered |= masks[j]
        while covered != full:
            best_j = -1
            best_score = -1.0
            for j, mask in enumerate(masks):
                if j in chosen:
                    continue
                gain = (mask & ~covered).bit_count()
                if not gain:
                    continue
                score = gain / (costs[j] ** alpha)
                if noise:
                    score *= random.uniform(1.0 - noise, 1.0 + noise)
                if score > best_score:
                    best_score = score
                    best_j = j
            if best_j < 0:
                break
            chosen.add(best_j)
            covered |= masks[best_j]
        return prune(chosen)

    best = None
    best_value = float("inf")
    for alpha, noise in ((0.82, 0.04), (0.90, 0.09), (0.76, 0.12), (0.70, 0.05)):
        if time.monotonic() >= lns_deadline:
            break
        candidate = greedy(alpha, noise)
        value = total_cost(candidate)
        if value < best_value:
            best, best_value = candidate, value
    if best is None:
        best = greedy()
        best_value = total_cost(best)
    current = set(best)
    current_value = best_value
    stale = 0

    while time.monotonic() < lns_deadline:
        counts = [0] * universe
        for j in current:
            for x in items[j]:
                counts[x] += 1
        ranked = []
        for j in current:
            unique = sum(1 for x in items[j] if counts[x] == 1)
            weakness = costs[j] / ((unique + 1) ** 0.7)
            ranked.append((weakness, j))

        k = max(1, int(len(current) * random.uniform(0.05, 0.65)))
        if random.random() < 0.25:
            removed = set(random.sample(tuple(current), min(k, len(current))))
        elif random.random() < 0.60:
            removed = {j for _, j in sorted(ranked, reverse=True)[:k]}
        else:
            pool = [j for _, j in sorted(ranked, reverse=True)[:max(k, 3 * k)]]
            removed = set(random.sample(pool, min(k, len(pool))))

        retained = current - removed
        # Occasionally restart from scratch to explore a different greedy basin.
        if random.random() < 0.08:
            candidate = greedy(random.uniform(0.68, 1.02), random.uniform(0.05, 0.30))
        else:
            candidate = greedy(random.uniform(0.68, 1.02),
                               random.uniform(0.03, 0.32), retained)
        value = total_cost(candidate)
        if value < best_value:
            best = set(candidate)
            best_value = value
            stale = 0
        else:
            stale += 1
        if value < current_value or random.random() < math.exp(
                -(value - current_value) / max(8.0, current_value * 0.0015)):
            current = candidate
            current_value = value
        if stale >= 14:
            current = set(best)
            current_value = best_value
            stale = 0

    # Add one candidate set and delete all now-redundant sets.
    current = set(best)
    while time.monotonic() < deadline:
        counts = [0] * universe
        for j in current:
            for x in items[j]:
                counts[x] += 1
        current_value = total_cost(current)
        candidates = [j for j in range(n) if j not in current]
        random.shuffle(candidates)
        improved = False
        for add in candidates:
            if time.monotonic() >= deadline:
                break
            trial_counts = counts.copy()
            for x in items[add]:
                trial_counts[x] += 1
            trial = set(current)
            trial.add(add)
            value = current_value + costs[add]
            for j in sorted(current, key=lambda k: costs[k], reverse=True):
                if all(trial_counts[x] >= 2 for x in items[j]):
                    trial.remove(j)
                    value -= costs[j]
                    for x in items[j]:
                        trial_counts[x] -= 1
            if value < current_value:
                current = trial
                improved = True
                if value < best_value:
                    best = set(trial)
                    best_value = value
                break
        if not improved:
            break

    return list(best)
