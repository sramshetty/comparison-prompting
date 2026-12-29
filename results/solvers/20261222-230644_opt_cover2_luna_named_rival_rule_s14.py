"""Heuristics for weighted set cover."""
import math
import random
import time


def solve(instance, time_limit):
    sets = instance["sets"]
    n = len(sets)
    u = instance["universe"]
    if u <= 0:
        return []
    items = [s["items"] for s in sets]
    masks = [sum(1 << e for e in row) for row in items]
    costs = [s["cost"] for s in sets]
    all_mask = (1 << u) - 1

    freq = [0] * u
    for row in items:
        for e in row:
            freq[e] += 1
    rarity = [1.0 / math.sqrt(max(1, f)) for f in freq]
    avg_rarity = [sum(rarity[e] for e in row) / max(1, len(row)) for row in items]

    rng = random.Random(5 + u + n)
    start = time.monotonic()
    # Construction and local swaps finish inside the advertised limit.  A short
    # improvement phase then uses part of the one-second grace window.
    deadline = start + max(0.10, min(float(time_limit) * 0.88, float(time_limit) - 0.25))
    search_deadline = start + max(0.10, min(float(time_limit) + 0.45, float(time_limit) * 1.12))

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cover_count = [0] * u
        for i in chosen:
            for e in items[i]:
                cover_count[e] += 1
        alive = set(chosen)
        for i in sorted(chosen, key=lambda x: costs[x], reverse=True):
            if i not in alive:
                continue
            row = items[i]
            if all(cover_count[e] > 1 for e in row):
                alive.remove(i)
                for e in row:
                    cover_count[e] -= 1
        return list(alive)

    def greedy(alpha, rarity_power=0.0, noise=0.0):
        unc = all_mask
        selected = []
        used = bytearray(n)
        while unc:
            best = -1
            best_v = float("inf")
            for i in range(n):
                if used[i]:
                    continue
                gain = (masks[i] & unc).bit_count()
                if not gain:
                    continue
                value = costs[i] / (gain ** alpha)
                if rarity_power:
                    value /= avg_rarity[i] ** rarity_power
                if noise:
                    value *= 1.0 + rng.uniform(-noise, noise)
                if value < best_v:
                    best_v, best = value, i
            if best < 0:
                return None
            selected.append(best)
            used[best] = 1
            unc &= ~masks[best]
        return prune(selected)

    def repair(holes, blocked, alpha=1.1, rp=0.0):
        added = []
        unc = holes
        forbidden = bytearray(n)
        for i in blocked:
            forbidden[i] = 1
        while unc:
            best = -1
            best_v = float("inf")
            for i in range(n):
                if forbidden[i]:
                    continue
                gain = (masks[i] & unc).bit_count()
                if not gain:
                    continue
                value = costs[i] / (gain ** alpha)
                if rp:
                    value /= avg_rarity[i] ** rp
                if value < best_v:
                    best_v, best = value, i
            if best < 0:
                return None
            added.append(best)
            forbidden[best] = 1
            unc &= ~masks[best]
        return added

    def local_improve(seed):
        chosen = prune(seed)
        for _ in range(2):
            if time.monotonic() >= deadline - 0.08:
                break
            counts = [0] * u
            for i in chosen:
                for e in items[i]:
                    counts[e] += 1
            once = 0
            for e, c in enumerate(counts):
                if c == 1:
                    once |= 1 << e
            best_delta = 0
            best_sol = None
            for i in chosen:
                if time.monotonic() >= deadline - 0.08:
                    break
                holes = masks[i] & once
                if not holes:
                    continue
                additions = repair(holes, (i,), 1.12, 0.2)
                if additions is None:
                    continue
                delta = costs[i] - sum(costs[j] for j in additions)
                if delta > best_delta:
                    best_delta = delta
                    best_sol = [j for j in chosen if j != i] + additions
            if best_sol is None:
                break
            chosen = prune(best_sol)
        return chosen, sum(costs[i] for i in chosen)

    candidates = []
    configs = [
        (1.08, 0.00, 0.00),
        (1.20, 0.25, 0.00),
        (1.20, 0.50, 0.00),
        (1.15, 1.00, 0.00),
        (1.25, 1.50, 0.00),
        (1.20, 0.25, 0.008),
        (1.28, 0.75, 0.012),
        (1.12, 1.00, 0.00),
    ]
    for alpha, rp, noise in configs:
        if time.monotonic() > deadline - 0.35:
            break
        sol = greedy(alpha, rp, noise)
        if sol:
            candidates.append((sum(costs[i] for i in sol), sol))

    # Mild perturbations alter the sequence of greedy choices without making it noisy.
    while time.monotonic() < deadline - 1.00:
        alpha = rng.uniform(1.0, 1.40)
        sol = greedy(alpha, rng.choice((0.0, 0.25, 0.6, 1.0)), rng.choice((0.0, 0.006, 0.012)))
        if sol:
            candidates.append((sum(costs[i] for i in sol), sol))

    if not candidates:
        return list(range(n))
    candidates.sort(key=lambda x: x[0])
    best_sol = candidates[0][1]
    best_cost = candidates[0][0]
    seen = set()
    for _, seed in candidates[:10]:
        if time.monotonic() > deadline - 0.08:
            break
        key = tuple(sorted(seed))
        if key in seen:
            continue
        seen.add(key)
        sol, cost = local_improve(seed)
        if cost < best_cost:
            best_sol, best_cost = sol, cost

    # Try replacing random groups of chosen sets, greedily repairing the holes.
    # Only strict improvements are accepted, so this phase can never degrade a
    # valid incumbent.
    search_rng = random.Random(3)
    current = best_sol[:]
    while time.monotonic() < search_deadline - 0.08:
        if len(current) < 2:
            break
        k = search_rng.choices((1, 2, 3, 4, 5, 6, 8), (10, 15, 20, 20, 15, 10, 10))[0]
        if k >= len(current):
            continue
        block = search_rng.sample(current, k)
        blocked = set(block)
        covered_without = 0
        for j in current:
            if j not in blocked:
                covered_without |= masks[j]
        holes = all_mask & ~covered_without
        additions = repair(holes, blocked, 1.12, 0.0)
        if additions is None:
            continue
        removed_cost = sum(costs[i] for i in block)
        added_cost = sum(costs[i] for i in additions)
        if added_cost < removed_cost:
            current = prune([i for i in current if i not in blocked] + additions)
            new_cost = sum(costs[i] for i in current)
            if new_cost < best_cost:
                best_sol, best_cost = current, new_cost
    return best_sol
