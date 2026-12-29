import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    data = instance['sets']
    costs = [s['cost'] for s in data]
    masks = []
    for s in data:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
    full = (1 << n) - 1
    # Randomized greedy choices make independent runs explore different basins.
    rng = random.Random(time.time_ns() ^ (n * 1000003 + len(data) * 9176 + sum(costs)))

    def clean(chosen):
        chosen = list(set(chosen))
        counts = [0] * n
        for i in chosen:
            m = masks[i]
            while m:
                b = m & -m
                counts[b.bit_length() - 1] += 1
                m ^= b
        # Remove expensive redundant sets first.
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            m = masks[i]
            redundant = True
            while m:
                b = m & -m
                if counts[b.bit_length() - 1] <= 1:
                    redundant = False
                    break
                m ^= b
            if redundant:
                m = masks[i]
                while m:
                    b = m & -m
                    counts[b.bit_length() - 1] -= 1
                    m ^= b
                chosen.remove(i)
        return chosen

    def greedy(base, alpha, noise):
        if base:
            chosen = list(base)
            covered = 0
            for i in chosen:
                covered |= masks[i]
            uncovered = full & ~covered
        else:
            chosen = []
            uncovered = full
        while uncovered:
            best_i = -1
            best_score = float('inf')
            for i, m in enumerate(masks):
                gain = (m & uncovered).bit_count()
                if gain:
                    score = costs[i] / (gain ** alpha)
                    if noise:
                        score *= 1.0 + noise * (2.0 * rng.random() - 1.0)
                    if score < best_score:
                        best_score, best_i = score, i
            if best_i < 0:
                break
            chosen.append(best_i)
            uncovered &= ~masks[best_i]
        return clean(chosen)

    def total(chosen):
        return sum(costs[i] for i in chosen)

    best = greedy([], 1.12, 0.02)
    best_cost = total(best)
    current = best
    current_cost = best_cost

    start = time.monotonic()
    budget = max(0.05, float(time_limit))
    deadline = start + min(budget * 0.92, max(0.05, budget - 0.22))
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        fraction = rng.choice((0.06, 0.10, 0.15, 0.22, 0.32, 0.45, 0.60))
        remove_count = max(1, round(fraction * len(current)))

        if rng.random() < 0.65:
            # Prefer removing costly sets with few uniquely covered elements.
            cover_count = [0] * n
            for i in current:
                m = masks[i]
                while m:
                    b = m & -m
                    cover_count[b.bit_length() - 1] += 1
                    m ^= b
            pool = list(current)
            weights = []
            for i in pool:
                m = masks[i]
                private = 0
                while m:
                    b = m & -m
                    private += cover_count[b.bit_length() - 1] == 1
                    m ^= b
                weights.append((costs[i] / (private + 1)) ** 0.7)
            removed = set()
            for _ in range(min(remove_count, len(pool))):
                total_weight = sum(weights)
                pick = rng.random() * total_weight
                pos = 0
                while pos < len(weights) - 1 and pick > weights[pos]:
                    pick -= weights[pos]
                    pos += 1
                removed.add(pool.pop(pos))
                weights.pop(pos)
            keep = [i for i in current if i not in removed]
        else:
            keep = [i for i in current if rng.random() >= fraction]

        candidate = greedy(keep, rng.uniform(1.04, 1.30), rng.uniform(0.0, 0.05))
        candidate_cost = total(candidate)
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost
        temperature = max(6.0, 45.0 * (1.0 - min(iteration, 300) / 300.0))
        if (candidate_cost < current_cost or
                rng.random() < math.exp((current_cost - candidate_cost) / temperature)):
            current, current_cost = candidate, candidate_cost
        if iteration % 25 == 0 and rng.random() < 0.5:
            current, current_cost = best, best_cost

    return best
