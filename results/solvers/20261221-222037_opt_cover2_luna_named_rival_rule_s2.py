import time
import random
import math


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    masks = []
    costs = []
    for s in sets:
        mask = 0
        for e in s['items']:
            mask |= 1 << e
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1

    start = time.monotonic()
    # Keep a margin under the evaluator's hard timeout.
    deadline = start + max(0.05, min(float(time_limit) * 0.78, float(time_limit) - 0.35))
    rng = random.Random(91731 + n * 17 + len(sets))

    def construct(alpha):
        uncovered = full
        chosen = []
        used = set()
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for i, mask in enumerate(masks):
                if i in used:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / gain
                    if ratio < best_ratio:
                        best_ratio = ratio
                    candidates.append((ratio, i))
            if not candidates:
                break
            if alpha:
                limit = best_ratio * (1.0 + alpha)
                rcl = [i for ratio, i in candidates if ratio <= limit]
                index = rng.choice(rcl)
            else:
                index = min(candidates)[1]
            chosen.append(index)
            used.add(index)
            uncovered &= ~masks[index]
        return chosen

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cover_count = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                cover_count[bit.bit_length() - 1] += 1
                bits -= bit
        # Remove redundant sets, considering expensive ones first.
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cover_count[e] > 1 for e in sets[i]['items']):
                for e in sets[i]['items']:
                    cover_count[e] -= 1
                chosen.remove(i)
        return chosen

    def total(chosen):
        return sum(costs[i] for i in chosen)

    def repair(base):
        covered = 0
        for i in base:
            covered |= masks[i]
        uncovered = full & ~covered
        used = set(base)
        result = list(base)
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for i, mask in enumerate(masks):
                if i in used:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / gain
                    if ratio < best_ratio:
                        best_ratio = ratio
                    candidates.append((ratio, i))
            if not candidates:
                return result
            threshold = best_ratio * (1.0 + (0.12 if rng.random() < 0.5 else 0.0))
            rcl = [i for ratio, i in candidates if ratio <= threshold]
            index = rng.choice(rcl)
            result.append(index)
            used.add(index)
            uncovered &= ~masks[index]
        return prune(result)

    best = prune(construct(0.0))
    best_cost = total(best)
    current = best
    current_cost = best_cost
    iteration = 0

    while time.monotonic() < deadline:
        iteration += 1
        # Multi-start randomized greedy (GRASP).
        if iteration < 14 or rng.random() < 0.20:
            alpha = (0.03, 0.08, 0.15, 0.25, 0.40)[rng.randrange(5)]
            candidate = prune(construct(alpha))
            candidate_cost = total(candidate)
            if candidate_cost < best_cost:
                best, best_cost = candidate, candidate_cost
                current, current_cost = candidate, candidate_cost
            elif candidate_cost < current_cost or rng.random() < 0.08:
                current, current_cost = candidate, candidate_cost
            continue

        # Iterated large-neighborhood search: remove some sets and repair.
        current_solution = current if rng.random() < 0.75 else best
        k = rng.choices((1, 2, 3, 4, 6), (20, 30, 27, 17, 6))[0]
        if len(current_solution) <= k:
            k = max(1, len(current_solution) // 3)
        removed = set()
        for _ in range(k):
            pool = [i for i in current_solution if i not in removed]
            if not pool:
                break
            if rng.random() < 0.60:
                weights = [max(1, costs[i]) ** 0.8 for i in pool]
                index = rng.choices(pool, weights=weights, k=1)[0]
            else:
                index = rng.choice(pool)
            removed.add(index)
        base = [i for i in current_solution if i not in removed]
        candidate = repair(base)
        candidate_cost = total(candidate)
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost
        temperature = max(1.0, current_cost * (0.025 if iteration % 80 < 40 else 0.008))
        if candidate_cost < current_cost or rng.random() < math.exp(min(0.0, (current_cost - candidate_cost) / temperature)):
            current, current_cost = candidate, candidate_cost

    return best
