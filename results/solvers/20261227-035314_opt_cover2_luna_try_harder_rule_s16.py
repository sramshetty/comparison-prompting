import time
import random


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    deadline = time.monotonic() + max(0.05, float(time_limit) - 0.15)
    costs = [s['cost'] for s in sets]
    items = [list(set(s['items'])) for s in sets]
    masks = []
    by_item = [[] for _ in range(n)]
    for j, it in enumerate(items):
        b = 0
        for x in it:
            b |= 1 << x
            by_item[x].append(j)
        masks.append(b)
    full = (1 << n) - 1

    def greedy(covered=0, forbidden=frozenset(), rng=None, noise=0.0, alpha=1.0):
        rankcost = costs if not noise else [c * rng.uniform(1.0 - noise, 1.0 + noise) for c in costs]
        uncovered = full ^ covered
        add = []
        marks = [0] * m
        stamp = 0
        while uncovered:
            best = -1
            best_score = float('inf')
            if uncovered.bit_count() < 20:
                cand = []
                bits = uncovered
                stamp += 1
                while bits:
                    bit = bits & -bits
                    x = bit.bit_length() - 1
                    for j in by_item[x]:
                        if marks[j] != stamp:
                            marks[j] = stamp
                            cand.append(j)
                    bits ^= bit
            else:
                cand = range(m)
            for j in cand:
                if j in forbidden:
                    continue
                gain = (masks[j] & uncovered).bit_count()
                if not gain:
                    continue
                score = rankcost[j] / (gain ** alpha)
                if score < best_score:
                    best_score, best = score, j
            if best < 0:
                return None
            add.append(best)
            uncovered &= ~masks[best]
        return add

    def solution_cost(sel):
        return sum(costs[j] for j in set(sel))

    def clean(sel):
        counts = [0] * n
        for j in sel:
            for x in items[j]:
                counts[x] += 1
        kept = set(sel)
        for j in sorted(sel, key=lambda j: (costs[j] / len(items[j]), costs[j]), reverse=True):
            if all(counts[x] > 1 for x in items[j]):
                kept.remove(j)
                for x in items[j]:
                    counts[x] -= 1
        return list(kept)

    def descend(sel, pair_budget=0):
        current = set(clean(sel))
        current_cost = solution_cost(current)
        while time.monotonic() < deadline:
            counts = [0] * n
            for j in current:
                for x in items[j]:
                    counts[x] += 1
            improved = False
            order = sorted(current, key=lambda j: (costs[j], -len(items[j])), reverse=True)
            for j in order:
                if time.monotonic() >= deadline:
                    break
                missing = 0
                for x in items[j]:
                    if counts[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue
                repair = greedy(full ^ missing, {j})
                if repair is not None and current_cost - costs[j] + solution_cost(repair) < current_cost:
                    current.remove(j)
                    current.update(repair)
                    current_cost = solution_cost(current)
                    improved = True
                    break
            if improved:
                continue
            if pair_budget <= 0 or time.monotonic() >= deadline:
                break
            chosen = sorted(current, key=lambda j: costs[j], reverse=True)
            itemsets = {j: set(items[j]) for j in chosen}
            pairs = []
            for p, a in enumerate(chosen):
                ia = itemsets[a]
                for b in chosen[p + 1:]:
                    ib = itemsets[b]
                    lost = sum(1 for x in ia if counts[x] == 1 or (counts[x] == 2 and x in ib))
                    lost += sum(1 for x in ib if counts[x] == 1)
                    pairs.append(((costs[a] + costs[b]) / (lost + 1.0), a, b))
            pairs.sort(reverse=True)
            for _, a, b in pairs[:pair_budget]:
                if time.monotonic() >= deadline:
                    break
                missing = 0
                ib = itemsets[b]
                for x in items[a]:
                    if counts[x] == 1 or (counts[x] == 2 and x in ib):
                        missing |= 1 << x
                for x in items[b]:
                    if counts[x] == 1:
                        missing |= 1 << x
                if missing:
                    repair = greedy(full ^ missing, {a, b})
                    if repair is not None and current_cost - costs[a] - costs[b] + solution_cost(repair) < current_cost:
                        current.remove(a)
                        current.remove(b)
                        current.update(repair)
                        current_cost = solution_cost(current)
                        improved = True
                        break
            if not improved:
                break
        return list(current)

    first = clean(greedy(alpha=1.15))
    best = first
    best_cost = solution_cost(first)
    candidate = descend(first, pair_budget=100)
    if solution_cost(candidate) < best_cost:
        best, best_cost = candidate, solution_cost(candidate)

    seed = (n * 1000003 + m * 9176) & 0xffffffff
    rng = random.Random(seed)
    run = 0
    alphas = (0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 0.95, 1.5)
    noises = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
    while time.monotonic() < deadline:
        run += 1
        noise = noises[run % len(noises)]
        alpha = alphas[run % len(alphas)]
        sel = clean(greedy(rng=rng, noise=noise, alpha=alpha))
        c = solution_cost(sel)
        if c < best_cost:
            candidate = descend(sel, pair_budget=100)
            cc = solution_cost(candidate)
            if cc < best_cost:
                best, best_cost = candidate, cc
        elif run % 4 == 0 and c < best_cost * 1.025 and time.monotonic() < deadline - 0.04:
            candidate = descend(sel, pair_budget=0)
            cc = solution_cost(candidate)
            if cc < best_cost:
                best, best_cost = candidate, cc
    return sorted(best)
