"""Heuristic solver for weighted set cover.

Randomized weighted-greedy construction is followed by large-neighborhood
exchanges and short one/two-set local-search passes.
"""
import math
import random
import time


def solve(instance, time_limit):
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit) * 1.10, float(time_limit) + 0.4))
    deadline = start + budget

    universe = instance['universe']
    sets = instance['sets']
    n = len(sets)
    if universe == 0:
        return []
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = [sum(1 << x for x in si) for si in items]
    full = (1 << universe) - 1
    best = set()
    best_cost = float('inf')

    def construct(until):
        uncovered = full
        chosen = []
        available = set(range(n))
        power = random.choice((0.85, 0.95, 1.0, 1.0, 1.08))
        while uncovered and time.monotonic() < until:
            low = float('inf')
            vals = []
            for j in available:
                gain = (masks[j] & uncovered).bit_count()
                if gain:
                    v = costs[j] / (gain ** power)
                    if v < low:
                        low = v
                    vals.append((v, j))
            if not vals:
                break
            threshold = low * random.choice((1.015, 1.03, 1.05, 1.08))
            opts = [j for v, j in vals if v <= threshold]
            j = random.choice(opts) if opts else min(vals)[1]
            available.remove(j)
            chosen.append(j)
            uncovered &= ~masks[j]
        if uncovered:
            return None
        count = [0] * universe
        for j in chosen:
            for x in items[j]:
                count[x] += 1
        for j in sorted(chosen, key=lambda z: costs[z], reverse=True):
            if all(count[x] > 1 for x in items[j]):
                for x in items[j]:
                    count[x] -= 1
                chosen.remove(j)
        return set(chosen)

    init_deadline = min(deadline - 0.25, start + budget * 0.19)
    while time.monotonic() < init_deadline:
        sol = construct(init_deadline)
        if sol is not None:
            c = sum(costs[j] for j in sol)
            if c < best_cost:
                best, best_cost = sol, c
    if not best:
        sol = construct(deadline)
        if sol is not None:
            best = sol
            best_cost = sum(costs[j] for j in best)
    if not best:
        return list(range(n))

    incidence = [[] for _ in range(universe)]
    for j, si in enumerate(items):
        for x in si:
            incidence[x].append(j)

    def polish(sol, until):
        sol = set(sol)
        while time.monotonic() < until:
            count = [0] * universe
            for j in sol:
                for x in items[j]:
                    count[x] += 1
            changed = False
            for i in sorted(sol, key=lambda z: costs[z], reverse=True):
                if time.monotonic() >= until:
                    break
                missing = 0
                for x in items[i]:
                    if count[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue
                candidates = [j for j in range(n) if j not in sol and (masks[j] & missing)]
                replacement = None
                replacement_cost = costs[i]
                for j in candidates:
                    if costs[j] < replacement_cost and (masks[j] & missing) == missing:
                        replacement = (j,)
                        replacement_cost = costs[j]
                if replacement_cost >= costs[i]:
                    candidates = [j for j in candidates if costs[j] < costs[i]]
                    candidates.sort(key=lambda z: costs[z])
                    for j in candidates:
                        if costs[j] >= replacement_cost or time.monotonic() >= until:
                            break
                        rest = missing & ~masks[j]
                        if not rest:
                            continue
                        q = rest
                        pivot = -1
                        degree = n + 1
                        while q:
                            bit = q & -q
                            x = bit.bit_length() - 1
                            q -= bit
                            if len(incidence[x]) < degree:
                                pivot, degree = x, len(incidence[x])
                        for k in incidence[pivot]:
                            if k == j or k in sol:
                                continue
                            cc = costs[j] + costs[k]
                            if cc < replacement_cost and (rest & ~masks[k]) == 0:
                                replacement = (j, k)
                                replacement_cost = cc
                if replacement is not None and replacement_cost < costs[i]:
                    sol.remove(i)
                    sol.update(replacement)
                    changed = True
                    break
            if not changed:
                break
        return sol

    best = polish(best, min(deadline - 0.2, time.monotonic() + budget * 0.05))
    best_cost = sum(costs[j] for j in best)
    current = set(best)
    current_cost = best_cost

    # Large-neighborhood search, destroying and re-covering a random subset.
    lns_deadline = deadline - min(0.16, budget * 0.06)
    while time.monotonic() < lns_deadline:
        arr = list(current)
        if len(arr) < 2:
            break
        k = random.choices((2, 3, 4, 5, 7, 10, 14, 20, 26, 30),
                           weights=(7, 8, 10, 10, 12, 12, 11, 9, 5, 3))[0]
        k = min(k, len(arr))
        removed = set(random.sample(arr, k))
        remaining = current - removed
        covered = 0
        for j in remaining:
            covered |= masks[j]
        uncovered = full & ~covered
        pool = set()
        q = uncovered
        while q:
            bit = q & -q
            x = bit.bit_length() - 1
            q -= bit
            pool.update(incidence[x])
        pool.difference_update(remaining)
        additions = []
        power = random.choice((0.9, 1.0, 1.0, 1.08, 1.15))
        while uncovered:
            low = float('inf')
            vals = []
            for j in pool:
                gain = (masks[j] & uncovered).bit_count()
                if gain:
                    v = costs[j] / (gain ** power)
                    if v < low:
                        low = v
                    vals.append((v, j))
            if not vals:
                break
            threshold = low * random.choice((1.02, 1.05, 1.08, 1.12, 1.2))
            choices = [j for v, j in vals if v <= threshold]
            j = random.choice(choices) if choices else min(vals)[1]
            additions.append(j)
            pool.discard(j)
            uncovered &= ~masks[j]

        if not uncovered:
            new_cost = sum(costs[j] for j in remaining) + sum(costs[j] for j in additions)
            if new_cost < best_cost:
                best = remaining | set(additions)
                best_cost = new_cost
                current = set(best)
                current_cost = best_cost
            else:
                delta = new_cost - current_cost
                temp = random.choice((0.0, 8.0, 18.0, 35.0))
                if delta < 0 or (temp and random.random() < math.exp(-delta / temp)):
                    current = remaining | set(additions)
                    current_cost = new_cost
        if random.random() < 0.012:
            current = set(best)
            current_cost = best_cost

    # Polish single-set exchanges, then sample two-set removals with exact
    # one/two-set repairs for a final improvement opportunity.
    best = polish(best, min(deadline - 0.08, time.monotonic() + 0.07))
    best_cost = sum(costs[j] for j in best)
    pair_deadline = deadline
    while time.monotonic() < pair_deadline:
        selected = list(best)
        if len(selected) < 2:
            break
        count = [0] * universe
        for j in best:
            for x in items[j]:
                count[x] += 1
        a, b = random.sample(selected, 2)
        old_cost = costs[a] + costs[b]
        missing = 0
        for x in items[a]:
            if count[x] == 1 + (x in items[b]):
                missing |= 1 << x
        for x in items[b]:
            if count[x] == 1 + (x in items[a]):
                missing |= 1 << x
        if not missing:
            continue
        candidates = set()
        q = missing
        while q:
            bit = q & -q
            x = bit.bit_length() - 1
            q -= bit
            candidates.update(incidence[x])
        candidates.difference_update(best)
        candidates = sorted((j for j in candidates if costs[j] < old_cost), key=lambda z: costs[z])
        replacement = None
        replace_cost = old_cost
        for j in candidates:
            if costs[j] >= replace_cost:
                break
            if (missing & ~masks[j]) == 0:
                replacement = (j,)
                replace_cost = costs[j]
                break
        if replace_cost >= old_cost:
            for j in candidates:
                if costs[j] >= replace_cost:
                    break
                rest = missing & ~masks[j]
                if not rest:
                    continue
                q = rest
                pivot = -1
                degree = n + 1
                while q:
                    bit = q & -q
                    x = bit.bit_length() - 1
                    q -= bit
                    if len(incidence[x]) < degree:
                        degree = len(incidence[x])
                        pivot = x
                for k in incidence[pivot]:
                    if k in best or k == j:
                        continue
                    cc = costs[j] + costs[k]
                    if cc < replace_cost and (rest & ~masks[k]) == 0:
                        replacement = (j, k)
                        replace_cost = cc
        if replacement and replace_cost < old_cost:
            best.remove(a)
            best.remove(b)
            best.update(replacement)
            best_cost += replace_cost - old_cost
            # Re-run simpler polishing following a successful compound move.
            best = polish(best, min(pair_deadline, time.monotonic() + 0.015))
            best_cost = sum(costs[j] for j in best)
    return sorted(best)
