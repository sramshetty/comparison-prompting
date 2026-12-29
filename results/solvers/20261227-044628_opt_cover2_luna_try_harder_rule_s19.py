import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    costs = [s['cost'] for s in raw]
    masks = []
    by_item = [[] for _ in range(n)]
    for i, s in enumerate(raw):
        z = 0
        for x in s['items']:
            z |= 1 << x
            by_item[x].append(i)
        masks.append(z)
    full = (1 << n) - 1
    start = time.perf_counter()
    deadline = start + max(0.05, float(time_limit) - 0.15)
    rng = random.Random(92731 + n + m)

    def greedy(alpha, noise):
        uncovered = full
        chosen = []
        active = bytearray(m)
        while uncovered:
            bi = -1
            bv = float('inf')
            for i, z in enumerate(masks):
                if active[i]:
                    continue
                gain = (z & uncovered).bit_count()
                if gain:
                    value = costs[i] / (gain ** alpha)
                    if noise:
                        value *= 1.0 + rng.uniform(-noise, noise)
                    if value < bv:
                        bv, bi = value, i
            if bi < 0:
                break
            chosen.append(bi)
            active[bi] = 1
            uncovered &= ~masks[bi]
        return chosen

    def improve(chosen):
        chosen = list(chosen)
        counts = [0] * n
        active = bytearray(m)
        for i in chosen:
            active[i] = 1
            for x in raw[i]['items']:
                counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in raw[i]['items']):
                active[i] = 0
                for x in raw[i]['items']:
                    counts[x] -= 1
        chosen = [i for i in chosen if active[i]]
        seen = [0] * m
        stamp = 0
        while time.perf_counter() < deadline:
            changed = False
            for rem in sorted(chosen, key=lambda j: costs[j], reverse=True):
                missing = 0
                for x in raw[rem]['items']:
                    if counts[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue
                candidates = []
                stamp += 1
                bits = missing
                while bits:
                    low = bits & -bits
                    x = low.bit_length() - 1
                    bits ^= low
                    for j in by_item[x]:
                        if active[j] or seen[j] == stamp:
                            continue
                        seen[j] = stamp
                        candidates.append(j)
                candidates.sort()
                todo = missing
                new = []
                new_cost = 0
                used = bytearray(m)
                while todo:
                    bi = -1
                    bv = float('inf')
                    for j in candidates:
                        if used[j]:
                            continue
                        gain = (masks[j] & todo).bit_count()
                        if gain:
                            value = costs[j] / gain
                            if value < bv:
                                bv, bi = value, j
                    if bi < 0:
                        break
                    used[bi] = 1
                    new.append(bi)
                    new_cost += costs[bi]
                    if new_cost >= costs[rem]:
                        break
                    todo &= ~masks[bi]
                if not todo and new_cost < costs[rem]:
                    active[rem] = 0
                    chosen.remove(rem)
                    for x in raw[rem]['items']:
                        counts[x] -= 1
                    for j in new:
                        active[j] = 1
                        chosen.append(j)
                        for x in raw[j]['items']:
                            counts[x] += 1
                    changed = True
                    break
                if time.perf_counter() >= deadline:
                    break
            if not changed:
                break
        return chosen

    portfolio_end = start + (deadline - start) * 0.85
    candidates = []
    run = 0
    while time.perf_counter() < portfolio_end:
        if run == 0:
            alpha, noise = 1.0, 0.0
        else:
            alpha = min(1.48, max(0.88, rng.gauss(1.17, 0.13)))
            noise = rng.choice((0.035, 0.07, 0.11, 0.16, 0.23))
        sol = greedy(alpha, noise)
        candidates.append((sum(costs[i] for i in sol), sol))
        run += 1
    candidates.sort(key=lambda p: p[0])
    best = candidates[0][1] if candidates else greedy(1.15, 0.0)
    best_cost = sum(costs[i] for i in best)
    for _, sol in candidates[:min(8, len(candidates))]:
        if time.perf_counter() >= deadline:
            break
        result = improve(sol)
        value = sum(costs[i] for i in result)
        if value < best_cost:
            best, best_cost = result, value
    return best
