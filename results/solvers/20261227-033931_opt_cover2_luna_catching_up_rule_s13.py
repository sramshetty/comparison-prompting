import time
import random


def solve(instance, time_limit):
    universe = instance['universe']
    source = instance['sets']
    n = len(source)
    if universe == 0:
        return []
    masks, costs, items = [], [], []
    for s in source:
        its = s['items']
        m = 0
        for x in its:
            m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])
        items.append(its)
    full = (1 << universe) - 1
    t0 = time.monotonic()
    limit = float(time_limit)
    stop = t0 + max(0.05, limit * 0.95)
    deep_stop = t0 + max(0.05, min(limit * 0.98, limit + 0.75))
    rng = random.Random((universe * 1000003 + n * 9176 + sum(costs) * 37 + 1) & 0xffffffff)

    by_elem = [[] for _ in range(universe)]
    for i, its in enumerate(items):
        for x in its:
            by_elem[x].append(i)
    for row in by_elem:
        row.sort(key=costs.__getitem__)
    degree = [len(row) for row in by_elem]
    weight_cache = {}

    def weights(alpha):
        if alpha not in weight_cache:
            weight_cache[alpha] = [1.0 / (max(1, d) ** alpha) for d in degree]
        return weight_cache[alpha]

    def reduce_redundant(chosen):
        chosen = set(chosen)
        freq = [0] * universe
        for i in chosen:
            for x in items[i]:
                freq[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i in chosen and all(freq[x] >= 2 for x in items[i]):
                chosen.remove(i)
                for x in items[i]:
                    freq[x] -= 1
        return chosen

    def greedy(initial=(), noise=0.0, power=1.0, alpha=1.0):
        chosen = set(initial)
        covered = 0
        for i in chosen:
            covered |= masks[i]
        w = weights(alpha)
        gain = [0.0] * n
        for x in range(universe):
            if not (covered >> x) & 1:
                wx = w[x]
                for i in by_elem[x]:
                    gain[i] += wx
        denom = [c ** power for c in costs]
        while covered != full:
            top = []
            for i in range(n):
                if i in chosen or gain[i] <= 0:
                    continue
                val = gain[i] / denom[i]
                if len(top) < 8 or val > top[-1][0]:
                    top.append((val, i))
                    top.sort(reverse=True)
                    if len(top) > 8:
                        top.pop()
            if not top:
                return None
            bestval = top[0][0]
            if noise > 0:
                rcl = [i for val, i in top if val >= bestval * (1.0 - noise)]
                best = rng.choice(rcl)
            else:
                best = top[0][1]
            chosen.add(best)
            for x in items[best]:
                bit = 1 << x
                if not covered & bit:
                    covered |= bit
                    wx = w[x]
                    for j in by_elem[x]:
                        gain[j] -= wx
        return reduce_redundant(chosen)

    def polish(sol):
        sol = reduce_redundant(sol)
        while time.monotonic() < stop:
            freq = [0] * universe
            for i in sol:
                for x in items[i]:
                    freq[x] += 1
            changed = False
            for i in sorted(sol, key=lambda j: costs[j], reverse=True):
                req = 0
                for x in items[i]:
                    if freq[x] == 1:
                        req |= 1 << x
                if not req:
                    sol.remove(i)
                    changed = True
                    break
                z = req
                anchor, dmin = -1, 10**9
                while z:
                    bit = z & -z
                    x = bit.bit_length() - 1
                    if degree[x] < dmin:
                        anchor, dmin = x, degree[x]
                    z ^= bit
                for j in by_elem[anchor]:
                    if costs[j] >= costs[i]:
                        break
                    if j not in sol and req & ~masks[j] == 0:
                        sol.remove(i)
                        sol.add(j)
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                return sol
        return sol

    def deep_polish(sol):
        sol = set(sol)
        while time.monotonic() < deep_stop:
            freq = [0] * universe
            for i in sol:
                for x in items[i]:
                    freq[x] += 1
            f1 = f2 = 0
            for x, c in enumerate(freq):
                if c == 1:
                    f1 |= 1 << x
                elif c == 2:
                    f2 |= 1 << x
            changed = False
            selected = sorted(sol, key=lambda i: costs[i], reverse=True)
            for i in selected:
                req = masks[i] & f1
                if not req:
                    continue
                z = req
                anchor, dmin = -1, 10**9
                while z:
                    bit = z & -z
                    x = bit.bit_length() - 1
                    if degree[x] < dmin:
                        anchor, dmin = x, degree[x]
                    z ^= bit
                for j in by_elem[anchor]:
                    if costs[j] >= costs[i]:
                        break
                    if j in sol:
                        continue
                    rem = req & ~masks[j]
                    if not rem:
                        continue
                    z = rem
                    anchor2, dmin2 = -1, 10**9
                    while z:
                        bit = z & -z
                        x = bit.bit_length() - 1
                        if degree[x] < dmin2:
                            anchor2, dmin2 = x, degree[x]
                        z ^= bit
                    for k in by_elem[anchor2]:
                        if costs[j] + costs[k] >= costs[i]:
                            break
                        if k == j or k in sol:
                            continue
                        if rem & ~masks[k] == 0:
                            sol.remove(i)
                            sol.add(j)
                            sol.add(k)
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                continue
            for ai, i in enumerate(selected):
                mi = masks[i]
                for j in selected[ai + 1:]:
                    req = ((mi & ~masks[j]) & f1) | ((masks[j] & ~mi) & f1) | ((mi & masks[j]) & f2)
                    if not req:
                        continue
                    z = req
                    anchor, dmin = -1, 10**9
                    while z:
                        bit = z & -z
                        x = bit.bit_length() - 1
                        if degree[x] < dmin:
                            anchor, dmin = x, degree[x]
                        z ^= bit
                    paircost = costs[i] + costs[j]
                    for k in by_elem[anchor]:
                        if costs[k] >= paircost:
                            break
                        if k in sol:
                            continue
                        if req & ~masks[k] == 0:
                            sol.remove(i)
                            sol.remove(j)
                            sol.add(k)
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if not changed and time.monotonic() < deep_stop:
                # Bounded 2 -> 2 exchanges: replace two expensive selected sets
                # by two outside sets covering the elements that would be lost.
                pairs = []
                top_selected = selected[:80]
                for ai, i in enumerate(top_selected):
                    for j in top_selected[ai + 1:]:
                        pairs.append((costs[i] + costs[j], i, j))
                pairs.sort(reverse=True)
                for paircost, i, j in pairs:
                    if time.monotonic() >= deep_stop:
                        break
                    mi, mj = masks[i], masks[j]
                    req = ((mi & ~mj) & f1) | ((mj & ~mi) & f1) | ((mi & mj) & f2)
                    if not req:
                        continue
                    z = req
                    anchor, dmin = -1, 10**9
                    while z:
                        bit = z & -z
                        x = bit.bit_length() - 1
                        if degree[x] < dmin:
                            anchor, dmin = x, degree[x]
                        z ^= bit
                    for a in by_elem[anchor]:
                        ca = costs[a]
                        if ca >= paircost:
                            break
                        if a in sol:
                            continue
                        rem = req & ~masks[a]
                        if not rem:
                            continue
                        z = rem
                        anchor2, dmin2 = -1, 10**9
                        while z:
                            bit = z & -z
                            x = bit.bit_length() - 1
                            if degree[x] < dmin2:
                                anchor2, dmin2 = x, degree[x]
                            z ^= bit
                        for b in by_elem[anchor2]:
                            if ca + costs[b] >= paircost:
                                break
                            if b == a or b in sol:
                                continue
                            if rem & ~masks[b] == 0:
                                sol.remove(i)
                                sol.remove(j)
                                sol.add(a)
                                sol.add(b)
                                changed = True
                                break
                        if changed:
                            break
                    if changed:
                        break
            if not changed:
                return sol
        return sol

    def solcost(sol):
        return sum(costs[i] for i in sol)

    best = greedy(noise=0.0, alpha=1.0)
    if best is None:
        return list(range(n))
    best = polish(best)
    bestcost = solcost(best)
    current, current_cost = set(best), bestcost

    iteration = 0
    while time.monotonic() < stop:
        iteration += 1
        if iteration <= 20 or rng.random() < 0.27:
            noise = rng.choice((0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.10))
            power = rng.choice((0.85, 0.95, 1.0, 1.05, 1.15))
            alpha = rng.choice((0.65, 0.85, 1.0, 1.15, 1.4))
            cand = greedy(noise=noise, power=power, alpha=alpha)
        else:
            base = current if rng.random() >= 0.18 else best
            k = rng.choices((1, 2, 3, 4, 6, 8, 10), (7, 19, 25, 22, 15, 8, 4))[0]
            if k >= len(base):
                k = max(1, len(base) // 3)
            removed = set(rng.sample(tuple(base), k))
            cand = greedy(base - removed, noise=rng.choice((0.0, 0.005, 0.02, 0.05, 0.09)),
                          power=rng.choice((0.9, 1.0, 1.1)),
                          alpha=rng.choice((0.75, 1.0, 1.25)))
        if cand is None:
            continue
        cand = polish(cand)
        cc = solcost(cand)
        if cc < bestcost:
            best, bestcost = set(cand), cc
        if cc <= current_cost or (cc < bestcost * 1.035 and rng.random() < 0.10):
            current, current_cost = set(cand), cc
        elif cc < bestcost * 1.01 and rng.random() < 0.025:
            current, current_cost = set(cand), cc
        if iteration % 50 == 0 and current_cost > bestcost * 1.02:
            current, current_cost = set(best), bestcost

    best = deep_polish(best)
    return sorted(best)
