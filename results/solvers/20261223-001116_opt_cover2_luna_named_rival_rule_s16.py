import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    if not n:
        return []
    masks, costs, items = [], [], []
    itemsets = [[] for _ in range(n)]
    for j, s in enumerate(raw):
        b = 0
        its = s['items']
        for x in its:
            b |= 1 << x
            itemsets[x].append(j)
        masks.append(b)
        costs.append(s['cost'])
        items.append(its)
    full = (1 << n) - 1
    start = time.monotonic()
    greedy_end = start + max(0.05, min(float(time_limit) * 0.68, float(time_limit) - 0.7))
    exchange_end = start + max(0.1, min(float(time_limit) * 0.78, float(time_limit) - 0.35))
    finish = start + max(0.15, min(float(time_limit) * 0.87, float(time_limit) - 0.18))
    rng = random.Random(999999)
    mincost = [float('inf')] * n
    degree = [len(v) for v in itemsets]
    for j, its in enumerate(items):
        for x in its:
            if costs[j] < mincost[x]:
                mincost[x] = costs[j]
    weighted_options = [None, mincost, [x ** .5 for x in mincost],
                        [1.0 / max(1, d) for d in degree]]

    def greedy(alpha, noise=0.0, rcl=1, weights=None):
        scaled = [c * rng.uniform(1.0-noise, 1.0+noise) for c in costs] if noise else costs
        uncovered = full
        chosen = []
        active = bytearray(m)
        if weights is not None:
            marginal = [sum(weights[x] for x in its) for its in items]
        while uncovered:
            best = -1
            bestval = float('inf')
            for j, b in enumerate(masks):
                if active[j]:
                    continue
                gain = marginal[j] if weights is not None else (b & uncovered).bit_count()
                if gain <= 1e-9:
                    continue
                value = scaled[j] / (gain ** alpha)
                if value < bestval:
                    bestval, best = value, j
            if best < 0:
                return None
            chosen.append(best)
            active[best] = 1
            newbits = masks[best] & uncovered
            uncovered &= ~masks[best]
            if weights is not None:
                while newbits:
                    bit = newbits & -newbits
                    x = bit.bit_length() - 1
                    w = weights[x]
                    for j in itemsets[x]:
                        marginal[j] -= w
                    newbits -= bit
        return chosen

    def prune(chosen):
        counts = [0] * n
        for j in chosen:
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        result = set(chosen)
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            b = masks[j]
            ok = True
            while b:
                bit = b & -b
                if counts[bit.bit_length() - 1] <= 1:
                    ok = False
                    break
                b -= bit
            if ok:
                result.remove(j)
                b = masks[j]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] -= 1
                    b -= bit
        return list(result)

    def objective(chosen):
        return sum(costs[j] for j in chosen)

    best = None
    bestcost = float('inf')
    params = [(1., 0., 1, None), (.85, 0., 1, None),
              (1.15, 0., 1, None), (1., .1, 1, mincost),
              (1., .12, 1, None), (1., .24, 1, None),
              (.9, .18, 1, weighted_options[2]),
              (1.1, .16, 1, weighted_options[3])]
    run = 0
    while time.monotonic() < greedy_end:
        if run < len(params):
            alpha, noise, rcl, weights = params[run]
        else:
            alpha = rng.choice((.82, .9, .96, 1., 1.08, 1.16, 1.22))
            noise = rng.choice((.06, .12, .2, .3, .4))
            rcl = 1
            weights = rng.choice(weighted_options)
        run += 1
        sol = greedy(alpha, noise, rcl, weights)
        if sol is None:
            continue
        sol = prune(sol)
        c = objective(sol)
        if c < bestcost:
            best, bestcost = sol, c
    if best is None:
        return list(range(m))

    def exchange_descent(sol, endtime):
        sol = set(sol)
        while time.monotonic() < endtime:
            counts = [0] * n
            for j in sol:
                b = masks[j]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] += 1
                    b -= bit
            best_delta, best_remove, best_add = 0, None, None
            for rem in sorted(sol, key=lambda j: costs[j], reverse=True):
                if time.monotonic() >= endtime:
                    break
                missing = 0
                b = masks[rem]
                while b:
                    bit = b & -b
                    if counts[bit.bit_length() - 1] == 1:
                        missing |= bit
                    b -= bit
                if not missing:
                    if costs[rem] > best_delta:
                        best_delta, best_remove, best_add = costs[rem], rem, []
                    continue
                for alpha in (1., .75):
                    todo = missing
                    added = []
                    addcost = 0
                    while todo:
                        bj, bv = -1, float('inf')
                        for j, mb in enumerate(masks):
                            if j == rem or j in sol:
                                continue
                            gain = (mb & todo).bit_count()
                            if gain:
                                v = costs[j] / (gain ** alpha)
                                if v < bv:
                                    bj, bv = j, v
                        if bj < 0 or addcost + costs[bj] >= costs[rem]:
                            addcost = costs[rem]
                            break
                        added.append(bj)
                        addcost += costs[bj]
                        todo &= ~masks[bj]
                    if not todo and costs[rem] - addcost > best_delta:
                        best_delta, best_remove, best_add = costs[rem] - addcost, rem, added
            if best_remove is None:
                break
            sol.remove(best_remove)
            sol.update(best_add)
        return list(sol)

    best = exchange_descent(best, exchange_end)

    # Add a set and delete any currently selected sets made redundant by it.
    sol = set(best)
    while time.monotonic() < finish:
        counts = [0] * n
        for j in sol:
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        unique = {}
        for j in sol:
            b = masks[j]
            u = 0
            while b:
                bit = b & -b
                if counts[bit.bit_length() - 1] == 1:
                    u |= bit
                b -= bit
            unique[j] = u
        chosen_candidate, chosen_removed, chosen_gain = None, None, 0
        for cand in range(m):
            if cand in sol:
                continue
            potential = 0
            for j, u in unique.items():
                if u & ~masks[cand] == 0:
                    potential += costs[j]
            if potential <= costs[cand] + chosen_gain:
                continue
            cc = counts.copy()
            b = masks[cand]
            while b:
                bit = b & -b
                cc[bit.bit_length() - 1] += 1
                b -= bit
            removed = []
            saved = 0
            for j in sorted(sol, key=lambda j: costs[j], reverse=True):
                b = masks[j]
                ok = True
                while b:
                    bit = b & -b
                    if cc[bit.bit_length() - 1] <= 1:
                        ok = False
                        break
                    b -= bit
                if ok:
                    removed.append(j)
                    saved += costs[j]
                    b = masks[j]
                    while b:
                        bit = b & -b
                        cc[bit.bit_length() - 1] -= 1
                        b -= bit
            gain = saved - costs[cand]
            if gain > chosen_gain:
                chosen_candidate, chosen_removed, chosen_gain = cand, removed, gain
        if chosen_candidate is None:
            break
        sol.add(chosen_candidate)
        sol.difference_update(chosen_removed)

    # Two-set exchanges can cross local minima that defeat individual removals.
    sol = set(sol)
    while time.monotonic() < finish:
        ordered = sorted(sol, key=lambda j: costs[j], reverse=True)
        focus = ordered[:min(36, len(ordered))]
        if len(focus) < 2:
            break
        counts = [0] * n
        for j in sol:
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        once = twice = 0
        for x, c in enumerate(counts):
            if c == 1:
                once |= 1 << x
            elif c == 2:
                twice |= 1 << x
        best_gain, best_pair, best_add = 0, None, None
        for ai in range(len(focus)):
            a = focus[ai]
            for bidx in range(ai + 1, len(focus)):
                b = focus[bidx]
                if costs[a] + costs[b] <= best_gain:
                    continue
                missing = ((masks[a] | masks[b]) & once) | (masks[a] & masks[b] & twice)
                if not missing:
                    gain = costs[a] + costs[b]
                    if gain > best_gain:
                        best_gain, best_pair, best_add = gain, (a, b), []
                    continue
                limit = costs[a] + costs[b]
                todo = missing
                added = []
                addcost = 0
                while todo:
                    bj, bv = -1, float('inf')
                    for j, mb in enumerate(masks):
                        if j == a or j == b or j in sol:
                            continue
                        gain = (mb & todo).bit_count()
                        if gain:
                            v = costs[j] / gain
                            if v < bv:
                                bj, bv = j, v
                    if bj < 0 or addcost + costs[bj] >= limit:
                        addcost = limit
                        break
                    added.append(bj)
                    addcost += costs[bj]
                    todo &= ~masks[bj]
                if not todo and limit - addcost > best_gain:
                    best_gain, best_pair, best_add = limit - addcost, (a, b), added
            if time.monotonic() >= finish:
                break
        if best_pair is None:
            break
        sol.difference_update(best_pair)
        sol.update(best_add)
        sol = set(prune(sol))

    # Three-set exchanges are limited to the costly part of the cover.
    sol = set(sol)
    while time.monotonic() < finish:
        focus = sorted(sol, key=lambda j: costs[j], reverse=True)[:min(17, len(sol))]
        if len(focus) < 3:
            break
        counts = [0] * n
        for j in sol:
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        once = twice = thrice = 0
        for x, c in enumerate(counts):
            if c == 1:
                once |= 1 << x
            elif c == 2:
                twice |= 1 << x
            elif c == 3:
                thrice |= 1 << x
        best_gain, best_triple, best_add = 0, None, None
        for ia in range(len(focus)):
            a = focus[ia]
            for ib in range(ia + 1, len(focus)):
                b = focus[ib]
                ab = masks[a] & masks[b]
                for ic in range(ib + 1, len(focus)):
                    c = focus[ic]
                    limit = costs[a] + costs[b] + costs[c]
                    if limit <= best_gain:
                        continue
                    union = masks[a] | masks[b] | masks[c]
                    missing = (union & once) | ((ab | (masks[a] & masks[c]) | (masks[b] & masks[c])) & twice) | (ab & masks[c] & thrice)
                    todo = missing
                    added = []
                    addcost = 0
                    while todo and time.monotonic() < finish:
                        bj, bv = -1, float('inf')
                        for j, mb in enumerate(masks):
                            if j == a or j == b or j == c or j in sol:
                                continue
                            gain = (mb & todo).bit_count()
                            if gain:
                                v = costs[j] / gain
                                if v < bv:
                                    bj, bv = j, v
                        if bj < 0 or addcost + costs[bj] >= limit:
                            addcost = limit
                            break
                        added.append(bj)
                        addcost += costs[bj]
                        todo &= ~masks[bj]
                    if not todo and limit - addcost > best_gain:
                        best_gain, best_triple, best_add = limit - addcost, (a, b, c), added
                if time.monotonic() >= finish:
                    break
            if time.monotonic() >= finish:
                break
        if best_triple is None:
            break
        sol.difference_update(best_triple)
        sol.update(best_add)
        sol = set(prune(sol))

    # Large-neighborhood descent: destroy a few sets, greedily repair, and keep
    # the best covers found. Occasional uphill transitions diversify.
    current = set(sol)
    current_cost = objective(current)
    if current_cost < bestcost:
        best, bestcost = list(current), current_cost
    attempts = 0
    while time.monotonic() < finish:
        attempts += 1
        base = current.copy()
        counts = [0] * n
        for j in base:
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        k = rng.randint(5, 10) if attempts % 12 == 0 else rng.randint(1, 4)
        k = min(k, len(base))
        # Bias destruction toward sets that are costly for their uniquely
        # contributed elements, while retaining randomness within the pool.
        bad = sorted(base, key=lambda j: costs[j] / (sum(1 for x in items[j] if counts[x] == 1) + .5), reverse=True)
        pool = bad[:max(k, len(bad) // 3)]
        destroy = rng.sample(pool, k)
        for j in destroy:
            base.remove(j)
            b = masks[j]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] -= 1
                b -= bit
        todo = 0
        for x, c in enumerate(counts):
            if c == 0:
                todo |= 1 << x
        active = bytearray(m)
        for j in base:
            active[j] = 1
        weights = rng.choice((None, mincost, mincost, weighted_options[2]))
        marginal = None
        if weights is not None:
            marginal = [0.0] * m
            bits = todo
            while bits:
                bit = bits & -bits
                x = bit.bit_length() - 1
                w = weights[x]
                for j in itemsets[x]:
                    marginal[j] += w
                bits -= bit
        while todo:
            bj, bv = -1, float('inf')
            alpha = rng.choice((.8, 1., 1.15))
            for j, b in enumerate(masks):
                if active[j]:
                    continue
                gain = marginal[j] if weights is not None else (b & todo).bit_count()
                if gain > 1e-9:
                    v = costs[j] / (gain ** alpha)
                    v *= rng.uniform(.92, 1.08)
                    if v < bv:
                        bj, bv = j, v
            if bj < 0:
                break
            active[bj] = 1
            base.add(bj)
            newbits = masks[bj] & todo
            todo &= ~masks[bj]
            if weights is not None:
                while newbits:
                    bit = newbits & -newbits
                    x = bit.bit_length() - 1
                    w = weights[x]
                    for j in itemsets[x]:
                        marginal[j] -= w
                    newbits -= bit
        if todo:
            continue
        candidate = prune(base)
        ccost = objective(candidate)
        if ccost < bestcost:
            best, bestcost = candidate, ccost
        temp = max(5., 35. * (1. - min(1., (time.monotonic() - exchange_end) / max(.01, finish - exchange_end))))
        if ccost < current_cost or rng.random() < math.exp(min(0., (current_cost - ccost) / temp)):
            current, current_cost = set(candidate), ccost
    return sorted(best)
