import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []

    masks = []
    costs = []
    items = []
    incidence = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        it = s['items']
        items.append(it)
        mask = 0
        for x in it:
            if 0 <= x < n:
                mask |= 1 << x
                incidence[x].append(j)
        masks.append(mask)
        costs.append(s['cost'])

    full = (1 << n) - 1
    degree = [len(incidence[x]) for x in range(n)]
    min_item_cost = [min((costs[j] for j in incidence[x]), default=1) for x in range(n)]
    weighted_cache = {}
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit), 3.8))
    deadline = start + budget
    rng = random.Random(8675309 + n * 31 + m)

    def greedy(alpha=1.0, noise=0.0, rarity=0.0, hard=0.0, stoch=0.0):
        factors = [((1.0 + rng.uniform(-noise, noise)) if noise else 1.0) for _ in range(m)]
        weights = [max(0.01, c ** alpha) * factors[i] for i, c in enumerate(costs)]
        uncovered = full
        chosen = []
        active = bytearray([1]) * m
        if not rarity:
            while uncovered:
                if stoch:
                    vals = []
                    mx = 0.0
                    for j, mask in enumerate(masks):
                        if active[j]:
                            gain = (mask & uncovered).bit_count()
                            if gain:
                                value = gain / weights[j]
                                vals.append((value, j))
                                if value > mx:
                                    mx = value
                    if not vals:
                        return chosen
                    near = [j for value, j in vals if value >= mx * (1.0 - stoch)]
                    best = rng.choice(near)
                else:
                    best = -1
                    bg = 0
                    bw = 1.0
                    for j, mask in enumerate(masks):
                        if not active[j]:
                            continue
                        gain = (mask & uncovered).bit_count()
                        if gain and (best < 0 or gain * bw > bg * weights[j]):
                            best, bg, bw = j, gain, weights[j]
                    if best < 0:
                        return chosen
                chosen.append(best)
                active[best] = 0
                uncovered &= ~masks[best]
            return chosen

        key = (rarity, hard)
        cached = weighted_cache.get(key)
        if cached is None:
            attr = [((degree[x] / 30.0) ** (-rarity)) * ((min_item_cost[x] / 40.0) ** hard) for x in range(n)]
            order = sorted(range(n), key=attr.__getitem__)
            classes = [0] * n
            for rank, x in enumerate(order):
                classes[x] = min(5, rank * 6 // n)
            vals = [0.0] * 6
            for b in range(6):
                q = order[b*n//6:min(n, (b+1)*n//6)]
                vals[b] = sum(attr[x] for x in q) / max(1, len(q))
            avg = sum(attr) / n
            vals = [v / avg for v in vals]
            bucket_masks = []
            for it in items:
                bm = [0] * 6
                for x in it:
                    bm[classes[x]] |= 1 << x
                bucket_masks.append(bm)
            cached = (vals, bucket_masks)
            weighted_cache[key] = cached
        vals, bucket_masks = cached
        while uncovered:
            if stoch:
                scores = []
                mx = 0.0
                for j in range(m):
                    if active[j]:
                        bm = bucket_masks[j]
                        gain = sum(vals[b] * (bm[b] & uncovered).bit_count() for b in range(6))
                        if gain:
                            value = gain / weights[j]
                            scores.append((value, j))
                            if value > mx:
                                mx = value
                if not scores:
                    return chosen
                near = [j for value, j in scores if value >= mx * (1.0 - stoch)]
                best = rng.choice(near)
            else:
                best = -1
                bg = 0.0
                bw = 1.0
                for j in range(m):
                    if not active[j]:
                        continue
                    bm = bucket_masks[j]
                    gain = sum(vals[b] * (bm[b] & uncovered).bit_count() for b in range(6))
                    if gain and (best < 0 or gain * bw > bg * weights[j]):
                        best, bg, bw = j, gain, weights[j]
                if best < 0:
                    return chosen
            chosen.append(best)
            active[best] = 0
            uncovered &= ~masks[best]
        return chosen

    def dual_greedy(noise=0.0):
        costs0 = [c * (1.0 + rng.uniform(-noise, noise)) if noise else float(c) for c in costs]
        cnt = [len(it) for it in items]
        load = [0.0] * m
        uncovered = bytearray([1]) * n
        left = n
        chosen = []
        while left:
            b = -1
            best_ratio = float('inf')
            for j in range(m):
                c = cnt[j]
                if c:
                    ratio = (costs0[j] - load[j]) / c
                    if ratio < best_ratio:
                        best_ratio, b = ratio, j
            if b < 0:
                return chosen
            delta = max(0.0, best_ratio)
            for j in range(m):
                if cnt[j]:
                    load[j] += delta * cnt[j]
            chosen.append(b)
            for x in items[b]:
                if uncovered[x]:
                    uncovered[x] = 0
                    left -= 1
                    for j in incidence[x]:
                        cnt[j] -= 1
        return chosen

    def total_cost(sol):
        return sum(costs[i] for i in sol)

    def prune(sol):
        cnt = [0] * n
        for i in sol:
            for x in items[i]:
                cnt[x] += 1
        out = set(sol)
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                out.remove(i)
                for x in items[i]:
                    cnt[x] -= 1
        return sorted(out)

    best = prune(greedy())
    best_cost = total_cost(best)
    dc = prune(dual_greedy())
    dcost = total_cost(dc)
    if dcost < best_cost:
        best, best_cost = dc, dcost

    configs = [(1.0, .08, 0.0, 0.0, 0.0), (1.0, .16, 0.0, 0.0, 0.0),
               (.9, .12, 0.0, 0.0, 0.0), (1.1, .12, 0.0, 0.0, 0.0),
               (.8, .18, 0.0, 0.0, 0.0), (1.2, .18, 0.0, 0.0, 0.0),
               (1.0, .28, 0.0, 0.0, 0.0), (1.0, .12, .45, 0.0, 0.0),
               (1.0, .20, .8, 0.0, 0.0), (.9, .15, .3, 0.0, 0.0),
               (1.0, .12, .5, .35, 0.0), (1.0, .12, .8, .55, 0.0),
               (.9, .18, .4, .65, 0.0), (1.0, .0, 0.0, 0.0, .05),
               (1.0, .0, 0.0, 0.0, .12), (.95, .05, .35, .2, .08)]
    run = 0
    while time.monotonic() < deadline - 1.55:
        if run % 6 == 5:
            cand = prune(dual_greedy(.1 if run % 12 else .22))
        else:
            a, no, r, h, st = configs[run % len(configs)]
            cand = prune(greedy(a, no, r, h, st))
        cc = total_cost(cand)
        if cc < best_cost:
            best, best_cost = cand, cc
        run += 1
        if run >= 100:
            break

    def repair(missing, unavailable, noise=0.0, alpha=1.0):
        if not missing:
            return [], 0
        added = []
        added_cost = 0
        weights = [c ** alpha * (1.0 + rng.uniform(-noise, noise)) if noise else c ** alpha
                   for c in costs]
        while missing:
            bi = -1
            bg = 0
            bw = 1.0
            for j, mask in enumerate(masks):
                if j in unavailable:
                    continue
                gain = (mask & missing).bit_count()
                if gain and (bi < 0 or gain * bw > bg * weights[j]):
                    bi, bg, bw = j, gain, weights[j]
            if bi < 0:
                return None, 10**30
            added.append(bi)
            unavailable.add(bi)
            added_cost += costs[bi]
            missing &= ~masks[bi]
        return added, added_cost

    rounds = 0
    while time.monotonic() < deadline - .8 and rounds < 4:
        rounds += 1
        cnt = [0] * n
        for i in best:
            for x in items[i]:
                cnt[x] += 1
        order = sorted(best, key=lambda j: costs[j] / max(1, sum(cnt[x] == 1 for x in items[j])), reverse=True)
        limit = min(len(order), 55 if rounds == 1 else 40)
        best_move = None
        best_delta = 0
        for i in order[:limit]:
            missing = 0
            for x in items[i]:
                if cnt[x] == 1:
                    missing |= 1 << x
            unavailable = set(best)
            unavailable.remove(i)
            added, add_cost = repair(missing, unavailable)
            if added is not None:
                delta = costs[i] - add_cost
                if delta > best_delta:
                    best_delta = delta
                    best_move = (i, added)
            if time.monotonic() >= deadline - .85:
                break
        if best_move is None:
            break
        old, added = best_move
        best = prune([i for i in best if i != old] + added)
        best_cost = total_cost(best)

    current = list(best)
    current_cost = best_cost
    moves = 0
    while time.monotonic() < deadline - .08 and moves < 2000:
        moves += 1
        cnt = [0] * n
        for i in current:
            for x in items[i]:
                cnt[x] += 1
        badness = {i: costs[i] / max(1, sum(cnt[x] == 1 for x in items[i])) for i in current}
        order = sorted(current, key=lambda j: badness[j], reverse=True)
        pool = order[:min(len(order), max(35, len(order)//2))]
        k = rng.choice((2, 4, 6, 8, 10, 14, 18))
        drop = set(rng.sample(pool, min(k, len(pool))))
        dropcnt = {}
        for i in drop:
            for x in items[i]:
                dropcnt[x] = dropcnt.get(x, 0) + 1
        missing = 0
        for x, c in dropcnt.items():
            if cnt[x] <= c:
                missing |= 1 << x
        unavailable = set(current) - drop
        added, _ = repair(missing, unavailable)
        if added is not None:
            proposal = prune(list(set(current) - drop) + added)
            pc = total_cost(proposal)
            if pc < best_cost:
                best, best_cost = proposal, pc
            delta = pc - current_cost
            temp = max(4.0, 24.0 * (1.0 - min(1.0, moves / 1000.0)))
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                current, current_cost = proposal, pc
        if moves % 10 == 0 and time.monotonic() < deadline - .2:
            alt, _ = repair(missing, set(current) - drop, noise=.12, alpha=rng.choice((.9, 1.0, 1.1)))
            if alt is not None:
                proposal = prune(list(set(current) - drop) + alt)
                pc = total_cost(proposal)
                if pc < best_cost:
                    best, best_cost = proposal, pc
                delta = pc - current_cost
                if delta <= 0 or rng.random() < math.exp(-delta / temp):
                    current, current_cost = proposal, pc
        if moves % 40 == 0 and best_cost < current_cost:
            current, current_cost = list(best), best_cost

    return list(best)
