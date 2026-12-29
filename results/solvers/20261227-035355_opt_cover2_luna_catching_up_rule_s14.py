import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    if n == 0:
        return []

    masks, costs, items = [], [], []
    by_item = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        its = list(set(s['items']))
        items.append(its)
        mask = 0
        for x in its:
            if 0 <= x < n:
                mask |= 1 << x
                by_item[x].append(i)
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1
    degree = [len(v) for v in by_item]
    deadline = time.perf_counter() + max(0.05, min(float(time_limit), 4.0) - 0.12)
    seed = n * 1000003 + m * 9176 + sum(costs)
    rng = random.Random(seed)
    best, best_cost = None, float('inf')

    def greedy(alpha, jitter, costnoise, power, prefix=()):
        weights = [((1.0 / max(1, degree[x])) ** alpha) * rng.uniform(1-jitter, 1+jitter)
                   for x in range(n)]
        chosen = list(prefix)
        picked = bytearray(m)
        covered = 0
        for i in prefix:
            picked[i] = 1
            covered |= masks[i]
        unc = full & ~covered
        if not unc:
            return chosen
        gain = [0.0] * m
        for i, its in enumerate(items):
            if not picked[i]:
                gain[i] = sum(weights[x] for x in its if (unc >> x) & 1)
        while unc:
            best_i, best_ratio = -1, float('inf')
            for i in range(m):
                g = gain[i]
                if not picked[i] and g > 1e-12:
                    r = costs[i] * costnoise[i] / (g ** power)
                    if r < best_ratio:
                        best_ratio, best_i = r, i
            if best_i < 0:
                return None
            picked[best_i] = 1
            chosen.append(best_i)
            newly = masks[best_i] & unc
            unc &= ~newly
            while newly:
                b = newly & -newly
                x = b.bit_length() - 1
                w = weights[x]
                for j in by_item[x]:
                    gain[j] -= w
                newly -= b
        return chosen

    def improve(chosen, local_deadline):
        chosen = list(chosen)
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                chosen.remove(i)
        in_sol = set(chosen)

        def repair(req, banned, limit_cost):
            rem = req
            adds, total = [], 0
            mode = rng.randrange(4)
            while rem and time.perf_counter() < local_deadline:
                bits = rem
                rx, rc = -1, 1 << 60
                while bits:
                    b = bits & -bits
                    x = b.bit_length() - 1
                    if len(by_item[x]) < rc:
                        rx, rc = x, len(by_item[x])
                    bits -= b
                bj, br = -1, float('inf')
                for j in by_item[rx]:
                    if j in banned or j in in_sol or j in adds:
                        continue
                    g = (masks[j] & rem).bit_count()
                    if g:
                        if mode == 0:
                            q = costs[j] / g
                        elif mode == 1:
                            q = costs[j] / (g ** 1.5)
                        elif mode == 2:
                            q = costs[j] / (g ** 0.7)
                        else:
                            q = float(costs[j])
                        if q < br:
                            br, bj = q, j
                if bj < 0 or total + costs[bj] >= limit_cost:
                    break
                adds.append(bj)
                total += costs[bj]
                rem &= ~masks[bj]
            return (tuple(adds), total) if not rem and adds and total < limit_cost else (None, total)

        while time.perf_counter() < local_deadline:
            did = False
            # Single-set deletion and repair.
            for old in sorted(chosen, key=lambda j: costs[j], reverse=True):
                req = 0
                for x in items[old]:
                    if counts[x] == 1:
                        req |= 1 << x
                if not req:
                    adds, total = (), 0
                else:
                    bits = req
                    rx, rc = -1, 1 << 60
                    while bits:
                        b = bits & -bits
                        x = b.bit_length() - 1
                        if len(by_item[x]) < rc:
                            rx, rc = x, len(by_item[x])
                        bits -= b
                    adds, total = None, costs[old]
                    for j in by_item[rx]:
                        if j != old and j not in in_sol and costs[j] < total and (masks[j] & req) == req:
                            adds, total = (j,), costs[j]
                    if adds is None:
                        adds, total = repair(req, {old}, costs[old])
                if adds is not None and total < costs[old]:
                    for x in items[old]:
                        counts[x] -= 1
                    chosen.remove(old)
                    in_sol.remove(old)
                    for j in adds:
                        chosen.append(j)
                        in_sol.add(j)
                        for x in items[j]:
                            counts[x] += 1
                    did = True
                    break
                if time.perf_counter() >= local_deadline:
                    break
            if did:
                continue

            # Random two-set ruin/recreate moves.
            pool = sorted(chosen, key=lambda j: costs[j], reverse=True)
            if len(pool) < 2:
                break
            top = set(pool[:max(2, (len(pool)+1)//2)])
            pairs = [(pool[u], pool[v]) for u in range(len(pool))
                     for v in range(u + 1, len(pool))
                     if pool[u] in top or pool[v] in top]
            pairs.sort(key=lambda pair: costs[pair[0]] + costs[pair[1]], reverse=True)
            for a, b in pairs:
                if time.perf_counter() >= local_deadline:
                    break
                pairmask = masks[a] | masks[b]
                req = 0
                bits = pairmask
                both = masks[a] & masks[b]
                while bits:
                    bit = bits & -bits
                    x = bit.bit_length() - 1
                    hits = 1 + (1 if both & bit else 0)
                    if counts[x] == hits:
                        req |= bit
                    bits -= bit
                limit = costs[a] + costs[b]
                if not req:
                    adds, total = (), 0
                else:
                    adds, total = repair(req, {a, b}, limit)
                if adds is not None and total < limit:
                    for x in items[a]:
                        counts[x] -= 1
                    for x in items[b]:
                        counts[x] -= 1
                    chosen.remove(a)
                    chosen.remove(b)
                    in_sol.remove(a)
                    in_sol.remove(b)
                    for j in adds:
                        chosen.append(j)
                        in_sol.add(j)
                        for x in items[j]:
                            counts[x] += 1
                    did = True
                    break
            if not did:
                continue
        return chosen

    run_no = 0
    while run_no < 200 and time.perf_counter() < deadline - 0.60:
        run_no += 1
        if run_no == 1:
            alpha, jitter, strength, power = 0.0, 0.0, 0.0, 1.0
        else:
            alphas = (0.0, 0.4, 0.8, 1.2, 1.8, 2.5)
            alpha = alphas[(run_no - 2) % len(alphas)]
            jitter = (0.0, 0.15, 0.35, 0.65)[(run_no // len(alphas)) % 4]
            strength = (0.0, 0.05, 0.12, 0.25, 0.45, 0.70)[(run_no - 2) % 6]
            powers = (0.75, 0.9, 1.0, 1.15, 1.35, 1.7)
            power = powers[(run_no // 2) % len(powers)]
        costnoise = [rng.uniform(1.0-strength, 1.0+strength) for _ in range(m)]
        prefix = ()
        if best and run_no % 4 != 0:
            drop_low = max(2, len(best) // 16)
            drop_high = max(drop_low, len(best) // 3)
            k = rng.randint(drop_low, drop_high)
            k = min(k, len(best)-1) if len(best) > 1 else 1
            removed = set(rng.sample(best, k))
            prefix = [i for i in best if i not in removed]
        sol = greedy(alpha, jitter, costnoise, power, prefix)
        if sol is None:
            continue
        sol = improve(sol, min(deadline - 0.57, time.perf_counter() + 0.004))
        c = sum(costs[i] for i in set(sol))
        if c < best_cost:
            best_cost, best = c, list(dict.fromkeys(sol))
    if best is not None:
        best = improve(best, deadline - 0.02)
        best_cost = sum(costs[i] for i in set(best))
    return best if best is not None else list(range(m))
