import time
import random
import heapq
from functools import lru_cache


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    items = [tuple(s['items']) for s in sets]
    costs = [s['cost'] for s in sets]
    masks = []
    freq = [0] * n
    for it in items:
        mask = 0
        for x in it:
            mask |= 1 << x
            freq[x] += 1
        masks.append(mask)
    full = (1 << n) - 1
    t0 = time.monotonic()
    deadline = t0 + max(0.05, float(time_limit) * 0.88)
    rng = random.Random(51432 + n * 37 + m)
    order = sorted(range(n), key=lambda x: freq[x])
    groups = [0] * 4
    for r, x in enumerate(order):
        groups[min(3, r * 4 // n)] |= 1 << x
    avgfreq = [sum(freq[x] for x in order[k*n//4:(k+1)*n//4]) /
               max(1, len(order[k*n//4:(k+1)*n//4])) for k in range(4)]

    def greedy(ids=None, noise=0.0, exponent=1.0, rarity=0.0):
        use = range(m) if ids is None else ids
        if rarity:
            weights = [f ** (-rarity) for f in avgfreq]
            def gainof(mask, rem):
                return sum((mask & rem & gm).bit_count() * w for gm, w in zip(groups, weights))
        else:
            def gainof(mask, rem):
                return (mask & rem).bit_count()
        factor = [1 + noise * (2 * rng.random() - 1) for _ in range(m)] if noise else None
        def score(i, gain):
            return gain ** exponent / costs[i] * (factor[i] if factor else 1.0)
        heap = []
        for i in use:
            g = gainof(masks[i], full)
            if g:
                heap.append((-score(i, g), i))
        heapq.heapify(heap)
        covered = 0
        chosen = []
        flag = bytearray(m)
        while covered != full:
            if not heap:
                return None
            _, i = heapq.heappop(heap)
            if flag[i]:
                continue
            rem = full ^ covered
            gain = gainof(masks[i], rem)
            if not gain:
                continue
            val = score(i, gain)
            while heap and flag[heap[0][1]]:
                heapq.heappop(heap)
            if not heap or val >= -heap[0][0]:
                flag[i] = 1
                chosen.append(i)
                covered |= masks[i]
            else:
                heapq.heappush(heap, (-val, i))
        return chosen

    def normalize(sol):
        live = set(sol)
        cnt = [0] * n
        for i in live:
            for x in items[i]:
                cnt[x] += 1
        total = sum(costs[i] for i in live)
        for i in sorted(live, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                live.remove(i)
                total -= costs[i]
                for x in items[i]:
                    cnt[x] -= 1
        return live, cnt, total

    def exact_cover(priv, live, excluded):
        p = len(priv)
        if not p or p > 13:
            return 10**18, ()
        loc = {x: k for k, x in enumerate(priv)}
        size = 1 << p
        inf = 10**18
        exact_cost = [inf] * size
        bymask = {}
        for j, it in enumerate(items):
            if j in live or j in excluded:
                continue
            sm = 0
            for x in it:
                k = loc.get(x)
                if k is not None:
                    sm |= 1 << k
            if sm and costs[j] < exact_cost[sm]:
                exact_cost[sm] = costs[j]
                bymask[sm] = j
        if not bymask:
            return inf, ()
        supcost = exact_cost[:]
        source = list(range(size))
        for b in range(p):
            bit = 1 << b
            for sm in range(size):
                if not sm & bit:
                    larger = sm | bit
                    if supcost[larger] <= supcost[sm]:
                        supcost[sm] = supcost[larger]
                        source[sm] = source[larger]
        useful = [sm for sm in bymask if source[sm] == sm]
        bybit = [[] for _ in range(p)]
        for sm in useful:
            for k in range(p):
                if sm >> k & 1:
                    bybit[k].append(sm)
        @lru_cache(None)
        def dp(mask):
            if mask == 0:
                return (0, ())
            opts = None
            bits = mask
            while bits:
                bit = (bits & -bits).bit_length() - 1
                ob = bybit[bit]
                if opts is None or len(ob) < len(opts):
                    opts = ob
                    if len(opts) <= 1:
                        break
                bits &= bits - 1
            ans = (inf, ())
            for sm in opts:
                nxt = mask & ~sm
                if nxt == mask:
                    continue
                sc, path = dp(nxt)
                j = bymask[sm]
                if costs[j] + sc < ans[0]:
                    ans = costs[j] + sc, (j,) + path
            return ans
        return dp(size - 1)

    def exact_replace(live, cnt, total, endtime):
        live = set(live)
        for _ in range(3):
            changed = False
            for old in sorted(tuple(live), key=lambda j: costs[j], reverse=True):
                if time.monotonic() >= endtime:
                    return live, cnt, total
                priv = [x for x in items[old] if cnt[x] == 1]
                rcost, replacement = exact_cover(priv, live, {old})
                if rcost < costs[old]:
                    live.remove(old)
                    total -= costs[old]
                    for x in items[old]:
                        cnt[x] -= 1
                    for j in replacement:
                        if j not in live:
                            live.add(j)
                            total += costs[j]
                            for x in items[j]:
                                cnt[x] += 1
                    for j in sorted(tuple(live), key=lambda z: costs[z], reverse=True):
                        if all(cnt[x] > 1 for x in items[j]):
                            live.remove(j)
                            total -= costs[j]
                            for x in items[j]:
                                cnt[x] -= 1
                    changed = True
            if not changed:
                break
        return live, cnt, total

    candidates = []
    construct_end = min(deadline, t0 + max(0.35, time_limit * 0.42))
    trial = 0
    while time.monotonic() < construct_end:
        if trial == 0:
            noise, exponent, rarity = 0.0, 1.0, 0.0
        else:
            noise = rng.choice((0.02, 0.05, 0.1, 0.16, 0.24, 0.32))
            exponent = rng.choice((0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2))
            rarity = rng.choice((0.0, 0.2, 0.4, 0.7, 1.0))
        sol = greedy(None, noise, exponent, rarity)
        if sol:
            live, cnt, val = normalize(sol)
            candidates.append((val, live, cnt))
        trial += 1
    if not candidates:
        live, cnt, val = normalize(greedy())
        candidates = [(val, live, cnt)]
    candidates.sort(key=lambda z: z[0])
    pool = set()
    for _, sol, _ in candidates[:min(14, len(candidates))]:
        pool.update(sol)
    pool_ids = sorted(pool)
    pool_end = min(deadline, time.monotonic() + max(0.2, time_limit * 0.24))
    while time.monotonic() < pool_end:
        noise = rng.choice((0.0, 0.04, 0.1, 0.18, 0.3))
        exponent = rng.choice((0.9, 0.95, 1.0, 1.05, 1.1))
        rarity = rng.choice((0.0, 0.2, 0.4, 0.7, 1.0))
        sol = greedy(pool_ids, noise, exponent, rarity)
        if sol:
            live, cnt, val = normalize(sol)
            candidates.append((val, live, cnt))
    candidates.sort(key=lambda z: z[0])
    best, cnt, bestcost = candidates[0][1], candidates[0][2], candidates[0][0]
    seen = set()
    for val, live0, cnt0 in candidates[:7]:
        sig = frozenset(live0)
        if sig in seen:
            continue
        seen.add(sig)
        if time.monotonic() >= deadline:
            break
        live, newcnt, newval = exact_replace(live0, cnt0, val,
                                              min(deadline, time.monotonic() + 0.20))
        if newval < bestcost:
            best, cnt, bestcost = set(live), newcnt, newval

    for _pass in range(2):
        if time.monotonic() >= deadline:
            break
        ranked = []
        for i in best:
            p = sum(cnt[x] == 1 for x in items[i])
            if 1 <= p <= 8:
                ranked.append((costs[i], p, i))
        ranked.sort(reverse=True)
        tops = [z[2] for z in ranked[:40]]
        pairs = []
        for a in range(len(tops)):
            for b in range(a + 1, len(tops)):
                i, j = tops[a], tops[b]
                if ranked[a][1] + ranked[b][1] <= 13:
                    pairs.append((costs[i] + costs[j], i, j))
        pairs.sort(reverse=True)
        changed = False
        for _, i, j in pairs:
            if time.monotonic() >= deadline:
                break
            if i not in best or j not in best:
                continue
            need = {}
            for x in items[i]:
                need[x] = need.get(x, 0) + 1
            for x in items[j]:
                need[x] = need.get(x, 0) + 1
            priv = [x for x, multiplicity in need.items() if cnt[x] == multiplicity]
            rcost, replacement = exact_cover(priv, best, {i, j})
            if rcost < costs[i] + costs[j]:
                best.remove(i)
                best.remove(j)
                bestcost -= costs[i] + costs[j]
                for x in items[i]:
                    cnt[x] -= 1
                for x in items[j]:
                    cnt[x] -= 1
                for k in replacement:
                    if k not in best:
                        best.add(k)
                        bestcost += costs[k]
                        for x in items[k]:
                            cnt[x] += 1
                for k in sorted(tuple(best), key=lambda z: costs[z], reverse=True):
                    if all(cnt[x] > 1 for x in items[k]):
                        best.remove(k)
                        bestcost -= costs[k]
                        for x in items[k]:
                            cnt[x] -= 1
                changed = True
        if not changed:
            break
    return list(best)
