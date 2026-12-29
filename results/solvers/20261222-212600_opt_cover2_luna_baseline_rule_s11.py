import heapq
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    incidence = [[] for _ in range(n)]
    for j, it in enumerate(items):
        b = 0
        for x in it:
            b |= 1 << x
            if 0 <= x < n:
                incidence[x].append(j)
        masks.append(b)
    degree = [len(row) for row in incidence]
    avgdeg = sum(degree) / max(1, n)
    avgsize = sum(len(it) for it in items) / max(1, m)
    rarity_options = (0.0,) if avgsize < 25 else (0.0, 0.0, 0.0, 0.0, 0.35, 0.7)

    full = (1 << n) - 1
    start = time.perf_counter()
    budget = max(0.05, min(float(time_limit) * 0.82, float(time_limit) - 0.12))
    deadline = start + budget
    seed = (n << 16) ^ m ^ sum(costs)
    rng = random.Random(seed)
    rarity_rng = random.Random(seed ^ 0x6A09E667)

    def clean(sel):
        sel = set(sel)
        cnt = [0] * n
        for i in sel:
            for x in items[i]:
                cnt[x] += 1
        for i in sorted(sel, key=lambda q: costs[q], reverse=True):
            if all(cnt[x] >= 2 for x in items[i]):
                sel.remove(i)
                for x in items[i]:
                    cnt[x] -= 1
        return sel

    def greedy(noise, alpha=1.0, rarity=0.0):
        if rarity:
            weight = [(avgdeg / max(1, d)) ** rarity for d in degree]
            gains = [sum(weight[x] for x in it) for it in items]
        else:
            weight = None
            gains = [len(it) for it in items]
        chosen_flag = [False] * m
        heap = [(noise[j] * costs[j] / (gains[j] ** alpha), j, gains[j])
                for j in range(m) if gains[j] > 0]
        heapq.heapify(heap)
        uncovered = full
        chosen = []
        while uncovered:
            best = -1
            while heap:
                _, j, oldgain = heapq.heappop(heap)
                if not chosen_flag[j] and gains[j] == oldgain and oldgain > 0:
                    best = j
                    break
            if best < 0:
                break
            chosen_flag[best] = True
            chosen.append(best)
            for x in items[best]:
                bit = 1 << x
                if uncovered & bit:
                    uncovered ^= bit
                    delta = weight[x] if weight is not None else 1
                    for k in incidence[x]:
                        if not chosen_flag[k] and gains[k] > 0:
                            gains[k] -= delta
                            if gains[k] > 0:
                                heapq.heappush(heap, (noise[k] * costs[k] / (gains[k] ** alpha), k, gains[k]))
        return clean(chosen)

    def refine(sel):
        sel = clean(sel)
        for _ in range(16):
            if time.perf_counter() > deadline:
                break
            cnt = [0] * n
            for i in sel:
                for x in items[i]:
                    cnt[x] += 1
            priv = {}
            single = 0
            for i in sel:
                b = 0
                for x in items[i]:
                    if cnt[x] == 1:
                        b |= 1 << x
                priv[i] = b
                single |= b

            best_add = -1
            best_removed = None
            best_saving = 0
            selected = set(sel)
            order = sorted(sel, key=lambda q: costs[q], reverse=True)
            for j, b in enumerate(masks):
                if j in selected:
                    continue
                singleton = single & ~b
                removed = []
                saved = 0
                for i in order:
                    if masks[i] & singleton:
                        continue
                    removed.append(i)
                    saved += costs[i]
                    for x in items[i]:
                        if cnt[x] == 2 and not (b >> x) & 1:
                            singleton |= 1 << x
                        cnt[x] -= 1
                for i in removed:
                    for x in items[i]:
                        cnt[x] += 1
                saving = saved - costs[j]
                if saving > best_saving:
                    best_saving = saving
                    best_add, best_removed = j, removed
                if (j & 63) == 0 and time.perf_counter() > deadline:
                    break
            if best_add >= 0:
                sel.difference_update(best_removed)
                sel.add(best_add)
                sel = clean(sel)
                continue

            best_i = -1
            best_cover = None
            best_saving = 0
            selected = set(sel)
            for i in sel:
                target = priv[i]
                if not target:
                    continue
                remaining = target
                cover = []
                while remaining:
                    best = -1
                    bestval = float('inf')
                    for j, b in enumerate(masks):
                        if j in selected:
                            continue
                        gain = (b & remaining).bit_count()
                        if gain:
                            val = costs[j] / gain
                            if val < bestval:
                                bestval, best = val, j
                    if best < 0:
                        break
                    cover.append(best)
                    remaining &= ~masks[best]
                if not remaining:
                    targets = [x for x in range(n) if (target >> x) & 1]
                    f = {x: 0 for x in targets}
                    for j in cover:
                        for x in items[j]:
                            if x in f:
                                f[x] += 1
                    trimmed = set(cover)
                    for j in sorted(cover, key=lambda q: costs[q], reverse=True):
                        if all(f[x] >= 2 for x in items[j] if x in f):
                            trimmed.remove(j)
                            for x in items[j]:
                                if x in f:
                                    f[x] -= 1
                    cover_cost = sum(costs[j] for j in trimmed)
                    if cover_cost < costs[i] and costs[i] - cover_cost > best_saving:
                        best_i, best_cover = i, trimmed
                        best_saving = costs[i] - cover_cost
                if time.perf_counter() > deadline:
                    break
            if best_i >= 0:
                sel.remove(best_i)
                sel.update(best_cover)
                sel = clean(sel)
                continue
            break
        return sel

    best = None
    best_cost = float('inf')
    greedy_end = start + budget * 0.63
    while time.perf_counter() < greedy_end:
        jitter = rng.uniform(0.03, 0.42)
        noise = [rng.uniform(1.0-jitter, 1.0+jitter) for _ in range(m)]
        alpha = rng.choice((0.88, 0.94, 1.0, 1.0, 1.06, 1.12))
        rarity = rarity_rng.choice(rarity_options)
        cand = greedy(noise, alpha, rarity)
        c = sum(costs[i] for i in cand)
        if c < best_cost:
            best, best_cost = cand, c

    if best is None:
        best = clean(range(m))

    starts = [best]
    for _ in range(4):
        if time.perf_counter() >= start + budget * 0.73:
            break
        noise = [rng.uniform(0.72, 1.28) for _ in range(m)]
        starts.append(greedy(noise, rng.choice((0.90, 0.96, 1.0, 1.04, 1.10)), rarity_rng.choice(rarity_options)))
    for cand in starts:
        if time.perf_counter() >= deadline:
            break
        cand = refine(cand)
        c = sum(costs[i] for i in cand)
        if c < best_cost:
            best, best_cost = cand, c

    return sorted(best)
