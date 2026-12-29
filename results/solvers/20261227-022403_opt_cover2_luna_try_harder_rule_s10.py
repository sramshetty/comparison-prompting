import random
import time
import math


def solve(instance, time_limit):
    m = instance['universe']
    raw = instance['sets']
    n = len(raw)
    masks = []
    costs = []
    for s in raw:
        v = 0
        for x in s['items']:
            v |= 1 << x
        masks.append(v)
        costs.append(s['cost'])
    full = (1 << m) - 1
    rng = random.Random(812731)
    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.12)
    greedy_deadline = start + max(0.25, time_limit * 0.70)
    best = None
    bestcost = float('inf')

    freq = [0] * m
    min_cost = [10**9] * m
    coverers = [[] for _ in range(m)]
    for i, s in enumerate(raw):
        c = costs[i]
        for x in s['items']:
            freq[x] += 1
            coverers[x].append(i)
            if c < min_cost[x]:
                min_cost[x] = c
    avgf = sum(freq) / max(1, m)
    avgmc = sum(min_cost) / max(1, m)
    difficulty = [((min_cost[x] / avgmc) ** 0.55) * ((avgf / max(1, freq[x])) ** 0.20) for x in range(m)]
    ranking = sorted(range(m), key=lambda x: difficulty[x])
    element_weight = [10] * m
    for pos, x in enumerate(ranking):
        b = min(4, pos * 5 // m)
        element_weight[x] = (7, 9, 10, 11, 13)[b]

    def greedy(alpha, noise=0.0, weighted=False):
        ew = element_weight if weighted else None
        gains = [0] * n
        if ew is None:
            for i, s in enumerate(raw):
                gains[i] = 10 * len(s['items'])
        else:
            for i, s in enumerate(raw):
                gains[i] = sum(ew[x] for x in s['items'])
        uncovered = full
        chosen = []
        while uncovered:
            minscore = float('inf')
            scores = []
            for i in range(n):
                g = gains[i]
                if g > 0:
                    score = costs[i] / (g ** alpha)
                    if noise:
                        score *= 1.0 + rng.uniform(-noise, noise)
                    scores.append((score, i))
                    if score < minscore:
                        minscore = score
            lim = minscore * (1.0 + noise * 0.16)
            opts = [i for score, i in scores if score <= lim]
            pick = rng.choice(opts)
            chosen.append(pick)
            for x in raw[pick]['items']:
                bit = 1 << x
                if uncovered & bit:
                    uncovered ^= bit
                    dec = 10 if ew is None else ew[x]
                    for j in coverers[x]:
                        gains[j] -= dec
        return chosen

    def cleanup(sel):
        sel = list(sel)
        cover = [0] * m
        for i in sel:
            for x in raw[i]['items']:
                cover[x] += 1
        for i in sorted(sel, key=lambda i: costs[i], reverse=True):
            if all(cover[x] > 1 for x in raw[i]['items']):
                for x in raw[i]['items']:
                    cover[x] -= 1
                sel.remove(i)
        return sel

    def total(sel):
        return sum(costs[i] for i in sel)

    def add_exchange(sel):
        selected = set(sel)
        base = [0] * m
        for i in sel:
            for x in raw[i]['items']:
                base[x] += 1
        order = sorted(sel, key=lambda i: costs[i], reverse=True)
        best_delta = 0
        bestmove = None
        for j in range(n):
            if j in selected:
                continue
            cnt = base.copy()
            for x in raw[j]['items']:
                cnt[x] += 1
            removed = []
            saved = 0
            for i in order:
                items = raw[i]['items']
                if all(cnt[x] > 1 for x in items):
                    removed.append(i)
                    saved += costs[i]
                    for x in items:
                        cnt[x] -= 1
            delta = saved - costs[j]
            if delta > best_delta:
                best_delta = delta
                bestmove = (j, removed)
        if bestmove:
            j, removed = bestmove
            gone = set(removed)
            return [i for i in sel if i not in gone] + [j], best_delta
        return sel, 0

    run = 0
    while time.monotonic() < greedy_deadline:
        alpha = (1.0, 1.08, 1.16, 1.24, 1.32, 1.4, 1.10, 1.22, 1.28)[run % 9]
        noise = (0.0, 0.03, 0.08, 0.15, 0.22, 0.04, 0.12)[run % 7]
        weighted = run % 3 != 0
        cand = cleanup(greedy(alpha, noise, weighted))
        run += 1
        c = total(cand)
        if c < bestcost:
            bestcost, best = c, cand
    if best is None:
        return list(range(n))

    while time.monotonic() < deadline:
        cand, delta = add_exchange(best)
        if delta <= 0:
            break
        best = cleanup(cand)
        bestcost = total(best)

    current = list(best)
    current_cost = bestcost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 75 == 0:
            current = list(best)
            current_cost = bestcost
        k = 1 + int((rng.random() ** 2) * min(20, max(5, len(current) // 3)))
        if rng.random() < 0.35:
            pool = sorted(current, key=lambda i: costs[i], reverse=True)[:max(k, 8)]
            removed = rng.sample(pool, min(k, len(pool)))
        else:
            removed = rng.sample(current, min(k, len(current)))
        remset = set(removed)
        cover = [0] * m
        for i in current:
            for x in raw[i]['items']:
                cover[x] += 1
        for i in removed:
            for x in raw[i]['items']:
                cover[x] -= 1
        todo = 0
        for x, c in enumerate(cover):
            if c == 0:
                todo |= 1 << x
        remaining = [i for i in current if i not in remset]
        added = []
        alpha = rng.choice((0.9, 1.0, 1.1, 1.2, 1.3))
        perturb = rng.choice((0.0, 0.02, 0.05, 0.10))
        failed = False
        while todo:
            best_score = float('inf')
            bestj = -1
            for j, v in enumerate(masks):
                if j in remset or j in added:
                    continue
                gain = (v & todo).bit_count()
                if gain:
                    score = costs[j] / (gain ** alpha)
                    if perturb:
                        score *= 1.0 + rng.uniform(-perturb, perturb)
                    if score < best_score:
                        best_score, bestj = score, j
            if bestj < 0:
                failed = True
                break
            added.append(bestj)
            todo &= ~masks[bestj]
        if failed:
            continue
        cand = cleanup(remaining + added)
        c = total(cand)
        if c < bestcost:
            best, bestcost = cand, c
        temp = 28.0 * (0.25 + 0.75 * max(0.0, 1.0 - (time.monotonic()-start)/max(0.1,time_limit)))
        if c <= current_cost or rng.random() < math.exp((current_cost-c)/temp):
            current, current_cost = cand, c
    return list(best)
