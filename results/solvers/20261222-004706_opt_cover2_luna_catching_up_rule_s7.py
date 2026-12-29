import time
import random
import math


def solve(instance, time_limit):
    start = time.monotonic()
    universe = instance['universe']
    sets = instance['sets']
    n = len(sets)
    full = (1 << universe) - 1
    costs = [s['cost'] for s in sets]
    inv_cost = [1.0 / max(1, c) for c in costs]
    masks = []
    for s in sets:
        m = 0
        for x in s['items']:
            if 0 <= x < universe:
                m |= 1 << x
        masks.append(m)

    usable = [i for i, m in enumerate(masks) if m]
    by_cost = sorted(usable, key=lambda i: costs[i])
    rng = random.Random((universe << 20) ^ n ^ sum(costs))
    deadline = start + max(0.15, time_limit - 0.25)
    construct_deadline = min(deadline - 0.65, start + max(0.55, time_limit * 0.43))

    best = None
    bestcost = float('inf')

    def greedy(noise, alpha=1.0):
        covered = 0
        chosen = []
        remaining = set(usable)
        while covered != full:
            need = full ^ covered
            pick = -1
            top = 0.0
            for i in remaining:
                gain = (masks[i] & need).bit_count()
                if gain:
                    v = gain / ((costs[i] ** alpha) * noise[i])
                    if v > top:
                        top, pick = v, i
            if pick < 0:
                return None
            chosen.append(pick)
            covered |= masks[pick]
            remaining.remove(pick)
        return chosen

    def improve(chosen):
        chosen = list(dict.fromkeys(chosen))
        selected = set(chosen)
        while True:
            cnt = [0] * universe
            for i in chosen:
                for x in sets[i]['items']:
                    if 0 <= x < universe:
                        cnt[x] += 1
            gone = [i for i in chosen if all(cnt[x] > 1 for x in sets[i]['items'] if 0 <= x < universe)]
            if not gone:
                break
            for i in gone:
                selected.discard(i)
            chosen = [i for i in chosen if i in selected]

        while True:
            cnt = [0] * universe
            for i in chosen:
                for x in sets[i]['items']:
                    if 0 <= x < universe:
                        cnt[x] += 1
            uniq = 0
            for x, c in enumerate(cnt):
                if c == 1:
                    uniq |= 1 << x
            action = False
            for p, old in enumerate(chosen):
                need = masks[old] & uniq
                if not need:
                    chosen.pop(p)
                    selected.remove(old)
                    action = True
                    break
                oldcost = costs[old]
                for new in by_cost:
                    if costs[new] >= oldcost:
                        break
                    if new not in selected and (masks[new] & need) == need:
                        chosen[p] = new
                        selected.remove(old)
                        selected.add(new)
                        action = True
                        break
                if action:
                    break
            if not action:
                break
        return chosen

    trial = 0
    while time.monotonic() < construct_deadline:
        trial += 1
        sigma = (0.015, 0.05, 0.10, 0.18, 0.28, 0.40)[trial % 6]
        noise = [rng.lognormvariate(0.0, sigma) for _ in range(n)]
        alpha = (0.90, 0.96, 1.0, 1.0, 1.04, 1.10)[trial % 6]
        cand = greedy(noise, alpha)
        if cand is None:
            continue
        c = sum(costs[i] for i in cand)
        if c < bestcost or trial % 4 == 0:
            cand = improve(cand)
            c = sum(costs[i] for i in cand)
            if c < bestcost:
                best, bestcost = cand, c

    if best is None:
        cand = greedy([1.0] * n)
        best = cand if cand is not None else list(range(n))
        bestcost = sum(costs[i] for i in best)

    current = list(best)
    current_cost = bestcost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        selected = set(current)
        k = rng.choices((1, 2, 3, 4, 5, 7, 9), (20, 25, 23, 15, 9, 5, 3))[0]
        k = min(k, len(current))

        if rng.random() < 0.65:
            cnt = [0] * universe
            for i in current:
                for x in sets[i]['items']:
                    if 0 <= x < universe:
                        cnt[x] += 1
            weights = []
            for i in current:
                unique = sum(1 for x in sets[i]['items'] if 0 <= x < universe and cnt[x] == 1)
                weights.append((costs[i] / (unique + 2.0)) ** 1.25)
            removed = set()
            ids = list(current)
            ws = weights[:]
            for _ in range(k):
                total = sum(ws)
                r = rng.random() * total
                acc = 0.0
                p = len(ids) - 1
                for z, w in enumerate(ws):
                    acc += w
                    if acc >= r:
                        p = z
                        break
                removed.add(ids.pop(p))
                ws.pop(p)
        else:
            removed = set(rng.sample(current, k))

        remain = [i for i in current if i not in removed]
        covered = 0
        for i in remain:
            covered |= masks[i]
        need = full & ~covered
        adds = []
        addcost = 0
        banned = selected - removed
        noise = [rng.uniform(0.93, 1.07) for _ in range(n)]
        alpha = rng.uniform(0.92, 1.08)
        while need:
            pick = -1
            top = 0.0
            for j in usable:
                if j in banned or j in removed:
                    continue
                gain = (masks[j] & need).bit_count()
                if gain:
                    val = gain * inv_cost[j] * noise[j]
                    if val > top:
                        top, pick = val, j
            if pick < 0:
                break
            adds.append(pick)
            addcost += costs[pick]
            need &= ~masks[pick]

        if need:
            continue
        cc = current_cost - sum(costs[i] for i in removed) + addcost
        if cc <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - cc) / 12.0)):
            candidate = improve(remain + adds)
            cc = sum(costs[i] for i in candidate)
            if cc < bestcost:
                best, bestcost = candidate, cc
            if cc <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - cc) / 10.0)):
                current, current_cost = candidate, cc
        if iteration % 60 == 0 and bestcost < current_cost:
            current, current_cost = list(best), bestcost

    return list(improve(best))
