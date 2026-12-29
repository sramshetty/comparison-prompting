import math
import random
import time


def _solve_once(instance, time_limit, seed_offset=0):
    U = instance['universe']
    data = instance['sets']
    n = len(data)
    full = (1 << U) - 1
    costs = [int(s['cost']) for s in data]
    item_lists = []
    masks = []
    min_cost = [10**9] * U
    for s in data:
        items = sorted(set(x for x in s['items'] if 0 <= x < U))
        item_lists.append(items)
        m = 0
        for x in items:
            m |= 1 << x
            if s['cost'] < min_cost[x]: min_cost[x] = s['cost']
        masks.append(m)
    useful = [i for i, m in enumerate(masks) if m]
    rng = random.Random(U * 1000003 + n + seed_offset)
    start = time.monotonic()
    deadline = start + max(0.05, time_limit * 0.90)
    best = None
    best_cost = 10**30

    order = sorted(range(U), key=lambda x: min_cost[x])
    thresholds = [min_cost[order[int(U * p)]] for p in (0.25, 0.50, 0.75)]
    ew = [0.78 if min_cost[x] <= thresholds[0] else
          0.93 if min_cost[x] <= thresholds[1] else
          1.10 if min_cost[x] <= thresholds[2] else 1.32 for x in range(U)]
    weighted_masks = []
    for i in range(n):
        cats = [0, 0, 0, 0]
        for x in item_lists[i]:
            if ew[x] < 0.85: c = 0
            elif ew[x] < 1.0: c = 1
            elif ew[x] < 1.2: c = 2
            else: c = 3
            cats[c] |= 1 << x
        weighted_masks.append(cats)

    def prune(chosen):
        counts = [0] * U
        for i in chosen:
            for x in item_lists[i]: counts[x] += 1
        out = list(chosen)
        for i in sorted(chosen, key=lambda x: (costs[x], len(item_lists[x])), reverse=True):
            if all(counts[x] > 1 for x in item_lists[i]):
                for x in item_lists[i]: counts[x] -= 1
                out.remove(i)
        return out

    def greedy(noise=0.0, alpha=0.94, weighted=False, rcl=0.0):
        nonlocal best, best_cost
        uncovered = full
        chosen = []
        remain = set(useful)
        while uncovered:
            top = 0.0
            vals = []
            for i in remain:
                if weighted:
                    c = weighted_masks[i]
                    gain = ((c[0] & uncovered).bit_count() * .78 +
                            (c[1] & uncovered).bit_count() * .93 +
                            (c[2] & uncovered).bit_count() * 1.10 +
                            (c[3] & uncovered).bit_count() * 1.32)
                else:
                    gain = (masks[i] & uncovered).bit_count()
                if gain:
                    score = gain / (costs[i] ** alpha)
                    if noise: score *= rng.uniform(1.0 - noise, 1.0 + noise)
                    vals.append((score, i))
                    if score > top: top = score
            if not vals: return
            if rcl:
                opts = [i for sc, i in vals if sc >= top * (1.0-rcl)]
            else:
                opts = [i for sc, i in vals if sc >= top * (1.0-1e-12)]
            i = rng.choice(opts)
            chosen.append(i)
            remain.remove(i)
            uncovered &= ~masks[i]
        chosen = prune(chosen)
        c = sum(costs[i] for i in chosen)
        if c < best_cost:
            best, best_cost = chosen, c

    def one_to_many(seed):
        chosen = list(seed)
        for _ in range(8):
            if time.monotonic() >= deadline: break
            counts = [0] * U
            for i in chosen:
                for x in item_lists[i]: counts[x] += 1
            unique = {}
            for i in chosen:
                um = 0
                for x in item_lists[i]:
                    if counts[x] == 1: um |= 1 << x
                unique[i] = um
            inside = set(chosen)
            best_delta, best_move = 0, None
            for j in useful:
                if j in inside: continue
                rem = []
                saving = 0
                mj = masks[j]
                for i in chosen:
                    if unique[i] & ~mj == 0:
                        rem.append(i)
                        saving += costs[i]
                delta = saving - costs[j]
                if not rem or delta <= best_delta: continue
                rem_count = {}
                for i in rem:
                    for x in item_lists[i]: rem_count[x] = rem_count.get(x, 0) + 1
                exposed = 0
                for x, v in rem_count.items():
                    if counts[x] == v: exposed |= 1 << x
                if exposed & ~mj: continue
                best_delta, best_move = delta, (j, rem)
            if best_move is None: break
            j, rem = best_move
            for i in rem: chosen.remove(i)
            chosen.append(j)
            chosen = prune(chosen)
        return chosen

    greedy()
    greedy_end = start + max(0.25, time_limit * 0.55)
    it = 0
    while time.monotonic() < greedy_end:
        it += 1
        if it % 6 == 0:
            greedy(noise=rng.uniform(.05, .20), alpha=rng.uniform(.70, .86), weighted=bool(it % 12), rcl=rng.uniform(.02, .12))
        elif it % 6 == 1:
            greedy(noise=rng.uniform(.01, .08), alpha=rng.uniform(.90, 1.0))
        elif it % 6 == 2:
            greedy(noise=rng.uniform(0, .06), alpha=rng.uniform(.82, .94), weighted=True)
        elif it % 6 == 3:
            greedy(noise=rng.uniform(0, .04), alpha=rng.uniform(.88, .98), rcl=rng.uniform(.01, .05))
        elif it % 6 == 4:
            greedy(noise=rng.uniform(.05, .16), alpha=rng.uniform(.78, .93))
        else:
            greedy(noise=rng.uniform(.02, .10), alpha=rng.uniform(.85, .97), weighted=True)

    if best is None: return list(range(n))
    candidate = one_to_many(best)
    cc = sum(costs[i] for i in candidate)
    if cc < best_cost: best, best_cost = candidate, cc

    current = list(best)
    current_cost = best_cost
    trial = 0
    while time.monotonic() < deadline:
        trial += 1
        if trial % 150 == 0:
            current = list(best)
            current_cost = best_cost
        temp = max(8.0, 35.0 * (1.0 - min(1.0, trial / 1800.0)))
        kmax = min(10, max(2, len(current) // 9))
        k = 1
        while k < kmax and rng.random() < .58: k += 1
        group = tuple(rng.sample(current, min(k, len(current))))
        group_set = set(group)
        removed_cost = sum(costs[i] for i in group)
        selected = set(current)
        retained = selected - group_set
        counts = [0] * U
        for i in current:
            for x in item_lists[i]: counts[x] += 1
        rem_counts = {}
        for i in group:
            for x in item_lists[i]: rem_counts[x] = rem_counts.get(x, 0) + 1
        todo = 0
        for x, v in rem_counts.items():
            if counts[x] == v: todo |= 1 << x
        additions = []
        addcost = 0
        cap = removed_cost + max(20, 3 * temp)
        while todo and addcost <= cap:
            bi, bg = -1, 0
            for j in useful:
                if j in retained or j in group_set: continue
                gain = (masks[j] & todo).bit_count()
                if gain and (bi < 0 or gain * costs[bi] > bg * costs[j]):
                    bi, bg = j, gain
            if bi < 0: break
            additions.append(bi)
            addcost += costs[bi]
            todo &= ~masks[bi]
        if todo or addcost > cap: continue
        candidate = prune(list(retained) + additions)
        cc = sum(costs[i] for i in candidate)
        if cc < best_cost:
            best, best_cost = candidate, cc
        if cc < current_cost or rng.random() < math.exp((current_cost - cc) / temp):
            current, current_cost = candidate, cc
    candidate = one_to_many(best)
    if sum(costs[i] for i in candidate) < best_cost: best = candidate
    return best


def solve(instance, time_limit):
    # Independent random trajectories are more robust than spending the full
    # budget on one greedy path. Keep the best valid result across them.
    started = time.monotonic()
    best = None
    best_cost = float("inf")
    nrun = 3
    for r in range(nrun):
        remaining = time_limit - (time.monotonic() - started) - 0.08
        if remaining < 0.45:
            break
        share = remaining / (nrun - r)
        ans = _solve_once(instance, share, r * 12345)
        cost = sum(instance["sets"][i]["cost"] for i in set(ans))
        if cost < best_cost:
            best, best_cost = ans, cost
    return best if best is not None else _solve_once(instance, max(0.1, time_limit * 0.8), 999)
