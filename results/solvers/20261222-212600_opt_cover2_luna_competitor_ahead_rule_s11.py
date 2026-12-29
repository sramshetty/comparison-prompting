import time
import random


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    if n <= 0:
        return []
    masks, costs, item_lists = [], [], []
    freq = [0] * n
    item_sets = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        items = []
        for x in s['items']:
            if 0 <= x < n and not ((mask >> x) & 1):
                mask |= 1 << x
                items.append(x)
                freq[x] += 1
                item_sets[x].append(i)
        masks.append(mask)
        item_lists.append(items)
        costs.append(float(s['cost']))
    full = (1 << n) - 1
    rng = random.Random((n * 1000003 + m * 9176) & 0xffffffff)
    start = time.monotonic()
    deadline = start + max(0.02, min(float(time_limit) * 0.90, float(time_limit) - 0.12))

    def greedy(noise=None, weights=None, alpha=1.0, rcl=0.0):
        uncovered = full
        picked = []
        while uncovered:
            bi, br = -1, float('inf')
            vals = [] if rcl else None
            if weights is None:
                for i, mask in enumerate(masks):
                    gain = (mask & uncovered).bit_count()
                    if gain:
                        ratio = costs[i] * (1.0 if noise is None else noise[i]) / (gain ** alpha)
                        if ratio < br:
                            br, bi = ratio, i
                        if vals is not None:
                            vals.append((ratio, i))
            else:
                for i, items in enumerate(item_lists):
                    gain = 0.0
                    for x in items:
                        if (uncovered >> x) & 1:
                            gain += weights[x]
                    if gain:
                        ratio = costs[i] * (1.0 if noise is None else noise[i]) / (gain ** alpha)
                        if ratio < br:
                            br, bi = ratio, i
                        if vals is not None:
                            vals.append((ratio, i))
            if bi < 0:
                return None
            if vals is not None:
                cutoff = br * (1.0 + rcl)
                candidates = [i for ratio, i in vals if ratio <= cutoff]
                bi = rng.choice(candidates)
            picked.append(bi)
            uncovered &= ~masks[bi]
        return picked

    def remove_redundant(picked):
        cnt = [0] * n
        for i in picked:
            for x in item_lists[i]:
                cnt[x] += 1
        live = set(picked)
        for i in sorted(picked, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in item_lists[i]):
                live.remove(i)
                for x in item_lists[i]:
                    cnt[x] -= 1
        return list(live)

    def exact_replace(need, excluded, maxcost):
        if not need:
            return []
        bestcost, best, cand = maxcost, None, []
        for j, mm in enumerate(masks):
            if j in excluded or costs[j] >= bestcost:
                continue
            if (need & ~mm) == 0:
                bestcost, best = costs[j], [j]
            elif mm & need:
                cand.append(j)
        for a in cand:
            ca = costs[a]
            if ca >= bestcost:
                continue
            left = need & ~masks[a]
            if not left:
                continue
            tmp = left
            rare, rare_count = -1, 10**9
            while tmp:
                bit = tmp & -tmp
                x = bit.bit_length() - 1
                if len(item_sets[x]) < rare_count:
                    rare, rare_count = x, len(item_sets[x])
                tmp ^= bit
            limit = bestcost - ca
            for b in item_sets[rare]:
                if b == a or b in excluded or costs[b] >= limit:
                    continue
                if (left & ~masks[b]) == 0:
                    bestcost, best = ca + costs[b], [a, b]
                    limit = bestcost - ca
        return best

    def repair_one(chosen, rounds=2):
        alive = set(chosen)
        for _ in range(rounds):
            cnt = [0] * n
            for i in alive:
                for x in item_lists[i]:
                    cnt[x] += 1
            changed = False
            for old in sorted(alive, key=lambda j: costs[j], reverse=True):
                need = 0
                for x in item_lists[old]:
                    if cnt[x] == 1:
                        need |= 1 << x
                if not need:
                    alive.remove(old)
                    for x in item_lists[old]:
                        cnt[x] -= 1
                    changed = True
                    continue
                excluded = alive | {old}
                add = exact_replace(need, excluded, costs[old])
                if add is None:
                    rest, add, total = need, [], 0.0
                    while rest and total < costs[old]:
                        bi, br = -1, float('inf')
                        for j, mm in enumerate(masks):
                            if j in excluded:
                                continue
                            gain = (mm & rest).bit_count()
                            if gain:
                                ratio = costs[j] / gain
                                if ratio < br:
                                    bi, br = j, ratio
                        if bi < 0:
                            break
                        add.append(bi)
                        total += costs[bi]
                        rest &= ~masks[bi]
                    if rest or total >= costs[old]:
                        continue
                alive.remove(old)
                for x in item_lists[old]:
                    cnt[x] -= 1
                for j in add:
                    alive.add(j)
                    for x in item_lists[j]:
                        cnt[x] += 1
                changed = True
            if not changed:
                break
        return list(alive)

    powers = (0.20, 0.35, 0.50, 0.70, 0.95, 1.25, 1.60)
    alphas = (1.0, 1.05, 1.10, 1.15, 1.05, 1.10)
    rcls = (0.0, 0.025, 0.06, 0.12)
    best, best_cost, starts = None, float('inf'), []
    for run in range(50):
        if time.monotonic() >= deadline - 1.0:
            break
        if run % 3 == 0:
            weights = None
        else:
            p = powers[(run // 3) % len(powers)]
            weights = [1.0 / (max(1, freq[x]) ** p) for x in range(n)]
        alpha = alphas[(run // 2) % len(alphas)]
        if run == 0:
            noise = None
        else:
            width = (0.025, 0.06, 0.10, 0.16, 0.24)[run % 5]
            noise = [rng.uniform(1.0 - width, 1.0 + width) for _ in range(m)]
        rcl = rcls[run % len(rcls)]
        sol = greedy(noise, weights, alpha, rcl)
        if sol is None:
            continue
        sol = remove_redundant(sol)
        val = sum(costs[i] for i in sol)
        starts.append((val, sol))
        if val < best_cost:
            best, best_cost = sol, val
    if best is None:
        return list(range(m))
    starts.sort(key=lambda x: x[0])
    elite = []
    for _, sol in starts[:4]:
        if time.monotonic() >= deadline - 0.50:
            break
        sol = repair_one(sol, 2)
        val = sum(costs[i] for i in sol)
        elite.append((val, sol))
        if val < best_cost:
            best, best_cost = sol, val
    if not elite:
        elite = [(best_cost, list(best))]
    elite.sort(key=lambda z: z[0])

    current, current_cost = list(best), best_cost
    iteration = 0
    while time.monotonic() < deadline - 0.015:
        iteration += 1
        if len(elite) > 1 and iteration % 3 == 0:
            src_idx = rng.randrange(len(elite))
            source_cost, source = elite[src_idx]
        else:
            src_idx, source_cost, source = -1, current_cost, current
        live = set(source)
        if len(live) < 2:
            break
        r = rng.random()
        k = 2 if r < .45 else (3 if r < .72 else (4 if r < .9 else (6 if r < .98 else 9)))
        k = min(k, len(live))
        pool = sorted(live, key=lambda j: costs[j], reverse=True)[:max(k, len(live) * 3 // 4)]
        removed = rng.sample(pool, k)
        retained = live.difference(removed)
        covered = 0
        for i in retained:
            covered |= masks[i]
        need = full & ~covered
        oldcost = sum(costs[i] for i in removed)
        add = exact_replace(need, retained, oldcost)
        if add is None:
            rest, add, total = need, [], 0.0
            noise = [rng.uniform(.92, 1.08) for _ in range(m)]
            while rest and total < oldcost:
                bi, br = -1, float('inf')
                for j, mm in enumerate(masks):
                    if j in retained:
                        continue
                    gain = (mm & rest).bit_count()
                    if gain:
                        ratio = costs[j] * noise[j] / gain
                        if ratio < br:
                            bi, br = j, ratio
                if bi < 0:
                    break
                add.append(bi)
                total += costs[bi]
                if total >= oldcost:
                    break
                rest &= ~masks[bi]
            if rest or total >= oldcost:
                continue
        candidate = remove_redundant(list(retained) + add)
        val = sum(costs[i] for i in candidate)
        if val < source_cost and src_idx >= 0:
            elite[src_idx] = (val, candidate)
            elite.sort(key=lambda z: z[0])
        if val < current_cost:
            current, current_cost = candidate, val
        if val < best_cost:
            best, best_cost = candidate, val
    return remove_redundant(best)
