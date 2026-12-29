import time
import random
import math


def solve(instance, time_limit):
    start = time.perf_counter()
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    costs = [s['cost'] for s in sets]
    itemlists = [s['items'] for s in sets]
    masks = []
    byitem = [[] for _ in range(u)]
    for i, s in enumerate(sets):
        m = 0
        for x in s['items']:
            m |= 1 << x
            byitem[x].append(i)
        masks.append(m)
    full = (1 << u) - 1
    nonempty = [i for i, m in enumerate(masks) if m]
    rng = random.Random(79231 + u + n)

    def greedy(alpha=1.0, noise=0.0):
        uncovered = full
        chosen = []
        available = bytearray([1]) * n
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(n)] if noise else None
        while uncovered:
            best = -1
            bestval = float('inf')
            for i in nonempty:
                if available[i]:
                    gain = (masks[i] & uncovered).bit_count()
                    if gain:
                        val = costs[i] * (factors[i] if factors else 1.0) / (gain ** alpha)
                        if val < bestval:
                            bestval, best = val, i
            if best < 0:
                return chosen
            chosen.append(best)
            available[best] = 0
            uncovered &= ~masks[best]
        return chosen

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        covered = 0
        for i in chosen:
            covered |= masks[i]
        if covered != full:
            return chosen
        changed = True
        while changed:
            changed = False
            for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
                other = 0
                for j in chosen:
                    if i != j:
                        other |= masks[j]
                if masks[i] & ~other == 0:
                    chosen.remove(i)
                    changed = True
        return chosen

    def repair_improve(chosen, deadline):
        chosen = prune(chosen)
        chosen_flag = bytearray(n)
        for i in chosen:
            chosen_flag[i] = 1
        rounds = 0
        while time.perf_counter() < deadline and rounds < 4:
            rounds += 1
            changed = False
            cnt = [0] * u
            for i in chosen:
                for x in itemlists[i]:
                    cnt[x] += 1
            order = sorted(chosen, key=lambda i: costs[i], reverse=True)
            for rem in order:
                if time.perf_counter() >= deadline:
                    break
                if not chosen_flag[rem]:
                    continue
                need = 0
                for x in itemlists[rem]:
                    if cnt[x] == 1:
                        need |= 1 << x
                if not need:
                    chosen_flag[rem] = 0
                    chosen.remove(rem)
                    for x in itemlists[rem]:
                        cnt[x] -= 1
                    changed = True
                    continue
                add = []
                todo = need
                while todo:
                    gains = {}
                    bits = todo
                    while bits:
                        bit = bits & -bits
                        x = bit.bit_length() - 1
                        for j in byitem[x]:
                            if not chosen_flag[j]:
                                gains[j] = gains.get(j, 0) + 1
                        bits ^= bit
                    bi = -1
                    bv = float('inf')
                    for j, gain in gains.items():
                        val = costs[j] / gain
                        if val < bv:
                            bv, bi = val, j
                    if bi < 0:
                        break
                    add.append(bi)
                    chosen_flag[bi] = 1
                    todo &= ~masks[bi]
                addcost = sum(costs[j] for j in add)
                if not todo and addcost < costs[rem]:
                    chosen_flag[rem] = 0
                    chosen.remove(rem)
                    chosen.extend(add)
                    for x in itemlists[rem]:
                        cnt[x] -= 1
                    for j in add:
                        for x in itemlists[j]:
                            cnt[x] += 1
                    changed = True
                else:
                    for j in add:
                        chosen_flag[j] = 0
            if not changed:
                break
            chosen = prune(chosen)
            chosen_flag = bytearray(n)
            for i in chosen:
                chosen_flag[i] = 1
        return chosen

    def destroy_repair(chosen, k, noise):
        if len(chosen) < 2:
            return None
        k = min(k, len(chosen))
        rem = rng.sample(chosen, k)
        remset = set(rem)
        cnt = [0] * u
        for i in chosen:
            for x in itemlists[i]:
                cnt[x] += 1
        for i in rem:
            for x in itemlists[i]:
                cnt[x] -= 1
        todo = 0
        for i in rem:
            for x in itemlists[i]:
                if cnt[x] == 0:
                    todo |= 1 << x
        remain = [i for i in chosen if i not in remset]
        flag = bytearray(n)
        for i in remain:
            flag[i] = 1
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(n)] if noise else None
        add = []
        while todo:
            gains = {}
            bits = todo
            while bits:
                bit = bits & -bits
                x = bit.bit_length() - 1
                for j in byitem[x]:
                    if not flag[j]:
                        gains[j] = gains.get(j, 0) + 1
                bits ^= bit
            bi = -1
            bv = float('inf')
            for j, gain in gains.items():
                val = costs[j] * (factors[j] if factors else 1.0) / gain
                if val < bv:
                    bv, bi = val, j
            if bi < 0:
                return None
            add.append(bi)
            flag[bi] = 1
            todo &= ~masks[bi]
        return prune(remain + add)

    deadline = start + max(0.05, min(time_limit * 0.92, time_limit - 0.08))
    best = prune(greedy())
    bestcost = sum(costs[i] for i in best)
    specs = [(0.9, 0.04), (1.0, 0.06), (1.1, 0.05), (0.95, 0.10),
             (1.05, 0.10), (1.0, 0.16), (0.85, 0.12), (1.15, 0.12)]
    build_deadline = start + max(0.05, (deadline - start) * 0.55)
    k = 0
    while time.perf_counter() < build_deadline:
        alpha, noise = specs[k % len(specs)]
        if k >= len(specs):
            noise = min(0.25, noise + 0.015 * (k // len(specs)))
        cur = repair_improve(prune(greedy(alpha, noise)), build_deadline)
        c = sum(costs[i] for i in cur)
        if c < bestcost:
            best, bestcost = cur, c
        k += 1

    current = list(best)
    currentcost = bestcost
    search_start = time.perf_counter()
    search_span = max(0.01, deadline - search_start)
    it = 0
    while time.perf_counter() < deadline:
        frac = min(1.0, (time.perf_counter() - search_start) / search_span)
        ks = rng.choice((2, 3, 4, 5, 7, 10, 14)) if rng.random() < 0.35 else rng.choice((3, 5, 8, 12, 18, 24))
        prop = destroy_repair(current, ks, 0.04 + 0.10 * (1.0 - frac))
        if prop is not None:
            pcost = sum(costs[i] for i in prop)
            if pcost < bestcost:
                best, bestcost = prop, pcost
            temp = 4.0 + 24.0 * (1.0 - frac)
            if pcost <= currentcost or rng.random() < math.exp((currentcost - pcost) / temp):
                current, currentcost = prop, pcost
                if it % 5 == 0 and time.perf_counter() < deadline:
                    current = repair_improve(current, min(deadline, time.perf_counter() + 0.015))
                    currentcost = sum(costs[i] for i in current)
                    if currentcost < bestcost:
                        best, bestcost = list(current), currentcost
        it += 1
    return list(dict.fromkeys(best))
