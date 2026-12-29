import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    masks = []
    costs = []
    by_element = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        x = 0
        seen = set()
        for e in s['items']:
            x |= 1 << e
            if e not in seen:
                by_element[e].append(i)
                seen.add(e)
        masks.append(x)
        costs.append(s['cost'])
    for a in by_element:
        a.sort(key=lambda i: costs[i])
    frequencies = [len(a) for a in by_element]
    avg_frequency = sum(frequencies) / n
    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.18)
    rng = random.Random((n << 16) + m + sum(costs))

    # Precompute element-weighted marginal gains for the different greedy
    # variants. Rare elements receive extra weight so the construction is less
    # likely to strand them until expensive singleton choices are needed.
    rarity_values = {}
    for power in (0.0, 0.25, 0.5, 1.0, 1.5):
        weights = [(avg_frequency / max(1, f)) ** power for f in frequencies]
        base = []
        for mask in masks:
            if power == 0.0:
                base.append(mask.bit_count())
            else:
                x = mask
                value = 0.0
                while x:
                    b = x & -x
                    value += weights[b.bit_length() - 1]
                    x -= b
                base.append(value)
        rarity_values[power] = weights, base

    def construct(alpha=0.0, power=1.0, rarity=0.0):
        uncovered = full
        chosen = []
        available = [True] * m
        weights, base = rarity_values[rarity]
        gains = base[:]
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for i in range(m):
                if not available[i]:
                    continue
                gain = gains[i]
                if gain <= 1e-10:
                    available[i] = False
                    continue
                ratio = costs[i] / gain
                if ratio < best_ratio:
                    best_ratio = ratio
                    candidates = [(i, ratio)]
                elif ratio <= best_ratio * (1.0 + alpha):
                    candidates.append((i, ratio))
            if not candidates:
                return None
            if alpha <= 0:
                i = candidates[0][0]
            else:
                den = max(best_ratio * alpha, 1e-12)
                candids = [j for j, _ in candidates]
                wc = [max(0.001, (best_ratio * (1.0 + alpha) - r) / den + 0.08) ** power
                      for _, r in candidates]
                i = rng.choices(candids, weights=wc, k=1)[0]
            available[i] = False
            chosen.append(i)
            new = masks[i] & uncovered
            uncovered &= ~new
            while new:
                b = new & -new
                e = b.bit_length() - 1
                for j in by_element[e]:
                    gains[j] -= weights[e]
                new -= b
        return chosen

    def prune(order):
        def reduce(sequence):
            cnt = [0] * n
            for i in sequence:
                x = masks[i]
                while x:
                    bit = x & -x
                    cnt[bit.bit_length() - 1] += 1
                    x -= bit
            alive = set(sequence)
            for i in sequence:
                x = masks[i]
                removable = True
                while x:
                    bit = x & -x
                    if cnt[bit.bit_length() - 1] <= 1:
                        removable = False
                        break
                    x -= bit
                if removable:
                    alive.remove(i)
                    x = masks[i]
                    while x:
                        bit = x & -x
                        cnt[bit.bit_length() - 1] -= 1
                        x -= bit
            return list(alive), cnt

        first, cnt1 = reduce(list(reversed(order)))
        second, cnt2 = reduce(sorted(order, key=lambda i: costs[i], reverse=True))
        if sum(costs[i] for i in second) < sum(costs[i] for i in first):
            return second, cnt2
        return first, cnt1

    def improve(order, endtime):
        chosen, cnt = prune(order)
        changed = True
        sweeps = 0
        while changed and sweeps < 2 and time.monotonic() < endtime:
            changed = False
            sweeps += 1
            chosen.sort(key=lambda i: costs[i], reverse=True)
            for old in list(chosen):
                if time.monotonic() >= endtime:
                    break
                if old not in chosen:
                    continue
                req = 0
                x = masks[old]
                while x:
                    b = x & -x
                    if cnt[b.bit_length() - 1] == 1:
                        req |= b
                    x -= b
                if not req:
                    chosen, cnt = prune([i for i in chosen if i != old])
                    changed = True
                    continue
                oldcost = costs[old]
                blocked = set(chosen)
                candset = set()
                x = req
                while x:
                    b = x & -x
                    candset.update(by_element[b.bit_length() - 1])
                    x -= b
                candlist = sorted((j for j in candset if j not in blocked), key=lambda j: costs[j])
                cap = oldcost + 70
                repl = None
                replcost = cap
                for j in candlist:
                    cj = costs[j]
                    if cj >= replcost:
                        break
                    rem = req & ~masks[j]
                    if not rem:
                        repl, replcost = [j], cj
                        break
                    p = -1
                    psize = 10**9
                    y = rem
                    while y:
                        b = y & -y
                        e = b.bit_length() - 1
                        if len(by_element[e]) < psize:
                            p, psize = e, len(by_element[e])
                        y -= b
                    for k in by_element[p]:
                        if k == j or k in blocked:
                            continue
                        total = cj + costs[k]
                        if total >= replcost:
                            break
                        if (rem & ~masks[k]) == 0:
                            repl, replcost = [j, k], total
                            break
                if repl is None:
                    rem = req
                    trial = []
                    trialcost = 0
                    while rem and trialcost < cap:
                        br = float('inf')
                        bi = -1
                        pool = set()
                        y = rem
                        while y:
                            b = y & -y
                            pool.update(by_element[b.bit_length() - 1])
                            y -= b
                        for j in pool:
                            if j == old or j in blocked or j in trial:
                                continue
                            g = (masks[j] & rem).bit_count()
                            if g:
                                r = costs[j] / g
                                if r < br:
                                    br, bi = r, j
                        if bi < 0 or trialcost + costs[bi] >= cap:
                            break
                        trial.append(bi)
                        trialcost += costs[bi]
                        rem &= ~masks[bi]
                    if not rem:
                        repl, replcost = trial, trialcost
                if repl is not None:
                    trial_solution = [i for i in chosen if i != old] + repl
                    trial_solution, trialcnt = prune(trial_solution)
                    if sum(costs[i] for i in trial_solution) < sum(costs[i] for i in chosen):
                        chosen, cnt = trial_solution, trialcnt
                        changed = True
        return chosen

    construction_deadline = deadline - max(0.32, time_limit * 0.10)
    first = construct()
    if first is None:
        return list(range(m))
    best = improve(first, min(construction_deadline, start + 0.18))
    bestcost = sum(costs[i] for i in best)
    pool_solutions = [(bestcost, best[:])]

    # Sample many near-greedy covers; improve promising candidates and preserve
    # time for a destroy-and-repair search phase.
    run = 0
    alphas = (0.012, 0.02, 0.03, 0.045, 0.06, 0.08, 0.035, 0.055)
    rarities = (0.0, 0.5, 1.0, 1.5, 1.0, 0.25)
    while time.monotonic() < construction_deadline:
        run += 1
        alpha = alphas[run % len(alphas)]
        rarity = rarities[run % len(rarities)]
        cand = construct(alpha, 1.7 if run % 2 else 2.5, rarity)
        if cand is None:
            continue
        cand, _ = prune(cand)
        value = sum(costs[i] for i in cand)
        if value < bestcost + 18:
            cand = improve(cand, min(construction_deadline, time.monotonic() + 0.085))
            value = sum(costs[i] for i in cand)
            if value < bestcost:
                best, bestcost = cand, value
            if value <= bestcost + 80:
                signature = frozenset(cand)
                if all(frozenset(sol) != signature for _, sol in pool_solutions):
                    pool_solutions.append((value, cand[:]))
                    pool_solutions.sort(key=lambda z: z[0])
                    pool_solutions = pool_solutions[:8]

    current, cnt = prune(best)
    current_cost = sum(costs[i] for i in current)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 100 == 0 and len(pool_solutions) > 1:
            _, seed_sol = rng.choice(pool_solutions[:min(6, len(pool_solutions))])
            current, cnt = prune(seed_sol)
            current_cost = sum(costs[i] for i in current)
        k = rng.choice((2, 2, 3, 3, 4, 5, 6, 8))
        if len(current) <= k:
            k = max(1, len(current) // 3)
        ranks = []
        for i in current:
            x = masks[i]
            unique = 0
            while x:
                b = x & -x
                if cnt[b.bit_length() - 1] == 1:
                    unique += 1
                x -= b
            ranks.append((costs[i] / max(1, unique), i))
        ranks.sort(reverse=True)
        pool = [i for _, i in ranks[:max(k, (len(ranks) * 2) // 3)]]
        removed = rng.sample(pool, k)
        removed_set = set(removed)
        removed_cost = sum(costs[i] for i in removed)
        remcnt = cnt.copy()
        union = 0
        for i in removed:
            x = masks[i]
            union |= x
            while x:
                b = x & -x
                remcnt[b.bit_length() - 1] -= 1
                x -= b
        req = 0
        x = union
        while x:
            b = x & -x
            if remcnt[b.bit_length() - 1] == 0:
                req |= b
            x -= b
        rem = req
        repl = []
        replcost = 0
        blocked = set(current)
        max_repair = removed_cost + 90
        while rem and replcost < max_repair:
            poolsets = set()
            y = rem
            while y:
                b = y & -y
                poolsets.update(by_element[b.bit_length() - 1])
                y -= b
            candidates = []
            br = float('inf')
            for j in poolsets:
                if j in blocked:
                    continue
                gain = (masks[j] & rem).bit_count()
                if gain:
                    ratio = costs[j] / gain
                    if ratio < br:
                        br, candidates = ratio, [j]
                    elif ratio <= br * 1.07:
                        candidates.append(j)
            if not candidates:
                break
            bi = rng.choice(candidates)
            if replcost + costs[bi] >= max_repair:
                break
            repl.append(bi)
            blocked.add(bi)
            replcost += costs[bi]
            rem &= ~masks[bi]
        if not rem:
            cand = [i for i in current if i not in removed_set] + repl
            cand, newcnt = prune(cand)
            value = sum(costs[i] for i in cand)
            delta = value - current_cost
            if delta < 0 or (delta < 90 and rng.random() < math.exp(-delta / 24.0)):
                current, cnt, current_cost = cand, newcnt, value
                if value < bestcost:
                    best, bestcost = current[:], value
    return best