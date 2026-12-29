import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    mincost = [10**9] * n
    for s in sets:
        b = 0
        j = len(masks)
        for x in s['items']:
            b |= 1 << x
            if costs[j] < mincost[x]:
                mincost[x] = costs[j]
        masks.append(b)
    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit) + 0.45, float(time_limit) * 1.15))

    # Build element-priority schemes. Elements with few inexpensive covering
    # options are difficult to repair late in greedy.
    def make_bins(weights):
        avg = sum(weights) / max(1, len(weights))
        levs = [round(math.log2(max(.125, min(8.0, w / avg)))) for w in weights]
        out = []
        for lev in sorted(set(levs)):
            bm = 0
            for i, x in enumerate(levs):
                if x == lev:
                    bm |= 1 << i
            out.append((bm, 2.0 ** lev))
        return out

    mean = sum(mincost) / max(1, n)
    bins_cost = make_bins([max(.125, min(8.0, (v / mean) ** .9)) for v in mincost])
    cheap_ids = sorted(range(m), key=lambda j: costs[j])[:max(1, m // 4)]
    cheap_count = [0] * n
    for j in cheap_ids:
        for x in sets[j]['items']:
            cheap_count[x] += 1
    avgcheap = sum(cheap_count) / max(1, n)
    bins_cheap = make_bins([(avgcheap / max(1, c)) ** .65 for c in cheap_count])
    all_bins = [None, bins_cost, bins_cheap]

    def gain(b, uncovered, mode):
        z = b & uncovered
        if mode == 0:
            return z.bit_count()
        return sum((z & bm).bit_count() * w for bm, w in all_bins[mode])

    def construct(mode=0, noise=0.0, seed=1):
        rng = random.Random(seed)
        uncovered = full
        chosen = []
        flag = bytearray(m)
        while uncovered:
            best = -1
            bv = float('inf')
            for j, b in enumerate(masks):
                if flag[j]:
                    continue
                g = gain(b, uncovered, mode)
                if g <= 0:
                    continue
                val = costs[j] / g
                if noise:
                    val *= math.exp(rng.uniform(-noise, noise))
                if val < bv:
                    bv, best = val, j
            if best < 0:
                return None
            flag[best] = 1
            chosen.append(best)
            uncovered &= ~masks[best]
        return chosen

    def prune(chosen):
        flag = bytearray(m)
        counts = [0] * n
        for j in chosen:
            flag[j] = 1
            for x in sets[j]['items']:
                counts[x] += 1
        for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
            if flag[j] and all(counts[x] > 1 for x in sets[j]['items']):
                flag[j] = 0
                for x in sets[j]['items']:
                    counts[x] -= 1
        return [j for j in chosen if flag[j]]

    def polish(chosen, max_moves=3):
        # Replace a set by a cheaper collection covering all elements that it
        # alone currently covers.
        chosen = prune(chosen)
        for _ in range(max_moves):
            flag = bytearray(m)
            counts = [0] * n
            for j in chosen:
                flag[j] = 1
                for x in sets[j]['items']:
                    counts[x] += 1
            changed = False
            for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
                critical = 0
                for x in sets[j]['items']:
                    if counts[x] == 1:
                        critical |= 1 << x
                if not critical:
                    continue
                left, repl, replcost = critical, [], 0
                while left:
                    best = -1
                    bv = float('inf')
                    for t, b in enumerate(masks):
                        if flag[t] or t == j:
                            continue
                        g = (b & left).bit_count()
                        if g:
                            v = costs[t] / g
                            if v < bv:
                                bv, best = v, t
                    if best < 0 or replcost + costs[best] >= costs[j]:
                        repl = []
                        break
                    repl.append(best)
                    replcost += costs[best]
                    left &= ~masks[best]
                if left == 0 and repl and replcost < costs[j]:
                    flag[j] = 0
                    for x in sets[j]['items']:
                        counts[x] -= 1
                    for t in repl:
                        flag[t] = 1
                        for x in sets[t]['items']:
                            counts[x] += 1
                    chosen = [t for t in chosen if t != j] + repl
                    chosen = prune(chosen)
                    changed = True
                    break
            if not changed:
                break
        return chosen

    best = None
    bestcost = float('inf')
    variants = ((0, 0.0), (2, 0.0), (1, 0.0), (2, .04), (0, .04))
    for k, (mode, noise) in enumerate(variants):
        if time.monotonic() >= deadline - .45:
            break
        c = construct(mode, noise, 5189 + k * 89)
        if c is not None:
            c = prune(c)
            val = sum(costs[j] for j in c)
            if val < bestcost:
                best, bestcost = c, val
    # A few additional mildly randomized cheap-option greedy starts diversify
    # the initial basin.
    for k in range(3):
        if time.monotonic() >= deadline - 1.05:
            break
        c = construct(2, (.025, .05, .08)[k], 77003 + 197 * k)
        if c is not None:
            c = prune(c)
            val = sum(costs[j] for j in c)
            if val < bestcost:
                best, bestcost = c, val
    if best is None:
        best = construct(0, 0, 1)
        if best is None:
            return []
        best = prune(best)
        bestcost = sum(costs[j] for j in best)

    best = polish(best, 2)
    bestcost = sum(costs[j] for j in best)

    # Destroy-and-repair large-neighborhood search. Randomized greedy repairs
    # explore combinations that a one-set exchange cannot reach.
    search_deadline = deadline - .85
    rng = random.Random(673451)
    current, currentcost = best[:], bestcost
    iteration = 0
    while time.monotonic() < search_deadline:
        iteration += 1
        r = rng.random()
        if r < .45:
            k = rng.randint(1, 3)
        elif r < .85:
            k = rng.randint(4, 8)
        else:
            k = rng.randint(9, min(16, max(9, len(current) // 5)))
        k = min(k, max(1, len(current) - 1))
        pool = current[:]
        removed = []
        for _ in range(k):
            if not pool:
                break
            if rng.random() < .35:
                j = max(pool, key=lambda x: costs[x] * rng.random())
            else:
                j = rng.choice(pool)
            pool.remove(j)
            removed.append(j)
        if not removed:
            continue
        selected = bytearray(m)
        for j in pool:
            selected[j] = 1
        covered = 0
        for j in pool:
            covered |= masks[j]
        uncovered = full & ~covered
        rr = rng.random()
        mode = 2 if rr < .78 else (1 if rr < .90 else 0)
        noise = 0.0
        while uncovered:
            choice, bv = -1, float('inf')
            for j, b in enumerate(masks):
                if selected[j]:
                    continue
                g = gain(b, uncovered, mode)
                if g <= 0:
                    continue
                v = costs[j] / g
                if noise:
                    v *= math.exp(rng.uniform(-noise, noise))
                if v < bv:
                    bv, choice = v, j
            if choice < 0:
                break
            selected[choice] = 1
            uncovered &= ~masks[choice]
        if uncovered:
            continue
        cand = prune([j for j in range(m) if selected[j]])
        val = sum(costs[j] for j in cand)
        if val < bestcost:
            best, bestcost = cand, val
        delta = val - currentcost
        temp = max(7.0, 42.0 * (1.0 - min(1.0, (time.monotonic() - start) / max(.1, search_deadline - start))))
        if delta <= 0 or (delta < 240 and rng.random() < math.exp(-delta / temp)):
            current, currentcost = cand, val
        if iteration % 120 == 0 and rng.random() < .65:
            current, currentcost = best[:], bestcost

    # Add a set and greedily remove all sets it renders redundant. This 1-for-many
    # exchange captures improvements missed by deleting/rebuilding alone.
    chosen = best[:]
    for _ in range(2):
        if time.monotonic() >= deadline - .55:
            break
        flag = bytearray(m)
        counts = [0] * n
        for j in chosen:
            flag[j] = 1
            for x in sets[j]['items']:
                counts[x] += 1
        order = sorted(chosen, key=lambda x: costs[x], reverse=True)
        best_save, best_t, best_remove = 0, -1, None
        for t in range(m):
            if flag[t] or time.monotonic() >= deadline - .55:
                continue
            trial = counts[:]
            for x in sets[t]['items']:
                trial[x] += 1
            removed = []
            saving = -costs[t]
            for j in order:
                if all(trial[x] > 1 for x in sets[j]['items']):
                    removed.append(j)
                    saving += costs[j]
                    for x in sets[j]['items']:
                        trial[x] -= 1
            if saving > best_save:
                best_save, best_t, best_remove = saving, t, removed
        if best_save <= 0 or best_t < 0:
            break
        gone = set(best_remove)
        chosen = [j for j in chosen if j not in gone] + [best_t]
        chosen = prune(chosen)
    # Random two-set exchanges: remove a pair, then greedily cover exactly the
    # elements that would otherwise become uncovered. This complements the
    # add-and-prune neighborhood above.
    pair_rng = random.Random(583021)
    pair_end = deadline - .02
    while len(chosen) >= 2 and time.monotonic() < pair_end:
        counts = [0] * n
        flag = bytearray(m)
        for j in chosen:
            flag[j] = 1
            for x in sets[j]['items']:
                counts[x] += 1
        one = 0
        two = 0
        for x, c in enumerate(counts):
            if c == 1:
                one |= 1 << x
            elif c == 2:
                two |= 1 << x
        if pair_rng.random() < .4:
            a = max(chosen, key=lambda j: costs[j] * pair_rng.random())
        else:
            a = pair_rng.choice(chosen)
        pool = [j for j in chosen if j != a]
        if pair_rng.random() < .4:
            b = max(pool, key=lambda j: costs[j] * pair_rng.random())
        else:
            b = pair_rng.choice(pool)
        target = ((masks[a] | masks[b]) & one) | (masks[a] & masks[b] & two)
        left = target
        repl = []
        replcost = 0
        cap = costs[a] + costs[b]
        while left:
            bestt, bv = -1, float('inf')
            for t, mask in enumerate(masks):
                if flag[t] or t == a or t == b:
                    continue
                g = (mask & left).bit_count()
                if g:
                    v = costs[t] / g
                    if v < bv:
                        bv, bestt = v, t
            if bestt < 0 or replcost + costs[bestt] >= cap:
                repl = []
                break
            repl.append(bestt)
            replcost += costs[bestt]
            left &= ~masks[bestt]
        if left == 0 and (repl or target == 0) and replcost < cap:
            chosen = [j for j in chosen if j != a and j != b] + repl
            chosen = prune(chosen)

    return chosen
