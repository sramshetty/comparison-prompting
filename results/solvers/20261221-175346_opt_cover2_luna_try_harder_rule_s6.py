import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    rows = []
    freq = [0] * n
    incidence = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        row = s['items']
        rows.append(row)
        mask = 0
        for e in row:
            mask |= 1 << e
            freq[e] += 1
            incidence[e].append(i)
        masks.append(mask)
    full = (1 << n) - 1
    start = time.monotonic()
    budget = max(.15, min(float(time_limit) - .45, 3.45))
    rng = random.Random(74931 + n * 13 + m)

    def greedy(noise=0.0, power=1.0, alpha=0.0):
        factors = [math.exp(rng.uniform(-noise, noise)) for _ in range(m)] if noise else None
        if alpha:
            weights = [f ** (-alpha) for f in freq]
            gains = [sum(weights[e] for e in row) for row in rows]
            uncovered = full
            chosen = []
            while uncovered:
                bi = -1
                bs = float('inf')
                for i, gain in enumerate(gains):
                    if gain > 1e-10:
                        score = costs[i] / (gain ** power)
                        if factors is not None:
                            score *= factors[i]
                        if score < bs:
                            bs, bi = score, i
                if bi < 0:
                    return None
                chosen.append(bi)
                new = masks[bi] & uncovered
                uncovered &= ~new
                while new:
                    bit = new & -new
                    e = bit.bit_length() - 1
                    w = weights[e]
                    for j in incidence[e]:
                        gains[j] -= w
                    new -= bit
            return chosen
        uncovered = full
        chosen = []
        while uncovered:
            bi = -1
            bs = float('inf')
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    score = costs[i] / (gain ** power)
                    if factors is not None:
                        score *= factors[i]
                    if score < bs:
                        bs, bi = score, i
            if bi < 0:
                return None
            chosen.append(bi)
            uncovered &= ~masks[bi]
        return chosen

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        changed = True
        while changed:
            changed = False
            chosen.sort(key=lambda i: costs[i], reverse=True)
            for i in chosen[:]:
                others = 0
                for j in chosen:
                    if j != i:
                        others |= masks[j]
                if masks[i] & ~others == 0:
                    chosen.remove(i)
                    changed = True
        return chosen

    def total(chosen):
        return sum(costs[i] for i in chosen)

    def refill(chosen, dropped, noise):
        drop_set = set(dropped)
        drop_cost = sum(costs[i] for i in dropped)
        remain = [i for i in chosen if i not in drop_set]
        covered = 0
        for i in remain:
            covered |= masks[i]
        target = full & ~covered
        if not target:
            return prune(remain)
        blocked = set(chosen)
        added = []
        add_cost = 0
        factors = [math.exp(rng.uniform(-noise, noise)) for _ in range(m)] if noise else None
        # Slack lets new sets make additional incumbent sets redundant.
        limit = drop_cost + 2 * max(costs) + 1
        while target:
            bi = -1
            bs = float('inf')
            for j, mask in enumerate(masks):
                if j in blocked:
                    continue
                gain = (mask & target).bit_count()
                if gain:
                    score = costs[j] / gain
                    if factors is not None:
                        score *= factors[j]
                    if score < bs:
                        bs, bi = score, j
            if bi < 0:
                return None
            add_cost += costs[bi]
            if add_cost > limit:
                return None
            added.append(bi)
            blocked.add(bi)
            target &= ~masks[bi]
        return prune(remain + added)

    best = None
    bestcost = float('inf')
    configs = [
        (0.0, 1.0, 0.0), (.15, 1.0, 0.0), (.30, 1.0, 0.0),
        (.50, 1.0, 0.0), (.75, 1.0, 0.0), (.30, 1.15, 0.0),
        (.50, 1.15, 0.0), (.35, 1.30, 0.0), (.45, .92, 0.0),
        (.35, 1.15, .5), (.45, 1.15, .7), (.45, 1.3, .7),
        (.55, 1.15, 1.5), (.30, 1.05, .4)
    ]
    construct_until = start + min(.65, budget * .20)
    it = 0
    while time.monotonic() < construct_until or best is None:
        if it < len(configs):
            noise, power, alpha = configs[it]
        else:
            noise = rng.choice((.16, .28, .42, .6, .8))
            power = rng.choice((.95, 1.0, 1.08, 1.16, 1.28))
            alpha = rng.choice((0.0, 0.0, .35, .6, .9, 1.4))
        ch = greedy(noise, power, alpha)
        it += 1
        if ch is not None:
            ch = prune(ch)
            val = total(ch)
            if val < bestcost:
                best, bestcost = ch, val

    if best is None:
        return list(range(m))

    current = best[:]
    curcost = bestcost
    rounds = 0
    ranked = None
    while time.monotonic() - start < budget:
        rounds += 1
        if rounds % 80 == 0:
            current, curcost = best[:], bestcost
        if len(current) < 2:
            break
        if ranked is None:
            counts = [0] * n
            for i in current:
                for e in rows[i]:
                    counts[e] += 1
            private = {i: sum(1 for e in rows[i] if counts[e] == 1) for i in current}
            ranked = sorted(current, key=lambda i: costs[i] / max(1, private[i]), reverse=True)
        k = rng.choices((1, 2, 3, 4, 5, 6), weights=(4, 20, 26, 23, 17, 10))[0]
        if rng.random() < .20:
            drop = rng.sample(current, min(k, len(current)))
        else:
            pool = ranked[:max(k, min(len(ranked), 3 * k + 12))]
            drop = rng.sample(pool, min(k, len(pool)))
        trial = refill(current, drop, rng.choice((0.0, .12, .25, .42)))
        if trial is None:
            continue
        val = total(trial)
        if val < curcost:
            current, curcost = trial, val
            ranked = None
            if val < bestcost:
                best, bestcost = trial[:], val
    return best
