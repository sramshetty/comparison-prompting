import random
import time
import math


def solve(instance, time_limit):
    start = time.monotonic()
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    items = []
    masks = []
    costs = []
    for s in sets:
        it = list(set(s['items']))
        items.append(it)
        b = 0
        for x in it:
            if 0 <= x < n:
                b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
    full = (1 << n) - 1
    usable = [i for i, b in enumerate(masks) if b]
    rng = random.Random((n << 16) ^ m ^ int(time.time() * 1000000))

    best = None
    bestcost = float('inf')
    greedy_deadline = start + time_limit * 0.32
    while time.monotonic() < greedy_deadline:
        unc = full
        chosen = []
        flag = bytearray(m)
        alpha = rng.uniform(0.82, 1.18)
        while unc:
            bs = float('inf')
            bi = -1
            for i in usable:
                if flag[i]:
                    continue
                gain = (masks[i] & unc).bit_count()
                if gain:
                    score = costs[i] / (gain ** alpha) * rng.uniform(0.88, 1.12)
                    if score < bs:
                        bs, bi = score, i
            if bi < 0:
                break
            chosen.append(bi)
            flag[bi] = 1
            unc &= ~masks[bi]
        if not unc:
            cov = [0] * n
            for i in chosen:
                for x in items[i]:
                    cov[x] += 1
            for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
                if all(cov[x] > 1 for x in items[i]):
                    for x in items[i]:
                        cov[x] -= 1
                    flag[i] = 0
            c = sum(costs[i] for i in chosen if flag[i])
            if c < bestcost:
                bestcost = c
                best = [i for i in chosen if flag[i]]

    if best is None:
        unc = full
        best = []
        while unc:
            i = min((i for i in usable if masks[i] & unc),
                    key=lambda j: costs[j] / (masks[j] & unc).bit_count())
            best.append(i)
            unc &= ~masks[i]

    current = list(best)
    selected = bytearray(m)
    cover = [0] * n
    for i in current:
        selected[i] = 1
        for x in items[i]:
            cover[x] += 1
    curcost = sum(costs[i] for i in current)

    order = sorted(current, key=lambda j: costs[j], reverse=True)
    for old in order:
        missing = [x for x in items[old] if cover[x] == 1]
        if not missing:
            selected[old] = 0
            for x in items[old]:
                cover[x] -= 1
            curcost -= costs[old]
            continue
        rem = 0
        for x in missing:
            rem |= 1 << x
        adds = []
        addcost = 0
        while rem:
            bs = float('inf')
            bi = -1
            for j in usable:
                if selected[j] or j == old:
                    continue
                gain = (masks[j] & rem).bit_count()
                if gain:
                    sc = costs[j] / gain
                    if sc < bs:
                        bs, bi = sc, j
            if bi < 0:
                adds = []
                break
            adds.append(bi)
            addcost += costs[bi]
            rem &= ~masks[bi]
        if adds and addcost < costs[old]:
            selected[old] = 0
            for x in items[old]:
                cover[x] -= 1
            for j in adds:
                selected[j] = 1
                current.append(j)
                for x in items[j]:
                    cover[x] += 1
            curcost += addcost - costs[old]
    for i in current:
        if selected[i] and all(cover[x] > 1 for x in items[i]):
            selected[i] = 0
            for x in items[i]:
                cover[x] -= 1
            curcost -= costs[i]
    current = [i for i in current if selected[i]]

    def swap_pass():
        nonlocal current, selected, cover, curcost
        while True:
            umasks = {}
            for i in current:
                b = 0
                for x in items[i]:
                    if cover[x] == 1:
                        b |= 1 << x
                umasks[i] = b
            best_delta = 0
            bestj = -1
            bestremove = None
            for j in usable:
                if selected[j]:
                    continue
                rm = []
                saving = 0
                bj = masks[j]
                for i, u in umasks.items():
                    if u and (u & ~bj) == 0:
                        rm.append(i)
                        saving += costs[i]
                delta = saving - costs[j]
                if delta > best_delta:
                    best_delta, bestj, bestremove = delta, j, rm
            if bestj < 0:
                break
            selected[bestj] = 1
            for x in items[bestj]:
                cover[x] += 1
            for i in bestremove:
                selected[i] = 0
                for x in items[i]:
                    cover[x] -= 1
            curcost -= best_delta
            gone = set(bestremove)
            current = [i for i in current if i not in gone]
            current.append(bestj)

    swap_pass()
    best = current[:]
    bestcost = curcost

    deadline = start + max(0.05, time_limit - 0.20)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        k = rng.choices((2, 3, 4, 5, 7), weights=(30, 28, 20, 14, 8))[0]
        if len(current) <= k:
            k = max(1, len(current) - 1)
        if rng.random() < 0.65:
            # Prefer sets with high cost per uniquely covered item, while
            # retaining uniform perturbations for exploration.
            pool = current[:]
            badness = {i: costs[i] / (1 + sum(1 for x in items[i] if cover[x] == 1)) for i in pool}
            removed = []
            for _ in range(k):
                weights = [badness[i] for i in pool]
                z = rng.choices(pool, weights=weights, k=1)[0]
                removed.append(z)
                pool.remove(z)
        else:
            removed = rng.sample(current, k)
        removed_set = set(removed)
        rcounts = {}
        for i in removed:
            for x in items[i]:
                rcounts[x] = rcounts.get(x, 0) + 1
        rem = 0
        for x, q in rcounts.items():
            if cover[x] == q:
                rem |= 1 << x
        excluded = bytearray(selected)
        for i in removed:
            excluded[i] = 0
        left = rem
        adds = []
        alpha = rng.uniform(0.9, 1.1)
        while left:
            bs = float('inf')
            bi = -1
            for j in usable:
                if excluded[j]:
                    continue
                gain = (masks[j] & left).bit_count()
                if gain:
                    sc = costs[j] / (gain ** alpha) * rng.uniform(0.95, 1.05)
                    if sc < bs:
                        bs, bi = sc, j
            if bi < 0:
                adds = []
                break
            adds.append(bi)
            excluded[bi] = 1
            left &= ~masks[bi]
        if rem and not adds:
            continue

        cand = [i for i in current if i not in removed_set] + adds
        cc = list(cover)
        for i in removed:
            for x in items[i]:
                cc[x] -= 1
        for i in adds:
            for x in items[i]:
                cc[x] += 1
        survivors = set(cand)
        for i in sorted(cand, key=lambda j: costs[j], reverse=True):
            if i in survivors and all(cc[x] > 1 for x in items[i]):
                survivors.remove(i)
                for x in items[i]:
                    cc[x] -= 1
        cand = list(survivors)
        candcost = sum(costs[i] for i in cand)
        elapsed = time.monotonic() - start
        temp = max(1.5, 24.0 * (1.0 - min(1.0, elapsed / max(0.1, time_limit))))
        accept = candcost < curcost or rng.random() < math.exp(min(0.0, (curcost - candcost) / temp))
        if accept:
            current = cand
            selected = bytearray(m)
            for i in current:
                selected[i] = 1
            cover = cc
            curcost = candcost
            if curcost < bestcost:
                bestcost = curcost
                best = current[:]
        if iteration % 25 == 0:
            swap_pass()
            if curcost < bestcost:
                bestcost = curcost
                best = current[:]

    chosen = list(dict.fromkeys(i for i in best if isinstance(i, int) and 0 <= i < m))
    covered = 0
    for i in chosen:
        covered |= masks[i]
    missing = full & ~covered
    while missing:
        bi = -1
        bs = float('inf')
        for i in usable:
            gain = (masks[i] & missing).bit_count()
            if gain:
                sc = costs[i] / gain
                if sc < bs:
                    bs, bi = sc, i
        if bi < 0:
            break
        chosen.append(bi)
        missing &= ~masks[bi]
    return chosen
