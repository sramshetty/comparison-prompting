import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for xs in items:
        b = 0
        for x in xs:
            b |= 1 << x
        masks.append(b)

    # Eliminate duplicate or dominated sets.
    order = sorted(range(m), key=lambda i: (costs[i], -masks[i].bit_count()))
    active = [True] * m
    for pos, i in enumerate(order):
        if not masks[i]:
            active[i] = False
            continue
        for j in order[:pos]:
            if active[j] and (masks[i] & masks[j]) == masks[i]:
                active[i] = False
                break
    cand = [i for i in range(m) if active[i] and masks[i]]
    if not cand:
        return list(range(m))

    start = time.monotonic()
    rng = random.Random(76392 + n + m)
    best = None
    bestcost = float('inf')
    greedy_end = start + max(0.12, time_limit * 0.90)
    max_runs = max(1, int(time_limit * 11.0))
    plain_runs = max(1, max_runs * 2 // 3)
    # A later batch uses rarity-weighted gains, prioritizing elements with
    # fewer available covering sets.
    freq = [0] * n
    for xs in items:
        for x in xs:
            freq[x] += 1
    rare_masks = [0, 0, 0, 0]
    for rank, x in enumerate(sorted(range(n), key=lambda x: freq[x])):
        rare_masks[min(3, rank * 4 // n)] |= 1 << x
    rare_freq = []
    for bm in rare_masks:
        b, total, count = bm, 0, 0
        while b:
            bit = b & -b
            total += freq[bit.bit_length() - 1]
            count += 1
            b ^= bit
        rare_freq.append(total / max(1, count))
    avgfreq = sum(rare_freq) / 4
    runs = 0
    while runs < max_runs and time.monotonic() < greedy_end:
        chosen = []
        selected = bytearray(m)
        uncovered = full
        alpha = 0.0 if runs == 0 else rng.choice((0.01, 0.025, 0.05, 0.09, 0.15, 0.23))
        weighted = runs >= plain_runs
        rare_weights = [(avgfreq / max(1.0, f)) ** rng.choice((0.25, 0.5, 0.8, 1.1)) for f in rare_freq] if weighted else None
        while uncovered:
            br = float('inf')
            near = []
            for i in cand:
                if selected[i]:
                    continue
                overlap = masks[i] & uncovered
                if weighted:
                    gain = sum((overlap & rare_masks[g]).bit_count() * rare_weights[g] for g in range(4))
                else:
                    gain = overlap.bit_count()
                if gain:
                    ratio = costs[i] / gain
                    if ratio < br:
                        br, near = ratio, [(i, ratio)]
                    elif ratio <= br * (1.0 + alpha):
                        near.append((i, ratio))
            if not near:
                break
            if alpha:
                weights = [1.0 / (ratio / br) ** 3 for _, ratio in near]
                i = rng.choices([x[0] for x in near], weights=weights, k=1)[0]
            else:
                i = near[0][0]
            chosen.append(i)
            selected[i] = 1
            uncovered &= ~masks[i]
        if not uncovered:
            chosen = _prune(chosen, masks, costs, n)
            cc = sum(costs[i] for i in chosen)
            if cc < bestcost:
                best, bestcost = chosen, cc
        runs += 1

    if best is None:
        # Feasible fallback.
        uncovered = full
        best = []
        for i in sorted(cand, key=lambda i: costs[i] / max(1, masks[i].bit_count())):
            if masks[i] & uncovered:
                best.append(i)
                uncovered &= ~masks[i]
                if not uncovered:
                    break
        best = _prune(best, masks, costs, n)
        bestcost = sum(costs[i] for i in best)

    # Greedy one-set replacement local search.
    deadline = start + max(0.2, time_limit * 0.96)
    changed = True
    while changed and time.monotonic() < deadline:
        changed = False
        counts = [0] * n
        selected = bytearray(m)
        for i in best:
            selected[i] = 1
            for x in items[i]:
                counts[x] += 1
        for old in sorted(best, key=lambda i: costs[i], reverse=True):
            unique = 0
            for x in items[old]:
                if counts[x] == 1:
                    unique |= 1 << x
            if not unique:
                best.remove(old)
                bestcost -= costs[old]
                changed = True
                break
            missing = unique
            added = []
            used = bytearray(m)
            addcost = 0
            while missing:
                br, bi = float('inf'), -1
                for j in cand:
                    if selected[j] or used[j]:
                        continue
                    gain = (masks[j] & missing).bit_count()
                    if gain:
                        ratio = costs[j] / gain
                        if ratio < br:
                            br, bi = ratio, j
                if bi < 0:
                    break
                added.append(bi)
                used[bi] = 1
                addcost += costs[bi]
                missing &= ~masks[bi]
                if addcost >= costs[old]:
                    break
            if not missing and addcost < costs[old]:
                best = [i for i in best if i != old] + added
                bestcost += addcost - costs[old]
                changed = True
                break
            if time.monotonic() >= deadline:
                break

    return sorted(set(best))


def _prune(chosen, masks, costs, n):
    counts = [0] * n
    for i in chosen:
        for x in _items_from_mask(masks[i]):
            counts[x] += 1
    keep = set(chosen)
    for i in sorted(chosen, key=lambda i: costs[i], reverse=True):
        if all(counts[x] > 1 for x in _items_from_mask(masks[i])):
            keep.remove(i)
            for x in _items_from_mask(masks[i]):
                counts[x] -= 1
    return list(keep)


def _items_from_mask(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit
