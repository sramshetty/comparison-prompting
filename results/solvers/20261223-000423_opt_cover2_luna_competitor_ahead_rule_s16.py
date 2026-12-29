import random
import time
import math
from functools import lru_cache


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    masks = []
    costs = []
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.22)
    rng = random.Random(41 + n + m)
    incidence = [[] for _ in range(n)]
    for i, mask in enumerate(masks):
        bits = mask
        while bits:
            bit = bits & -bits
            incidence[bit.bit_length() - 1].append(i)
            bits -= bit
    useful = []
    for i, mask in enumerate(masks):
        if not mask:
            continue
        bits = mask
        rare = None
        while bits:
            bit = bits & -bits
            row = incidence[bit.bit_length() - 1]
            if rare is None or len(row) < len(rare):
                rare = row
            bits -= bit
        if not any(i != j and costs[j] <= costs[i] and masks[i] & ~masks[j] == 0 and (costs[j] < costs[i] or masks[i] != masks[j] or j < i) for j in rare):
            useful.append(i)

    def greedy(covered=0, chosen=None, noise=0.0, beta=1.0, forbidden=None):
        chosen = [] if chosen is None else list(chosen)
        used = set(chosen)
        if forbidden:
            used.update(forbidden)
        while covered != full:
            unc = full ^ covered
            winner = -1
            best_ratio = float('inf')
            for i in useful:
                if i in used:
                    continue
                gain = (masks[i] & unc).bit_count()
                if not gain:
                    continue
                ratio = costs[i] / (gain ** beta)
                if noise:
                    ratio *= 1.0 + rng.random() * noise
                if ratio < best_ratio:
                    winner, best_ratio = i, ratio
            if winner < 0:
                return None
            chosen.append(winner)
            used.add(winner)
            covered |= masks[winner]
        return chosen

    def exact_repair(covered, kept):
        missing = full ^ covered
        d = missing.bit_count()
        if d == 0 or d > 10:
            return None
        item_ids = []
        bits = missing
        while bits:
            bit = bits & -bits
            item_ids.append(bit.bit_length() - 1)
            bits -= bit
        local_bit = {item: 1 << j for j, item in enumerate(item_ids)}
        used = set(kept)
        best_for_mask = {}
        for i in useful:
            if i in used:
                continue
            hit = masks[i] & missing
            if hit:
                pm = 0
                while hit:
                    bit = hit & -hit
                    pm |= local_bit[bit.bit_length() - 1]
                    hit -= bit
                if pm not in best_for_mask or costs[i] < best_for_mask[pm][0]:
                    best_for_mask[pm] = (costs[i], i)
        by_bit = [[] for _ in range(d)]
        for pm, (c, i) in best_for_mask.items():
            q = pm
            while q:
                bit = q & -q
                by_bit[bit.bit_length() - 1].append((pm, c, i))
                q -= bit
        allmask = (1 << d) - 1
        @lru_cache(None)
        def rec(state):
            if state == 0:
                return 0, -1, 0
            opts = None
            q = state
            while q:
                bit = q & -q
                row = by_bit[bit.bit_length() - 1]
                if opts is None or len(row) < len(opts):
                    opts = row
                q -= bit
            bc, bi, bn = float('inf'), -1, 0
            for pm, c, i in opts:
                nxt = state & ~pm
                if nxt != state:
                    total = c + rec(nxt)[0]
                    if total < bc:
                        bc, bi, bn = total, i, nxt
            return bc, bi, bn
        if rec(allmask)[0] == float('inf'):
            return None
        added, state = [], allmask
        while state:
            _, i, nxt = rec(state)
            added.append(i)
            state = nxt
        return list(kept) + added

    best = greedy()
    if best is None:
        return list(range(m))
    best = prune(best, masks, costs, full)
    best_cost = sum(costs[i] for i in best)
    current, current_cost = best, best_cost
    warm_end = min(deadline - 0.15, start + max(0.20, time_limit * 0.08))
    attempt = 0
    while time.monotonic() < warm_end:
        attempt += 1
        sol = greedy(noise=rng.random() * (0.04 if attempt % 4 else 0.28),
                     beta=(0.94, 1.0, 1.04, 1.10)[attempt % 4])
        if sol is not None:
            sol = prune(sol, masks, costs, full)
            c = sum(costs[i] for i in sol)
            if c < best_cost:
                best, best_cost = sol, c
                current, current_cost = sol, c

    sizes = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 10, 13)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 120 == 0:
            current, current_cost = best, best_cost
        base = current
        k = min(sizes[rng.randrange(len(sizes))], max(1, len(base) - 1))
        if rng.random() < 0.62:
            counts = [0] * n
            for i in base:
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] += 1
                    bits -= bit
            quality = []
            for i in base:
                bits = masks[i]
                exclusive = 0
                while bits:
                    bit = bits & -bits
                    if counts[bit.bit_length() - 1] == 1:
                        exclusive += 1
                    bits -= bit
                quality.append((costs[i] / max(1, exclusive), i))
            quality.sort(reverse=True)
            pool = [i for _, i in quality[:min(len(base), max(k * 3, k + 2))]]
            removed = set(rng.sample(pool, min(k, len(pool))))
        else:
            removed = set(rng.sample(base, k))
        kept = [i for i in base if i not in removed]
        covered = 0
        for i in kept:
            covered |= masks[i]
        beta = (0.94, 1.0, 1.04, 1.10)[iteration % 4]
        noise = rng.random() * (0.16 if iteration % 5 else 0.4)
        blocked = removed if rng.random() < 0.5 else None
        candidate = greedy(covered, kept, noise=noise, beta=beta, forbidden=blocked)
        if candidate is None and blocked:
            candidate = greedy(covered, kept, noise=noise, beta=beta)
        if candidate is None:
            continue
        if iteration % 20 == 0:
            exact = exact_repair(covered, kept)
            if exact is not None and sum(costs[i] for i in exact) < sum(costs[i] for i in candidate):
                candidate = exact
        candidate = prune(candidate, masks, costs, full)
        ccost = sum(costs[i] for i in candidate)
        if ccost < best_cost:
            best, best_cost = candidate, ccost
        temp = max(2.0, 17.0 * (1.0 - ((time.monotonic() - start) / max(0.01, deadline-start))))
        delta = ccost - current_cost
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            current, current_cost = candidate, ccost
    return best


def prune(chosen, masks, costs, full):
    chosen = list(dict.fromkeys(chosen))
    order = sorted(range(len(chosen)), key=lambda j: costs[chosen[j]], reverse=True)
    alive = [True] * len(chosen)
    for j in order:
        other_cover = 0
        for k, q in enumerate(chosen):
            if k != j and alive[k]:
                other_cover |= masks[q]
        if other_cover == full:
            alive[j] = False
    return [i for j, i in enumerate(chosen) if alive[j]]
