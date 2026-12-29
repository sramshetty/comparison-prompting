"""Heuristics for weighted set cover.

The instances are small enough that Python's arbitrary-precision integers make
very effective bitsets.  We combine several perturbed greedy constructions,
followed by deletion and local replacement search.
"""

import math
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n <= 0:
        return []

    item_lists = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    freq = [0] * n
    for items in item_lists:
        mask = 0
        for e in items:
            if 0 <= e < n:
                mask |= 1 << e
                freq[e] += 1
        masks.append(mask)
    full = (1 << n) - 1
    start = time.monotonic()
    tl = max(0.1, float(time_limit))
    build_deadline = start + min(tl * 0.74, max(0.10, tl - 0.80))
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def prune(chosen):
        chosen = set(chosen)
        while chosen:
            counts = [0] * n
            for j in chosen:
                x = masks[j]
                while x:
                    b = x & -x
                    counts[b.bit_length() - 1] += 1
                    x -= b
            removable = []
            for j in chosen:
                if all(counts[e] > 1 for e in item_lists[j]):
                    removable.append(j)
            if not removable:
                break
            chosen.remove(max(removable, key=lambda q: costs[q]))
        return chosen

    best = None
    best_cost = float("inf")

    def retain(chosen):
        nonlocal best, best_cost
        chosen = prune(chosen)
        c = sum(costs[j] for j in chosen)
        if c < best_cost:
            best, best_cost = chosen, c

    def greedy(power=1.15, noise=0.0, fixed_noise=False):
        if fixed_noise and noise:
            effective = [c / rng.uniform(1.0 - noise, 1.0 + noise) for c in costs]
        else:
            effective = costs
        uncovered = full
        selected = [False] * m
        chosen = []
        while uncovered:
            bj = -1
            bv = -1.0
            for j, mask in enumerate(masks):
                if selected[j]:
                    continue
                gain = (mask & uncovered).bit_count()
                if not gain:
                    continue
                score = (gain ** power) / effective[j]
                if noise and not fixed_noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score > bv:
                    bv, bj = score, j
            if bj < 0:
                return None
            selected[bj] = True
            chosen.append(bj)
            uncovered &= ~masks[bj]
        return chosen

    # Rarity weighted greedy, quantized into frequency classes to preserve the
    # speed of bit-count scoring.
    sorted_freq = sorted(freq)
    ng = 4
    cuts = [sorted_freq[min(n - 1, n * b // ng)] for b in range(1, ng)]
    group_masks = [0] * ng
    group_sums = [0.0] * ng
    group_counts = [0] * ng
    for e, f in enumerate(freq):
        if f:
            g = sum(f > c for c in cuts)
            group_masks[g] |= 1 << e
            group_sums[g] += (1.0 / f) ** 0.5
            group_counts[g] += 1
    group_weights = [group_sums[g] / group_counts[g] if group_counts[g] else 0.0
                     for g in range(ng)]

    def rarity_greedy(power, noise):
        uncovered = full
        selected = [False] * m
        chosen = []
        while uncovered:
            bj = -1
            bv = -1.0
            for j, mask in enumerate(masks):
                if selected[j]:
                    continue
                gain = 0.0
                for gm, weight in zip(group_masks, group_weights):
                    if weight:
                        gain += weight * (mask & uncovered & gm).bit_count()
                if gain <= 0:
                    continue
                score = (gain ** power) / costs[j]
                if noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score > bv:
                    bv, bj = score, j
            if bj < 0:
                return None
            selected[bj] = True
            chosen.append(bj)
            uncovered &= ~masks[bj]
        return chosen

    retain(greedy(1.0, 0.0))
    while time.monotonic() < build_deadline:
        r = rng.random()
        if r < 0.56:
            sol = greedy(rng.uniform(1.06, 1.28), rng.uniform(0.008, 0.055), True)
        elif r < 0.91:
            sol = greedy(rng.uniform(1.05, 1.27), rng.uniform(0.015, 0.09), False)
        else:
            sol = rarity_greedy(rng.uniform(1.05, 1.25), rng.uniform(0.005, 0.04))
        if sol is not None:
            retain(sol)

    if best is None:
        return []

    # Short destroy-and-repair search around the incumbent.  Removing a few
    # selected sets allows coordinated changes that one-set replacement misses.
    current = set(best)
    current_cost = best_cost
    lns_deadline = min(start + tl - 0.45, time.monotonic() + 0.65)
    full_neighborhood = (1, 2, 3, 4, 6, 9, 14)
    neighborhood_weights = (0.20, 0.20, 0.19, 0.17, 0.12, 0.08, 0.04)
    iteration = 0
    while time.monotonic() < lns_deadline:
        iteration += 1
        k = rng.choices(full_neighborhood, weights=neighborhood_weights, k=1)[0]
        k = min(k, len(current))
        removed = set(rng.sample(tuple(current), k))
        remain = current - removed
        covered = 0
        for j in remain:
            covered |= masks[j]
        todo = full & ~covered
        candidate = set(remain)
        power = rng.choice((1.0, 1.1, 1.2, 1.3))
        noise = rng.choice((0.0, 0.025, 0.06))
        while todo:
            bj = -1
            bv = -1.0
            for j, mask in enumerate(masks):
                if j in candidate:
                    continue
                gain = (mask & todo).bit_count()
                if not gain:
                    continue
                score = (gain ** power) / costs[j]
                if noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score > bv:
                    bv, bj = score, j
            if bj < 0:
                break
            candidate.add(bj)
            todo &= ~masks[bj]
        if todo:
            continue
        candidate = prune(candidate)
        candidate_cost = sum(costs[j] for j in candidate)
        if candidate_cost < best_cost:
            best, best_cost = set(candidate), candidate_cost
        temp = 18.0 if iteration % 5 else 35.0
        if candidate_cost <= current_cost or rng.random() < math.exp(
                min(0.0, (current_cost - candidate_cost) / temp)):
            current, current_cost = candidate, candidate_cost
        if iteration % 60 == 0:
            current, current_cost = set(best), best_cost

    # Remove one chosen set and greedily repair its private elements.  This
    # explores replacements by one or several alternative sets.
    def replace_pass(solution):
        chosen = set(solution)
        changed = False
        order = sorted(chosen, key=lambda j: -costs[j])
        for removed in order:
            if removed not in chosen:
                continue
            remain = chosen - {removed}
            covered = 0
            for j in remain:
                covered |= masks[j]
            todo = masks[removed] & ~covered
            if not todo:
                chosen.remove(removed)
                changed = True
                continue
            added = []
            extra_cost = 0
            while todo and extra_cost < costs[removed]:
                bj = -1
                bv = -1.0
                for j, mask in enumerate(masks):
                    if j in remain or j == removed:
                        continue
                    gain = (mask & todo).bit_count()
                    if not gain:
                        continue
                    score = gain / costs[j]
                    if score > bv:
                        bv, bj = score, j
                if bj < 0:
                    break
                added.append(bj)
                extra_cost += costs[bj]
                todo &= ~masks[bj]
            if not todo and extra_cost < costs[removed]:
                chosen.remove(removed)
                chosen.update(added)
                changed = True
        return prune(chosen), changed

    polished = best
    for _ in range(2):
        polished, changed = replace_pass(polished)
        c = sum(costs[j] for j in polished)
        if c < best_cost:
            best, best_cost = set(polished), c
        if not changed:
            break

    return list(best)
