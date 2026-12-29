"""Heuristic weighted set-cover solver.

Combines perturbed greedy constructions with local set replacement.  The
local search tries both group removals followed by greedy repair and additions
that make existing choices redundant.
"""

import random
import time
import math


def _make_masks(items):
    masks = []
    for row in items:
        mask = 0
        for i in row:
            mask |= 1 << i
        masks.append(mask)
    return masks


def _greedy(n, items, costs, masks, rng, alpha, noise):
    m = len(costs)
    full = (1 << n) - 1
    if noise:
        priority_cost = [c * rng.uniform(1.0 - noise, 1.0 + noise) for c in costs]
    else:
        priority_cost = costs

    selected = []
    used = [False] * m
    covered = 0
    while covered != full:
        best = -1
        best_value = float("inf")
        unseen = ~covered
        for j in range(m):
            if used[j]:
                continue
            gain = (masks[j] & unseen).bit_count()
            if gain:
                value = priority_cost[j] / (gain ** alpha)
                if value < best_value:
                    best_value = value
                    best = j
        if best < 0:
            return list(range(m))
        selected.append(best)
        used[best] = True
        covered |= masks[best]

    # Remove redundant sets, expensive ones first.
    counts = [0] * n
    for j in selected:
        for i in items[j]:
            counts[i] += 1
    for j in sorted(selected, key=lambda x: costs[x], reverse=True):
        if all(counts[i] >= 2 for i in items[j]):
            for i in items[j]:
                counts[i] -= 1
            selected.remove(j)
    return selected


def _add_and_prune(n, items, costs, selected, max_rounds=30):
    """Apply profitable one-set additions and remove sets they supersede."""
    m = len(costs)
    selected_set = set(selected)
    counts = [0] * n
    for j in selected_set:
        for i in items[j]:
            counts[i] += 1

    for _ in range(max_rounds):
        # Sequential deletion avoids uncovering elements shared by two
        # otherwise-redundant sets.
        for j in sorted(selected_set, key=lambda x: costs[x], reverse=True):
            if j in selected_set and all(counts[i] >= 2 for i in items[j]):
                selected_set.remove(j)
                for i in items[j]:
                    counts[i] -= 1

        owner = [-1] * n
        unique_count = {}
        for j in selected_set:
            num = 0
            for i in items[j]:
                if counts[i] == 1:
                    owner[i] = j
                    num += 1
            unique_count[j] = num

        best_set = -1
        best_removed = None
        best_saving = 0
        for t in range(m):
            if t in selected_set:
                continue
            touched = {}
            for i in items[t]:
                j = owner[i]
                if j >= 0:
                    touched[j] = touched.get(j, 0) + 1
            eligible = [
                j for j, amount in touched.items()
                if amount == unique_count[j]
            ]
            if not eligible:
                continue

            # Adding t makes these sets individually redundant, but deleting
            # all of them at once may uncover an element they share.  Simulate
            # the deletions in order and only retain safe removals.
            tmask = 0
            for i in items[t]:
                tmask |= 1 << i
            removed_cover = {}
            removed = []
            saving = 0
            for j in sorted(eligible, key=lambda x: costs[x], reverse=True):
                safe = True
                for i in items[j]:
                    remaining = counts[i] - removed_cover.get(i, 0)
                    if remaining + (1 if (tmask >> i) & 1 else 0) < 2:
                        safe = False
                        break
                if safe:
                    removed.append(j)
                    saving += costs[j]
                    for i in items[j]:
                        removed_cover[i] = removed_cover.get(i, 0) + 1
            saving -= costs[t]
            if saving > best_saving:
                best_saving = saving
                best_set = t
                best_removed = removed

        if best_set < 0:
            break
        for j in best_removed:
            selected_set.remove(j)
            for i in items[j]:
                counts[i] -= 1
        selected_set.add(best_set)
        for i in items[best_set]:
            counts[i] += 1

    return list(selected_set)


def solve(instance, time_limit):
    started = time.monotonic()
    n = instance["universe"]
    sets = instance["sets"]
    # Deduplication keeps the coverage counters correct for repeated entries.
    items = [list(dict.fromkeys(s["items"])) for s in sets]
    costs = [s["cost"] for s in sets]
    m = len(sets)
    if n == 0 or m == 0:
        return []
    masks = _make_masks(items)

    try:
        budget = min(4.55, max(0.05, float(time_limit) + 0.55))
    except (TypeError, ValueError):
        budget = 3.5
    deadline = started + budget

    rng = random.Random(3)
    best = None
    best_cost = float("inf")

    # Multiple biased greedy starts provide diversity for the local search.
    for trial in range(20):
        if trial and time.monotonic() >= deadline - 0.15:
            break
        alpha = rng.choice((1.0, 1.05, 1.10, 1.15, 1.20, 1.25))
        noise = rng.choice((0.0, 0.02, 0.05, 0.10, 0.15))
        candidate = _greedy(n, items, costs, masks, rng, alpha, noise)
        candidate = _add_and_prune(n, items, costs, candidate)
        value = sum(costs[j] for j in candidate)
        if value < best_cost:
            best_cost = value
            best = candidate

    if best is None:
        return list(range(m))

    current = best[:]
    current_cost = best_cost
    counts = [0] * n
    for j in current:
        for i in items[j]:
            counts[i] += 1
    full = (1 << n) - 1

    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 120 == 0:
            current = best[:]
            current_cost = best_cost
            counts = [0] * n
            for j in current:
                for i in items[j]:
                    counts[i] += 1

        k = rng.choices(
            (1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 24),
            (1, 2, 4, 5, 7, 8, 12, 14, 16, 16, 15),
        )[0]
        weights = []
        for j in current:
            unique = sum(1 for i in items[j] if counts[i] == 1)
            weights.append((costs[j] + 8) / (unique + 3))

        available = list(range(len(current)))
        removed = []
        for _ in range(min(k, len(current))):
            total = sum(weights[q] for q in available)
            pick = rng.random() * total
            chosen_pos = available[-1]
            for q in available:
                pick -= weights[q]
                if pick <= 0:
                    chosen_pos = q
                    break
            removed.append(current[chosen_pos])
            available.remove(chosen_pos)

        removed_set = set(removed)
        retained = [j for j in current if j not in removed_set]
        remaining_cover = 0
        for j in retained:
            remaining_cover |= masks[j]
        missing = full & ~remaining_cover

        additions = []
        chosen = set(retained)
        add_cost = 0
        while missing:
            best_j = -1
            best_value = float("inf")
            for j in range(m):
                if j in chosen:
                    continue
                gain = (masks[j] & missing).bit_count()
                if gain:
                    value = costs[j] / (gain ** 1.1)
                    if value < best_value:
                        best_value = value
                        best_j = j
            if best_j < 0:
                break
            additions.append(best_j)
            chosen.add(best_j)
            add_cost += costs[best_j]
            missing &= ~masks[best_j]

        removed_cost = sum(costs[j] for j in removed)
        if not missing and add_cost <= removed_cost + 25:
            candidate = _add_and_prune(n, items, costs, retained + additions)
            candidate_cost = sum(costs[j] for j in candidate)
            temperature = 15.0
            if candidate_cost < current_cost or rng.random() < math.exp((current_cost - candidate_cost) / temperature):
                current = candidate
                current_cost = candidate_cost
                counts = [0] * n
                for j in current:
                    for i in items[j]:
                        counts[i] += 1
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best = candidate[:]

    return sorted(best)
