import heapq
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n == 0:
        return []

    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    frequencies = [0] * n
    for xs in items:
        mask = 0
        for x in xs:
            mask |= 1 << x
            frequencies[x] += 1
        masks.append(mask)
    full = (1 << n) - 1

    # Three coarse rarity classes let us try a frequency-weighted greedy
    # heuristic without paying for per-element loops at every greedy step.
    ordered_freq = sorted(frequencies)
    cut1 = ordered_freq[n // 3]
    cut2 = ordered_freq[(2 * n) // 3]
    group_masks = []
    group_counts = [0, 0, 0]
    for x in range(n):
        g = 0 if frequencies[x] <= cut1 else (1 if frequencies[x] <= cut2 else 2)
        group_counts[g] += 1
    for xs in items:
        groups = [0, 0, 0]
        for x in xs:
            g = 0 if frequencies[x] <= cut1 else (1 if frequencies[x] <= cut2 else 2)
            groups[g] |= 1 << x
        group_masks.append(groups)
    avg_freq = sum(frequencies) / n

    started = time.monotonic()
    # The evaluator allows a one-second grace interval after time_limit. Use
    # some of that slack, but keep a safety margin for process/runtime overhead.
    budget = max(0.15, float(time_limit) + 0.45)
    deadline = started + budget
    rng_seed = sum((i + 1) * ord(c) for i, c in enumerate(instance.get("name", "")))
    rng_seed += 131 * n + 17 * m
    rng = random.Random(rng_seed)

    def make_greedy():
        exponent = rng.choice((1.08, 1.11, 1.13, 1.15, 1.15, 1.15, 1.17, 1.20, 1.23))
        noise = rng.choice((0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10))
        weighted = rng.random() < 0.10
        noise_factors = [1.0 + rng.uniform(-noise, noise) for _ in range(m)]
        group_weights = None
        if weighted:
            q = rng.choice((0.5, 0.8, 1.1, 1.4))
            sums = [0.0, 0.0, 0.0]
            for x, f in enumerate(frequencies):
                g = 0 if f <= cut1 else (1 if f <= cut2 else 2)
                sums[g] += (avg_freq / f) ** q
            group_weights = [sums[g] / group_counts[g] if group_counts[g] else 1.0
                             for g in range(3)]

        heap = []
        if weighted:
            for i, groups in enumerate(group_masks):
                gain = (group_weights[0] * groups[0].bit_count()
                        + group_weights[1] * groups[1].bit_count()
                        + group_weights[2] * groups[2].bit_count())
                if gain:
                    heap.append((-(gain ** exponent) / costs[i] * noise_factors[i], i))
        else:
            for i, mask in enumerate(masks):
                gain = mask.bit_count()
                if gain:
                    heap.append((-(gain ** exponent) / costs[i] * noise_factors[i], i))
        heapq.heapify(heap)

        covered = 0
        chosen = []
        while covered != full:
            missing = ~covered
            selected = -1
            while heap:
                old_negative, i = heapq.heappop(heap)
                if weighted:
                    groups = group_masks[i]
                    gain = (group_weights[0] * (groups[0] & missing).bit_count()
                            + group_weights[1] * (groups[1] & missing).bit_count()
                            + group_weights[2] * (groups[2] & missing).bit_count())
                else:
                    gain = (masks[i] & missing).bit_count()
                if not gain:
                    continue
                value = (gain ** exponent) / costs[i] * noise_factors[i]
                if not heap or value >= -heap[0][0]:
                    selected = i
                    break
                heapq.heappush(heap, (-value, i))
            if selected < 0:
                return None
            chosen.append(selected)
            covered |= masks[selected]

        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                chosen.remove(i)
        return chosen

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    pool = []
    pool_keys = set()
    reserve = min(1.35, max(1.20, budget * 0.31))
    attempts = 0
    while time.monotonic() < deadline - reserve and attempts < 600:
        attempts += 1
        candidate = make_greedy()
        if candidate is None:
            continue
        c = solution_cost(candidate)
        key = tuple(sorted(candidate))
        if key in pool_keys:
            continue
        pool_keys.add(key)
        pool.append((c, candidate))
        pool.sort(key=lambda z: z[0])
        if len(pool) > 4:
            removed = pool.pop()
            pool_keys.discard(tuple(sorted(removed[1])))

    if not pool:
        candidate = make_greedy()
        return candidate or []

    def improve(initial, pair_trials=100):
        chosen = list(initial)
        chosen_set = set(chosen)
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1

        def patch(uncovered, removed):
            rem = uncovered
            additions = []
            added_cost = 0
            while rem:
                best = -1
                best_value = -1.0
                for j, mask in enumerate(masks):
                    if j in chosen_set and j not in removed:
                        continue
                    gain = (mask & rem).bit_count()
                    if gain:
                        value = gain / costs[j]
                        if value > best_value:
                            best, best_value = j, value
                if best < 0:
                    return None, 10**30
                additions.append(best)
                added_cost += costs[best]
                rem &= ~masks[best]
            return additions, added_cost

        for _ in range(3):
            if time.monotonic() >= deadline - 0.03:
                break
            best_delta = 0
            best_move = None
            completed = True
            for old in chosen:
                if time.monotonic() >= deadline - 0.03:
                    completed = False
                    break
                uncovered = 0
                for x in items[old]:
                    if counts[x] == 1:
                        uncovered |= 1 << x
                if uncovered:
                    additions, add_cost = patch(uncovered, {old})
                    delta = add_cost - costs[old]
                    if additions is not None and delta < best_delta:
                        best_delta = delta
                        best_move = ([old], additions)

            pair_count = min(pair_trials, len(chosen) * (len(chosen) - 1) // 2)
            for _ in range(pair_count):
                if time.monotonic() >= deadline - 0.03:
                    completed = False
                    break
                a, b = rng.sample(chosen, 2)
                uncovered = 0
                bmask = masks[b]
                for x in items[a]:
                    if counts[x] == 1 or (counts[x] == 2 and ((bmask >> x) & 1)):
                        uncovered |= 1 << x
                for x in items[b]:
                    if counts[x] == 1:
                        uncovered |= 1 << x
                if not uncovered:
                    continue
                additions, add_cost = patch(uncovered, {a, b})
                delta = add_cost - costs[a] - costs[b]
                if additions is not None and delta < best_delta:
                    best_delta = delta
                    best_move = ([a, b], additions)

            if best_move is None:
                break
            old_sets, additions = best_move
            for old in old_sets:
                chosen_set.remove(old)
                chosen.remove(old)
                for x in items[old]:
                    counts[x] -= 1
            for j in additions:
                if j not in chosen_set:
                    chosen.append(j)
                    chosen_set.add(j)
                    for x in items[j]:
                        counts[x] += 1

            for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
                if all(counts[x] > 1 for x in items[i]):
                    for x in items[i]:
                        counts[x] -= 1
                    chosen.remove(i)
                    chosen_set.remove(i)
            if not completed:
                break
        return chosen

    best_cost, best_solution = pool[0]
    for c, candidate in pool[:2]:
        if time.monotonic() >= deadline - 0.05:
            break
        refined = improve(candidate)
        refined_cost = solution_cost(refined)
        if refined_cost < best_cost:
            best_cost, best_solution = refined_cost, refined

    # Destroy-and-repair a handful of selected sets at a time.  This explores
    # exchanges that are invisible to single/double-set local search.
    chosen = list(best_solution)
    chosen_set = set(chosen)
    counts = [0] * n
    for i in chosen:
        for x in items[i]:
            counts[x] += 1

    while time.monotonic() < deadline - 0.03:
        k = rng.choice((2, 3, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30))
        if k >= len(chosen):
            k = max(1, len(chosen) // 4)
        available = list(chosen)
        removal_weights = []
        for i in available:
            private = sum(1 for x in items[i] if counts[x] == 1)
            removal_weights.append(costs[i] / (1 + private))
        removed = []
        for _ in range(k):
            pos = rng.choices(range(len(available)), weights=removal_weights, k=1)[0]
            removed.append(available.pop(pos))
            removal_weights.pop(pos)
        removed_set = set(removed)
        remaining = [i for i in chosen if i not in removed_set]
        temporary_counts = counts.copy()
        uncovered = 0
        for i in removed:
            for x in items[i]:
                temporary_counts[x] -= 1
                if temporary_counts[x] == 0:
                    uncovered |= 1 << x

        missing = uncovered
        additions = []
        added_cost = 0
        while missing:
            best = -1
            best_value = -1.0
            for j, mask in enumerate(masks):
                if j in chosen_set and j not in removed_set:
                    continue
                gain = (mask & missing).bit_count()
                if gain:
                    value = (gain ** 1.12) / costs[j]
                    value *= 1.0 + rng.uniform(-0.03, 0.03)
                    if value > best_value:
                        best, best_value = j, value
            if best < 0:
                break
            additions.append(best)
            added_cost += costs[best]
            missing &= ~masks[best]
        delta = added_cost - sum(costs[i] for i in removed)
        if missing:
            continue
        # Occasionally accept a small uphill move to escape a narrow local
        # optimum; the best solution is tracked separately and never lost.
        if delta > 0 and (delta > 8 or rng.random() > 0.30 * (2.718281828 ** (-delta / 6.0))):
            continue

        chosen = remaining + additions
        chosen_set = set(chosen)
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                chosen.remove(i)
                chosen_set.remove(i)
        current_cost = solution_cost(chosen)
        if current_cost < best_cost:
            best_cost = current_cost
            best_solution = chosen[:]

    return best_solution
