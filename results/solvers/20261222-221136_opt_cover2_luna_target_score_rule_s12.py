"""Heuristics for weighted set cover using randomized lazy greedy search."""

import heapq
import random
import time


def solve(instance, time_limit):
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    if universe <= 0 or not n:
        return []

    costs = [s["cost"] for s in sets]
    masks = []
    for s in sets:
        mask = 0
        for e in s["items"]:
            if 0 <= e < universe:
                mask |= 1 << e
        masks.append(mask)

    full = (1 << universe) - 1
    start = time.monotonic()
    # Leave a small margin for returning before the grader's hard timeout.
    budget = max(0.05, min(float(time_limit) - 0.18, float(time_limit) * 0.955))
    deadline = start + budget
    rng = random.Random(734927 + universe * 31 + n)

    def prune(solution):
        solution = list(set(solution))
        counts = [0] * universe
        for i in solution:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits -= bit
        removed = set()
        for i in sorted(solution, key=lambda j: costs[j], reverse=True):
            bits = masks[i]
            can_remove = True
            while bits:
                bit = bits & -bits
                bits -= bit
                if counts[bit.bit_length() - 1] <= 1:
                    can_remove = False
                    break
            if can_remove:
                removed.add(i)
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] -= 1
                    bits -= bit
        return [i for i in solution if i not in removed]

    def greedy_run(p, noise):
        factors = [rng.uniform(1.0 - noise, 1.0 + noise) for _ in range(n)]
        heap = []
        for i, mask in enumerate(masks):
            gain = mask.bit_count()
            if gain:
                heap.append((costs[i] / (gain ** p) * factors[i], -gain, i, 0))
        if not heap:
            return None
        heapq.heapify(heap)

        uncovered = full
        chosen = []
        iteration = 0
        while uncovered:
            if time.monotonic() > deadline or not heap:
                return None
            _, _, i, stamp = heapq.heappop(heap)
            gain = (masks[i] & uncovered).bit_count()
            if not gain:
                continue
            if stamp == iteration:
                chosen.append(i)
                uncovered &= ~masks[i]
                iteration += 1
            else:
                heapq.heappush(
                    heap,
                    (costs[i] / (gain ** p) * factors[i], -gain, i, iteration),
                )
        return prune(chosen)

    def improve_by_replacement(solution):
        """Add one set and safely remove a profitable subset of the cover."""
        solution = set(solution)
        while time.monotonic() < deadline:
            counts = [0] * universe
            for i in solution:
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] += 1
                    bits -= bit
            unique = 0
            for e, count in enumerate(counts):
                if count == 1:
                    unique |= 1 << e
            selected_order = sorted(solution, key=lambda i: costs[i], reverse=True)
            best_gain = 0
            best_candidate = -1
            best_remove = None

            for j, candidate_mask in enumerate(masks):
                if j in solution or not (candidate_mask & unique):
                    continue
                trial_counts = counts[:]
                bits = candidate_mask
                while bits:
                    bit = bits & -bits
                    trial_counts[bit.bit_length() - 1] += 1
                    bits -= bit
                saving = 0
                to_remove = []
                for i in selected_order:
                    bits = masks[i]
                    can_remove = True
                    while bits:
                        bit = bits & -bits
                        bits -= bit
                        if trial_counts[bit.bit_length() - 1] <= 1:
                            can_remove = False
                            break
                    if can_remove:
                        to_remove.append(i)
                        saving += costs[i]
                        bits = masks[i]
                        while bits:
                            bit = bits & -bits
                            trial_counts[bit.bit_length() - 1] -= 1
                            bits -= bit
                gain = saving - costs[j]
                if gain > best_gain:
                    best_gain = gain
                    best_candidate = j
                    best_remove = to_remove

            if best_candidate < 0:
                break
            solution.difference_update(best_remove)
            solution.add(best_candidate)
            solution = set(prune(solution))
        return list(solution)

    # Valid standard-greedy fallback.
    fallback = []
    uncovered = full
    while uncovered:
        best_i = -1
        best_score = float("inf")
        for i, mask in enumerate(masks):
            gain = (mask & uncovered).bit_count()
            if gain:
                score = costs[i] / gain
                if score < best_score:
                    best_score, best_i = score, i
        if best_i < 0:
            return list(range(n))
        fallback.append(best_i)
        uncovered &= ~masks[best_i]
    best_solution = prune(fallback)
    best_cost = sum(costs[i] for i in best_solution)

    p_values = (1.07, 1.11, 1.15, 1.19, 1.23, 1.27, 1.31)
    noise_values = (0.025, 0.06, 0.12, 0.22, 0.38)
    trial = 0
    while time.monotonic() < deadline:
        p = p_values[trial % len(p_values)]
        noise = noise_values[(trial * 3 + trial // len(p_values)) % len(noise_values)]
        candidate = greedy_run(p, noise)
        trial += 1
        if candidate is None:
            break
        candidate_cost = sum(costs[i] for i in candidate)
        if candidate_cost < best_cost:
            candidate = improve_by_replacement(candidate)
            candidate_cost = sum(costs[i] for i in candidate)
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_solution = candidate

    # A final pass helps even if none of the randomized runs beat standard
    # greedy before local improvement.
    if time.monotonic() < deadline:
        candidate = improve_by_replacement(best_solution)
        candidate_cost = sum(costs[i] for i in candidate)
        if candidate_cost < best_cost:
            best_solution = candidate

    return list(best_solution)
