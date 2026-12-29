import math
import time


def solve(instance, time_limit):
    """Weighted set cover heuristic: weighted greedy starts plus exchange repair."""
    started = time.monotonic()
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    full = (1 << n) - 1
    if n == 0:
        return []

    costs = [s["cost"] for s in sets]
    masks = []
    items = []
    degree = [0] * n
    min_cost = [float("inf")] * n
    max_cost = [0.0] * n
    sum_cost = [0.0] * n
    for s, c in zip(sets, costs):
        its = sorted(set(i for i in s["items"] if 0 <= i < n))
        mask = 0
        for i in its:
            mask |= 1 << i
            degree[i] += 1
            if c < min_cost[i]:
                min_cost[i] = c
            if c > max_cost[i]:
                max_cost[i] = c
            sum_cost[i] += c
        items.append(its)
        masks.append(mask)

    if any(d == 0 for d in degree):
        return list(range(m))

    avg_cost = [sum_cost[i] / degree[i] for i in range(n)]
    cost_spread = [max_cost[i] - min_cost[i] for i in range(n)]
    min_cost_per_occurrence = [min_cost[i] / degree[i] for i in range(n)]

    best_solution = None
    best_cost = float("inf")

    def consider(chosen):
        nonlocal best_solution, best_cost
        chosen = set(chosen)
        cover_count = [0] * n
        for j in chosen:
            for i in items[j]:
                cover_count[i] += 1
        for j in sorted(chosen, key=lambda k: costs[k], reverse=True):
            if all(cover_count[i] > 1 for i in items[j]):
                chosen.remove(j)
                for i in items[j]:
                    cover_count[i] -= 1
        value = sum(costs[j] for j in chosen)
        if value < best_cost:
            best_cost = value
            best_solution = chosen

    # Weighting some items more heavily during construction diversifies the
    # greedy solutions, while quantized bitsets keep each pass inexpensive.
    features = [
        (min_cost, 0.25, 0.9),
        (min_cost, 0.5, 0.9),
        (min_cost, 1.0, 0.9),
        (max_cost, 0.5, 0.9),
        (avg_cost, 0.5, 0.9),
        (cost_spread, -0.25, 0.9),
        (cost_spread, 0.5, 0.9),
        (min_cost_per_occurrence, 0.5, 0.9),
        (min_cost_per_occurrence, 1.0, 0.9),
        # Cost exponent variants help when small sets are unusually attractive.
        (min_cost_per_occurrence, 1.0, 1.0),
        (min_cost_per_occurrence, 0.5, 1.0),
        (min_cost, 0.5, 1.0),
        (min_cost, 1.0, 1.0),
        (max_cost, 0.5, 1.0),
        (avg_cost, 0.5, 1.0),
    ]
    schemes = [(None, 0.0, a) for a in (0.85, 0.9, 1.0)]
    schemes.extend(features)

    total_budget = max(0.15, min(float(time_limit), 4.0) - 0.12)
    greedy_deadline = started + min(2.62, total_budget * 0.70)
    for raw, power, cost_power in schemes:
        if time.monotonic() >= greedy_deadline:
            break
        if raw is None:
            group_masks = None
            group_weights = None
        else:
            mean = sum(raw) / n
            vals = []
            for x in raw:
                ratio = max(1e-12, x / mean)
                vals.append(ratio ** power)
            order = sorted(range(n), key=vals.__getitem__)
            group_masks = [0] * 8
            group_sums = [0.0] * 8
            group_counts = [0] * 8
            for rank, i in enumerate(order):
                g = min(7, rank * 8 // n)
                group_masks[g] |= 1 << i
                group_sums[g] += vals[i]
                group_counts[g] += 1
            group_weights = [group_sums[g] / group_counts[g] for g in range(8)]

        remaining = full
        chosen = []
        while remaining:
            best_j = -1
            best_ratio = -1.0
            for j, mask in enumerate(masks):
                overlap = mask & remaining
                if not overlap:
                    continue
                if group_masks is None:
                    gain = overlap.bit_count()
                else:
                    gain = 0.0
                    for g in range(8):
                        gain += group_weights[g] * (overlap & group_masks[g]).bit_count()
                c = costs[j]
                denom = c ** cost_power if c > 0 else 1e-12
                ratio = gain / denom
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_j = j
            if best_j < 0:
                break
            chosen.append(best_j)
            remaining &= ~masks[best_j]
        if not remaining:
            consider(chosen)

    if best_solution is None:
        return list(range(m))

    repair_deadline = started + total_budget
    solution = set(best_solution)
    for _round in range(4):
        if time.monotonic() >= repair_deadline:
            break
        counts = [0] * n
        for j in solution:
            for i in items[j]:
                counts[i] += 1
        best_move = None
        best_saving = 0
        for old in list(solution):
            if time.monotonic() >= repair_deadline:
                break
            uncovered = 0
            for i in items[old]:
                if counts[i] == 1:
                    uncovered |= 1 << i
            if not uncovered:
                saving = costs[old]
                if saving > best_saving:
                    best_saving = saving
                    best_move = (old, [])
                continue

            beam = [(uncovered, (), 0)]
            for _depth in range(5):
                next_beam = []
                completed = []
                for rem, additions, added_cost in beam:
                    if not rem:
                        completed.append((added_cost, additions))
                        continue
                    ranked = []
                    for j, mask in enumerate(masks):
                        if j == old or j in solution or j in additions:
                            continue
                        gain = (mask & rem).bit_count()
                        if gain:
                            denom = costs[j] ** 0.9 if costs[j] > 0 else 1e-12
                            ranked.append((gain / denom, j))
                    ranked.sort(reverse=True)
                    for _, j in ranked[:7]:
                        next_rem = rem & ~masks[j]
                        new_additions = additions + (j,)
                        new_cost = added_cost + costs[j]
                        if not next_rem:
                            completed.append((new_cost, new_additions))
                        else:
                            next_beam.append((next_rem, new_additions, new_cost))
                if completed:
                    price, additions = min(completed, key=lambda x: x[0])
                    saving = costs[old] - price
                    if saving > best_saving:
                        best_saving = saving
                        best_move = (old, list(additions))
                if not next_beam:
                    break
                next_beam.sort(key=lambda x: (x[2] + x[0].bit_count() / 20.0, x[2]))
                beam = []
                seen = set()
                for state in next_beam:
                    if state[0] not in seen:
                        seen.add(state[0])
                        beam.append(state)
                    if len(beam) >= 8:
                        break

        if best_move is None or best_saving <= 0:
            break
        old, additions = best_move
        solution.remove(old)
        solution.update(additions)
        counts = [0] * n
        for j in solution:
            for i in items[j]:
                counts[i] += 1
        for j in sorted(solution, key=lambda k: costs[k], reverse=True):
            if all(counts[i] > 1 for i in items[j]):
                solution.remove(j)
                for i in items[j]:
                    counts[i] -= 1

    if sum(costs[j] for j in solution) < best_cost:
        best_solution = solution
    return sorted(best_solution)
