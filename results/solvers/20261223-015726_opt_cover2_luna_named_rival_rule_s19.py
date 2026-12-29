"""Heuristic weighted set-cover solver.

The instances are small enough for several weighted-greedy passes. We use
incremental uncovered gains, then remove redundant sets and perform local
one-, two-, and small multi-set replacement searches.
"""

import random
import time


def solve(instance, time_limit):
    started = time.monotonic()
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n == 0:
        return []

    costs = [s["cost"] for s in sets]
    items = [s["items"] for s in sets]
    incidence = [[] for _ in range(n)]
    for i, xs in enumerate(items):
        for x in xs:
            incidence[x].append(i)

    freq = [len(v) for v in incidence]
    min_cost = [float("inf")] * n
    avg_density = [0.0] * n
    for i, xs in enumerate(items):
        if not xs:
            continue
        density = costs[i] / len(xs)
        for x in xs:
            if costs[i] < min_cost[x]:
                min_cost[x] = costs[i]
            avg_density[x] += density
    for x in range(n):
        if freq[x]:
            avg_density[x] /= freq[x]
        else:
            return []

    def normalize(values):
        mean = sum(values) / n
        if mean <= 0:
            return [1.0] * n
        return [v / mean for v in values]

    weight_rules = [("uniform", [1.0] * n)]
    min_cost_weights = {}
    for power in (0.5, 1.0):
        vals = [v ** power for v in min_cost]
        min_cost_weights[power] = vals
        weight_rules.append(("mincost" + str(power), normalize(vals)))
    for power in (0.5, 1.0):
        weight_rules.append(("avgdensity" + str(power),
                             normalize([v ** power for v in avg_density])))
    for power in (0.5, 1.0):
        weight_rules.append(("frequency" + str(power),
                             normalize([max(1, v) ** (-power) for v in freq])))
    # Combining fallback cost with element scarcity is particularly useful on
    # instances where either signal alone is misleading.
    for power in (0.5, 1.0):
        weight_rules.append(("cost_frequency" + str(power),
                             normalize([min_cost_weights[power][x] / max(1, freq[x])
                                        for x in range(n)])))

    masks = [0] * m
    for i, xs in enumerate(items):
        mask = 0
        for x in xs:
            mask |= 1 << x
        masks[i] = mask
    full_mask = (1 << n) - 1

    def prune(chosen):
        """Delete redundant sets, trying expensive sets first."""
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        active = set(chosen)
        for i in sorted(active, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                active.remove(i)
        return list(active)

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    budget = max(0.05, min(float(time_limit) - 0.04, 3.95))
    deadline = started + budget
    best_sol = None
    best_cost = float("inf")
    best_for_rule = {}
    q_values = (0.70, 0.85, 1.00, 1.10)
    p_values = (0.85, 1.00, 1.10, 1.20)
    cost_powers = {q: [c ** q for c in costs] for q in q_values}

    def construct(weights, q, p, noise_seed=None, weight_noise=0.0):
        if weight_noise:
            rng = random.Random(noise_seed)
            w = [v * rng.uniform(1.0 - weight_noise, 1.0 + weight_noise)
                 for v in weights]
        else:
            w = weights
        gains = [sum(w[x] for x in xs) for xs in items]
        covered = [False] * n
        remaining = n
        chosen = []
        cp = cost_powers[q]
        while remaining:
            bi = -1
            br = float("inf")
            for i, gain in enumerate(gains):
                if gain > 1e-12:
                    score = cp[i] / (gain ** p)
                    if score < br:
                        br = score
                        bi = i
            if bi < 0:
                return None
            chosen.append(bi)
            for x in items[bi]:
                if not covered[x]:
                    covered[x] = True
                    remaining -= 1
                    wx = w[x]
                    for j in incidence[x]:
                        gains[j] -= wx
        return prune(chosen)

    # Exponentiated cost/gain ratios and element priorities give a range of
    # complementary greedy covers.
    for q in q_values:
        for p in p_values:
            for rule_name, weights in weight_rules:
                if time.monotonic() >= deadline:
                    break
                sol = construct(weights, q, p)
                if sol is None:
                    continue
                c = solution_cost(sol)
                if c < best_cost:
                    best_cost, best_sol = c, sol
                prev = best_for_rule.get(rule_name)
                if prev is None or c < prev[0]:
                    best_for_rule[rule_name] = (c, sol, q, p, weights)
            if time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break

    if best_sol is None:
        return list(range(m))

    # Perturb the most promising priority rules slightly to explore nearby
    # greedy trajectories.
    ranked_rules = sorted(best_for_rule.values(), key=lambda row: row[0])[:3]
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xFFFFFFFF)
    for rank, (_, _, q, p, weights) in enumerate(ranked_rules):
        for trial in range(20):
            if time.monotonic() >= deadline:
                break
            noise = (0.010, 0.018, 0.027, 0.038)[(trial + rank) % 4]
            sol = construct(weights, q, p, rng.randrange(1 << 30), noise)
            if sol is None:
                continue
            c = solution_cost(sol)
            if c < best_cost:
                best_cost, best_sol = c, sol
        if time.monotonic() >= deadline:
            break

    def one_set_polish(sol):
        sol = prune(sol)
        while time.monotonic() < deadline:
            counts = [0] * n
            for i in sol:
                for x in items[i]:
                    counts[x] += 1
            local_cost = solution_cost(sol)
            local_sol = None
            active = set(sol)
            for i in sorted(sol, key=lambda j: costs[j], reverse=True):
                if time.monotonic() >= deadline:
                    break
                missing = 0
                for x in items[i]:
                    if counts[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue
                remaining = missing
                blocked = active.copy()
                blocked.remove(i)
                additions = []
                while remaining:
                    bj = -1
                    br = float("inf")
                    for j in range(m):
                        if j in blocked:
                            continue
                        gain = (masks[j] & remaining).bit_count()
                        if gain:
                            score = costs[j] / gain
                            if score < br:
                                br, bj = score, j
                    if bj < 0:
                        break
                    additions.append(bj)
                    blocked.add(bj)
                    remaining &= ~masks[bj]
                if remaining:
                    continue
                candidate = prune([j for j in sol if j != i] + additions)
                candidate_cost = solution_cost(candidate)
                if candidate_cost < local_cost:
                    local_cost, local_sol = candidate_cost, candidate
            if local_sol is None:
                break
            sol = local_sol
        return sol

    best_sol = one_set_polish(best_sol)
    best_cost = solution_cost(best_sol)

    # Sample two-set exchanges.
    rng = random.Random((n * 65537 + m * 31337 + best_cost) & 0xFFFFFFFF)
    incumbent_counts = [0] * n
    for k in best_sol:
        for x in items[k]:
            incumbent_counts[x] += 1
    for trial in range(1400):
        if time.monotonic() >= deadline or len(best_sol) < 2:
            break
        i, j = rng.sample(best_sol, 2)
        active = set(best_sol)
        missing = 0
        mj = masks[j]
        for x in items[i]:
            if incumbent_counts[x] == 1 or (((mj >> x) & 1) and incumbent_counts[x] == 2):
                missing |= 1 << x
        for x in items[j]:
            if incumbent_counts[x] == 1:
                missing |= 1 << x
        if not missing:
            continue
        remaining = missing
        blocked = active.copy()
        blocked.remove(i)
        blocked.remove(j)
        additions = []
        while remaining:
            bj = -1
            br = float("inf")
            for k in range(m):
                if k in blocked:
                    continue
                gain = (masks[k] & remaining).bit_count()
                if gain:
                    score = costs[k] / gain
                    if score < br:
                        br, bj = score, k
            if bj < 0:
                break
            additions.append(bj)
            blocked.add(bj)
            remaining &= ~masks[bj]
        if remaining:
            continue
        candidate = prune([k for k in best_sol if k != i and k != j] + additions)
        candidate_cost = solution_cost(candidate)
        if candidate_cost < best_cost:
            best_sol, best_cost = candidate, candidate_cost
            incumbent_counts = [0] * n
            for k in best_sol:
                for x in items[k]:
                    incumbent_counts[x] += 1

    # A few slightly larger destroy-and-repair moves help escape pairwise
    # local minima.
    for trial in range(450):
        if time.monotonic() >= deadline or len(best_sol) < 3:
            break
        q = 3 + (trial % 3)
        gone = set(rng.sample(best_sol, min(q, len(best_sol))))
        remaining_sets = [i for i in best_sol if i not in gone]
        covered_mask = 0
        for i in remaining_sets:
            covered_mask |= masks[i]
        missing = full_mask & ~covered_mask
        blocked = set(remaining_sets)
        additions = []
        while missing:
            bj = -1
            br = float("inf")
            for j in range(m):
                if j in blocked:
                    continue
                gain = (masks[j] & missing).bit_count()
                if gain:
                    score = costs[j] / gain
                    if score < br:
                        br, bj = score, j
            if bj < 0:
                break
            additions.append(bj)
            blocked.add(bj)
            missing &= ~masks[bj]
        if missing:
            continue
        candidate = prune(remaining_sets + additions)
        candidate_cost = solution_cost(candidate)
        if candidate_cost < best_cost:
            best_sol, best_cost = candidate, candidate_cost

    # Finish with another inexpensive single-set pass if time remains.
    if time.monotonic() < deadline:
        best_sol = one_set_polish(best_sol)

    return best_sol
