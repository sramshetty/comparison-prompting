import random
import time


def solve(instance, time_limit):
    sets = instance["sets"]
    n = instance["universe"]
    m = len(sets)
    costs = [s["cost"] for s in sets]
    items = [s["items"] for s in sets]
    masks = [sum(1 << x for x in xs) for xs in items]

    incident = [[] for _ in range(n)]
    for i, xs in enumerate(items):
        for x in xs:
            incident[x].append(i)
    min_cost = [min(costs[i] for i in incident[x]) if incident[x] else 1.0
                for x in range(n)]
    profiles = [
        [v ** 0.5 for v in min_cost],
        list(min_cost),
        [1.0] * n,
        [v ** 1.5 for v in min_cost],
    ]
    factors = [1.01, 1.05, 1.10, 1.01]

    start = time.monotonic()
    budget = max(0.1, min(3.72, float(time_limit) * 0.93))
    end_time = start + budget
    search_end = end_time - min(0.30, budget * 0.08)

    def greedy(weights, factor, rng):
        gain = [sum(weights[x] for x in xs) for xs in items]
        active = [True] * m
        uncovered = [True] * n
        remaining = n
        chosen = []
        while remaining:
            best_ratio = float("inf")
            options = []
            for i, g in enumerate(gain):
                if active[i] and g > 1e-10:
                    ratio = costs[i] / g
                    if ratio < best_ratio:
                        best_ratio = ratio
                        options = [i]
                    elif ratio <= best_ratio * factor:
                        options.append(i)
            if not options:
                break
            i = rng.choice(options)
            chosen.append(i)
            active[i] = False
            for x in items[i]:
                if uncovered[x]:
                    uncovered[x] = False
                    remaining -= 1
                    w = weights[x]
                    for j in incident[x]:
                        if active[j]:
                            gain[j] = max(0.0, gain[j] - w)
        return chosen

    def improve(chosen, seconds):
        chosen = list(dict.fromkeys(chosen))
        stop = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < stop:
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            moved = False
            order = sorted(chosen, key=lambda i: -costs[i])
            for i in order:
                xs = items[i]
                if all(counts[x] > 1 for x in xs):
                    chosen.remove(i)
                    moved = True
                    break
                private = 0
                for x in xs:
                    if counts[x] == 1:
                        private |= 1 << x
                if not private:
                    continue
                missing = private
                additions = []
                while missing:
                    best = -1
                    best_ratio = float("inf")
                    for j, mask in enumerate(masks):
                        if j == i:
                            continue
                        gain = (mask & missing).bit_count()
                        if gain:
                            ratio = costs[j] / gain
                            if ratio < best_ratio:
                                best_ratio = ratio
                                best = j
                    if best < 0:
                        break
                    additions.append(best)
                    missing &= ~masks[best]
                if not missing:
                    add_set = set(additions)
                    new_cost = sum(costs[j] for j in add_set if j not in chosen)
                    if new_cost < costs[i]:
                        chosen.remove(i)
                        chosen.extend(j for j in add_set if j not in chosen)
                        moved = True
                        break
            if not moved:
                break
        return chosen

    best_solution = None
    best_cost = float("inf")
    run = 0
    while time.monotonic() < search_end and run < 100:
        profile = run % len(profiles)
        rng = random.Random(run)
        candidate = greedy(profiles[profile], factors[profile], rng)
        remaining = search_end - time.monotonic()
        if remaining > 0.01:
            candidate = improve(candidate, min(0.008, remaining))
        candidate_cost = sum(costs[i] for i in set(candidate))
        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_solution = candidate
        run += 1

    if best_solution is None:
        best_solution = greedy(profiles[0], factors[0], random.Random(0))
    remaining = max(0.0, end_time - time.monotonic())
    if remaining > 0.02:
        best_solution = improve(best_solution, remaining - 0.01)
    return list(dict.fromkeys(best_solution))
