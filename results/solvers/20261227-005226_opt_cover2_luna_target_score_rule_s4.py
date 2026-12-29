import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    degree = [0] * n
    for s in sets:
        mask = 0
        for x in s['items']:
            mask |= 1 << x
            degree[x] += 1
        masks.append(mask)
    full = (1 << n) - 1
    avg_degree = sum(degree) / max(1, n)
    raremask = 0
    for x, d in enumerate(degree):
        if d <= avg_degree * 0.72:
            raremask |= 1 << x

    start = time.perf_counter()
    deadline = start + max(0.1, float(time_limit) - 0.16)
    rng = random.Random(739109)

    def gain_value(mask, uncovered, boost):
        overlap = mask & uncovered
        gain = overlap.bit_count()
        if boost:
            gain += boost * (overlap & raremask).bit_count()
        return gain

    def greedy(alpha=1.0, noise=0.0, boost=0.0):
        uncovered = full
        chosen = []
        chosen_flag = bytearray(m)
        while uncovered:
            best = -1
            best_value = float('inf')
            for j, mask in enumerate(masks):
                if chosen_flag[j]:
                    continue
                gain = gain_value(mask, uncovered, boost)
                if gain:
                    value = costs[j] / (gain ** alpha)
                    if noise:
                        value *= rng.uniform(1.0 - noise, 1.0 + noise)
                    if value < best_value:
                        best_value, best = value, j
            if best < 0:
                break
            chosen.append(best)
            chosen_flag[best] = 1
            uncovered &= ~masks[best]
        return chosen

    def prune(chosen):
        counts = [0] * n
        for j in chosen:
            bits = masks[j]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits -= bit
        active = set(chosen)
        # Removing expensive sets first tends to expose more redundancies.
        for j in sorted(chosen, key=lambda i: (-costs[i], i)):
            if j in active and all(counts[x] > 1 for x in sets[j]['items']):
                active.remove(j)
                for x in sets[j]['items']:
                    counts[x] -= 1
        return active

    def total_cost(solution):
        return sum(costs[j] for j in solution)

    # Several greedy variants supply different starting basins.
    best = None
    best_cost = 10**30
    trial = 0
    while trial < 24 and time.perf_counter() < min(deadline, start + 0.95):
        if trial == 0:
            alpha, noise, boost = 1.0, 0.0, 0.0
        else:
            alpha = (0.82, 0.9, 0.96, 1.0, 1.04, 1.1, 1.18)[(trial - 1) % 7]
            noise = (0.04, 0.1, 0.18, 0.28)[((trial - 1) // 7) % 4]
            boost = (0.0, 0.5, 1.25, 2.5)[(trial - 1) % 4]
        solution = prune(greedy(alpha, noise, boost))
        solution_cost = total_cost(solution)
        if solution_cost < best_cost:
            best, best_cost = solution, solution_cost
        trial += 1

    if best is None:
        best = prune(greedy())
        best_cost = total_cost(best)

    # Destroy-and-repair local search. Removing costly sets that contribute few
    # unique elements tends to expose especially promising replacement moves.
    current = set(best)
    current_cost = best_cost
    last_reset = time.perf_counter()
    while time.perf_counter() < deadline:
        if time.perf_counter() - last_reset > 0.45:
            if rng.random() < 0.75:
                current = set(best)
                current_cost = best_cost
            last_reset = time.perf_counter()

        ordered = sorted(current)
        if not ordered:
            break
        r = rng.random()
        if r < 0.48:
            k = 1
        elif r < 0.78:
            k = 2
        elif r < 0.93:
            k = rng.randint(3, 5)
        else:
            k = rng.randint(min(6, len(ordered)), min(14, len(ordered)))
        k = min(k, len(ordered))

        if rng.random() < 0.65:
            counts = [0] * n
            for j in ordered:
                for x in sets[j]['items']:
                    counts[x] += 1
            ranked = sorted(
                ordered,
                key=lambda j: costs[j] / (1 + sum(counts[x] == 1 for x in sets[j]['items'])),
                reverse=True,
            )
            pool = ranked[:max(k, len(ranked) // 16)]
            removed = set(rng.sample(pool, k))
        else:
            removed = set(rng.sample(ordered, k))

        remain = current - removed
        covered = 0
        for j in remain:
            covered |= masks[j]
        holes = full & ~covered
        added = []
        forbidden = remain | removed
        alpha = rng.choice((0.9, 1.0, 1.08))
        noise = rng.choice((0.0, 0.08, 0.18, 0.30))
        boost = rng.choice((0.0, 0.5, 1.25, 2.5))
        failed = False
        while holes:
            pick = -1
            pick_value = float('inf')
            for j, mask in enumerate(masks):
                if j in forbidden:
                    continue
                gain = gain_value(mask, holes, boost)
                if gain:
                    value = costs[j] / (gain ** alpha)
                    if noise:
                        value *= rng.uniform(1.0 - noise, 1.0 + noise)
                    if value < pick_value:
                        pick, pick_value = j, value
            if pick < 0:
                failed = True
                break
            added.append(pick)
            forbidden.add(pick)
            holes &= ~masks[pick]
        if failed:
            continue

        candidate = prune(remain | set(added))
        candidate_cost = total_cost(candidate)
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost

        delta = candidate_cost - current_cost
        elapsed = time.perf_counter() - start
        temperature = 16.0 * max(0.08, 1.0 - elapsed / max(0.2, float(time_limit)))
        if delta <= 0 or rng.random() < math.exp(-delta / max(0.5, temperature)):
            current, current_cost = candidate, candidate_cost

    return sorted(best)
