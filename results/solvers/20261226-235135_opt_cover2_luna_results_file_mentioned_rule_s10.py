import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        x = 0
        for v in s['items']:
            x |= 1 << v
        masks.append(x)
    max_size = max((len(s['items']) for s in sets), default=1)

    start = time.monotonic()
    deadline = start + float(time_limit) + 0.62
    greedy_deadline = start + float(time_limit) * 0.38
    rng = random.Random((n << 16) ^ m ^ sum(costs))
    best = None
    best_cost = float('inf')
    run = 0
    while time.monotonic() < greedy_deadline:
        noise = (0.0, 0.05, 0.10, 0.20, 0.30)[run % 5]
        power = (0.90, 1.00, 1.10, 1.00, 1.00)[run % 5]
        gain_scale = [0.0] + [g ** power for g in range(1, max_size + 1)]
        adjusted = [c * (1.0 + rng.uniform(-noise, noise)) for c in costs]
        uncovered = full
        chosen = []
        while uncovered:
            bi = -1
            bv = float('inf')
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = adjusted[i] / gain_scale[gain]
                    if ratio < bv:
                        bv, bi = ratio, i
            if bi < 0:
                break
            chosen.append(bi)
            uncovered &= ~masks[bi]
        if not uncovered:
            value = sum(costs[i] for i in chosen)
            if value < best_cost:
                best, best_cost = chosen, value
        run += 1

    if best is None:
        return list(range(m))

    def prune(sol):
        counts = [0] * n
        for i in sol:
            for v in sets[i]['items']:
                counts[v] += 1
        keep = []
        for i in sorted(sol, key=lambda q: costs[q], reverse=True):
            if all(counts[v] > 1 for v in sets[i]['items']):
                for v in sets[i]['items']:
                    counts[v] -= 1
            else:
                keep.append(i)
        return keep

    best = prune(best)
    best_cost = sum(costs[i] for i in best)
    current = list(best)
    current_cost = best_cost
    iteration = 0
    last_best = 0
    temp = 10.0
    sizes = (1, 2, 2, 3, 3, 4, 5, 6, 8, 10, 14, 20, 30)

    def repair(missing, forbidden, adjusted, scale):
        added = []
        value = 0
        while missing:
            bi = -1
            bv = float('inf')
            for j, mask in enumerate(masks):
                if forbidden[j]:
                    continue
                gain = (mask & missing).bit_count()
                if gain:
                    r = adjusted[j] / scale[gain]
                    if r < bv:
                        bv, bi = r, j
            if bi < 0:
                return None, float('inf')
            added.append(bi)
            forbidden[bi] = 1
            value += costs[bi]
            missing &= ~masks[bi]
        return added, value

    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 180 == 0:
            temp = max(4.0, temp * 0.78)
        if iteration - last_best > 220:
            current = list(best)
            current_cost = best_cost
            last_best = iteration
            temp = min(16.0, temp * 1.15)

        cover_count = [0] * n
        for i in current:
            for v in sets[i]['items']:
                cover_count[v] += 1
        metrics = []
        for i in current:
            unique = sum(1 for v in sets[i]['items'] if cover_count[v] == 1)
            metrics.append((i, costs[i] / max(1, unique)))
        largest = max(x[1] for x in metrics)
        weighted = []
        for i, score in metrics:
            w = 0.12 + (score / largest) ** 3
            weighted.append((rng.random() ** (1.0 / w), i))
        weighted.sort(reverse=True)
        k = min(len(current), rng.choice(sizes))
        removed = [i for _, i in weighted[:k]]
        removed_set = set(removed)
        remaining = [i for i in current if i not in removed_set]
        forbidden = bytearray(m)
        covered = 0
        for i in remaining:
            forbidden[i] = 1
            covered |= masks[i]
        missing = full & ~covered
        if missing:
            noise = 0.10 if iteration % 4 else 0.20
            adjusted = [c * (1.0 + rng.uniform(-noise, noise)) for c in costs]
            power = (0.90, 1.00, 1.10, 1.00)[iteration % 4]
            scale = [0.0] + [g ** power for g in range(1, max_size + 1)]
            adds, _ = repair(missing, forbidden, adjusted, scale)
            if adds is None:
                continue
            candidate = remaining + adds
        else:
            candidate = remaining

        candidate = prune(candidate)
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = list(candidate), value
            last_best = iteration
        delta = value - current_cost
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            current = candidate
            current_cost = value

    return best
