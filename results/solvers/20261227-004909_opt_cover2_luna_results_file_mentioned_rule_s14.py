import random
import time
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
        for e in s['items']:
            x |= 1 << e
        masks.append(x)

    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.20)

    def prune(chosen):
        cover = 0
        for j in chosen:
            cover |= masks[j]
        keep = set(chosen)
        for j in sorted(chosen, key=lambda k: costs[k], reverse=True):
            other = cover & ~masks[j]
            if other == cover:
                keep.remove(j)
                cover = other
        return list(keep)

    rng = random.Random(731923)

    def greedy(uncovered, forbidden, alpha=0.0):
        out = []
        used = bytearray(m)
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for j, mask in enumerate(masks):
                if forbidden[j] or used[j]:
                    continue
                gain = (mask & uncovered).bit_count()
                if not gain:
                    continue
                ratio = costs[j] / gain
                if ratio < best_ratio:
                    best_ratio = ratio
                    candidates = [j]
                elif alpha and ratio <= best_ratio * (1.0 + alpha):
                    candidates.append(j)
            if not candidates:
                return None
            j = candidates[0] if not alpha else rng.choice(candidates)
            used[j] = 1
            out.append(j)
            uncovered &= ~masks[j]
        return out

    best = None
    best_cost = float('inf')
    trial = 0
    init_end = min(deadline - .12, start + max(.05, (deadline - start) * .24))
    while time.monotonic() < init_end:
        trial += 1
        alpha = 0.0 if trial == 1 else 0.04 + 0.32 * rng.random()
        initial = greedy(full, bytearray(m), alpha)
        if initial is None:
            return []
        initial = prune(initial)
        value = sum(costs[j] for j in initial)
        if value < best_cost:
            best, best_cost = initial, value

    if best is None:
        best = prune(greedy(full, bytearray(m), 0.0))
        best_cost = sum(costs[j] for j in best)
    current = list(best)
    current_cost = best_cost
    incumbent = list(best)
    incumbent_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 180 == 0:
            current = list(incumbent)
            current_cost = incumbent_cost

        coverage = [0] * n
        for j in current:
            x = masks[j]
            while x:
                b = x & -x
                coverage[b.bit_length() - 1] += 1
                x -= b
        private = {}
        for j in current:
            cnt = 0
            x = masks[j]
            while x:
                b = x & -x
                if coverage[b.bit_length() - 1] == 1:
                    cnt += 1
                x -= b
            private[j] = cnt

        r = rng.random()
        k = 1 if r < .10 else 2 if r < .23 else 3 if r < .38 else 5 if r < .56 else 8 if r < .72 else 12 if r < .84 else 20 if r < .93 else 32
        k = min(k, len(current))
        if not k:
            break
        pool = list(current)
        removed = []
        for step in range(k):
            if step == 0 or rng.random() < .25:
                ws = [(max(1.0, costs[j] / (private[j] + 1.0))) ** 1.4 for j in pool]
            else:
                prev = removed[-1]
                ws = []
                for j in pool:
                    overlap = (masks[prev] & masks[j]).bit_count()
                    scale = 1.0 + 3.0 * overlap / max(1, min(len(sets[j]['items']), len(sets[prev]['items'])))
                    ws.append((max(1.0, costs[j] / (private[j] + 1.0))) ** .7 * scale)
            j = rng.choices(pool, weights=ws, k=1)[0]
            removed.append(j)
            pool.remove(j)
        removed_set = set(removed)
        retained = bytearray(m)
        cover = 0
        for j in current:
            if j not in removed_set:
                retained[j] = 1
                cover |= masks[j]
        missing = full & ~cover
        alpha = 0.0 if rng.random() < .55 else 0.08 + .24 * rng.random()
        replacement = greedy(missing, retained, alpha)
        if replacement is None:
            continue
        candidate = prune([j for j in current if retained[j]] + replacement)
        value = sum(costs[j] for j in candidate)
        if value < incumbent_cost:
            incumbent, incumbent_cost = candidate, value
        elapsed = time.monotonic() - start
        temp = max(1.0, 12.0 * (1.0 - elapsed / max(.1, time_limit)))
        if value <= current_cost or rng.random() < (0.12 * math.exp((current_cost - value) / temp)):
            current, current_cost = candidate, value
    return incumbent
