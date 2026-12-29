import time
import random
import heapq


def solve(instance, time_limit):
    start = time.perf_counter()
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        z = 0
        for x in s['items']:
            z |= 1 << x
        masks.append(z)
    full = (1 << n) - 1

    def build(uncovered, blocked, alpha, factors=None):
        # Lazy greedy: each candidate's cost/gain key only worsens as coverage
        # increases, so stale keys are valid lower bounds in the heap.
        used = bytearray(blocked)
        heap = []
        for i, mask in enumerate(masks):
            if not used[i]:
                gain = (mask & uncovered).bit_count()
                if gain:
                    f = factors[i] if factors is not None else 1.0
                    heap.append((costs[i] * f / (gain ** alpha), i))
        heapq.heapify(heap)
        chosen = []
        while uncovered:
            while heap:
                _, i = heapq.heappop(heap)
                if used[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    used[i] = 1
                    continue
                f = factors[i] if factors is not None else 1.0
                val = costs[i] * f / (gain ** alpha)
                if not heap or val <= heap[0][0] + 1e-12:
                    used[i] = 1
                    chosen.append(i)
                    uncovered &= ~masks[i]
                    break
                heapq.heappush(heap, (val, i))
            else:
                return None
        return chosen

    def prune(chosen):
        count = [0] * n
        for i in chosen:
            z = masks[i]
            while z:
                b = z & -z
                count[b.bit_length() - 1] += 1
                z -= b
        kept = set(chosen)
        for i in reversed(chosen):
            if all(count[x] > 1 for x in sets[i]['items']):
                kept.remove(i)
                for x in sets[i]['items']:
                    count[x] -= 1
        return list(kept)

    def cost_of(chosen):
        return sum(costs[i] for i in chosen)

    rng = random.Random(8675309)
    best = None
    best_cost = 10**30
    trial = 0
    greedy_deadline = start + max(0.05, time_limit * 0.68)
    while time.perf_counter() < greedy_deadline:
        if trial < 6:
            alpha = (1.0, 0.85, 1.15, 0.95, 1.05, 0.9)[trial]
            noise = 0.0
        else:
            alpha = rng.uniform(0.82, 1.18)
            noise = rng.uniform(0.01, 0.24)
        factors = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(m)] if noise else None
        raw = build(full, bytearray(m), alpha, factors)
        if raw:
            candidate = prune(raw)
            c = cost_of(candidate)
            if c < best_cost:
                best, best_cost = candidate, c
        trial += 1

    if best is None:
        return []
    deadline = start + min(time_limit * 0.96, time_limit + 0.75)
    current = best
    current_cost = best_cost
    iteration = 0
    while time.perf_counter() < deadline:
        source = best if rng.random() < 0.72 else current
        blocked = bytearray(m)
        for i in source:
            blocked[i] = 1
        if iteration % 3 == 0:
            k = max(2, int(len(source) * rng.uniform(0.15, 0.34)))
        else:
            k = max(1, int(len(source) * rng.uniform(0.04, 0.14)))
        removed = rng.sample(source, min(k, len(source)))
        for i in removed:
            blocked[i] = 0
        covered = 0
        for i, yes in enumerate(blocked):
            if yes:
                covered |= masks[i]
        missing = full & ~covered
        alpha = rng.uniform(0.88, 1.12)
        perturb = rng.uniform(0.0, 0.10)
        factors = [rng.uniform(1.0-perturb, 1.0+perturb) for _ in range(m)] if perturb else None
        add = build(missing, blocked, alpha, factors)
        if add is not None:
            candidate = prune([i for i, yes in enumerate(blocked) if yes] + add)
            c = cost_of(candidate)
            if c < best_cost:
                best, best_cost = candidate, c
            if c < current_cost or rng.random() < 0.08:
                current, current_cost = candidate, c
        iteration += 1
    return best
