import random
import time
import heapq


def solve(instance, time_limit):
    start = time.monotonic()
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    masks, costs, sizes, item_lists = [], [], [], []
    for s in sets:
        b = 0
        for x in s['items']:
            b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
        sizes.append(b.bit_count())
        item_lists.append(s['items'])
    full = (1 << n) - 1
    rng = random.Random(981723)
    best = None
    best_cost = float('inf')
    pool = []
    deadline = start + max(0.15, time_limit + 0.68)

    def complete(chosen, cov, alpha=1.0, pert=None):
        used = bytearray(m)
        total = 0
        for i in chosen:
            if not used[i]:
                used[i] = 1
                total += costs[i]
        uncovered = full & ~cov
        if not uncovered:
            return [i for i in range(m) if used[i]], total
        if pert is None:
            pert = [1.0] * m
        vals = [costs[i] * pert[i] for i in range(m)]
        heap = [(vals[i] / (sizes[i] ** alpha), i) for i in range(m) if not used[i] and sizes[i]]
        heapq.heapify(heap)
        while uncovered:
            winner = -1
            while heap:
                _, i = heapq.heappop(heap)
                if used[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                score = vals[i] / (gain ** alpha)
                if heap and score > heap[0][0]:
                    heapq.heappush(heap, (score, i))
                    continue
                winner = i
                break
            if winner < 0:
                return None, float('inf')
            used[winner] = 1
            total += costs[winner]
            uncovered &= ~masks[winner]
        return [i for i in range(m) if used[i]], total

    def prune(sol):
        counts = [0] * n
        for i in sol:
            for x in item_lists[i]:
                counts[x] += 1
        keep = set(sol)
        total = sum(costs[i] for i in sol)
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if i in keep and all(counts[x] > 1 for x in item_lists[i]):
                keep.remove(i)
                total -= costs[i]
                for x in item_lists[i]:
                    counts[x] -= 1
        return list(keep), total

    def noise(scale):
        return [rng.uniform(1.0-scale, 1.0+scale) for _ in range(m)]

    def add_elite(sol, val):
        nonlocal best, best_cost, pool
        if val < best_cost:
            best, best_cost = list(sol), val
        key = frozenset(sol)
        if any(k == key for _, _, k in pool):
            return
        if pool and val > best_cost + 240:
            return
        newset = set(sol)
        for _, old, _ in pool:
            if len(set(old) ^ newset) < 5:
                return
        pool.append((val, list(sol), key))
        pool.sort(key=lambda x: x[0])
        pool = pool[:10]

    attempt = 0
    fresh = 0
    while time.monotonic() < deadline:
        full_run = best is None or attempt % 5 == 0
        if full_run:
            alphas = (1.1, 1.2, 1.1, 1.4, 1.2, 1.6, 1.0)
            alpha = alphas[fresh % len(alphas)]
            scale = (0.0, .04, .08, .14, .22, .32)[(fresh // 5) % 6]
            pert = noise(scale) if scale else None
            sol, val = complete([], 0, alpha, pert)
            fresh += 1
        else:
            weights = [1.0 / (1.0 + (c - best_cost) / 80.0) for c, _, _ in pool]
            base = rng.choices([v for _, v, _ in pool], weights=weights)[0]
            k = rng.choices((1, 2, 3, 5, 8, 12, 18, 25, 35), weights=(6, 12, 16, 18, 16, 12, 8, 7, 5))[0]
            k = min(k, max(1, len(base)-1))
            weights = [max(1, costs[i]) ** .6 for i in base]
            drop = set()
            while len(drop) < k:
                totalw = sum(weights[j] for j in range(len(base)) if base[j] not in drop)
                r = rng.random() * totalw
                for j, w in enumerate(weights):
                    if base[j] in drop:
                        continue
                    r -= w
                    if r <= 0:
                        drop.add(base[j])
                        break
            survivors = [i for i in base if i not in drop]
            cov = 0
            for i in survivors:
                cov |= masks[i]
            alpha = rng.choice((1.0, 1.1, 1.2, 1.3, 1.4))
            pert = noise(.10) if attempt % 3 == 1 else None
            sol, val = complete(survivors, cov, alpha, pert)
        if sol is not None:
            sol, val = prune(sol)
            add_elite(sol, val)
        attempt += 1
    return best if best is not None else list(range(m))
