import random
import time


def solve(instance, time_limit):
    universe = instance['universe']
    sets = instance['sets']
    n = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for row in items:
        m = 0
        for x in row:
            m |= 1 << x
        masks.append(m)
    full = (1 << universe) - 1
    rng = random.Random(97117 + universe * 29 + n)
    start = time.monotonic()

    def greedy(eps, power):
        factors = [1.0 + rng.uniform(-eps, eps) for _ in range(n)] if eps else None
        uncovered = full
        used = bytearray(n)
        sol = []
        while uncovered:
            bi, bv = -1, float('inf')
            for i, m in enumerate(masks):
                if used[i]:
                    continue
                gain = (m & uncovered).bit_count()
                if gain:
                    v = costs[i] * (factors[i] if factors else 1.0) / (gain ** power)
                    if v < bv:
                        bv, bi = v, i
            if bi < 0:
                return None
            used[bi] = 1
            sol.append(bi)
            uncovered &= ~masks[bi]
        return sol

    # Keep several high-quality starting covers from different greedy prices.
    roots = []
    seen = set()

    def remember(sol):
        if not sol:
            return
        key = frozenset(sol)
        if key in seen:
            return
        seen.add(key)
        val = sum(costs[i] for i in sol)
        roots.append((val, sol))
        roots.sort(key=lambda z: z[0])
        del roots[8:]

    configs = [
        (0.0, 1.0), (0.0, 1.08), (0.0, 1.15),
        (0.025, 1.1), (0.05, 1.1), (0.08, 1.1),
        (0.12, 1.1), (0.04, 1.18), (0.08, 1.2),
        (0.14, 1.18), (0.05, 1.25), (0.10, 1.28),
    ]
    for eps, power in configs:
        remember(greedy(eps, power))
    remember(greedy(0.02, 1.06))
    if not roots:
        return list(range(n))

    def optimize(initial, deadline):
        sol = list(initial)
        chosen = bytearray(n)
        for i in sol:
            chosen[i] = 1

        def coverage_counts():
            counts = [0] * universe
            for i in sol:
                for x in items[i]:
                    counts[x] += 1
            return counts

        # Deterministic single-set deletion and replacement passes.
        for _ in range(2):
            if time.monotonic() >= deadline:
                break
            counts = coverage_counts()
            changed = False
            for rem in sorted(sol, key=lambda i: costs[i], reverse=True):
                if not chosen[rem]:
                    continue
                need = 0
                for x in items[rem]:
                    if counts[x] == 1:
                        need |= 1 << x
                if not need:
                    sol.remove(rem)
                    chosen[rem] = 0
                    changed = True
                    break

                tmp = need
                blocked = chosen[:]
                adds = []
                while tmp:
                    bi, bv = -1, float('inf')
                    for j, mask in enumerate(masks):
                        if blocked[j]:
                            continue
                        gain = (mask & tmp).bit_count()
                        if gain:
                            value = costs[j] / (gain ** 1.1)
                            if value < bv:
                                bi, bv = j, value
                    if bi < 0:
                        break
                    adds.append(bi)
                    blocked[bi] = 1
                    tmp &= ~masks[bi]
                if not tmp and sum(costs[j] for j in adds) < costs[rem]:
                    sol.remove(rem)
                    chosen[rem] = 0
                    for j in adds:
                        sol.append(j)
                        chosen[j] = 1
                    changed = True
                    break
            if not changed:
                break

        # Destroy-and-repair neighborhoods: remove a group of current sets,
        # then greedily cover the newly exposed elements with replacement sets.
        counts = coverage_counts()
        attempts = 0
        while attempts < 400 and time.monotonic() < deadline and sol:
            attempts += 1
            ordered = sorted(sol, key=lambda i: costs[i], reverse=True)
            q = 10 + rng.randrange(25)
            if rng.random() < 0.7:
                pivot = ordered[rng.randrange(max(1, len(ordered) // 3))]
            else:
                pivot = rng.choice(sol)
            group = [pivot]
            pool = [i for i in sol if i != pivot]
            q = min(q, len(sol))
            if q > 1:
                group.extend(rng.sample(pool, q - 1))

            removed_count = {}
            removed_cost = 0
            for i in group:
                removed_cost += costs[i]
                for x in items[i]:
                    removed_count[x] = removed_count.get(x, 0) + 1
            need = 0
            for x, k in removed_count.items():
                if counts[x] == k:
                    need |= 1 << x

            blocked = chosen[:]
            for i in group:
                blocked[i] = 0
            tmp = need
            adds = []
            power = (1.0, 1.12, 1.22)[attempts % 3]
            while tmp:
                bi, bv = -1, float('inf')
                for j, mask in enumerate(masks):
                    if blocked[j]:
                        continue
                    gain = (mask & tmp).bit_count()
                    if gain:
                        value = costs[j] / (gain ** power)
                        if value < bv:
                            bi, bv = j, value
                if bi < 0:
                    break
                adds.append(bi)
                blocked[bi] = 1
                tmp &= ~masks[bi]

            if not tmp and sum(costs[j] for j in adds) < removed_cost:
                for i in group:
                    chosen[i] = 0
                    sol.remove(i)
                    for x in items[i]:
                        counts[x] -= 1
                for j in adds:
                    if not chosen[j]:
                        chosen[j] = 1
                        sol.append(j)
                        for x in items[j]:
                            counts[x] += 1
        return sol

    best = None
    best_cost = float('inf')
    budget = min(time_limit * 0.90, max(0.15, time_limit - 0.25))
    selected_roots = roots[:min(2, len(roots))]
    for k, (_, initial) in enumerate(selected_roots):
        now = time.monotonic()
        remaining = start + budget - now
        if remaining <= 0.08:
            break
        deadline = now + remaining / (len(selected_roots) - k)
        candidate = optimize(initial, deadline)
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate, value
    return best if best is not None else roots[0][1]
