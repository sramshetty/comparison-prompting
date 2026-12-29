import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    items = [s['items'] for s in sets]
    costs = [s['cost'] for s in sets]
    masks = []
    for xs in items:
        mask = 0
        for x in xs:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    rng = random.Random((n << 20) ^ m ^ sum(costs))
    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.20)
    build_deadline = start + min(max(0.20, (deadline - start) * 0.92), deadline - 0.05)

    def greedy(alpha=1.0, jitter=0.0, candidates=None, need=None):
        left = full if need is None else need
        pool = range(m) if candidates is None else candidates
        chosen = []
        used = set()
        while left:
            best_i = -1
            best_val = float('inf')
            for i in pool:
                if i in used:
                    continue
                gain = (masks[i] & left).bit_count()
                if not gain:
                    continue
                val = costs[i] / (gain ** alpha)
                if jitter:
                    val *= 1.0 + rng.uniform(-jitter, jitter)
                if val < best_val:
                    best_val, best_i = val, i
            if best_i < 0:
                return None
            chosen.append(best_i)
            used.add(best_i)
            left &= ~masks[best_i]
        return chosen

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            rest = 0
            for j in chosen:
                if j != i:
                    rest |= masks[j]
            if rest == full:
                chosen.remove(i)
        return chosen

    best = None
    best_cost = float('inf')
    pool = []
    configs = [(1.0, 0.0), (0.9, 0.0), (1.1, 0.0),
               (1.0, 0.08), (0.9, 0.12), (1.1, 0.12),
               (0.8, 0.08), (1.2, 0.08), (1.0, 0.20),
               (0.9, 0.20), (1.1, 0.20), (0.75, 0.14),
               (0.65, 0.22), (1.3, 0.18), (1.4, 0.25),
               (0.55, 0.25), (1.5, 0.25), (0.7, 0.30),
               (1.25, 0.30), (0.85, 0.30)]
    run = 0
    while time.monotonic() < build_deadline:
        alpha, jitter = configs[run % len(configs)]
        run += 1
        sol = greedy(alpha, jitter)
        if sol is None:
            continue
        sol = prune(sol)
        c = sum(costs[i] for i in sol)
        if c < best_cost:
            best, best_cost = sol, c
        if len(pool) < 8 or c < max(x[0] for x in pool):
            pool.append((c, sol))
            pool.sort(key=lambda x: x[0])
            pool = pool[:8]

    # Greedy restricted to the elite union can recombine useful choices.
    if len(pool) >= 2 and time.monotonic() < deadline:
        union = sorted(set(i for _, s in pool for i in s))
        for alpha in (0.8, 1.0, 1.2):
            if time.monotonic() >= deadline:
                break
            sol = greedy(alpha, 0.03, candidates=union)
            if sol is not None:
                sol = prune(sol)
                c = sum(costs[i] for i in sol)
                if c < best_cost:
                    best, best_cost = sol, c

    # Remove one expensive set and cover its unique elements with alternatives.
    if best is not None and time.monotonic() < deadline:
        changed = True
        attempts = 0
        while changed and attempts < 2 and time.monotonic() < deadline:
            changed = False
            attempts += 1
            for i in sorted(best, key=lambda j: costs[j], reverse=True)[:35]:
                if time.monotonic() >= deadline:
                    break
                others = [j for j in best if j != i]
                other_cover = 0
                for j in others:
                    other_cover |= masks[j]
                deficit = masks[i] & ~other_cover
                if not deficit:
                    best = others
                    best_cost -= costs[i]
                    changed = True
                    break
                replacement = None
                replacement_cost = costs[i]
                for alpha in (1.0, 0.82):
                    add = greedy(alpha, 0.02, need=deficit)
                    if add is not None:
                        ac = sum(costs[j] for j in add)
                        if ac < replacement_cost:
                            replacement, replacement_cost = add, ac
                if replacement is not None:
                    best = list(dict.fromkeys(others + replacement))
                    best_cost += replacement_cost - costs[i]
                    changed = True
                    break

    # Add one set, then remove all selected sets made redundant by it.
    rounds = 0
    while best is not None and rounds < 4 and time.monotonic() < deadline:
        rounds += 1
        k = len(best)
        prefix = [0] * (k + 1)
        suffix = [0] * (k + 1)
        for p, i in enumerate(best):
            prefix[p + 1] = prefix[p] | masks[i]
        for p in range(k - 1, -1, -1):
            suffix[p] = suffix[p + 1] | masks[best[p]]
        best_move = None
        move_cost = best_cost
        selected = set(best)
        for j in range(m):
            if time.monotonic() >= deadline:
                break
            if j in selected or not masks[j]:
                continue
            removed = []
            removed_cost = 0
            mj = masks[j]
            for p, i in enumerate(best):
                if masks[i] & ~(prefix[p] | suffix[p + 1] | mj) == 0:
                    removed.append(i)
                    removed_cost += costs[i]
            if removed_cost <= costs[j]:
                continue
            removed_set = set(removed)
            covered = mj
            for i in best:
                if i not in removed_set:
                    covered |= masks[i]
            if covered != full:
                # Multiple sets can be mutually redundant. Fall back to one safe deletion.
                i = max(removed, key=lambda x: costs[x])
                removed_set = {i}
                removed_cost = costs[i]
            value = best_cost + costs[j] - removed_cost
            if value < move_cost:
                best_move = [i for i in best if i not in removed_set] + [j]
                move_cost = value
        if best_move is None:
            break
        best, best_cost = best_move, move_cost

    if best is None:
        return list(range(m))
    return prune(best)
