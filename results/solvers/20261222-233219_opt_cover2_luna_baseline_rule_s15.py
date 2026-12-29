import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    by_item = [[] for _ in range(n)]
    for j, it in enumerate(items):
        b = 0
        for x in it:
            b |= 1 << x
            if 0 <= x < n:
                by_item[x].append(j)
        masks.append(b)
    full = (1 << n) - 1
    rng = random.Random(99173 + n * 7 + m)
    end_time = time.monotonic() + max(0.04, time_limit - 0.14)
    deadline = end_time - min(0.55, max(0.2, time_limit * 0.14))

    # Element prices reflect how difficult it is to cover an element: elements
    # whose only alternatives are expensive should receive extra attention.
    min_cost = [float('inf')] * n
    inv_cost_sum = [0.0] * n
    freq = [0] * n
    for j, it in enumerate(items):
        for x in it:
            if 0 <= x < n:
                freq[x] += 1
                if costs[j] < min_cost[x]:
                    min_cost[x] = costs[j]
                inv_cost_sum[x] += 1.0 / max(1, costs[j])
    for x in range(n):
        if min_cost[x] == float('inf'):
            min_cost[x] = 1.0

    best = None
    best_cost = float('inf')
    trials = 0

    def prune(sol):
        # Remove any redundant choices in a single reverse pass.
        cnt = [0] * n
        for j in sol:
            for x in items[j]:
                cnt[x] += 1
        ans = list(sol)
        for j in sol[::-1]:
            if all(cnt[x] > 1 for x in items[j]):
                ans.remove(j)
                for x in items[j]:
                    cnt[x] -= 1
        return ans

    def greedy(weight, temp, trial_costs=None):
        if trial_costs is None:
            trial_costs = costs
        gains = [sum(weight[x] for x in it if 0 <= x < n) for it in items]
        uncovered = bytearray(b'\x01') * n
        left = n
        used = bytearray(m)
        chosen = []
        while left:
            best_ratio = float('inf')
            for j in range(m):
                g = gains[j]
                if not used[j] and g > 1e-10:
                    r = trial_costs[j] / g
                    if r < best_ratio:
                        best_ratio = r
            if best_ratio == float('inf'):
                return list(range(m))
            cutoff = best_ratio * (1.0 + temp)
            pool = []
            for j in range(m):
                g = gains[j]
                if not used[j] and g > 1e-10 and trial_costs[j] / g <= cutoff:
                    pool.append(j)
            j = pool[rng.randrange(len(pool))] if len(pool) > 1 else pool[0]
            used[j] = 1
            chosen.append(j)
            for x in items[j]:
                if 0 <= x < n and uncovered[x]:
                    uncovered[x] = 0
                    left -= 1
                    wx = weight[x]
                    for k in by_item[x]:
                        gains[k] -= wx
        return chosen

    def improve(sol):
        # Repeatedly replace a selected set by a cheaper bundle which covers
        # the elements that would otherwise become uncovered.
        chosen = list(sol)
        chosen_set = set(chosen)
        cnt = [0] * n
        for j in chosen:
            for x in items[j]:
                cnt[x] += 1
        # Redundancy pruning.
        for j in chosen[:]:
            if all(cnt[x] > 1 for x in items[j]):
                chosen.remove(j)
                chosen_set.remove(j)
                for x in items[j]:
                    cnt[x] -= 1
        for _ in range(2):
            did = False
            for old in chosen[:]:
                target_items = [x for x in items[old] if cnt[x] == 1]
                if not target_items:
                    continue
                missing = 0
                for x in target_items:
                    missing |= 1 << x
                repl = []
                repl_cost = 0
                while missing:
                    minr = float('inf')
                    bj = -1
                    for j, b in enumerate(masks):
                        if j == old or j in chosen_set:
                            continue
                        g = (b & missing).bit_count()
                        if g:
                            r = costs[j] / g
                            if r < minr:
                                minr, bj = r, j
                    if bj < 0:
                        break
                    repl.append(bj)
                    repl_cost += costs[bj]
                    missing &= ~masks[bj]
                if not missing and repl_cost < costs[old]:
                    chosen.remove(old)
                    chosen_set.remove(old)
                    for x in items[old]:
                        cnt[x] -= 1
                    for j in repl:
                        chosen.append(j)
                        chosen_set.add(j)
                        for x in items[j]:
                            cnt[x] += 1
                    did = True
                    break
            if not did:
                break
        # Add-one/remove-many exchanges: one new set may make several old sets
        # redundant at once, a neighborhood not captured by single deletions.
        while True:
            private = {}
            for j in chosen:
                b = 0
                for x in items[j]:
                    if cnt[x] == 1:
                        b |= 1 << x
                if b:
                    private[j] = b
            best_add = -1
            best_remove = []
            best_gain = 0
            for j, b in enumerate(masks):
                if j in chosen_set:
                    continue
                removed = []
                saved = 0
                for old, priv in private.items():
                    if priv & ~b == 0:
                        removed.append(old)
                        saved += costs[old]
                if removed:
                    removed_counts = {}
                    for old in removed:
                        for x in items[old]:
                            removed_counts[x] = removed_counts.get(x, 0) + 1
                    safe = True
                    for x, num in removed_counts.items():
                        if cnt[x] + ((b >> x) & 1) - num < 1:
                            safe = False
                            break
                    gain = saved - costs[j] if safe else 0
                else:
                    gain = 0
                if gain > best_gain:
                    best_gain, best_add, best_remove = gain, j, removed
            if best_add < 0:
                break
            chosen.append(best_add)
            chosen_set.add(best_add)
            for x in items[best_add]:
                cnt[x] += 1
            for old in best_remove:
                chosen.remove(old)
                chosen_set.remove(old)
                for x in items[old]:
                    cnt[x] -= 1
        return chosen

    # Explore several natural element-price systems and randomized greedy ties.
    while time.monotonic() < deadline:
        t = trials
        trials += 1
        mode = t % 8
        if mode in (0, 1):
            p = 0.9 if mode == 0 else 1.5
            weight = [max(1.0, min_cost[x]) ** p for x in range(n)]
        elif mode in (2, 3):
            p = 1.0 if mode == 2 else 1.45
            weight = [(1.0 / max(1e-12, inv_cost_sum[x])) ** p for x in range(n)]
        elif mode == 4:
            weight = [max(1, freq[x]) ** -1.5 for x in range(n)]
        elif mode == 5:
            weight = [max(1, min_cost[x]) ** 0.55 / max(1, freq[x]) ** 0.35 for x in range(n)]
        elif mode == 6:
            weight = [1.0] * n
        else:
            weight = [max(1.0, min_cost[x]) ** 1.25 for x in range(n)]
        # Normalize weights to keep arithmetic in a comfortable range.
        mean = sum(weight) / n
        weight = [w / mean for w in weight]
        temp = (0.0, 0.025, 0.055, 0.10)[(t // 2) % 4]
        if t % 3 == 1:
            sigma = 0.008 if (t // 3) % 2 == 0 else 0.018
            trial_costs = [c * math.exp(rng.gauss(0.0, sigma)) for c in costs]
        else:
            trial_costs = costs
        sol = prune(greedy(weight, temp, trial_costs))
        val = sum(costs[j] for j in sol)
        if val < best_cost:
            best, best_cost = sol, val
    if best is None:
        weight = [1.0] * n
        best = prune(greedy(weight, 0.0))
    best = improve(best)
    best_cost = sum(costs[j] for j in best)

    # Ruin-and-recreate around the incumbent: remove a few choices, then
    # greedily repair. This explores combinations which a single-set exchange
    # cannot reach.
    current = list(best)
    current_cost = best_cost
    iter_no = 0
    while time.monotonic() < end_time:
        iter_no += 1
        counts = [0] * n
        for j in current:
            for x in items[j]:
                counts[x] += 1
        # Prefer removing sets with a large cost relative to their private gain.
        q = rng.choice((1, 2, 2, 3, 3, 4, 5))
        pool_remove = []
        weights_remove = []
        for j in current:
            unique = sum(1 for x in items[j] if counts[x] == 1)
            pool_remove.append(j)
            weights_remove.append(1.0 + costs[j] / (unique + 1.0))
        removed = set()
        for _ in range(min(q, len(pool_remove))):
            totalw = sum(weights_remove)
            r = rng.random() * totalw
            acc = 0.0
            pos = len(pool_remove) - 1
            for z, w in enumerate(weights_remove):
                acc += w
                if acc >= r:
                    pos = z
                    break
            removed.add(pool_remove.pop(pos))
            weights_remove.pop(pos)
        kept = set(current) - removed
        covered = 0
        for j in kept:
            covered |= masks[j]
        missing = full & ~covered
        cand = list(kept)
        blocked = set(kept) | removed
        while missing:
            minr = float('inf')
            for j, b in enumerate(masks):
                if j in blocked:
                    continue
                gain = (b & missing).bit_count()
                if gain:
                    r = costs[j] / gain
                    if r < minr:
                        minr = r
            if minr == float('inf'):
                break
            options = []
            cutoff = minr * 1.04
            for j, b in enumerate(masks):
                if j not in blocked and costs[j] / max(1, (b & missing).bit_count()) <= cutoff:
                    gain = (b & missing).bit_count()
                    if gain:
                        options.append((j, gain))
            if not options:
                break
            j, gain = options[rng.randrange(len(options))] if len(options) > 1 else options[0]
            cand.append(j)
            blocked.add(j)
            missing &= ~masks[j]
        if missing:
            continue
        cand = prune(cand)
        val = sum(costs[j] for j in cand)
        if val < best_cost:
            cand = improve(cand)
            val = sum(costs[j] for j in cand)
            if val < best_cost:
                best, best_cost = cand, val
        # Mild annealing lets the repair search move out of local minima.
        if val <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - val) / 30.0)):
            current, current_cost = cand, val
        if current_cost > best_cost + 120:
            current, current_cost = list(best), best_cost
    return best
