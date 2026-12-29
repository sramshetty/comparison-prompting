import time
import random


def _prune(chosen, masks, costs, n):
    chosen = list(dict.fromkeys(chosen))
    counts = [0] * n
    for j in chosen:
        m = masks[j]
        while m:
            b = m & -m
            counts[b.bit_length() - 1] += 1
            m ^= b
    for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
        m = masks[j]
        t = m
        while t:
            b = t & -t
            if counts[b.bit_length() - 1] <= 1:
                break
            t ^= b
        if not t:
            t = m
            while t:
                b = t & -t
                counts[b.bit_length() - 1] -= 1
                t ^= b
            chosen.remove(j)
    return chosen


def _improve_by_add(chosen, masks, costs, n):
    while True:
        counts = [0] * n
        current = 0
        for i in chosen:
            m = masks[i]
            current |= m
            while m:
                b = m & -m
                counts[b.bit_length() - 1] += 1
                m ^= b
        private = []
        for i in chosen:
            p = 0
            m = masks[i]
            while m:
                b = m & -m
                if counts[b.bit_length() - 1] == 1:
                    p |= b
                m ^= b
            private.append((i, p))
        have = set(chosen)
        best_j = -1
        best_removed = None
        best_delta = 0
        for j, m in enumerate(masks):
            if j in have:
                continue
            removed = []
            saving = 0
            for i, p in private:
                if p and (p & m) == p:
                    removed.append(i)
                    saving += costs[i]
            delta = costs[j] - saving
            if not removed or delta >= best_delta:
                continue
            remset = set(removed)
            remaining_cover = 0
            for i in chosen:
                if i not in remset:
                    remaining_cover |= masks[i]
            if (current & ~remaining_cover) & ~m:
                continue
            best_delta = delta
            best_j = j
            best_removed = remset
        if best_j < 0:
            return chosen
        chosen = [i for i in chosen if i not in best_removed]
        chosen.append(best_j)
        chosen = _prune(chosen, masks, costs, n)


def _replace_single(chosen, masks, costs, n, deadline):
    while time.monotonic() < deadline:
        counts = [0] * n
        for i in chosen:
            m = masks[i]
            while m:
                b = m & -m
                counts[b.bit_length() - 1] += 1
                m ^= b
        have = set(chosen)
        best = None
        best_delta = 0
        for i in chosen:
            target = 0
            m = masks[i]
            while m:
                b = m & -m
                if counts[b.bit_length() - 1] == 1:
                    target |= b
                m ^= b
            if not target:
                continue
            unc = target
            repl = []
            repl_cost = 0
            while unc:
                bj = -1
                bv = float('inf')
                for j, sm in enumerate(masks):
                    if j in have:
                        continue
                    gain = (sm & unc).bit_count()
                    if gain:
                        score = costs[j] / (gain ** 1.1)
                        if score < bv:
                            bv, bj = score, j
                if bj < 0:
                    repl = []
                    break
                repl.append(bj)
                repl_cost += costs[bj]
                unc &= ~masks[bj]
            delta = repl_cost - costs[i]
            if repl and delta < best_delta:
                best_delta = delta
                best = (i, repl)
            if time.monotonic() >= deadline:
                break
        if best is None:
            return chosen
        i, repl = best
        chosen = [j for j in chosen if j != i] + repl
        chosen = _prune(chosen, masks, costs, n)
    return chosen


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
    full = (1 << n) - 1
    rng = random.Random(72831 + n + len(sets))
    main_seconds = max(0.05, time_limit * 0.84)
    deadline = time.monotonic() + main_seconds
    best = None
    bestcost = float('inf')
    run = 0
    alphas = (1.0, 1.08, 1.14, 1.2, 1.27, 1.1, 1.17)
    while time.monotonic() < deadline or best is None:
        run += 1
        alpha = alphas[(run - 1) % len(alphas)]
        noise = 0.0 if run == 1 else 0.10
        unc = full
        chosen = []
        while unc:
            bj = -1
            bv = float('inf')
            for j, m in enumerate(masks):
                gain = (m & unc).bit_count()
                if gain:
                    score = costs[j] / (gain ** alpha)
                    if noise:
                        score *= 1.0 + noise * (rng.random() * 2 - 1)
                    if score < bv:
                        bv, bj = score, j
            if bj < 0:
                return []
            chosen.append(bj)
            unc &= ~masks[bj]
        chosen = _prune(chosen, masks, costs, n)
        chosen = _improve_by_add(chosen, masks, costs, n)
        total = sum(costs[j] for j in chosen)
        if total < bestcost:
            bestcost, best = total, chosen[:]
    swap_deadline = deadline + max(0.0, time_limit * 0.10)
    best = _replace_single(best, masks, costs, n, swap_deadline)
    best = _improve_by_add(best, masks, costs, n)
    return best
