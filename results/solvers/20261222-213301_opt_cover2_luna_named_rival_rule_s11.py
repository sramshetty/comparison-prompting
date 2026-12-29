import random
import time


def solve(instance, time_limit):
    raw = instance['sets']
    n, m = instance['universe'], len(raw)
    costs = [s['cost'] for s in raw]
    items = [list(dict.fromkeys(s['items'])) for s in raw]
    masks = []
    incidence = [[] for _ in range(n)]
    degree = [0] * n
    for j, row in enumerate(items):
        b = 0
        for x in row:
            b |= 1 << x
            degree[x] += 1
            incidence[x].append(j)
        masks.append(b)
    full = (1 << n) - 1
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit) * 0.96, float(time_limit) - 0.16))
    deadline = start + budget
    rng = random.Random(4)

    def greedy(alpha, power, rarity):
        # Incremental weighted marginal gains let us prioritize hard-to-cover
        # elements cheaply. rarity=0 is the ordinary marginal cardinality.
        weights = [max(1, int(1000 / (max(1, d) ** rarity))) for d in degree]
        marginal = [sum(weights[x] for x in row) for row in items]
        uncovered = bytearray(b'\x01') * n
        used = bytearray(m)
        left = n
        chosen = []
        while left:
            best = float('inf')
            scores = []
            for j in range(m):
                if used[j] or marginal[j] <= 0:
                    continue
                r = costs[j] / (marginal[j] ** power)
                scores.append((j, r))
                if r < best:
                    best = r
            if not scores:
                break
            lim = best * (1.0 + alpha) + 1e-12
            pool = [j for j, r in scores if r <= lim]
            j = pool[rng.randrange(len(pool))] if len(pool) > 1 else pool[0]
            used[j] = 1
            chosen.append(j)
            for x in items[j]:
                if uncovered[x]:
                    uncovered[x] = 0
                    left -= 1
                    wx = weights[x]
                    for k in incidence[x]:
                        marginal[k] -= wx
        return chosen

    def prune(chosen):
        cnt = [0] * n
        for j in chosen:
            b = masks[j]
            while b:
                bit = b & -b
                cnt[bit.bit_length() - 1] += 1
                b ^= bit
        keep = set(chosen)
        for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
            b = masks[j]
            while b and cnt[(bit := b & -b).bit_length() - 1] > 1:
                b ^= bit
            if not b:
                keep.remove(j)
                b = masks[j]
                while b:
                    bit = b & -b
                    cnt[bit.bit_length() - 1] -= 1
                    b ^= bit
        return list(keep)

    def patch(missing, removed, flags):
        blocked = set(removed)
        for j in removed:
            flags[j] = 0
        added = []
        total = 0
        while missing:
            bj, br = -1, float('inf')
            for j, b in enumerate(masks):
                if flags[j] or j in blocked:
                    continue
                gain = (b & missing).bit_count()
                if gain:
                    ratio = costs[j] / (gain ** 1.1)
                    if ratio < br:
                        bj, br = j, ratio
            if bj < 0:
                for j in removed:
                    flags[j] = 1
                for j in added:
                    flags[j] = 0
                return None, float('inf')
            added.append(bj)
            total += costs[bj]
            flags[bj] = 1
            missing &= ~masks[bj]
        for j in removed:
            flags[j] = 1
        for j in added:
            flags[j] = 0
        return added, total

    def improve(chosen, rounds=30):
        chosen = prune(chosen)
        for _ in range(rounds):
            if time.monotonic() >= deadline:
                break
            flags = bytearray(m)
            for j in chosen:
                flags[j] = 1
            cnt = [0] * n
            for j in chosen:
                b = masks[j]
                while b:
                    bit = b & -b
                    cnt[bit.bit_length() - 1] += 1
                    b ^= bit
            private = {}
            twice = thrice = 0
            for x, c in enumerate(cnt):
                if c == 2:
                    twice |= 1 << x
                elif c == 3:
                    thrice |= 1 << x
            for j in chosen:
                b = masks[j]
                p = 0
                while b:
                    bit = b & -b
                    if cnt[bit.bit_length() - 1] == 1:
                        p |= bit
                    b ^= bit
                private[j] = p
            best_move, best_saving = None, 0

            # Delete one set and cheaply repair its private items.
            for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
                if time.monotonic() >= deadline:
                    break
                miss = private[j]
                if not miss:
                    continue
                adds, extra = patch(miss, (j,), flags)
                # Ensure a single broad replacement is not hidden by greedy repair.
                for k, b in enumerate(masks):
                    if not flags[k] and k != j and (b & miss) == miss and costs[k] < extra:
                        adds, extra = [k], costs[k]
                saving = costs[j] - extra
                if adds is not None and saving > best_saving:
                    best_saving, best_move = saving, ((j,), adds)

            ordered = sorted(chosen, key=lambda x: costs[x], reverse=True)
            hot = ordered[:max(12, 3 * len(ordered) // 4)]
            # Sample two-set and three-set exchanges.
            for size, trials in ((2, 140), (3, 60)):
                if len(hot) < size or time.monotonic() >= deadline:
                    continue
                seen_groups = set()
                for _ in range(trials):
                    if time.monotonic() >= deadline:
                        break
                    group = tuple(sorted(rng.sample(hot, size)))
                    if group in seen_groups:
                        continue
                    seen_groups.add(group)
                    if size == 2:
                        j, k = group
                        miss = private[j] | private[k] | (masks[j] & masks[k] & twice)
                    else:
                        j, k, l = group
                        miss = private[j] | private[k] | private[l]
                        miss |= masks[j] & masks[k] & twice
                        miss |= masks[j] & masks[l] & twice
                        miss |= masks[k] & masks[l] & twice
                        miss |= masks[j] & masks[k] & masks[l] & thrice
                    removal = sum(costs[j] for j in group)
                    if not miss or removal <= best_saving:
                        continue
                    adds, extra = patch(miss, group, flags)
                    saving = removal - extra
                    if adds is not None and saving > best_saving:
                        best_saving, best_move = saving, (group, adds)
            if best_move is None:
                break
            removed, adds = best_move
            rset = set(removed)
            chosen = [j for j in chosen if j not in rset] + adds
            chosen = prune(chosen)
        return chosen

    pool = []
    seen = set()
    generation_end = start + budget * 0.65
    it = 0
    settings = [(1.10, 0.0), (1.15, 0.0), (1.15, 0.5),
                (1.15, 0.75), (1.15, 1.5), (1.25, 1.5),
                (1.10, 0.25), (1.20, 1.0), (1.25, 0.75)]
    while time.monotonic() < generation_end:
        power, rarity = settings[it % len(settings)]
        alpha = 0.0 if it < 2 else rng.uniform(0.003, 0.07)
        cand = prune(greedy(alpha, power, rarity))
        key = tuple(sorted(cand))
        if key not in seen:
            seen.add(key)
            pool.append((sum(costs[j] for j in cand), cand))
            pool.sort(key=lambda z: z[0])
            if len(pool) > 16:
                pool.pop()
        it += 1
    if not pool:
        cand = prune(greedy(0.0, 1.1, 0.0))
        pool = [(sum(costs[j] for j in cand), cand)]

    best_cost, best = pool[0]
    for _, cand in pool:
        if time.monotonic() >= deadline:
            break
        improved = improve(cand)
        val = sum(costs[j] for j in improved)
        if val < best_cost:
            best_cost, best = val, improved
    return best
