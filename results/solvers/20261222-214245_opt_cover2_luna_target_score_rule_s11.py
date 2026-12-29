import heapq
import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    masks = []
    costs = []
    freq = [0] * n
    for s in sets:
        b = 0
        for x in s['items']:
            b |= 1 << x
            freq[x] += 1
        masks.append(b)
        costs.append(s['cost'])
    if n == 0:
        return []

    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.1, time_limit - 0.08)
    rng = random.Random(928374)
    best = None
    bestcost = float('inf')

    def prune(sel):
        # Delete redundant sets, checking expensive ones first.
        cnt = [0] * n
        for i in sel:
            b = masks[i]
            while b:
                bit = b & -b
                cnt[bit.bit_length() - 1] += 1
                b -= bit
        alive = set(sel)
        for i in sorted(sel, key=lambda j: costs[j], reverse=True):
            b = masks[i]
            removable = True
            while b:
                bit = b & -b
                if cnt[bit.bit_length() - 1] <= 1:
                    removable = False
                    break
                b -= bit
            if removable:
                b = masks[i]
                while b:
                    bit = b & -b
                    cnt[bit.bit_length() - 1] -= 1
                    b -= bit
                alive.remove(i)
        return list(alive)

    def one_swap(sel):
        # Replace a set by a cheaper set covering all elements uniquely supplied by it.
        sel = list(sel)
        while True:
            counts = [0] * n
            for i in sel:
                b = masks[i]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] += 1
                    b -= bit
            members = set(sel)
            did = False
            for pos, i in enumerate(sel):
                need = 0
                b = masks[i]
                while b:
                    bit = b & -b
                    if counts[bit.bit_length() - 1] == 1:
                        need |= bit
                    b -= bit
                if not need:
                    continue
                bestj, bestc = -1, costs[i]
                for j, bj in enumerate(masks):
                    if j not in members and costs[j] < bestc and (bj & need) == need:
                        bestj, bestc = j, costs[j]
                if bestj >= 0:
                    sel[pos] = bestj
                    sel = prune(sel)
                    did = True
                    break
            if not did:
                return sel

    def greedy_fill(target, forbidden, noise=0.0):
        avail = [j for j in range(m) if not forbidden[j]]
        rem = target
        add = []
        while rem:
            top = -1
            topval = 0.0
            for j in avail:
                gain = (masks[j] & rem).bit_count()
                if gain:
                    val = gain / costs[j]
                    if noise:
                        val *= 1.0 + noise * (2.0 * rng.random() - 1.0)
                    if val > topval:
                        topval, top = val, j
            if top < 0:
                return None
            add.append(top)
            rem &= ~masks[top]
            avail.remove(top)
        return add

    def exchange(sel, removed, noise=0.0):
        removed_set = set(removed)
        remain = [i for i in sel if i not in removed_set]
        cov = 0
        for i in remain:
            cov |= masks[i]
        target = full & ~cov
        if not target:
            cand = remain
        else:
            forbidden = bytearray(m)
            for i in remain:
                forbidden[i] = 1
            add = greedy_fill(target, forbidden, noise)
            if add is None:
                return None
            cand = remain + add
        return prune(cand)

    # Rarer elements get more weight in some greedy constructions, making the
    # search less likely to leave difficult elements for expensive final sets.
    mean_freq = sum(freq) / n
    weighted_groups = []
    for gamma in (0.5, 1.0, 1.5, 2.0):
        weights = [max(1, round(10 * (mean_freq / max(1, f)) ** gamma)) for f in freq]
        groups = []
        for w in set(weights):
            b = 0
            for x, wx in enumerate(weights):
                if wx == w:
                    b |= 1 << x
            groups.append((w, b))
        groups.sort()
        weighted_groups.append(groups)

    def construct(noise, alpha=1.0, group=None):
        bias = ([1.0 + noise * (rng.random() * 2 - 1) for _ in range(m)]
                if noise else [1.0] * m)
        if group is None:
            def gain_of(b):
                return b.bit_count()
        else:
            def gain_of(b):
                return sum(w * (b & g).bit_count() for w, g in group)
        heap = [(-(gain_of(masks[j]) ** alpha / costs[j] * bias[j]), j)
                for j in range(m)]
        heapq.heapify(heap)
        uncovered = full
        chosen = []
        used = bytearray(m)
        while uncovered:
            while heap:
                _, j = heapq.heappop(heap)
                if used[j]:
                    continue
                gain = gain_of(masks[j] & uncovered)
                if not gain:
                    continue
                val = gain ** alpha / costs[j] * bias[j]
                nextval = -heap[0][0] if heap else -1.0
                if val + 1e-14 < nextval:
                    heapq.heappush(heap, (-val, j))
                    continue
                chosen.append(j)
                used[j] = 1
                uncovered &= ~masks[j]
                break
            else:
                return None
        return prune(chosen)

    scale = min(1.0, max(0.1, time_limit / 4.0))
    build_limit = max(1, int(275 * scale))
    run = 0
    while run < build_limit and time.monotonic() < deadline - 1.25 * scale:
        noise = (0.0 if run == 0 else (0.04, 0.12, 0.25, 0.45, 0.75, 1.0)[(run - 1) % 6])
        alpha = (1.08, 1.16, 1.24, 1.32, 1.2, 1.28)[run % 6]
        if run % 3 == 0:
            group = None
        else:
            group = weighted_groups[((run // 3) - 1) % len(weighted_groups)]
        cand = construct(noise, alpha, group)
        if cand:
            c = sum(costs[i] for i in cand)
            if c < bestcost:
                best, bestcost = cand, c
        run += 1

    if best:
        best = one_swap(best)
        bestcost = sum(costs[i] for i in best)

    current = best[:] if best else []
    curcost = bestcost
    if current:
        trials = 0
        phase_start = time.monotonic()
        while trials < int(800 * scale) and time.monotonic() < deadline:
            elapsed = time.monotonic() - phase_start
            progress = min(1.0, elapsed / max(0.1, deadline - phase_start))
            temp = 55.0 * (1.0 - progress) + 8.0
            k = rng.choice((1, 2, 2, 3, 3, 4, 5, 6, 8, 10, 12, 16))
            if len(current) <= k:
                k = max(1, len(current) - 1)
            if rng.random() < 0.3:
                pool = sorted(current, key=lambda j: costs[j], reverse=True)[:max(k, len(current) // 2)]
            else:
                pool = current
            removed = rng.sample(pool, k)
            cand = exchange(current, removed, noise=0.1)
            if cand is not None:
                c = sum(costs[i] for i in cand)
                delta = c - curcost
                if delta < 0 or rng.random() < math.exp(-delta / temp):
                    current, curcost = cand, c
                if c < bestcost:
                    cand = one_swap(cand)
                    c = sum(costs[i] for i in cand)
                    if c < bestcost:
                        best, bestcost = cand, c
            trials += 1
            if trials % 100 == 0 and rng.random() < 0.45:
                current = best[:]
                curcost = bestcost
    return best if best is not None else list(range(m))
