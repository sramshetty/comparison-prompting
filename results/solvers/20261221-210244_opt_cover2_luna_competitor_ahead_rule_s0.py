import time
import random
import heapq


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [int(s['cost']) for s in sets]
    masks, sizes = [], []
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
        sizes.append(mask.bit_count())

    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) - 0.15)
    rng = random.Random((n << 16) ^ m ^ sum(costs))

    def greedy(alpha=1.0, noise=0.0):
        factors = [(1.0 + noise * (2.0 * rng.random() - 1.0)) /
                   (costs[i] ** alpha) for i in range(m)]
        heap = [(-sizes[i] * factors[i], i) for i in range(m) if sizes[i]]
        heapq.heapify(heap)
        uncovered = full
        chosen = []
        used = bytearray(m)
        while uncovered and heap:
            _, i = heapq.heappop(heap)
            if used[i]:
                continue
            gain = (masks[i] & uncovered).bit_count()
            if not gain:
                continue
            score = gain * factors[i]
            if heap and score + 1e-14 < -heap[0][0]:
                heapq.heappush(heap, (-score, i))
                continue
            used[i] = 1
            chosen.append(i)
            uncovered &= ~masks[i]
        return chosen if not uncovered else []

    def prune(chosen, mode=0):
        counts = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                b = x & -x
                counts[b.bit_length() - 1] += 1
                x -= b
        keep = set(chosen)
        if mode == 0:
            key, reverse = lambda j: (costs[j], -sizes[j]), True
        elif mode == 1:
            key, reverse = lambda j: (costs[j], sizes[j]), True
        else:
            key, reverse = lambda j: (costs[j] / max(1, sizes[j]), costs[j]), True
        for i in sorted(chosen, key=key, reverse=reverse):
            if i not in keep:
                continue
            x = masks[i]
            while x:
                b = x & -x
                if counts[b.bit_length() - 1] <= 1:
                    break
                x -= b
            if not x:
                keep.remove(i)
                x = masks[i]
                while x:
                    b = x & -x
                    counts[b.bit_length() - 1] -= 1
                    x -= b
        return list(keep)

    def total(ch):
        return sum(costs[i] for i in ch)

    best, bestcost = [], 10**30
    params = [(1.0, 0.0), (1.0, .06), (.94, .10), (1.06, .10),
              (.88, .16), (1.12, .16), (1.0, .24), (.97, .32),
              (.92, .08), (1.08, .08), (.80, .12), (1.20, .12)]
    r = 0
    while time.monotonic() < deadline - 0.10:
        alpha, noise = params[r % len(params)]
        r += 1
        raw = greedy(alpha, noise)
        if raw:
            for mode in (0, 1, 2):
                ch = prune(raw, mode)
                c = total(ch)
                if c < bestcost:
                    best, bestcost = ch, c

    if not best:
        best = prune(greedy())
        bestcost = total(best)

    changed = True
    while changed and time.monotonic() < deadline:
        changed = False
        selected = set(best)
        counts = [0] * n
        for i in best:
            x = masks[i]
            while x:
                b = x & -x
                counts[b.bit_length() - 1] += 1
                x -= b
        for i in sorted(best, key=lambda j: costs[j], reverse=True):
            private = 0
            x = masks[i]
            while x:
                b = x & -x
                if counts[b.bit_length() - 1] == 1:
                    private |= b
                x -= b
            if not private:
                best.remove(i)
                bestcost -= costs[i]
                changed = True
                break
            rem, additions, add_cost = private, [], 0
            while rem and add_cost < costs[i]:
                bj, bg = -1, 0
                for j, mask in enumerate(masks):
                    if j in selected:
                        continue
                    gain = (mask & rem).bit_count()
                    if gain and (bj < 0 or gain * costs[bj] > bg * costs[j]):
                        bj, bg = j, gain
                if bj < 0:
                    break
                additions.append(bj)
                add_cost += costs[bj]
                rem &= ~masks[bj]
            if not rem and add_cost < costs[i]:
                best.remove(i)
                best.extend(additions)
                bestcost += add_cost - costs[i]
                changed = True
                break

    return best
