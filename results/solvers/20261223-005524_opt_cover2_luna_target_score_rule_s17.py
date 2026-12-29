import heapq
import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    full = (1 << u) - 1
    masks = []
    costs = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])
    useful = [i for i in range(n) if masks[i]]
    start = time.monotonic()
    budget = max(0.05, float(time_limit) - 0.24)
    deadline = start + budget
    rng = random.Random((u * 1000003 + n * 9176 + sum(costs) + 987654321) & 0xffffffff)

    def greedy(alpha=1.0, noise=0.0, forbidden=None, initial=0):
        # Lazy greedy: gains are monotone decreasing, allowing old heap scores
        # to be used as upper bounds instead of rescanning all sets at each step.
        blocked = set() if forbidden is None else forbidden
        residual = full ^ initial
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(n)] if noise else None
        heap = []
        for i in useful:
            if i in blocked:
                continue
            gain = (masks[i] & residual).bit_count()
            if gain:
                factor = factors[i] if factors is not None else 1.0
                heap.append((-gain / (costs[i] ** alpha) * factor, rng.random(), i))
        heapq.heapify(heap)
        chosen = []
        while residual:
            if not heap:
                return None
            _, _, i = heapq.heappop(heap)
            gain = (masks[i] & residual).bit_count()
            if not gain:
                continue
            factor = factors[i] if factors is not None else 1.0
            score = gain / (costs[i] ** alpha) * factor
            if heap and score < -heap[0][0]:
                heapq.heappush(heap, (-score, rng.random(), i))
                continue
            chosen.append(i)
            blocked.add(i)
            residual &= ~masks[i]
        return chosen

    def prune(chosen):
        chosen = list(set(chosen))
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            other = 0
            for j in chosen:
                if j != i:
                    other |= masks[j]
            if other == full:
                chosen.remove(i)
        return chosen

    def total(ch):
        return sum(costs[i] for i in ch)

    best = None
    bestcost = float('inf')
    runs = 0
    construct_until = start + budget * 0.66
    # Sweep a range of exponents, then perturb the greedy rankings slightly.
    noise_levels = (0.0, 0.012, 0.03, 0.06, 0.10, 0.16)
    grid_n = 141
    while runs < 500 and time.monotonic() < construct_until:
        alpha = 0.55 + 0.005 * (runs % grid_n)
        noise = noise_levels[(runs // grid_n) % len(noise_levels)]
        ch = greedy(alpha, noise)
        runs += 1
        if ch is not None:
            ch = prune(ch)
            c = total(ch)
            if c < bestcost:
                best, bestcost = ch, c
    if best is None:
        return sorted(set(greedy() or []))

    # Exact local exchanges of one selected set for one or two alternatives.
    while time.monotonic() < deadline:
        improved = False
        chosen_set = set(best)
        for drop in sorted(best, key=lambda i: costs[i], reverse=True):
            if time.monotonic() >= deadline:
                break
            base_cov = 0
            for j in best:
                if j != drop:
                    base_cov |= masks[j]
            missing = full ^ base_cov
            single = -1
            for j in useful:
                if j not in chosen_set and costs[j] < costs[drop] and (masks[j] & missing) == missing:
                    if single < 0 or costs[j] < costs[single]:
                        single = j
            if single >= 0:
                best.remove(drop)
                best.append(single)
                best = prune(best)
                bestcost = total(best)
                improved = True
                break
            bits = []
            x = missing
            while x:
                b = x & -x
                bits.append(b.bit_length() - 1)
                x ^= b
            r = len(bits)
            if r > 13:
                continue
            size = 1 << r
            exact = {}
            for j in useful:
                if j in chosen_set:
                    continue
                m = masks[j]
                pat = 0
                for b, item in enumerate(bits):
                    if (m >> item) & 1:
                        pat |= 1 << b
                if not pat:
                    continue
                prev = exact.get(pat)
                if prev is None:
                    exact[pat] = [j]
                elif costs[j] < costs[prev[0]]:
                    exact[pat] = [j, prev[0]]
                elif len(prev) < 2:
                    prev.append(j)
                elif costs[j] < costs[prev[1]]:
                    prev[1] = j
            dp = [()] * size
            for pat, ids in exact.items():
                dp[pat] = tuple(ids)
            for b in range(r):
                flag = 1 << b
                for mask in range(size):
                    if not (mask & flag):
                        a, z = dp[mask], dp[mask | flag]
                        if z:
                            merged = list(a)
                            for q in z:
                                if q not in merged:
                                    merged.append(q)
                            merged.sort(key=lambda q: costs[q])
                            dp[mask] = tuple(merged[:2])
            saving_pair = None
            saving_cost = costs[drop]
            for pat, ids in exact.items():
                for a in ids:
                    for b in dp[(size - 1) ^ pat]:
                        if a != b and costs[a] + costs[b] < saving_cost:
                            saving_pair = (a, b)
                            saving_cost = costs[a] + costs[b]
            if saving_pair:
                best.remove(drop)
                best.extend(saving_pair)
                best = prune(best)
                bestcost = total(best)
                improved = True
                break
        if not improved:
            break

    # Iterated destroy-and-repair, with occasional uphill moves to leave a local basin.
    current = list(best)
    current_cost = bestcost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 35 == 0:
            current = list(best)
            current_cost = bestcost
        if not current:
            break
        r = rng.random()
        k = 1 if r < 0.23 else 2 if r < 0.52 else 3 if r < 0.73 else 4 if r < 0.88 else 5 + rng.randrange(4)
        k = min(k, len(current))
        drops = set(rng.sample(current, k))
        base = [i for i in current if i not in drops]
        covered = 0
        for i in base:
            covered |= masks[i]
        cand = greedy((0.72, 0.82, 0.90, 0.98, 1.06)[iteration % 5],
                      (0.04, 0.10, 0.18)[(iteration // 5) % 3],
                      set(base) | drops, covered)
        if cand is None:
            cand = greedy(0.82, 0.08, set(base), covered)
        if cand is None:
            continue
        cand = prune(base + cand)
        c = total(cand)
        if c < bestcost:
            best, bestcost = list(cand), c
        temp = max(5.0, 24.0 * (0.88 ** (iteration // 35)))
        if c < current_cost or rng.random() < math.exp((current_cost - c) / temp):
            current, current_cost = cand, c
    return sorted(set(best))
