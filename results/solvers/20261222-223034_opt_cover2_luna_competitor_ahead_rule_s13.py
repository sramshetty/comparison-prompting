import heapq
import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    elements = []
    degree = [0] * n
    for s in sets:
        es = sorted(set(s['items']))
        elements.append(es)
        x = 0
        for e in es:
            x |= 1 << e
            degree[e] += 1
        masks.append(x)
    rare_weights = [1.0 / max(1, d) ** 0.25 for d in degree]

    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.20)
    greedy_end = start + max(0.15, (deadline - start) * 0.70)
    rng = random.Random((n << 20) + m)
    best = None
    best_cost = float('inf')

    # Lazy randomized greedy. Some restarts use scarcity-weighted element
    # gains (rare elements are more important to cover early).
    trial = 0
    while time.monotonic() < greedy_end:
        trial += 1
        if trial == 1 or trial % 3 == 1:
            weights = None
            noise = 0.0 if trial == 1 else 0.08
        elif trial % 3 == 2:
            weights = rare_weights
            noise = 0.02
        else:
            alpha = (0.18, 0.30, 0.40)[(trial // 3) % 3]
            weights = [1.0 / max(1, d) ** alpha for d in degree]
            noise = 0.04
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(m)] if noise else None
        heap = []
        for i, mask in enumerate(masks):
            if weights is None:
                gain = mask.bit_count()
            else:
                gain = sum(weights[e] for e in elements[i])
            if gain:
                f = factors[i] if factors else 1.0
                heap.append((-(gain / costs[i] * f), i))
        heapq.heapify(heap)
        uncovered = full
        chosen = []
        while uncovered and heap:
            _, i = heapq.heappop(heap)
            if weights is None:
                gain = (masks[i] & uncovered).bit_count()
            else:
                gain = 0.0
                for e in elements[i]:
                    if uncovered & (1 << e):
                        gain += weights[e]
            if not gain:
                continue
            f = factors[i] if factors else 1.0
            priority = gain / costs[i] * f
            if heap and priority < -heap[0][0]:
                heapq.heappush(heap, (-priority, i))
                continue
            chosen.append(i)
            uncovered &= ~masks[i]
        if uncovered:
            continue
        cnt = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                b = x & -x
                cnt[b.bit_length() - 1] += 1
                x -= b
        chosen.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in chosen:
            x = masks[i]
            y = x
            redundant = True
            while y:
                b = y & -y
                if cnt[b.bit_length() - 1] == 1:
                    redundant = False
                    break
                y -= b
            if redundant:
                y = x
                while y:
                    b = y & -y
                    cnt[b.bit_length() - 1] -= 1
                    y -= b
            else:
                kept.append(i)
        val = sum(costs[i] for i in kept)
        if val < best_cost:
            best, best_cost = kept, val

    if best is None:
        return list(range(m))

    def repair(current, removed):
        remset = set(removed)
        remain = [i for i in current if i not in remset]
        cov = 0
        inuse = set(remain)
        for i in remain:
            cov |= masks[i]
        holes = full & ~cov
        added = []
        use_weights = rng.random() < 0.80
        while holes:
            bi = -1
            br = -1.0
            for j, mask in enumerate(masks):
                if j in inuse or j in remset:
                    continue
                new = mask & holes
                if new:
                    if use_weights:
                        gain = 0.0
                        for e in elements[j]:
                            if holes & (1 << e):
                                gain += rare_weights[e]
                    else:
                        gain = new.bit_count()
                    r = gain / costs[j] * (1.0 + rng.uniform(-0.04, 0.04))
                    if r > br:
                        br, bi = r, j
            if bi < 0:
                return None, float('inf')
            added.append(bi)
            inuse.add(bi)
            holes &= ~masks[bi]

        candidate = remain + added
        cnt = [0] * n
        for i in candidate:
            x = masks[i]
            while x:
                b = x & -x
                cnt[b.bit_length() - 1] += 1
                x -= b
        candidate.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in candidate:
            x = masks[i]
            y = x
            redundant = True
            while y:
                b = y & -y
                if cnt[b.bit_length() - 1] <= 1:
                    redundant = False
                    break
                y -= b
            if redundant:
                y = x
                while y:
                    b = y & -y
                    cnt[b.bit_length() - 1] -= 1
                    y -= b
            else:
                kept.append(i)
        val = sum(costs[i] for i in kept)
        return kept, val

    # Descend to a one-/two-/three-set local optimum.
    current, current_cost = best, best_cost
    while time.monotonic() < deadline:
        improved = False
        for old in current[:]:
            if time.monotonic() >= deadline:
                break
            cand, val = repair(current, [old])
            if val < current_cost:
                current, current_cost = cand, val
                improved = True
                break
        if improved:
            if current_cost < best_cost:
                best, best_cost = current[:], current_cost
            continue
        bestcand, bestval = current, current_cost
        L = len(current)
        if L > 1:
            trials = min(700, max(100, 5 * L))
            order = sorted(current, key=lambda i: costs[i], reverse=True)
            exp_n = min(len(order), max(2, L // 3))
            for t in range(trials):
                if time.monotonic() >= deadline:
                    break
                if t % 3 == 0:
                    a = order[rng.randrange(exp_n)]
                    b = rng.choice(current)
                    while b == a:
                        b = rng.choice(current)
                else:
                    a, b = rng.sample(current, 2)
                removed = [a, b]
                if t % 5 == 0 and L > 2:
                    c = rng.choice(current)
                    while c == a or c == b:
                        c = rng.choice(current)
                    removed.append(c)
                cand, val = repair(current, removed)
                if val < bestval:
                    bestcand, bestval = cand, val
            if bestval < current_cost:
                current, current_cost = bestcand, bestval
                if current_cost < best_cost:
                    best, best_cost = current[:], current_cost
                continue
        break

    # Anneal larger exchanges to escape local minima. Every move is repaired
    # to a feasible cover, and the best solution is kept independently.
    current, current_cost = best[:], best_cost
    step = 0
    while time.monotonic() < deadline:
        step += 1
        if step % 100 == 1 and step > 1:
            current, current_cost = best[:], best_cost
        if len(current) < 3:
            break
        q = rng.choices((1, 2, 3, 4, 5), (8, 28, 30, 22, 12))[0]
        q = min(q, len(current))
        cand, val = repair(current, rng.sample(current, q))
        if val < best_cost:
            best, best_cost = cand[:], val
        phase = (step - 1) % 100
        temp = 38.0 * (1.0 - phase / 100.0) + 5.0
        delta = val - current_cost
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            current, current_cost = cand, val

    return best
