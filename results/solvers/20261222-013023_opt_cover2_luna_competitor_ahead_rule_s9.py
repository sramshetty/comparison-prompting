import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    allmask = (1 << u) - 1
    masks = []
    costs = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])

    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit), 4.0) - 0.06)
    rng = random.Random(2000)
    freq = [0] * u
    for s in sets:
        for x in s['items']:
            freq[x] += 1
    sorted_freq = sorted(freq)
    threshold = sorted_freq[max(0, u // 4 - 1)] if u else 0
    rare = 0
    for x, f in enumerate(freq):
        if f <= threshold:
            rare |= 1 << x

    def greedy(covered, used, alpha=1.15, noise=0.0, rare_weight=0.0):
        factors = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(n)] if noise else None
        added = []
        while covered != allmask:
            rem = allmask ^ covered
            pick = -1
            bestscore = float('inf')
            if rare_weight:
                for j, m in enumerate(masks):
                    if used[j]:
                        continue
                    g = (m & rem).bit_count() + rare_weight * (m & rem & rare).bit_count()
                    if g:
                        score = costs[j] * (factors[j] if factors else 1.0) / (g ** alpha)
                        if score < bestscore:
                            bestscore, pick = score, j
            else:
                for j, m in enumerate(masks):
                    if used[j]:
                        continue
                    g = (m & rem).bit_count()
                    if g:
                        score = costs[j] * (factors[j] if factors else 1.0) / (g ** alpha)
                        if score < bestscore:
                            bestscore, pick = score, j
            if pick < 0:
                return None
            used[pick] = 1
            added.append(pick)
            covered |= masks[pick]
        return added

    def prune(sol):
        sol = list(sol)
        while True:
            counts = [0] * u
            for j in sol:
                for x in sets[j]['items']:
                    counts[x] += 1
            changed = False
            for j in sorted(sol, key=lambda z: costs[z], reverse=True):
                if all(counts[x] > 1 for x in sets[j]['items']):
                    for x in sets[j]['items']:
                        counts[x] -= 1
                    sol.remove(j)
                    changed = True
            if not changed:
                return sol

    def improve(sol):
        sol = list(sol)
        while True:
            counts = [0] * u
            used = bytearray(n)
            for j in sol:
                used[j] = 1
                for x in sets[j]['items']:
                    counts[x] += 1
            changed = False
            for pos, j in enumerate(sol):
                private = 0
                for x in sets[j]['items']:
                    if counts[x] == 1:
                        private |= 1 << x
                if not private:
                    sol.pop(pos)
                    changed = True
                    break
                bestj, bestc = -1, costs[j]
                for q, m in enumerate(masks):
                    if not used[q] and costs[q] < bestc and (m & private) == private:
                        bestj, bestc = q, costs[q]
                if bestj >= 0:
                    sol[pos] = bestj
                    changed = True
                    break
            if not changed:
                return sol

    best = None
    bestval = float('inf')
    starts = [(1.15, 0.00, 0.0), (1.3, 0.00, 0.0), (1.0, 0.00, 0.0),
              (1.15, 0.04, 0.0), (1.3, 0.04, 0.0), (1.15, 0.03, 0.7),
              (1.4, 0.04, 0.4)]
    si = 0
    while si < len(starts) and time.monotonic() < deadline - 0.20:
        alpha, noise, rw = starts[si]
        sol = greedy(0, bytearray(n), alpha, noise, rw)
        if sol:
            sol = improve(prune(sol))
            val = sum(costs[j] for j in sol)
            if val < bestval:
                best, bestval = sol, val
        si += 1
    if best is None:
        sol = greedy(0, bytearray(n))
        return sol if sol else list(range(n))

    current = best[:]
    curval = bestval
    iteration = 0
    while time.monotonic() < deadline:
        cover_count = [0] * u
        for j in current:
            for x in sets[j]['items']:
                cover_count[x] += 1
        ranked = []
        for pos, j in enumerate(current):
            private = sum(cover_count[x] == 1 for x in sets[j]['items'])
            ranked.append((costs[j] / max(1, private), pos))
        ranked.sort(reverse=True)
        q = 1 if rng.random() < 0.18 else rng.randint(2, 8)
        if rng.random() < 0.25:
            pool = list(range(len(current)))
        else:
            pool = [pos for _, pos in ranked[:max(q, int(len(current) * 0.42))]]
        q = min(q, len(pool))
        removed = set(rng.sample(pool, q))
        base = [j for pos, j in enumerate(current) if pos not in removed]
        covered = 0
        used = bytearray(n)
        for j in base:
            covered |= masks[j]
            used[j] = 1
        alpha = (1.15, 1.2, 1.3, 1.05)[iteration % 4]
        noise = (0.0, 0.03, 0.07, 0.11)[iteration % 4]
        rw = 0.7 if iteration % 9 == 4 else 0.0
        added = greedy(covered, used, alpha, noise, rw)
        if added is not None:
            cand = base + added
            val = sum(costs[j] for j in cand)
            if val <= bestval + 1:
                cand = improve(prune(cand))
                val = sum(costs[j] for j in cand)
                if val < bestval:
                    best, bestval = cand[:], val
            temp = max(5.0, 26.0 * (1.0 - (iteration % 220) / 220.0))
            if val < curval or rng.random() < math.exp(min(0.0, (curval - val) / temp)):
                current, curval = cand, val
        iteration += 1
        if iteration % 220 == 0:
            current, curval = best[:], bestval
    return best
