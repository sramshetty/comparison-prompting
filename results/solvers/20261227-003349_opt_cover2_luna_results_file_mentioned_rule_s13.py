import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []

    masks, costs, items = [], [], []
    for s in sets:
        its = list(set(x for x in s['items'] if 0 <= x < n))
        items.append(its)
        mask = 0
        for x in its:
            mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])

    incidence = [[] for _ in range(n)]
    for i, it in enumerate(items):
        for x in it:
            incidence[x].append(i)
    full = (1 << n) - 1
    # The runner allows a one-second grace period after time_limit; retain a margin.
    deadline = time.monotonic() + max(0.05, min(float(time_limit), 4.0) + 0.30)
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def candidates(uncovered, forbidden):
        if uncovered.bit_count() > 180:
            return range(m)
        found = set()
        q = uncovered
        while q:
            bit = q & -q
            x = bit.bit_length() - 1
            for j in incidence[x]:
                if not forbidden[j]:
                    found.add(j)
            q ^= bit
        return found

    def greedy(uncovered, forbidden, noise=None):
        chosen = []
        pool = candidates(uncovered, forbidden)
        while uncovered:
            best = -1
            bestval = float('inf')
            for i in pool:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    val = costs[i] / gain
                    if noise is not None:
                        val *= noise[i]
                    if val < bestval:
                        bestval, best = val, i
            if best < 0:
                return None
            chosen.append(best)
            uncovered &= ~masks[best]
        return chosen

    def exact_repair(deficit, forbidden, limit):
        # Exact min-cost set cover for small residuals arising from a single-set swap.
        bits = []
        q = deficit
        while q:
            bit = q & -q
            bits.append(bit)
            q ^= bit
        d = len(bits)
        if d == 0 or d > 6:
            return None
        size = 1 << d
        dp = [10**18] * size
        paths = [None] * size
        dp[0] = 0
        paths[0] = ()
        pool = candidates(deficit, forbidden)
        cand = []
        for j in pool:
            if costs[j] >= limit:
                continue
            sub = 0
            for z, bit in enumerate(bits):
                if masks[j] & bit:
                    sub |= 1 << z
            if sub:
                cand.append((j, sub, costs[j]))
        for j, sub, c in cand:
            for state in range(size):
                oldcost = dp[state]
                if oldcost >= 10**18:
                    continue
                newstate = state | sub
                newcost = oldcost + c
                if newcost < dp[newstate]:
                    dp[newstate] = newcost
                    paths[newstate] = paths[state] + (j,)
        if dp[-1] < limit:
            return list(paths[-1]), dp[-1]
        return None

    def improve(solution, endtime, rounds=2):
        sol = list(dict.fromkeys(solution))
        chosen = [False] * m
        counts = [0] * n
        for i in sol:
            chosen[i] = True
            for x in items[i]:
                counts[x] += 1

        # Remove sets one at a time, so overlapping redundant sets never lose coverage.
        for i in sorted(sol, key=lambda j: costs[j]):
            if all(counts[x] > 1 for x in items[i]):
                chosen[i] = False
                for x in items[i]:
                    counts[x] -= 1
        sol = [i for i in sol if chosen[i]]

        for _ in range(rounds):
            changed = False
            ordered = sorted(sol[:], key=lambda j: costs[j], reverse=True)
            for old in ordered:
                if time.monotonic() >= endtime or not chosen[old]:
                    continue
                deficit = 0
                for x in items[old]:
                    if counts[x] == 1:
                        deficit |= 1 << x
                if not deficit:
                    chosen[old] = False
                    sol.remove(old)
                    for x in items[old]:
                        counts[x] -= 1
                    changed = True
                    continue

                forbidden = chosen[:]
                forbidden[old] = True
                pool = candidates(deficit, forbidden)
                best_single = -1
                bestcost = costs[old]
                for j in pool:
                    if costs[j] < bestcost and (masks[j] & deficit) == deficit:
                        best_single, bestcost = j, costs[j]
                replacement = [best_single] if best_single >= 0 else None
                replacement_cost = bestcost if best_single >= 0 else costs[old]
                if replacement is None:
                    exact = exact_repair(deficit, forbidden, costs[old])
                    if exact is not None:
                        replacement, replacement_cost = exact
                if replacement is not None and replacement_cost < costs[old]:
                    chosen[old] = False
                    for x in items[old]:
                        counts[x] -= 1
                    for j in replacement:
                        if not chosen[j]:
                            chosen[j] = True
                            sol.append(j)
                            for x in items[j]:
                                counts[x] += 1
                    changed = True
            if not changed or time.monotonic() >= endtime:
                break
        return sol

    def total(sol):
        return sum(costs[i] for i in sol)

    best = greedy(full, [False] * m)
    if best is None:
        return []
    best = improve(best, deadline, 3)
    bestcost = total(best)
    trial = 0

    while time.monotonic() < deadline:
        trial += 1
        strength = (0.01, 0.025, 0.05)[trial % 3]
        noise = [1.0 + (rng.random() * 2.0 - 1.0) * strength for _ in range(m)]
        candidate = greedy(full, [False] * m, noise)
        if candidate is not None:
            candidate = improve(candidate, deadline, 1)
            candidate_cost = total(candidate)
            if candidate_cost < bestcost:
                best, bestcost = candidate, candidate_cost

        # Occasionally perturb a few selected sets and greedily re-cover their holes.
        if trial % 2 == 0 and time.monotonic() < deadline:
            base = best
            counts = [0] * n
            for i in base:
                for x in items[i]:
                    counts[x] += 1
            k = min(len(base), rng.choice((2, 2, 3, 4, 6, max(2, len(base) // 10))))
            removed = rng.sample(base, k) if k < len(base) else list(base)
            removed_flag = [False] * m
            removed_count = [0] * n
            removed_cost = 0
            for i in removed:
                removed_flag[i] = True
                removed_cost += costs[i]
                for x in items[i]:
                    removed_count[x] += 1
            deficit = 0
            for x in range(n):
                if removed_count[x] and removed_count[x] == counts[x]:
                    deficit |= 1 << x
            forbidden = [False] * m
            for i in base:
                if not removed_flag[i]:
                    forbidden[i] = True

            if not deficit:
                repair, repair_cost = [], 0
            else:
                repair, repair_cost = None, removed_cost
                pool = candidates(deficit, forbidden)
                for j in pool:
                    if costs[j] < repair_cost and (masks[j] & deficit) == deficit:
                        repair, repair_cost = [j], costs[j]
                if repair is None:
                    repair = greedy(deficit, forbidden)
                    if repair is not None:
                        repair_cost = sum(costs[i] for i in repair)
                    if repair_cost >= removed_cost:
                        exact = exact_repair(deficit, forbidden, removed_cost)
                        if exact is not None:
                            repair, repair_cost = exact
            if repair is not None and repair_cost < removed_cost:
                candidate = [i for i in base if not removed_flag[i]] + repair
                candidate = improve(candidate, deadline, 1)
                candidate_cost = total(candidate)
                if candidate_cost < bestcost:
                    best, bestcost = candidate, candidate_cost

    return best
