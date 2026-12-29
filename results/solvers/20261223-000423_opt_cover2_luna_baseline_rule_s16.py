import random
import time
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        b = 0
        for x in s['items']:
            b |= 1 << x
        masks.append(b)

    start = time.monotonic()
    deadline = start + min(float(time_limit) + .25, float(time_limit) * 1.2)
    rng = random.Random(7919 + n * 17 + m)

    def greedy(target, noise=0.0, alpha=1.0):
        if not target:
            return []
        uncovered = target
        chosen = []
        while uncovered:
            best = -1
            bestscore = float('inf')
            for j, b in enumerate(masks):
                gain = (b & uncovered).bit_count()
                if gain:
                    score = costs[j] / (gain ** alpha)
                    if noise:
                        score *= 1.0 + rng.uniform(-noise, noise)
                    if score < bestscore:
                        bestscore = score
                        best = j
            if best < 0:
                return None
            chosen.append(best)
            uncovered &= ~masks[best]
        return chosen

    def prune(sol):
        sol = list(dict.fromkeys(sol))
        counts = [0] * n
        for i in sol:
            b = masks[i]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        present = set(sol)
        for i in sorted(sol, key=lambda x: (costs[x], masks[x].bit_count()), reverse=True):
            if i not in present:
                continue
            b = masks[i]
            redundant = True
            while b:
                bit = b & -b
                if counts[bit.bit_length() - 1] <= 1:
                    redundant = False
                    break
                b -= bit
            if redundant:
                present.remove(i)
                b = masks[i]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] -= 1
                    b -= bit
        return list(present)

    def solution_cost(sol):
        return sum(costs[i] for i in sol)

    def improve(sol, max_passes=2):
        sol = prune(sol)
        for _ in range(max_passes):
            changed = False
            for i in sorted(sol, key=lambda j: costs[j], reverse=True):
                if i not in sol:
                    continue
                base = 0
                for j in sol:
                    if j != i:
                        base |= masks[j]
                missing = masks[i] & ~base
                if not missing:
                    sol.remove(i)
                    changed = True
                    continue
                add = greedy(missing)
                if add is None:
                    continue
                addcost = sum(costs[j] for j in set(add))
                if addcost >= costs[i] and time.monotonic() < deadline:
                    for _trial in range(2):
                        alt = greedy(missing, noise=.25)
                        if alt is not None:
                            v = sum(costs[j] for j in set(alt))
                            if v < addcost:
                                add, addcost = alt, v
                if addcost < costs[i]:
                    sol = [j for j in sol if j != i]
                    sol.extend(j for j in add if j not in sol)
                    sol = prune(sol)
                    changed = True
            if not changed or time.monotonic() >= deadline:
                break
        return sol

    def pair_improve(sol, trials=80):
        sol = prune(sol)
        if len(sol) < 2:
            return sol
        counts = [0] * n
        for i in sol:
            b = masks[i]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        q = []
        for i in sol:
            b = masks[i]
            unique = 0
            while b:
                bit = b & -b
                if counts[bit.bit_length() - 1] == 1:
                    unique += 1
                b -= bit
            q.append((unique / costs[i], i))
        q.sort()
        pool = [i for _, i in q[:min(30, len(q))]]
        pairs = [(pool[a], pool[b]) for a in range(len(pool)) for b in range(a + 1, len(pool))]
        rng.shuffle(pairs)
        for i, j in pairs[:trials]:
            if time.monotonic() >= deadline:
                break
            if i not in sol or j not in sol:
                continue
            base = 0
            for h in sol:
                if h != i and h != j:
                    base |= masks[h]
            missing = (masks[i] | masks[j]) & ~base
            if not missing:
                sol = [h for h in sol if h != i and h != j]
                continue
            targetcost = costs[i] + costs[j]
            bestadd, bestaddcost = None, targetcost
            for noise, alpha in ((0.0, 1.0), (.2, 1.08)):
                add = greedy(missing, noise=noise, alpha=alpha)
                if add is not None:
                    value = sum(costs[x] for x in set(add))
                    if value < bestaddcost:
                        bestadd, bestaddcost = add, value
            if bestadd is not None:
                sol = [h for h in sol if h != i and h != j]
                sol.extend(x for x in bestadd if x not in sol)
                sol = prune(sol)
        return sol

    best = None
    bestcost = float('inf')
    run = 0
    alphas = (.92, 1.0, 1.06, 1.12, 1.20)
    while run < 20 and time.monotonic() < deadline:
        alpha = alphas[run % len(alphas)]
        noise = 0.0 if run == 0 else (.06 + .34 * rng.random())
        sol = greedy(full, noise=noise, alpha=alpha)
        if sol is not None:
            sol = prune(sol)
            c = solution_cost(sol)
            if c < bestcost:
                best, bestcost = sol, c
            if run < 7 or c <= bestcost * 1.025:
                cand = improve(sol, max_passes=2)
                cc = solution_cost(cand)
                if cc < bestcost:
                    best, bestcost = cand, cc
        run += 1

    if best is None:
        return list(range(m))
    best = pair_improve(best, 80)
    bestcost = solution_cost(best)
    current, currentcost = list(best), bestcost
    iteration = 0
    while time.monotonic() < deadline:
        ksol = len(current)
        if ksol < 2:
            break
        counts = [0] * n
        for i in current:
            b = masks[i]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b -= bit
        if iteration % 3 == 0:
            qualities = []
            for i in current:
                b = masks[i]
                unique = 0
                while b:
                    bit = b & -b
                    if counts[bit.bit_length() - 1] == 1:
                        unique += 1
                    b -= bit
                qualities.append((unique / costs[i], i))
            qualities.sort()
            pool = [i for _, i in qualities[:max(2, len(qualities) // 2)]]
            frac = rng.choice((.03, .05, .08, .12, .18, .25))
            count = max(1, min(len(pool), int(ksol * frac + rng.random())))
            removed = set(rng.sample(pool, count))
        else:
            frac = rng.choice((.025, .04, .06, .09, .13, .18, .25))
            count = max(1, min(ksol - 1, int(ksol * frac + rng.random())))
            removed = set(rng.sample(current, count))
        retained = [i for i in current if i not in removed]
        covered = 0
        for i in retained:
            covered |= masks[i]
        missing = full & ~covered
        candbest, candcost = None, float('inf')
        for _trial in range(2):
            alpha = rng.choice((.95, 1.0, 1.06, 1.12, 1.2))
            repair = greedy(missing, noise=rng.uniform(.04, .32), alpha=alpha)
            if repair is not None:
                cand = prune(retained + repair)
                cc = solution_cost(cand)
                if cc < candcost:
                    candbest, candcost = cand, cc
        if candbest is not None:
            if candcost < bestcost:
                best, bestcost = list(candbest), candcost
                current, currentcost = list(candbest), candcost
            else:
                delta = candcost - currentcost
                temp = max(22.0, currentcost * (.008 if iteration < 250 else .003))
                if delta <= 0 or rng.random() < math.exp(-delta / temp):
                    current, currentcost = list(candbest), candcost
        iteration += 1
    return best
