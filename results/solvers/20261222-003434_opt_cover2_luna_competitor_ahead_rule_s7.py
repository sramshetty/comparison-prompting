import time
import random
import math


def solve(instance, time_limit):
    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) * 0.95)
    n = instance['universe']
    sets = instance['sets']
    full = (1 << n) - 1
    masks = []
    costs = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])
    msets = len(masks)
    rng = random.Random(7919 + n + msets)

    def construct(alpha=1.15, power=0.0):
        uncovered = full
        selected = []
        in_sol = bytearray(msets)
        factors = ([rng.uniform(1.0-power, 1.0+power) for _ in range(msets)]
                   if power else None)
        while uncovered:
            best_i = -1
            best_val = float('inf')
            for i, m in enumerate(masks):
                if in_sol[i]:
                    continue
                gain = (m & uncovered).bit_count()
                if gain:
                    val = costs[i] / (gain ** alpha)
                    if factors is not None:
                        val *= factors[i]
                    if val < best_val:
                        best_val, best_i = val, i
            if best_i < 0:
                return selected
            selected.append(best_i)
            in_sol[best_i] = 1
            uncovered &= ~masks[best_i]
        return selected

    def solution_cost(sol):
        return sum(costs[i] for i in sol)

    def costly_marginal_order(sol):
        # High cost per exclusively covered item is a promising candidate for
        # replacement: removing it tends to expose only a small repair frontier.
        k = len(sol)
        pref = [0] * (k + 1)
        suff = [0] * (k + 1)
        for p, idx in enumerate(sol):
            pref[p+1] = pref[p] | masks[idx]
        for p in range(k-1, -1, -1):
            suff[p] = suff[p+1] | masks[sol[p]]
        rank = []
        for p, idx in enumerate(sol):
            unique = (masks[idx] & ~(pref[p] | suff[p+1])).bit_count()
            rank.append((costs[idx] / (max(1, unique) ** 1.15), idx))
        return [idx for _, idx in sorted(rank, reverse=True)]

    def prune(sol, randomized=False):
        sol = list(sol)
        while True:
            order = sol[:]
            if randomized:
                rng.shuffle(order)
                order.sort(key=lambda i: costs[i] * rng.uniform(.9, 1.1), reverse=True)
            else:
                order.sort(key=lambda i: costs[i], reverse=True)
            # Prefix/suffix unions let us test every possible deletion in O(k)
            # bit operations rather than recomputing the union of k-1 sets.
            pos = {idx: p for p, idx in enumerate(sol)}
            pref = [0] * (len(sol) + 1)
            for p, idx in enumerate(sol):
                pref[p+1] = pref[p] | masks[idx]
            suff = [0] * (len(sol) + 1)
            for p in range(len(sol)-1, -1, -1):
                suff[p] = suff[p+1] | masks[sol[p]]
            removed = False
            for idx in order:
                p = pos[idx]
                if pref[p] | suff[p+1] == full:
                    sol.remove(idx)
                    removed = True
                    break
            if not removed:
                return sol

    def repair(missing, forbidden, noise=0.0, alpha=1.15):
        chosen = []
        factors = ([rng.uniform(1.0-noise, 1.0+noise) for _ in range(msets)]
                   if noise else None)
        while missing:
            bi = -1
            bv = float('inf')
            for i, m in enumerate(masks):
                if forbidden[i]:
                    continue
                gain = (m & missing).bit_count()
                if gain:
                    v = costs[i] / (gain ** alpha)
                    if factors is not None:
                        v *= factors[i]
                    if v < bv:
                        bv, bi = v, i
            if bi < 0:
                return None
            chosen.append(bi)
            forbidden[bi] = 1
            missing &= ~masks[bi]
        return chosen

    best = None
    bestcost = float('inf')
    init_end = min(deadline - .3, start + max(.25, float(time_limit) * .22))
    it = 0
    while time.monotonic() < init_end:
        alpha = rng.choice((1.0, 1.05, 1.10, 1.15, 1.20, 1.25))
        p = 0.0 if it == 0 else rng.choice((.04, .08, .12, .18, .25, .32))
        cand = prune(construct(alpha, p), randomized=(it % 3 == 2))
        c = solution_cost(cand)
        if c < bestcost:
            best, bestcost = cand, c
        it += 1

    if best is None:
        best = prune(construct())
        bestcost = solution_cost(best)

    current = best[:]
    current_cost = bestcost
    while time.monotonic() < deadline - .5:
        improved = False
        order = costly_marginal_order(current)
        for rem in order:
            if time.monotonic() >= deadline - .6:
                break
            cov = 0
            forbidden = bytearray(msets)
            for j in current:
                if j != rem:
                    cov |= masks[j]
                    forbidden[j] = 1
            missing = full & ~cov
            if not missing:
                current.remove(rem)
                current_cost -= costs[rem]
                improved = True
                break
            repl = repair(missing, forbidden[:], 0.0)
            if repl is not None and solution_cost(repl) < costs[rem]:
                current.remove(rem)
                current.extend(repl)
                current_cost += solution_cost(repl) - costs[rem]
                improved = True
                break
            if repl is not None and solution_cost(repl) < costs[rem] * 1.3 and time.monotonic() < deadline-.8:
                repl2 = repair(missing, forbidden[:], .12, rng.choice((1.0, 1.15, 1.25)))
                if repl2 is not None and solution_cost(repl2) < costs[rem]:
                    current.remove(rem)
                    current.extend(repl2)
                    current_cost += solution_cost(repl2) - costs[rem]
                    improved = True
                    break
        if improved:
            current = prune(current)
            current_cost = solution_cost(current)
            if current_cost < bestcost:
                best, bestcost = current[:], current_cost
            continue

        if len(current) >= 2 and time.monotonic() < deadline - .4:
            ordered = costly_marginal_order(current)
            lim = min(len(ordered), 15)
            pairs = []
            for a in range(lim):
                for b in range(a+1, min(len(ordered), a+6)):
                    pairs.append((ordered[a], ordered[b]))
            rng.shuffle(pairs)
            for ra, rb in pairs:
                if time.monotonic() >= deadline - .4:
                    break
                cov = 0
                forbidden = bytearray(msets)
                for j in current:
                    if j != ra and j != rb:
                        cov |= masks[j]
                        forbidden[j] = 1
                missing = full & ~cov
                repl = repair(missing, forbidden, .06)
                old = costs[ra] + costs[rb]
                if repl is not None and solution_cost(repl) < old:
                    current.remove(ra)
                    current.remove(rb)
                    current.extend(repl)
                    current = prune(current)
                    current_cost = solution_cost(current)
                    if current_cost < bestcost:
                        best, bestcost = current[:], current_cost
                    improved = True
                    break
        if not improved:
            break

    current = best[:]
    current_cost = bestcost
    iteration = 0
    while time.monotonic() < deadline - .06:
        if len(current) < 3:
            break
        kmax = max(3, min(100, (len(current) * 9) // 10))
        k = rng.randint(2, kmax)
        if rng.random() < .55:
            ranked = costly_marginal_order(current)
            pool = ranked[:max(k, len(ranked)//2)]
            removed = rng.sample(pool, min(k, len(pool)))
        else:
            removed = rng.sample(current, k)
        removed_set = set(removed)
        cov = 0
        forbidden = bytearray(msets)
        for j in current:
            if j not in removed_set:
                cov |= masks[j]
                forbidden[j] = 1
        missing = full & ~cov
        additions = repair(missing, forbidden, rng.choice((.04, .10, .18, .25)), rng.choice((1.0, 1.1, 1.2, 1.3)))
        iteration += 1
        if additions is None:
            continue
        cand = [j for j in current if j not in removed_set] + additions
        cand = prune(cand, randomized=(iteration % 7 == 0))
        cc = solution_cost(cand)
        if cc < bestcost:
            best, bestcost = cand[:], cc
        temp = 12.0 + 27.0 * (1.0 - min(1.0, iteration/100.0))
        if cc < current_cost or rng.random() < math.exp(min(0.0, (current_cost-cc) / temp)):
            current, current_cost = cand, cc
        if iteration % 35 == 0:
            current, current_cost = best[:], bestcost

    return best
