import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    by_item = [[] for _ in range(u)]
    for i, it in enumerate(items):
        m = 0
        for x in it:
            m |= 1 << x
            by_item[x].append(i)
        masks.append(m)

    rng = random.Random((u * 1000003 + n * 9176 + sum(costs)) & 0xffffffff)
    start = time.monotonic()
    deadline = start + max(0.05, min(time_limit * 1.06, time_limit + 0.28))
    all_ids = list(range(n))

    def relevant_ids(bits):
        if bits.bit_count() > u // 3:
            return all_ids
        ids = set()
        while bits:
            b = bits & -bits
            ids.update(by_item[b.bit_length() - 1])
            bits ^= b
        return list(ids)

    def greedy(uncovered, forbidden=None, eps=0.0, alpha=1.0, candidates=None):
        if forbidden is None:
            forbidden = set()
        if candidates is None:
            candidates = all_ids
        added = []
        while uncovered:
            best = float('inf')
            opts = []
            for j in candidates:
                if j in forbidden:
                    continue
                gain = (masks[j] & uncovered).bit_count()
                if not gain:
                    continue
                ratio = costs[j] / (gain ** alpha)
                if ratio < best:
                    best = ratio
                    opts = [(j, ratio)]
                elif eps and ratio <= best * (1.0 + eps):
                    opts.append((j, ratio))
            if best == float('inf'):
                return None
            if eps and len(opts) > 1:
                weights = [1.0 / ((r / best) ** 5) for _, r in opts]
                pick = rng.choices(opts, weights=weights, k=1)[0][0]
            else:
                pick = opts[0][0]
            added.append(pick)
            forbidden.add(pick)
            uncovered &= ~masks[pick]
        return added

    def prune(sol):
        sol = list(dict.fromkeys(sol))
        counts = [0] * u
        for i in sol:
            for x in items[i]:
                counts[x] += 1
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if i not in sol:
                continue
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                sol.remove(i)
        return sol

    def solcost(sol):
        return sum(costs[i] for i in sol)

    allbits = (1 << u) - 1
    s1 = prune(greedy(allbits, set(), 0.0, 1.0))
    s2 = prune(greedy(allbits, set(), 0.0, 1.1))
    best_sol = s1 if solcost(s1) <= solcost(s2) else s2
    best_cost = solcost(best_sol)

    def construct(eps, alpha):
        s = greedy(allbits, set(), eps, alpha)
        return None if s is None else prune(s)

    def perturb(base, q):
        rem = set(rng.sample(base, min(q, len(base))))
        keep = [i for i in base if i not in rem]
        cover = 0
        for i in keep:
            cover |= masks[i]
        unc = allbits & ~cover
        add = greedy(unc, set(keep), rng.choice((0.0, 0.02, 0.05, 0.08)),
                     rng.choice((1.0, 1.08, 1.15)), relevant_ids(unc))
        return None if add is None else prune(keep + add)

    def exchange(sol):
        counts = [0] * u
        for i in sol:
            for x in items[i]:
                counts[x] += 1
        unique = []
        target = 0
        for i in sol:
            um = 0
            for x in items[i]:
                if counts[x] == 1:
                    um |= 1 << x
            unique.append((i, um))
            target |= um
        if not target:
            return None
        selected = set(sol)
        best_saving = 0
        best_j = -1
        best_drop = None
        for j in relevant_ids(target):
            if j in selected:
                continue
            mj = masks[j]
            saving = -costs[j]
            drop = []
            for i, um in unique:
                if um and not (um & ~mj):
                    saving += costs[i]
                    drop.append(i)
            if saving <= best_saving:
                continue
            drops = set(drop)
            cover = mj
            for i in sol:
                if i not in drops:
                    cover |= masks[i]
            if cover == allbits:
                best_saving, best_j, best_drop = saving, j, drop
        if best_j < 0:
            return None
        drops = set(best_drop)
        return prune([i for i in sol if i not in drops] + [best_j])

    def swap_improve(sol, max_accept=4):
        sol = list(sol)
        current = solcost(sol)
        accepted = 0
        while accepted < max_accept and time.monotonic() < deadline:
            ex = exchange(sol)
            if ex is not None and solcost(ex) < current:
                sol, current = ex, solcost(ex)
                accepted += 1
                continue
            counts = [0] * u
            for i in sol:
                for x in items[i]:
                    counts[x] += 1
            changed = False
            for i in sorted(sol, key=lambda j: costs[j], reverse=True):
                if time.monotonic() >= deadline:
                    break
                unique = 0
                for x in items[i]:
                    if counts[x] == 1:
                        unique |= 1 << x
                if not unique:
                    trial = [j for j in sol if j != i]
                    val = solcost(trial)
                    if val < current:
                        sol, current, changed = trial, val, True
                        accepted += 1
                        break
                    continue
                base = [j for j in sol if j != i]
                add = greedy(unique, set(base) | {i}, 0.0, 1.0, relevant_ids(unique))
                if add is None:
                    continue
                trial = prune(base + add)
                val = solcost(trial)
                if val < current:
                    sol, current, changed = trial, val, True
                    accepted += 1
                    break
            if not changed:
                break
        return sol

    best_sol = swap_improve(best_sol, 8)
    best_cost = solcost(best_sol)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 3 == 0:
            q = rng.randint(3, max(3, min(28, len(best_sol) // 4)))
            cand = perturb(best_sol, q)
            if cand is not None:
                cand = swap_improve(cand, 4)
        else:
            eps = rng.choice((0.0, 0.008, 0.02, 0.04, 0.07))
            alpha = rng.choice((1.0, 1.04, 1.08, 1.12, 1.18))
            cand = construct(eps, alpha)
            if cand is not None and solcost(cand) <= best_cost * 1.015:
                cand = swap_improve(cand, 3)
        if cand is None:
            continue
        c = solcost(cand)
        if c < best_cost:
            best_sol, best_cost = cand, c

    covered = 0
    for i in best_sol:
        covered |= masks[i]
    return best_sol if covered == allbits else s1
