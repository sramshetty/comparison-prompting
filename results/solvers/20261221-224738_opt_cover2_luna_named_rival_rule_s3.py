import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    if not m:
        return []
    masks = []
    costs = [s['cost'] for s in sets]
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.03, float(time_limit) * 0.95)
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs) + 92821) & 0xffffffff)

    def greedy(alpha=0.75, randomized=0.0):
        covered = 0
        chosen = []
        blocked = set()
        divisors = [c ** alpha for c in costs]
        while covered != full:
            missing = full ^ covered
            best = 0.0
            best_i = -1
            cand = []
            for i, mask in enumerate(masks):
                if i in blocked:
                    continue
                gain = (mask & missing).bit_count()
                if not gain:
                    continue
                val = gain / divisors[i]
                if randomized:
                    val *= 1.0 + randomized * (rng.random() * 2.0 - 1.0)
                if val > best:
                    best = val
                    best_i = i
                    cand = [i] if randomized else []
                elif randomized and val >= best * (1.0 - randomized * 0.65):
                    cand.append(i)
            if best_i < 0:
                break
            idx = rng.choice(cand) if randomized and len(cand) > 1 else best_i
            chosen.append(idx)
            blocked.add(idx)
            covered |= masks[idx]
        return chosen, covered

    def complete(base_mask, already, noise=0.0, alpha=0.75):
        covered = base_mask
        chosen = []
        blocked = set(already)
        divisors = [c ** alpha for c in costs]
        while covered != full:
            missing = full ^ covered
            best = 0.0
            best_i = -1
            cand = []
            for i, mask in enumerate(masks):
                if i in blocked:
                    continue
                gain = (mask & missing).bit_count()
                if not gain:
                    continue
                val = gain / divisors[i]
                if noise:
                    val *= 1.0 + noise * (rng.random() * 2 - 1)
                if val > best:
                    best = val
                    best_i = i
                    cand = [i] if noise else []
                elif noise and val >= best * (1.0 - noise * 0.65):
                    cand.append(i)
            if best_i < 0:
                return None
            idx = rng.choice(cand) if noise and len(cand) > 1 else best_i
            blocked.add(idx)
            chosen.append(idx)
            covered |= masks[idx]
        return chosen

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        count = [0] * n
        for i in chosen:
            for x in sets[i]['items']:
                if 0 <= x < n:
                    count[x] += 1
        if any(v == 0 for v in count):
            return chosen
        chosen.sort(key=lambda i: costs[i], reverse=True)
        removed = set()
        for i in chosen:
            items = sets[i]['items']
            if all(count[x] > 1 for x in items):
                removed.add(i)
                for x in items:
                    count[x] -= 1
        return [i for i in chosen if i not in removed]

    def solcost(sol):
        return sum(costs[i] for i in sol)

    # Exact 1->1 and 1->2 exchanges based on elements uniquely covered by each
    # chosen set. These small neighborhoods often improve a greedy cover.
    def exchange(sol):
        sol = list(sol)
        in_sol = set(sol)
        for _ in range(2):
            counts = [0] * n
            for i in sol:
                for x in sets[i]['items']:
                    counts[x] += 1
            private = {}
            for i in sol:
                z = 0
                for x in sets[i]['items']:
                    if counts[x] == 1:
                        z |= 1 << x
                private[i] = z
            changed = False
            for i in sorted(sol, key=lambda x: costs[x], reverse=True):
                target = private[i]
                if not target:
                    continue
                avail = [j for j in range(m) if j not in in_sol and costs[j] < costs[i] and (masks[j] & target)]
                avail.sort(key=lambda j: costs[j])
                if not avail:
                    continue
                replacement = None
                # Cheapest single set covering all private items.
                for j in avail:
                    if costs[j] < costs[i] and target & ~masks[j] == 0:
                        replacement = [j]
                        break
                # Cheapest useful pair among the low-cost candidates.
                if replacement is None:
                    cand = avail[:70]
                    best_pair = None
                    best_pair_cost = costs[i]
                    for p, j in enumerate(cand):
                        cj = costs[j]
                        if cj >= best_pair_cost:
                            break
                        rest = target & ~masks[j]
                        if not rest:
                            best_pair, best_pair_cost = [j], cj
                            break
                        for k in cand[p + 1:]:
                            total = cj + costs[k]
                            if total >= best_pair_cost:
                                break
                            if rest & ~masks[k] == 0:
                                best_pair, best_pair_cost = [j, k], total
                                break
                    replacement = best_pair
                if replacement:
                    sol = [j for j in sol if j != i] + replacement
                    sol = prune(sol)
                    in_sol = set(sol)
                    changed = True
                    break
            if not changed:
                break
        return sol

    best_sol = None
    best_cost = float('inf')
    variants = ((0.72, 0.0), (0.72, .10), (.82, .12), (.65, .12), (.9, .15),
                (.75, .24), (.62, .22), (.85, .25), (.7, .18), (1.0, .20),
                (.58, .10), (.95, .10))
    for alpha, noise in variants:
        if time.monotonic() >= deadline - 0.04:
            break
        sol, cov = greedy(alpha, noise)
        if cov == full:
            sol = prune(sol)
            c = solcost(sol)
            if c < best_cost:
                best_cost, best_sol = c, sol
    if best_sol is None:
        return list(range(m))

    # Invest in direct local exchanges once a good feasible solution exists.
    if time.monotonic() < deadline - .2:
        improved = exchange(best_sol)
        c = solcost(improved)
        if c < best_cost:
            best_sol, best_cost = improved, c

    current = best_sol[:]
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline - 0.015:
        iteration += 1
        if iteration % 120 == 0:
            current = best_sol[:]
            current_cost = best_cost
        k = rng.choices((2, 4, 7, 11, 16, 23, 30), weights=(9, 18, 22, 21, 16, 9, 5))[0]
        k = min(k, max(1, len(current) // 2))
        if len(current) <= 1:
            break
        if rng.random() < 0.8:
            counts = [0] * n
            for si in current:
                for x in sets[si]['items']:
                    counts[x] += 1
            weights = []
            for si in current:
                uniq = sum(1 for x in sets[si]['items'] if counts[x] == 1)
                weights.append((costs[si] ** 1.25) / ((uniq + 1) ** .55))
            removed = set(rng.choices(current, weights=weights, k=k))
            while len(removed) < k:
                removed.add(rng.choice(current))
        else:
            removed = set(rng.sample(current, k))
        remain = [i for i in current if i not in removed]
        base = 0
        for i in remain:
            base |= masks[i]
        noise = rng.choice((0.0, .08, .18, .25)) if iteration % 3 else 0.0
        alpha = rng.choice((.62, .7, .78, .86, .95))
        patch = complete(base, set(remain), noise=noise, alpha=alpha)
        if patch is None:
            continue
        cand = prune(remain + patch)
        c = solcost(cand)
        if c < best_cost:
            best_sol, best_cost = cand, c
            if time.monotonic() < deadline - .18:
                exch = exchange(best_sol)
                ec = solcost(exch)
                if ec < best_cost:
                    best_sol, best_cost = exch, ec
        if c < current_cost:
            current, current_cost = cand, c
        else:
            phase = (iteration % 70) / 70.0
            temp = 24.0 * (1.0 - phase) + 7.0
            if rng.random() < .22 * (2.718281828 ** (-(c - current_cost) / temp)):
                current, current_cost = cand, c
    return best_sol
