import time
import random


def solve(instance, time_limit):
    n_univ = instance['universe']
    raw = instance['sets']
    n = len(raw)
    if n == 0:
        return []

    masks = []
    costs = []
    item_sets = []
    for s in raw:
        m = 0
        its = s['items']
        for x in its:
            m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])
        item_sets.append(its)
    full = (1 << n_univ) - 1
    deadline = time.monotonic() + max(0.05, min(float(time_limit), 3.72))
    rng = random.Random(2024)

    # Remove dominated sets (a cheaper superset is always at least as useful).
    active = [True] * n
    order_size = sorted(range(n), key=lambda i: (costs[i], -masks[i].bit_count()))
    by_item = [[] for _ in range(n_univ)]
    for i, its in enumerate(item_sets):
        for x in its:
            by_item[x].append(i)
    for i in order_size:
        if not active[i] or not masks[i]:
            active[i] = False
            continue
        anchor = min(item_sets[i], key=lambda x: len(by_item[x])) if item_sets[i] else -1
        if anchor < 0:
            continue
        mi = masks[i]
        ci = costs[i]
        size_i = mi.bit_count()
        for j in by_item[anchor]:
            if j == i or not active[j] or costs[j] > ci or masks[j].bit_count() < size_i:
                continue
            if (mi & masks[j]) == mi:
                active[i] = False
                break

    cand = [i for i in range(n) if active[i] and masks[i]]
    if not cand:
        return list(range(n))

    def prune(sel):
        sel = list(dict.fromkeys(sel))
        counts = [0] * n_univ
        for i in sel:
            for x in item_sets[i]:
                counts[x] += 1
        changed = True
        while changed:
            changed = False
            for i in sorted(sel, key=lambda k: costs[k], reverse=True):
                if all(counts[x] > 1 for x in item_sets[i]):
                    sel.remove(i)
                    for x in item_sets[i]:
                        counts[x] -= 1
                    changed = True
        return sel

    def solcost(sel):
        return sum(costs[i] for i in sel)

    def greedy(alpha=1.0, noise=0.0, target=None):
        uncovered = full if target is None else target
        selected = []
        perturb = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(n)] if noise else None
        while uncovered:
            best_score = -1.0
            best = -1
            for i in cand:
                gain = (masks[i] & uncovered).bit_count()
                if gain == 0:
                    continue
                score = gain / (costs[i] ** alpha)
                if perturb is not None:
                    score *= perturb[i]
                if score > best_score:
                    best_score = score
                    best = i
            if best < 0:
                return None
            selected.append(best)
            uncovered &= ~masks[best]
        return prune(selected)

    def counts_for(sel):
        cnt = [0] * n_univ
        for i in sel:
            for x in item_sets[i]:
                cnt[x] += 1
        return cnt


    best_sel = None
    best_cost = float('inf')
    params = [(1.0, 0.0), (1.0, .015), (.95, .02), (1.05, .02), (.9, .04), (1.1, .04)]
    for a, noise in params:
        if time.monotonic() >= deadline - .08:
            break
        s = greedy(a, noise)
        if s is not None:
            c = solcost(s)
            if c < best_cost:
                best_sel, best_cost = s, c
    if best_sel is None:
        return list(range(n))

    starts = [best_sel]
    seen = {tuple(sorted(best_sel))}
    for a, noise in [(1.0, .03), (.94, .05), (1.07, .05), (.88, .08)]:
        if time.monotonic() >= deadline - .12:
            break
        q = greedy(a, noise)
        if q is not None:
            key = tuple(sorted(q))
            if key not in seen:
                seen.add(key)
                starts.append(q)
                c = solcost(q)
                if c < best_cost:
                    best_sel, best_cost = q, c

    # Deterministic one-to-many exchanges.
    for start in starts:
        sel = list(start)
        for _round in range(3):
            if time.monotonic() >= deadline - .04:
                break
            counts = counts_for(sel)
            improved = False
            for old in sorted(sel, key=lambda i: costs[i], reverse=True):
                if time.monotonic() >= deadline - .04:
                    break
                need = 0
                for x in item_sets[old]:
                    if counts[x] == 1:
                        need |= 1 << x
                if not need:
                    continue
                local_best = None
                local_cost = costs[old]
                for alpha in (1.0, .9, 1.1):
                    rem = need
                    added = []
                    used = set(sel)
                    used.discard(old)
                    while rem:
                        bi = -1
                        bs = -1.0
                        for j in cand:
                            if j in used:
                                continue
                            gain = (masks[j] & rem).bit_count()
                            if gain:
                                sc = gain / (costs[j] ** alpha)
                                if sc > bs:
                                    bs, bi = sc, j
                        if bi < 0:
                            added = []
                            break
                        added.append(bi)
                        used.add(bi)
                        rem &= ~masks[bi]
                        if solcost(added) >= local_cost:
                            added = []
                            break
                    if added:
                        ac = solcost(added)
                        if ac < local_cost:
                            local_cost, local_best = ac, added
                if local_best is not None:
                    sel.remove(old)
                    sel.extend(local_best)
                    sel = prune(sel)
                    c = solcost(sel)
                    if c < best_cost:
                        best_sel, best_cost = list(sel), c
                    improved = True
                    break
            if not improved:
                break

    # Iterated destroy-and-repair. Removing a small random group of selected
    # sets and greedily covering the holes explores exchanges that one-for-many
    # local search cannot reach. A mild annealing acceptance criterion helps
    # traverse plateaus; the best solution is always retained separately.
    current = list(best_sel)
    current_cost = best_cost
    it = 0
    while time.monotonic() < deadline - .025:
        it += 1
        # Usually destroy a small neighborhood; occasional larger shakes escape
        # local minima. Bias some selections toward expensive sets.
        if rng.random() < .82:
            d = 1 + int(rng.random() ** 1.5 * min(10, max(1, len(current) // 7)))
        else:
            d = min(len(current), rng.randint(7, 22))
        if not current:
            break
        d = min(d, len(current))
        if rng.random() < .9:
            # Remove sets with a poor unique-coverage contribution per dollar.
            cc = counts_for(current)
            def weak(i):
                unique = sum(1 for x in item_sets[i] if cc[x] == 1)
                return unique / max(1, costs[i])
            ranked = sorted(current, key=weak)
            pool = ranked[:max(d, min(len(ranked), d + 3))]
            removed = rng.sample(pool, min(d, len(pool)))
        else:
            removed = rng.sample(current, d)
        removed_set = set(removed)
        keep = [i for i in current if i not in removed_set]
        covered = 0
        for i in keep:
            covered |= masks[i]
        missing = full & ~covered
        # Repair the missing part with a randomized greedy order.
        alpha = rng.choice((.88, .94, 1.0, 1.06, 1.12))
        noise = rng.choice((.0, .025, .05, .08, .12, .18))
        perturb = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(n)] if noise else None
        def repair(pool):
            add = []
            rem = missing
            while rem:
                bi = -1
                bs = -1.0
                for j in pool:
                    gain = (masks[j] & rem).bit_count()
                    if gain:
                        sc = gain / (costs[j] ** alpha)
                        if perturb is not None:
                            sc *= perturb[j]
                        if sc > bs:
                            bs, bi = sc, j
                if bi < 0:
                    return None
                add.append(bi)
                rem &= ~masks[bi]
            return add
        # Refill the holes; nearby sets may legitimately be selected again if
        # they are the cheapest way to maintain coverage.
        add = repair(cand)
        if add is None:
            continue
        trial = prune(keep + add)
        tc = solcost(trial)
        if tc < best_cost:
            best_sel, best_cost = trial, tc
        # Temperature gradually cools, then resets so the search can continue
        # exploring around a different local minimum.
        temp = 90.0 * max(.18, 1.0 - (it % 160) / 190.0)
        if tc <= current_cost or rng.random() < (2.718281828 ** (-(tc-current_cost) / temp)):
            current, current_cost = trial, tc
        if it % 90 == 0 and rng.random() < .65:
            current, current_cost = list(best_sel), best_cost

    return sorted(set(best_sel))
