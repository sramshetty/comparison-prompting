import random
import time
import math


def solve(instance, time_limit):
    start = time.monotonic()
    n_univ = instance['universe']
    raw_sets = instance['sets']
    n = len(raw_sets)
    if n_univ <= 0:
        return []

    masks = []
    costs = []
    for s in raw_sets:
        m = 0
        for x in s['items']:
            if 0 <= x < n_univ:
                m |= 1 << x
        masks.append(m)
        costs.append(s['cost'])
    full = (1 << n_univ) - 1

    cheapest = {}
    for i, m in enumerate(masks):
        if m:
            old = cheapest.get(m)
            if old is None or costs[i] < costs[old]:
                cheapest[m] = i
    active = list(cheapest.values())
    if not active:
        return list(range(n))

    incidence = [[] for _ in range(n_univ)]
    for i in active:
        m = masks[i]
        while m:
            bit = m & -m
            incidence[bit.bit_length() - 1].append(i)
            m ^= bit
    rarity = [1.0 / max(1, len(row)) ** 0.5 for row in incidence]
    mean_rarity = sum(rarity) / max(1, n_univ)
    rarity = [w / mean_rarity for w in rarity]

    rng = random.Random(918273)
    try:
        budget = max(0.05, float(time_limit))
    except Exception:
        budget = 4.0
    deadline = start + min(budget * 0.96, budget + 0.65)
    total_budget = max(0.1, deadline - start)
    first_phase_end = start + total_budget * 0.38

    def greedy_cover(initial, forbidden, max_cost=float('inf'), eps=0.0, weighted=False):
        todo = initial
        additions = []
        add_cost = 0
        if weighted:
            gains = [0.0] * n
            bits = todo
            while bits:
                bit = bits & -bits
                item = bit.bit_length() - 1
                w = rarity[item]
                for i in incidence[item]:
                    gains[i] += w
                bits ^= bit
        else:
            gains = [0] * n
            for i in active:
                gains[i] = (masks[i] & todo).bit_count()
        while todo:
            candidates = []
            best_ratio = float('inf')
            for i in active:
                if i in forbidden:
                    continue
                gain = gains[i]
                if gain > 1e-12:
                    ratio = costs[i] / gain
                    candidates.append((i, ratio))
                    if ratio < best_ratio:
                        best_ratio = ratio
            if not candidates:
                return None
            cutoff = best_ratio * (1.0 + eps)
            near = [(i, r) for i, r in candidates if r <= cutoff]
            weights = ([1.0] * len(near) if best_ratio <= 0 else
                       [1.0 / (1.0 + 5.0 * (r / best_ratio - 1.0)) for _, r in near])
            i = rng.choices(near, weights=weights, k=1)[0][0]
            additions.append(i)
            add_cost += costs[i]
            if add_cost > max_cost:
                return None
            newly = masks[i] & todo
            while newly:
                bit = newly & -newly
                item = bit.bit_length() - 1
                decrement = rarity[item] if weighted else 1
                for j in incidence[item]:
                    gains[j] -= decrement
                newly ^= bit
            todo &= ~masks[i]
            forbidden.add(i)
        return additions, add_cost

    best = None
    best_cost = float('inf')
    first = True
    while time.monotonic() < first_phase_end:
        eps = 0.0 if first else rng.uniform(0.01, 0.28)
        first = False
        weighted = rng.random() < 0.15
        result = greedy_cover(full, set(), eps=eps, weighted=weighted)
        if result is not None:
            chosen, value = result
            if value < best_cost:
                best, best_cost = chosen, value

    if best is None:
        result = greedy_cover(full, set(), eps=0.0)
        if result is None:
            return list(range(n))
        best, best_cost = result

    def one_pass(solution):
        selected = set(solution)
        changed = False
        order = sorted(selected, key=lambda i: costs[i], reverse=True)
        for rem in order:
            if time.monotonic() >= deadline:
                break
            if rem not in selected:
                continue
            covered_elsewhere = 0
            for j in selected:
                if j != rem:
                    covered_elsewhere |= masks[j]
            missing = masks[rem] & ~covered_elsewhere
            if not missing:
                selected.remove(rem)
                changed = True
                continue
            forbidden = set(selected)
            forbidden.discard(rem)
            replacement = greedy_cover(missing, forbidden, max_cost=costs[rem] - 1,
                                       eps=0.05)
            if replacement is not None:
                adds, _ = replacement
                selected.remove(rem)
                selected.update(adds)
                changed = True

        return list(selected), sum(costs[i] for i in selected), changed

    while time.monotonic() < deadline:
        candidate, value, changed = one_pass(best)
        if value < best_cost:
            best, best_cost = candidate, value
        if not changed:
            break

    current = list(best)
    current_cost = best_cost
    curset = set(current)
    temperature = max(10.0, best_cost * 0.003)
    while time.monotonic() < deadline:
        k = rng.choices((1, 2, 3, 5, 8, 12, 16), weights=(10, 15, 20, 20, 15, 12, 8), k=1)[0]
        k = min(k, len(current))

        # Prefer sets that are costly relative to the number of elements they uniquely
        # cover; exchanges around such sets are more likely to improve the incumbent.
        element_count = [0] * n_univ
        for i in current:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                element_count[bit.bit_length() - 1] += 1
                bits ^= bit
        unique = {}
        for i in current:
            bits = masks[i]
            u = 0
            while bits:
                bit = bits & -bits
                if element_count[bit.bit_length() - 1] == 1:
                    u += 1
                bits ^= bit
            unique[i] = u
        pool = list(current)
        removed = []
        for _ in range(k):
            if not pool:
                break
            weights = [max(1, costs[i]) ** 0.45 / (max(1, unique[i]) ** 0.85) for i in pool]
            chosen = rng.choices(pool, weights=weights, k=1)[0]
            removed.append(chosen)
            pool.remove(chosen)
        if not removed:
            continue
        remaining = curset.difference(removed)
        covered = 0
        for i in remaining:
            covered |= masks[i]
        missing = full & ~covered
        removed_cost = sum(costs[i] for i in removed)
        repair = greedy_cover(missing, set(remaining), max_cost=removed_cost + temperature,
                              eps=rng.uniform(0.0, 0.18))
        if repair is None:
            temperature = max(2.0, temperature * 0.9995)
            continue
        adds, add_cost = repair
        proposed = remaining.union(adds)
        proposed_cost = current_cost - removed_cost + add_cost
        if proposed_cost < best_cost:
            best = list(proposed)
            best_cost = proposed_cost
            while time.monotonic() < deadline:
                refined, rv, changed = one_pass(best)
                if rv < best_cost:
                    best, best_cost = refined, rv
                if not changed:
                    break
        delta = proposed_cost - current_cost
        if delta <= 0 or rng.random() < 0.25 * math.exp(-max(0.0, delta) / temperature):
            current = list(proposed)
            current_cost = proposed_cost
            curset = proposed
        temperature = max(2.0, temperature * 0.9995)

    return list(best)
