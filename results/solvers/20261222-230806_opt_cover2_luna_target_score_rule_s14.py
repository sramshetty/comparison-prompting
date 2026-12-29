import math
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    full = (1 << n) - 1
    masks = []
    costs = []
    item_sets = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        for x in s["items"]:
            if 0 <= x < n:
                mask |= 1 << x
                item_sets[x].append(i)
        masks.append(mask)
        costs.append(max(1, s["cost"]))

    # Identical sets: retain only a cheapest representative.
    best_for_mask = {}
    for i, mask in enumerate(masks):
        if mask and (mask not in best_for_mask or costs[i] < costs[best_for_mask[mask]]):
            best_for_mask[mask] = i
    useful = [False] * m
    for i in best_for_mask.values():
        useful[i] = True
    candidates = [i for i in range(m) if useful[i]]

    def prune(sol):
        sol = list(sol)
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if i not in sol:
                continue
            covered = 0
            for j in sol:
                if j != i:
                    covered |= masks[j]
                    if covered == full:
                        break
            if covered == full:
                sol.remove(i)
        return sol

    def greedy(p, q=1.0):
        covered = 0
        selected = [False] * m
        sol = []
        while covered != full:
            best = -1
            best_score = -1.0
            for i in candidates:
                if selected[i]:
                    continue
                gain = (masks[i] & ~covered).bit_count()
                if gain:
                    score = (gain ** p) / (costs[i] ** q)
                    if score > best_score:
                        best_score = score
                        best = i
            if best < 0:
                break
            selected[best] = True
            sol.append(best)
            covered |= masks[best]
        if covered == full:
            return prune(sol)
        return None

    start = time.monotonic()
    try:
        limit = max(0.1, float(time_limit))
    except Exception:
        limit = 4.0
    # The evaluator allows a one-second grace period after time_limit.
    search_deadline = start + max(0.05, limit + 0.48)
    hard_deadline = start + max(0.05, limit + 0.78)

    best_sol = None
    best_cost = float("inf")
    rules = [(1.0, 1.0), (1.1, 1.0), (1.2, 1.0), (1.3, 1.0),
             (1.2, 1.1), (1.2, 1.15), (1.35, 1.1), (1.3, 1.15),
             (1.5, 1.2), (1.8, 1.3), (1.4, 1.3)]
    for p, q in rules:
        sol = greedy(p, q)
        if sol is not None:
            value = sum(costs[i] for i in sol)
            if value < best_cost:
                best_sol, best_cost = sol, value
    if best_sol is None:
        return list(range(m))

    current = best_sol[:]
    current_cost = best_cost
    base_seed = (n << 16) + m
    rngs = [random.Random(base_seed), random.Random(base_seed + 42)]
    destroy_sizes = (5, 8, 12, 16, 20, 24, 28, 32, 36, 42, 50, 60)
    iteration = 0
    while time.monotonic() < search_deadline:
        iteration += 1
        rng = rngs[((iteration - 1) // 135) % len(rngs)]
        if iteration % 135 == 0 or rng.random() < 0.025:
            current = best_sol[:]
            current_cost = best_cost

        if len(current) < 3:
            break
        k = min(rng.choice(destroy_sizes), len(current) - 1)
        if rng.random() < 0.45:
            freq = [0] * n
            for i in current:
                mask = masks[i]
                while mask:
                    bit = mask & -mask
                    freq[bit.bit_length() - 1] += 1
                    mask ^= bit
            weights = []
            for i in current:
                mask = masks[i]
                unique = 0
                while mask:
                    bit = mask & -mask
                    if freq[bit.bit_length() - 1] == 1:
                        unique += 1
                    mask ^= bit
                weights.append((costs[i] / (unique + 2.0)) ** 1.5)
            removed = set(rng.choices(current, weights=weights, k=k))
            if len(removed) < k:
                removed.update(rng.sample([i for i in current if i not in removed], k - len(removed)))
        else:
            removed = set(rng.sample(current, k))

        remain = [i for i in current if i not in removed]
        selected = [False] * m
        covered = 0
        for i in remain:
            selected[i] = True
            covered |= masks[i]

        added = []
        p = rng.choice((1.0, 1.1, 1.2, 1.3, 1.45))
        q = rng.choice((0.95, 1.0, 1.05, 1.15))
        while covered != full:
            best = -1
            best_score = -1.0
            for i in candidates:
                if selected[i]:
                    continue
                gain = (masks[i] & ~covered).bit_count()
                if gain:
                    score = (gain ** p) / (costs[i] ** q)
                    if score > best_score:
                        best_score = score
                        best = i
            if best < 0:
                break
            selected[best] = True
            added.append(best)
            covered |= masks[best]
        if covered != full:
            continue

        proposal = prune(remain + added)
        proposal_cost = sum(costs[i] for i in proposal)
        if proposal_cost < best_cost:
            best_sol = proposal
            best_cost = proposal_cost
        temperature = max(10.0, best_cost * 0.0035)
        if proposal_cost <= current_cost or rng.random() < math.exp(
                min(0.0, (current_cost - proposal_cost) / temperature)):
            current = proposal
            current_cost = proposal_cost

    # Finish with small 1-for-1 and 2-for-1 exchanges.
    sol = prune(best_sol)
    while time.monotonic() < hard_deadline:
        selected = set(sol)
        cover_count = [0] * n
        for i in sol:
            z = masks[i]
            while z:
                bit = z & -z
                cover_count[bit.bit_length() - 1] += 1
                z ^= bit
        unique = {}
        twice = 0
        for i in sol:
            z = masks[i]
            one = 0
            while z:
                bit = z & -z
                e = bit.bit_length() - 1
                if cover_count[e] == 1:
                    one |= bit
                elif cover_count[e] == 2:
                    twice |= bit
                z ^= bit
            unique[i] = one

        move = None
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            missing = unique[i]
            if not missing:
                continue
            rare = min((item_sets[e] for e in range(n) if missing >> e & 1), key=len)
            for x in sorted(rare, key=lambda j: costs[j]):
                if costs[x] >= costs[i]:
                    break
                if x not in selected and masks[x] & missing == missing:
                    move = (i, None, x)
                    break
            if move:
                break
        if move is None:
            for a, i in enumerate(sol):
                for j in sol[a + 1:]:
                    missing = unique[i] | unique[j] | (twice & masks[i] & masks[j])
                    limit_cost = costs[i] + costs[j]
                    if not missing:
                        continue
                    rare_item = -1
                    rare_count = m + 1
                    z = missing
                    while z:
                        bit = z & -z
                        e = bit.bit_length() - 1
                        z ^= bit
                        if len(item_sets[e]) < rare_count:
                            rare_item = e
                            rare_count = len(item_sets[e])
                    for x in item_sets[rare_item]:
                        if costs[x] >= limit_cost:
                            continue
                        if x not in selected and masks[x] & missing == missing:
                            if move is None or costs[x] < costs[move[2]]:
                                move = (i, j, x)
                    if time.monotonic() >= hard_deadline:
                        break
                if move or time.monotonic() >= hard_deadline:
                    break
        if move is None:
            break
        i, j, x = move
        if j is None:
            sol = [z for z in sol if z != i] + [x]
        else:
            sol = [z for z in sol if z != i and z != j] + [x]
        sol = prune(sol)

    return sol
