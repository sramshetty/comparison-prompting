import random
import time
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    masks = []
    costs = []
    item_sets = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
                item_sets[x].append(j)
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1
    min_cost = [min((costs[j] for j in js), default=1) for js in item_sets]
    weight_cost_degree = [min_cost[x] / max(1, len(item_sets[x])) for x in range(n)]
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit), 4.0) - 0.16)
    deadline = start + budget
    rng = random.Random((n << 20) ^ m ^ sum(costs))

    def prune(chosen):
        counts = [0] * n
        for j in chosen:
            z = masks[j]
            while z:
                bit = z & -z
                counts[bit.bit_length() - 1] += 1
                z ^= bit
        kept = set(chosen)
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if j in kept and all(counts[x] > 1 for x in sets[j]['items']):
                kept.remove(j)
                for x in sets[j]['items']:
                    counts[x] -= 1
        return list(kept)

    def greedy(noise=0.0, mode=0):
        uncovered = full
        chosen = []
        in_solution = bytearray(m)
        weights = min_cost if mode == 1 else weight_cost_degree
        while uncovered:
            best = -1
            best_score = float('inf')
            for j, mask in enumerate(masks):
                if in_solution[j]:
                    continue
                if mode == 1 or mode == 2:
                    gain = 0.0
                    for x in sets[j]['items']:
                        if uncovered & (1 << x):
                            gain += weights[x]
                else:
                    gain = (mask & uncovered).bit_count()
                if gain:
                    factor = 1.0 + noise * (rng.random() * 2.0 - 1.0) if noise else 1.0
                    score = costs[j] * factor / (gain ** 1.15 if mode == 3 else gain)
                    if score < best_score:
                        best_score = score
                        best = j
            if best < 0:
                return None
            chosen.append(best)
            in_solution[best] = 1
            uncovered &= ~masks[best]
        return prune(chosen)

    def counts_for(chosen):
        counts = [0] * n
        for j in chosen:
            for x in sets[j]['items']:
                counts[x] += 1
        return counts

    def repair(todo, blocked, noise=0.0):
        adds = []
        while todo:
            best = -1
            best_score = float('inf')
            for j, mask in enumerate(masks):
                if blocked[j]:
                    continue
                gain = (mask & todo).bit_count()
                if gain:
                    factor = 1.0 + noise * (rng.random() * 2.0 - 1.0) if noise else 1.0
                    score = costs[j] * factor / (gain ** 1.15)
                    if score < best_score:
                        best_score = score
                        best = j
            if best < 0:
                return None
            adds.append(best)
            blocked[best] = 1
            todo &= ~masks[best]
        return adds

    def one_remove_search(chosen, end_time):
        chosen = prune(chosen)
        while time.monotonic() < end_time:
            counts = counts_for(chosen)
            picked = set(chosen)
            order = sorted(chosen, key=lambda j: costs[j], reverse=True)
            improved = False
            for j in order:
                if time.monotonic() >= end_time:
                    break
                req = 0
                for x in sets[j]['items']:
                    if counts[x] == 1:
                        req |= 1 << x
                if not req:
                    chosen.remove(j)
                    improved = True
                    break
                blocked = bytearray(m)
                for q in picked:
                    blocked[q] = 1
                adds = repair(req, blocked, 0.0)
                if adds is not None and sum(costs[q] for q in adds) < costs[j]:
                    chosen = [q for q in chosen if q != j] + adds
                    chosen = prune(chosen)
                    improved = True
                    break
            if not improved:
                break
        return chosen

    def insert_delete_search(chosen, end_time):
        while time.monotonic() < end_time:
            counts = counts_for(chosen)
            picked = set(chosen)
            reqs = []
            for i in chosen:
                req = 0
                for x in sets[i]['items']:
                    if counts[x] == 1:
                        req |= 1 << x
                if req:
                    reqs.append((i, req))
            best_j = -1
            best_drop = None
            best_gain = 0
            for j, mask in enumerate(masks):
                if j in picked:
                    continue
                saving = 0
                drop = []
                for i, req in reqs:
                    if req & ~mask == 0:
                        saving += costs[i]
                        drop.append(i)
                gain = saving - costs[j]
                if gain > best_gain:
                    best_gain = gain
                    best_j, best_drop = j, drop
            if best_j < 0:
                break
            drop_set = set(best_drop)
            chosen = [i for i in chosen if i not in drop_set]
            chosen.append(best_j)
            chosen = prune(chosen)
        return chosen

    best = None
    best_cost = float('inf')
    construct_until = start + budget * 0.34
    it = 0
    while time.monotonic() < construct_until:
        if it == 0:
            mode, noise = 0, 0.0
        elif it == 1:
            mode, noise = 3, 0.0
        elif it == 2:
            mode, noise = 1, 0.0
        elif it == 3:
            mode, noise = 2, 0.0
        else:
            mode, noise = (3 if rng.random() < 0.35 else 0), 0.02 + 0.15 * rng.random()
        cand = greedy(noise, mode)
        if cand is not None:
            c = sum(costs[j] for j in cand)
            if c < best_cost:
                best, best_cost = cand, c
        it += 1
    if best is None:
        best = greedy(0.0, 0)
        if best is None:
            return list(range(m))
        best_cost = sum(costs[j] for j in best)

    best = one_remove_search(best, deadline - budget * 0.53)
    best = insert_delete_search(best, deadline - budget * 0.49)
    best_cost = sum(costs[j] for j in best)
    current, current_cost = list(best), best_cost
    temp0 = max(8.0, best_cost * 0.018)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        pool = list(current)
        removed = []
        all_counts = counts_for(current)
        badness = {q: costs[q] / max(1, sum(all_counts[x] == 1 for x in sets[q]['items'])) ** 1.2 for q in pool}
        k = rng.choices((5, 10, 20, 30, 45, 60), (15, 20, 24, 20, 13, 8))[0]
        for _ in range(min(k, len(pool))):
            weights = [badness[q] for q in pool]
            pos = rng.choices(range(len(pool)), weights=weights, k=1)[0]
            removed.append(pool.pop(pos))
        blocked = bytearray(m)
        covered = 0
        for q in pool:
            blocked[q] = 1
            covered |= masks[q]
        todo = 0
        for q in removed:
            todo |= masks[q]
        todo &= ~covered
        adds = repair(todo, blocked, 0.03 + 0.12 * rng.random())
        if adds is None:
            continue
        cand = prune(pool + adds)
        cand_cost = sum(costs[q] for q in cand)
        if cand_cost < best_cost:
            best, best_cost = list(cand), cand_cost
            best = one_remove_search(best, min(deadline, time.monotonic() + 0.05))
            best = insert_delete_search(best, min(deadline, time.monotonic() + 0.05))
            best_cost = sum(costs[q] for q in best)
            current, current_cost = list(best), best_cost
        else:
            temp = temp0 * max(0.08, 1.0 - (time.monotonic() - start) / budget)
            delta = cand_cost - current_cost
            if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
                current, current_cost = cand, cand_cost
        if iteration % 30 == 0:
            current, current_cost = list(best), best_cost

    cover = 0
    for j in best:
        cover |= masks[j]
    if cover != full:
        blocked = bytearray(m)
        for j in best:
            blocked[j] = 1
        adds = repair(full & ~cover, blocked, 0.0)
        if adds is None:
            return list(range(m))
        best += adds
    return sorted(best)
