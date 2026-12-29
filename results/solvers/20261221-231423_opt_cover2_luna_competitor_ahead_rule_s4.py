import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    full = (1 << u) - 1
    costs = [s['cost'] for s in sets]

    masks = []
    items = []
    by_element = [[] for _ in range(u)]
    for i, s in enumerate(sets):
        xs = s['items']
        items.append(xs)
        m = 0
        for x in xs:
            m |= 1 << x
            by_element[x].append(i)
        masks.append(m)

    start = time.monotonic()
    # The runner allows a one-second grace period after time_limit. Keep a
    # substantial margin even when using most of it for local search.
    budget = max(0.1, min(float(time_limit) * 1.10, float(time_limit) + 0.55))
    deadline = start + budget
    rng = random.Random(5)

    degree = [len(v) for v in by_element]
    min_cost = [min(costs[i] for i in v) if v else 1.0 for v in by_element]
    weight_profiles = [[1.0] * u]
    for power in (0.5, 0.85, 1.15):
        w = [max(0.1, min_cost[x] ** power) for x in range(u)]
        avg = sum(w) / u
        weight_profiles.append([z / avg for z in w])
    w = [degree[x] ** -0.5 for x in range(u)]
    avg = sum(w) / u
    weight_profiles.append([z / avg for z in w])

    def greedy(alpha, weights, noise):
        # Incremental weighted marginal gains allow useful item priorities without
        # repeatedly traversing every candidate set's items.
        gains = [sum(weights[x] for x in xs) for xs in items]
        active = bytearray([1]) * n
        seen = bytearray(u)
        covered = 0
        chosen = []
        while covered < u:
            vals = []
            bestval = float('inf')
            best = -1
            for i, gain in enumerate(gains):
                if active[i] and gain > 1e-9:
                    val = costs[i] / (gain ** alpha)
                    if val < bestval:
                        bestval, best = val, i
                    if noise:
                        vals.append((val, i))
            if best < 0:
                break
            if noise:
                cutoff = bestval * (1.0 + noise)
                pool = [i for val, i in vals if val <= cutoff]
                if pool:
                    best = rng.choice(pool)
            active[best] = 0
            chosen.append(best)
            m = masks[best]
            while m:
                bit = m & -m
                x = bit.bit_length() - 1
                m ^= bit
                if not seen[x]:
                    seen[x] = 1
                    covered += 1
                    wx = weights[x]
                    for j in by_element[x]:
                        gains[j] -= wx
        return chosen

    def prune(chosen):
        selected = set(chosen)
        count = [0] * u
        for i in selected:
            for x in items[i]:
                count[x] += 1
        for i in sorted(selected, key=lambda j: costs[j], reverse=True):
            if i in selected and all(count[x] > 1 for x in items[i]):
                selected.remove(i)
                for x in items[i]:
                    count[x] -= 1
        return list(selected)

    def total_cost(chosen):
        return sum(costs[i] for i in chosen)

    best_sol = None
    best_cost = float('inf')
    # Diverse greedy constructions with a mildly superlinear marginal exponent.
    init_deadline = start + min(1.1, budget * 0.31)
    trial = 0
    alphas = (1.0, 1.08, 1.16, 1.24, 1.32)
    noises = (0.0, 0.015, 0.035, 0.07, 0.12)
    while time.monotonic() < init_deadline or best_sol is None:
        trial += 1
        profile = (trial - 1) % len(weight_profiles)
        alpha = alphas[(trial - 1) % len(alphas)]
        noise = noises[(trial // 2) % len(noises)]
        cand = prune(greedy(alpha, weight_profiles[profile], noise))
        val = total_cost(cand)
        if val < best_cost:
            best_sol, best_cost = cand, val
        if time.monotonic() >= deadline:
            break

    if best_sol is None:
        return []

    # Large-neighborhood simulated repair: remove several chosen sets, then greedily
    # rebuild the uncovered portion. Uphill moves help escape ordinary greedy minima.
    current = best_sol[:]
    current_cost = best_cost
    anneal_start = time.monotonic()
    while time.monotonic() < deadline - min(0.25, budget * 0.08):
        elapsed = time.monotonic() - anneal_start
        phase = (elapsed % 0.35) / 0.35
        temperature = 2.0 + 24.0 * (1.0 - phase)
        k = rng.choice((2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40))
        removed = rng.sample(current, min(k, len(current)))
        removed_set = set(removed)
        keep = [i for i in current if i not in removed_set]
        count = [0] * u
        for i in keep:
            for x in items[i]:
                count[x] += 1
        uncovered = 0
        for x, c in enumerate(count):
            if c == 0:
                uncovered |= 1 << x
        used = set(keep)
        added = []
        while uncovered:
            bi = -1
            bv = float('inf')
            for i, m in enumerate(masks):
                if i not in used:
                    gain = (m & uncovered).bit_count()
                    if gain:
                        val = costs[i] / (gain ** 1.12)
                        if val < bv:
                            bv, bi = val, i
            if bi < 0:
                break
            added.append(bi)
            used.add(bi)
            uncovered &= ~masks[bi]
        if uncovered:
            continue
        cand = prune(keep + added)
        val = total_cost(cand)
        delta = val - current_cost
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            current, current_cost = cand, val
        if val < best_cost:
            best_sol, best_cost = cand, val

    # Best one-for-one exchanges on elements currently covered uniquely.
    while time.monotonic() < deadline - 0.01:
        selected = set(best_sol)
        count = [0] * u
        for i in selected:
            for x in items[i]:
                count[x] += 1
        best_move = None
        best_saving = 0
        for i in selected:
            deficit = 0
            for x in items[i]:
                if count[x] == 1:
                    deficit |= 1 << x
            if not deficit:
                continue
            bits = deficit
            rare = None
            rare_len = n + 1
            while bits:
                bit = bits & -bits
                x = bit.bit_length() - 1
                if len(by_element[x]) < rare_len:
                    rare_len, rare = len(by_element[x]), x
                bits ^= bit
            if rare is None:
                continue
            for j in by_element[rare]:
                if j not in selected and costs[i] - costs[j] > best_saving and (masks[j] & deficit) == deficit:
                    best_saving = costs[i] - costs[j]
                    best_move = (i, j)
        if best_move is None:
            break
        i, j = best_move
        selected.remove(i)
        selected.add(j)
        best_sol = prune(list(selected))
        best_cost = total_cost(best_sol)

    # Best-improvement 2-to-1 set exchanges.
    while time.monotonic() < deadline - 0.01:
        selected = set(best_sol)
        count = [0] * u
        for i in selected:
            for x in items[i]:
                count[x] += 1
        singles = {}
        for i in selected:
            uniq = 0
            m = masks[i]
            while m:
                bit = m & -m
                x = bit.bit_length() - 1
                if count[x] == 1:
                    uniq |= bit
                m ^= bit
            singles[i] = uniq
        doubles = 0
        for x, c in enumerate(count):
            if c == 2:
                doubles |= 1 << x

        best_move = None
        best_saving = 0
        chosen_list = list(selected)
        for ai in range(len(chosen_list)):
            i = chosen_list[ai]
            mi = masks[i]
            for bj in range(ai + 1, len(chosen_list)):
                j = chosen_list[bj]
                deficit = singles[i] | singles[j] | (mi & masks[j] & doubles)
                if not deficit:
                    continue
                # Probe replacements through the rarest deficient element.
                bits = deficit
                rare = None
                rare_len = n + 1
                while bits:
                    bit = bits & -bits
                    x = bit.bit_length() - 1
                    ln = len(by_element[x])
                    if ln < rare_len:
                        rare_len, rare = ln, x
                        if ln <= 1:
                            break
                    bits ^= bit
                if rare is None:
                    continue
                old_cost = costs[i] + costs[j]
                for kidx in by_element[rare]:
                    if kidx == i or kidx == j:
                        continue
                    add_cost = 0 if kidx in selected else costs[kidx]
                    saving = old_cost - add_cost
                    if saving > best_saving and (masks[kidx] & deficit) == deficit:
                        best_saving = saving
                        best_move = (i, j, kidx)
        if best_move is None:
            break
        i, j, kidx = best_move
        selected.remove(i)
        selected.remove(j)
        selected.add(kidx)
        best_sol = prune(list(selected))
        best_cost = total_cost(best_sol)

    return list(best_sol)
