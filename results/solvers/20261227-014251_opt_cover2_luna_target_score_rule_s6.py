import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for its in items:
        mask = 0
        for x in its:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
    allmask = (1 << n) - 1
    incidence = [[] for _ in range(n)]
    for j, its in enumerate(items):
        for x in its:
            if 0 <= x < n:
                incidence[x].append(j)
    start = time.monotonic()
    deadline = start + max(0.15, min(float(time_limit), 3.72))
    rng = random.Random((n << 16) ^ m ^ sum(costs))

    def greedy(slack, power=1.0, noise=0.0):
        uncovered = allmask
        chosen = []
        in_chosen = bytearray(m)
        if noise:
            perturbed = [c * rng.uniform(1.0 - noise, 1.0 + noise) for c in costs]
        else:
            perturbed = costs
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for j in range(m):
                if in_chosen[j]:
                    continue
                gain = (masks[j] & uncovered).bit_count()
                if not gain:
                    continue
                ratio = perturbed[j] / (gain ** power)
                if ratio < best_ratio:
                    best_ratio = ratio
                    candidates = [(j, ratio)]
                elif slack and ratio <= best_ratio * (1.0 + slack):
                    candidates.append((j, ratio))
            if not candidates:
                return chosen
            if slack:
                weights = [1.0 / (r / best_ratio) ** 2 for _, r in candidates]
                j = rng.choices([q for q, _ in candidates], weights=weights, k=1)[0]
            else:
                j = candidates[0][0]
            in_chosen[j] = 1
            chosen.append(j)
            uncovered &= ~masks[j]
        return chosen

    def clean(chosen):
        chosen = list(dict.fromkeys(chosen))
        cov = [0] * n
        for j in chosen:
            for x in items[j]:
                cov[x] += 1
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if all(cov[x] > 1 for x in items[j]):
                for x in items[j]:
                    cov[x] -= 1
                chosen.remove(j)
        return chosen

    def total(chosen):
        return sum(costs[j] for j in chosen)

    def improve(chosen, max_rounds=2):
        chosen = clean(chosen)
        for _ in range(max_rounds):
            if time.monotonic() > deadline - 0.025:
                break
            chosen_set = set(chosen)
            cov = [0] * n
            for j in chosen:
                for x in items[j]:
                    cov[x] += 1
            best_move = None
            best_save = 0
            for old in chosen:
                if time.monotonic() > deadline - 0.025:
                    break
                target = 0
                for x in items[old]:
                    if cov[x] == 1:
                        target |= 1 << x
                if not target:
                    best_move = (old, [])
                    best_save = costs[old]
                    break
                remain = target
                added = []
                add_cost = 0
                direct = None
                used = set(chosen_set)
                while remain and add_cost < costs[old]:
                    b_ratio = float('inf')
                    b_idx = -1
                    for j in range(m):
                        if j in used:
                            continue
                        overlap = masks[j] & target
                        if overlap == target and costs[j] < costs[old]:
                            if direct is None or costs[j] < costs[direct]:
                                direct = j
                        gain = (masks[j] & remain).bit_count()
                        if gain:
                            ratio = costs[j] / (gain ** 1.08)
                            if ratio < b_ratio:
                                b_ratio = ratio
                                b_idx = j
                    if b_idx < 0:
                        break
                    add_cost += costs[b_idx]
                    if add_cost >= costs[old]:
                        break
                    added.append(b_idx)
                    used.add(b_idx)
                    remain &= ~masks[b_idx]
                if direct is not None and costs[old] - costs[direct] > best_save:
                    best_save = costs[old] - costs[direct]
                    best_move = (old, [direct])
                if not remain and add_cost < costs[old]:
                    saving = costs[old] - add_cost
                    if saving > best_save:
                        best_save = saving
                        best_move = (old, added)
            if best_move is None:
                break
            old, added = best_move
            chosen.remove(old)
            chosen.extend(added)
            chosen = clean(chosen)
        return chosen

    def improve_pairs(chosen, rounds=2):
        chosen = clean(chosen)
        for _ in range(rounds):
            if time.monotonic() > deadline - 0.05:
                break
            selected = set(chosen)
            cov = [0] * n
            for j in chosen:
                for x in items[j]:
                    cov[x] += 1
            best = None
            best_save = 0
            L = len(chosen)
            for ai in range(L):
                a = chosen[ai]
                ma = masks[a]
                for bi in range(ai + 1, L):
                    b = chosen[bi]
                    mb = masks[b]
                    limit = costs[a] + costs[b] - best_save
                    if limit <= 0:
                        continue
                    target = 0
                    for x in items[a]:
                        cnt_remove = 2 if ((mb >> x) & 1) else 1
                        if cov[x] == cnt_remove:
                            target |= 1 << x
                    for x in items[b]:
                        if (ma >> x) & 1:
                            continue
                        if cov[x] == 1:
                            target |= 1 << x
                    if not target:
                        save = costs[a] + costs[b]
                        if save > best_save:
                            best_save = save
                            best = (a, b, None)
                        continue
                    # Any complete replacement must contain every target item;
                    # use the rarest such item to scan a short candidate list.
                    titems = []
                    z = target
                    while z:
                        bit = z & -z
                        titems.append(bit.bit_length() - 1)
                        z ^= bit
                    rare = min(titems, key=lambda x: len(incidence[x]))
                    for j in incidence[rare]:
                        if j in selected or costs[j] >= limit:
                            continue
                        if (masks[j] & target) == target:
                            save = costs[a] + costs[b] - costs[j]
                            if save > best_save:
                                best_save = save
                                best = (a, b, j)
            if best is None:
                break
            a, b, j = best
            chosen.remove(a)
            chosen.remove(b)
            if j is not None:
                chosen.append(j)
            chosen = clean(chosen)
        return chosen

    def destroy_repair(chosen, k):
        cov = [0] * n
        for j in chosen:
            for x in items[j]:
                cov[x] += 1
        removed = rng.sample(chosen, min(k, len(chosen)))
        removed_count = {}
        for j in removed:
            for x in items[j]:
                removed_count[x] = removed_count.get(x, 0) + 1
        target = 0
        for x, c in removed_count.items():
            if cov[x] == c:
                target |= 1 << x
        remset = set(removed)
        retained = [j for j in chosen if j not in remset]
        if not target:
            return clean(retained)
        remain = target
        added = []
        used = set(retained)
        while remain:
            best_ratio = float('inf')
            best_j = -1
            for j in range(m):
                if j in used:
                    continue
                gain = (masks[j] & remain).bit_count()
                if gain:
                    r = costs[j] / (gain ** 1.08)
                    if r < best_ratio:
                        best_ratio = r
                        best_j = j
            if best_j < 0:
                return chosen
            added.append(best_j)
            used.add(best_j)
            remain &= ~masks[best_j]
        return clean(retained + added)

    # Explore both conventional and slightly coverage-favoring greedy rules.
    best = None
    best_cost = float('inf')
    pool = []
    config = [
        (1.00, 0.04, 0.00), (1.10, 0.06, 0.00), (1.18, 0.08, 0.00),
        (1.24, 0.10, 0.00), (1.12, 0.12, 0.08), (1.20, 0.08, 0.12),
        (1.05, 0.16, 0.10), (1.15, 0.05, 0.18), (1.00, 0.10, 0.12),
    ]
    # One run per config followed by random restarts around the stronger settings.
    for p, slack, noise in config:
        if time.monotonic() > deadline - 1.8:
            break
        cand = clean(greedy(slack, p, noise))
        c = total(cand)
        pool.append((c, cand))
        if c < best_cost:
            best, best_cost = cand, c
    r = 0
    while time.monotonic() < start + 1.45 and time.monotonic() < deadline - 1.8:
        p = (1.02, 1.08, 1.14, 1.20, 1.25)[r % 5]
        slack = (0.025, 0.05, 0.08, 0.12, 0.17)[(r // 2) % 5]
        noise = (0.0, 0.06, 0.12)[r % 3]
        cand = clean(greedy(slack, p, noise))
        c = total(cand)
        pool.append((c, cand))
        if c < best_cost:
            best, best_cost = cand, c
        r += 1

    pool.sort(key=lambda z: z[0])
    optimized = []
    seen = set()
    for _, cand in pool[:8]:
        key = tuple(sorted(cand))
        if key in seen:
            continue
        seen.add(key)
        cand = improve(cand, 2)
        c = total(cand)
        optimized.append((c, cand))
        if c < best_cost:
            best, best_cost = cand, c
        if time.monotonic() > deadline - 0.85:
            break
    for c, cand in optimized:
        if c < best_cost:
            best, best_cost = cand, c
    if best is None:
        best = clean(greedy(0.0))
        best_cost = total(best)

    best = improve_pairs(best, 5)
    best_cost = total(best)
    current, current_cost = best, best_cost
    attempt = 0
    while time.monotonic() < deadline - 0.05:
        r = rng.random()
        k = 1 if r < .30 else (2 if r < .58 else (3 if r < .78 else (4 if r < .90 else 6)))
        cand = destroy_repair(current, k)
        c = total(cand)
        if c < best_cost:
            if attempt % 15 == 0 and time.monotonic() < deadline - 0.25:
                cand = improve_pairs(cand, 1)
                c = total(cand)
            best, best_cost = cand, c
            current, current_cost = cand, c
            if attempt % 5 == 0:
                current = improve(current, 1)
                current_cost = total(current)
                if current_cost < best_cost:
                    best, best_cost = current, current_cost
        elif c < current_cost or rng.random() < math.exp(min(0.0, (current_cost - c) / 10.0)):
            current, current_cost = cand, c
        attempt += 1

    return clean(best)
