import heapq
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    incidence = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        mask = 0
        for e in s['items']:
            mask |= 1 << e
            incidence[e].append(j)
        masks.append(mask)
    full = (1 << n) - 1
    usable = [j for j in range(m) if masks[j]]
    deadline = time.monotonic() + max(0.05, time_limit * 0.94)
    rng = random.Random((n << 16) + m + 271828182)

    def complete(seed, noise=0.0, power=1.0, rare=0.0, item_noise=0.0):
        chosen = list(seed)
        taken = bytearray(m)
        covered = 0
        for j in chosen:
            if not taken[j]:
                taken[j] = 1
                covered |= masks[j]
        if covered == full:
            return chosen
        uncovered = full ^ covered
        weights = ([1.0 / (len(incidence[e]) ** rare) *
                    (rng.uniform(1.0-item_noise, 1.0+item_noise) if item_noise else 1.0)
                    for e in range(n)] if rare or item_noise else None)
        gains = [0] * m
        versions = [0] * m
        factors = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(m)] if noise else None
        heap = []
        for j in usable:
            if not taken[j]:
                g = ((masks[j] & uncovered).bit_count() if weights is None else
                     sum(weights[e] for e in items[j] if (uncovered >> e) & 1))
                gains[j] = g
                if g:
                    v = costs[j] / (g ** power)
                    if factors is not None:
                        v *= factors[j]
                    heapq.heappush(heap, (v, rng.random(), j, 0))
        while covered != full:
            while heap:
                _, _, j, ver = heapq.heappop(heap)
                if taken[j] or gains[j] == 0:
                    continue
                if ver != versions[j]:
                    v = costs[j] / (gains[j] ** power)
                    if factors is not None:
                        v *= factors[j]
                    heapq.heappush(heap, (v, rng.random(), j, versions[j]))
                    continue
                break
            else:
                return chosen
            taken[j] = 1
            chosen.append(j)
            newly = masks[j] & uncovered
            covered |= newly
            while newly:
                bit = newly & -newly
                e = bit.bit_length() - 1
                for k in incidence[e]:
                    if not taken[k] and gains[k]:
                        gains[k] -= (1.0 if weights is None else weights[e])
                        if gains[k] < 1e-12:
                            gains[k] = 0
                        versions[k] += 1
                newly -= bit
            uncovered = full ^ covered
        return chosen

    def improve(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * n
        for j in chosen:
            for e in items[j]:
                counts[e] += 1
        kept = []
        for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
            if all(counts[e] > 1 for e in items[j]):
                for e in items[j]:
                    counts[e] -= 1
            else:
                kept.append(j)
        chosen = kept
        selected = set(chosen)
        while time.monotonic() < deadline:
            counts = [0] * n
            for j in chosen:
                for e in items[j]:
                    counts[e] += 1
            best_move = None
            best_saving = 0
            uniques = {}
            for j in chosen:
                if costs[j] <= best_saving:
                    continue
                uniq_elems = [e for e in items[j] if counts[e] == 1]
                if not uniq_elems:
                    best_move = (j, [])
                    best_saving = costs[j]
                    continue
                unique = 0
                for e in uniq_elems:
                    unique |= 1 << e
                uniques[j] = (uniq_elems, unique)
                e = min(uniq_elems, key=lambda x: len(incidence[x]))
                for k in incidence[e]:
                    if k in selected or costs[k] >= costs[j] - best_saving:
                        continue
                    if (unique & ~masks[k]) == 0:
                        best_saving = costs[j] - costs[k]
                        best_move = (j, [k])
            if best_move is not None:
                j, add = best_move
                chosen.remove(j)
                selected.remove(j)
                for k in add:
                    if k not in selected:
                        chosen.append(k)
                        selected.add(k)
                continue
            # Exact one-set-to-two-set exchange, searched through rare unique items.
            pair_move = None
            pair_saving = 0
            for j, (uniq_elems, unique) in uniques.items():
                if costs[j] <= pair_saving:
                    continue
                e = min(uniq_elems, key=lambda x: len(incidence[x]))
                for k in incidence[e]:
                    if k in selected or k == j or costs[k] >= costs[j] - pair_saving:
                        continue
                    rem = unique & ~masks[k]
                    if not rem:
                        continue
                    rem_elems = []
                    x = rem
                    while x:
                        bit = x & -x
                        rem_elems.append(bit.bit_length()-1)
                        x -= bit
                    rare = min(rem_elems, key=lambda x: len(incidence[x]))
                    for l in incidence[rare]:
                        if l in selected or l == k or l == j:
                            continue
                        total = costs[k] + costs[l]
                        if total >= costs[j] - pair_saving:
                            continue
                        if (rem & ~masks[l]) == 0:
                            pair_saving = costs[j] - total
                            pair_move = (j, [k, l])
            if pair_move is None:
                break
            j, add = pair_move
            chosen.remove(j)
            selected.remove(j)
            for k in add:
                if k not in selected:
                    chosen.append(k)
                    selected.add(k)
        return chosen

    first_rare = rng.choice((0.0, 0.0, 0.0, 0.30, 0.60, 0.90, 1.20, -0.40))
    best = improve(complete([], rare=first_rare, item_noise=0.0))
    best_cost = sum(costs[j] for j in best)
    iteration = 0
    while time.monotonic() < deadline:
        if iteration % 3 == 2:
            seed = []
            noise = rng.choice((0.0, 0.04, 0.10, 0.20, 0.35))
            power = rng.choice((0.82, 0.90, 0.96, 1.0, 1.05, 1.12, 1.25))
            rare = rng.choice((0.0, 0.0, 0.0, 0.25, 0.50, 0.80, 1.10, -0.35))
            item_noise = rng.choice((0.0, 0.0, 0.12, 0.25, 0.40))
        else:
            seed = list(best)
            r = rng.random()
            if r < 0.20:
                p = rng.randint(1, 3)
            elif r < 0.70:
                p = rng.randint(4, 12)
            elif r < 0.92:
                p = rng.randint(13, 25)
            else:
                p = rng.randint(26, 40)
            if seed:
                if rng.random() < 0.30:
                    removable = sorted(seed, key=lambda j: costs[j], reverse=True)[:max(p, len(seed)//3)]
                    remove = rng.sample(removable, min(p, len(removable)))
                else:
                    remove = rng.sample(seed, min(p, len(seed)))
                removed = set(remove)
                seed = [j for j in seed if j not in removed]
            noise = rng.choice((0.0, 0.04, 0.10, 0.18))
            power = rng.choice((0.90, 0.96, 1.0, 1.05, 1.12))
            rare = rng.choice((0.0, 0.0, 0.0, 0.25, 0.50, 0.80, 1.10, -0.35))
            item_noise = rng.choice((0.0, 0.0, 0.12, 0.25, 0.40))
        candidate = improve(complete(seed, noise, power, rare, item_noise))
        value = sum(costs[j] for j in set(candidate))
        if value < best_cost:
            best, best_cost = candidate, value
        iteration += 1
    covered = 0
    for j in best:
        covered |= masks[j]
    if covered != full:
        return complete([])
    return best
