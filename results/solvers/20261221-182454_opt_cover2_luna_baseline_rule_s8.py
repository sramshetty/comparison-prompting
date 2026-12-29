import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    full = (1 << n) - 1
    masks = []
    items = []
    costs = [s["cost"] for s in sets]
    for s in sets:
        it = s["items"]
        items.append(it)
        mask = 0
        for x in it:
            mask |= 1 << x
        masks.append(mask)

    # A small part of the permitted grace period is useful for extra restarts.
    started = time.monotonic()
    try:
        budget = max(0.05, min(float(time_limit) + 0.5, 4.5))
    except Exception:
        budget = 4.5
    deadline = started + budget

    # Estimate which elements may be difficult to cover late in a greedy run.
    freq = [0] * n
    for it in items:
        for x in it:
            freq[x] += 1
    freq = [max(1, f) for f in freq]

    def greedy(alpha=1.12, noise=0.0, covered=0, chosen=None,
               rarity=0.0, rank_count=35):
        if chosen is None:
            chosen = []
        else:
            chosen = list(chosen)
        selected = set(chosen)
        uncovered = full & ~covered
        if rarity:
            weights = [f ** (-rarity) for f in freq]
        else:
            weights = None

        while uncovered:
            best = -1
            best_value = float("inf")
            if weights is None:
                for i, mask in enumerate(masks):
                    if i in selected:
                        continue
                    gain = (mask & uncovered).bit_count()
                    if not gain:
                        continue
                    value = costs[i] / (gain ** alpha)
                    if noise:
                        value *= random.uniform(1.0 - noise, 1.0 + noise)
                    if value < best_value:
                        best, best_value = i, value
            else:
                # Shortlist by ordinary marginal density, then score by rarity-
                # weighted gain, avoiding a bit-by-bit scan of every set.
                ranked = []
                for i, mask in enumerate(masks):
                    if i in selected:
                        continue
                    gain = (mask & uncovered).bit_count()
                    if gain:
                        ranked.append((costs[i] / (gain ** alpha), i))
                ranked.sort()
                for _, i in ranked[:rank_count]:
                    x = masks[i] & uncovered
                    gain = 0.0
                    while x:
                        bit = x & -x
                        gain += weights[bit.bit_length() - 1]
                        x -= bit
                    if gain:
                        value = costs[i] / (gain ** alpha)
                        if noise:
                            value *= random.uniform(1.0 - noise, 1.0 + noise)
                        if value < best_value:
                            best, best_value = i, value

            if best < 0:
                return None
            chosen.append(best)
            selected.add(best)
            covered |= masks[best]
            uncovered = full & ~covered
        return chosen

    def prune(chosen):
        chosen = list(chosen)
        count = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                bit = x & -x
                count[bit.bit_length() - 1] += 1
                x -= bit
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            x = masks[i]
            removable = True
            while x:
                bit = x & -x
                if count[bit.bit_length() - 1] <= 1:
                    removable = False
                    break
                x -= bit
            if removable:
                chosen.remove(i)
                x = masks[i]
                while x:
                    bit = x & -x
                    count[bit.bit_length() - 1] -= 1
                    x -= bit
        return chosen

    def unique_masks(chosen):
        count = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                bit = x & -x
                count[bit.bit_length() - 1] += 1
                x -= bit
        unique = []
        for i in chosen:
            x = masks[i]
            u = 0
            while x:
                bit = x & -x
                if count[bit.bit_length() - 1] == 1:
                    u |= bit
                x -= bit
            unique.append((i, u))
        return unique

    def improve_single(chosen, max_rounds=100):
        chosen = prune(chosen)
        selected = set(chosen)
        for _ in range(max_rounds):
            if time.monotonic() >= deadline:
                break
            uniques = unique_masks(chosen)
            best_saving = 0
            best_j = -1
            best_drop = None
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                drop = []
                saving = 0
                for i, u in uniques:
                    if u & ~mask == 0:
                        saving += costs[i]
                        drop.append(i)
                saving -= costs[j]
                if saving > best_saving:
                    best_saving, best_j, best_drop = saving, j, drop
            if best_j < 0:
                break
            for i in best_drop:
                chosen.remove(i)
                selected.remove(i)
            chosen.append(best_j)
            selected.add(best_j)
        return chosen

    def improve_pair(chosen, top_count=42, max_rounds=12):
        chosen = prune(chosen)
        selected = set(chosen)
        for _ in range(max_rounds):
            if time.monotonic() >= deadline:
                break
            uniques = unique_masks(chosen)
            best_saving = 0
            best_pair = None
            best_drop = None
            ranked = []
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                weighted_gain = 0.0
                single_save = 0
                for i, u in uniques:
                    if u & ~mask == 0:
                        single_save += costs[i]
                    bits = u.bit_count()
                    if bits:
                        weighted_gain += costs[i] * (u & mask).bit_count() / bits
                saving = single_save - costs[j]
                if saving > best_saving:
                    best_saving = saving
                    best_pair = (j,)
                    best_drop = [i for i, u in uniques if u & ~mask == 0]
                if weighted_gain:
                    ranked.append((weighted_gain / (costs[j] ** 0.8), j))
            ranked.sort(reverse=True)
            candidates = [j for _, j in ranked[:top_count]]
            pairs = [(j, k) for p, j in enumerate(candidates)
                     for k in candidates[p + 1:]]
            for j, k in pairs:
                if time.monotonic() >= deadline:
                    break
                pair_mask = masks[j] | masks[k]
                gross = 0
                for i, u in uniques:
                    if u & ~pair_mask == 0:
                        gross += costs[i]
                pair_cost = costs[j] + costs[k]
                if gross <= pair_cost + best_saving:
                    continue
                saving = 0
                drop = []
                for i, u in uniques:
                    if u & ~pair_mask == 0:
                        saving += costs[i]
                        drop.append(i)
                saving -= pair_cost
                if saving > best_saving:
                    best_saving = saving
                    best_pair = (j, k)
                    best_drop = drop
            if best_pair is None:
                break
            for i in best_drop:
                chosen.remove(i)
                selected.remove(i)
            for j in best_pair:
                chosen.append(j)
                selected.add(j)
        return prune(chosen)

    # Establish a valid answer before spending time on refinements.
    initial = greedy(alpha=1.12, noise=0.015)
    if initial is None:
        return list(range(m))
    best = improve_single(initial)
    safe_answer = list(best)
    best_cost = sum(costs[i] for i in best)

    # Randomized greedy restarts give diverse covers. Occasional destroy-and-
    # repair runs search around the incumbent instead.
    while time.monotonic() < deadline:
        use_repair = bool(best) and random.random() < 0.22
        if use_repair:
            q = random.choices([1, 2, 3, 4, 6, 9, 13, 20],
                               weights=[12, 18, 20, 18, 14, 9, 6, 3])[0]
            q = min(q, len(best))
            removed = set(random.sample(best, q))
            base = [i for i in best if i not in removed]
            covered = 0
            for i in base:
                covered |= masks[i]
        else:
            base = None
            covered = 0

        alpha = random.choice([1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.35])
        noise = random.uniform(0.0, 0.13)
        rarity = 0.0
        if random.random() < 0.30:
            rarity = random.choice([0.25, 0.4, 0.6, 0.8, 1.0])
        candidate = greedy(alpha=alpha, noise=noise, covered=covered,
                           chosen=base, rarity=rarity,
                           rank_count=random.choice([20, 35, 60]))
        if candidate is None:
            continue
        candidate = improve_single(candidate)
        if time.monotonic() < deadline and random.random() < 0.7:
            candidate = improve_pair(candidate)
        candidate_cost = sum(costs[i] for i in candidate)
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost

    # Guard against any unexpected issue in an optional local-search move.
    covered = 0
    for i in best:
        if not isinstance(i, int) or not (0 <= i < m):
            return safe_answer
        covered |= masks[i]
    if covered != full:
        return safe_answer
    return best
