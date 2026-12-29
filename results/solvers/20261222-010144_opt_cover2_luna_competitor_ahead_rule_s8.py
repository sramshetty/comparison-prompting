import random
import time


def solve(instance, time_limit):
    """Randomized greedy construction and cost-improving set exchanges."""
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    if universe == 0:
        return []
    if n == 0:
        return []

    start = time.monotonic()
    # Leave a safety margin while using most of the available search time.
    budget = max(0.15, min(float(time_limit) * 0.91, float(time_limit) - 0.35))
    deadline = start + budget

    masks, costs, item_lists = [], [], []
    by_item = [[] for _ in range(universe)]
    for i, s in enumerate(sets):
        mask = 0
        items = []
        for x in s["items"]:
            bit = 1 << x
            if not mask & bit:
                mask |= bit
                items.append(x)
                by_item[x].append(i)
        masks.append(mask)
        costs.append(s["cost"])
        item_lists.append(items)

    full = (1 << universe) - 1
    freq = [max(1, len(v)) for v in by_item]
    alphas = (0.0, 0.5, 1.0, 0.25)
    weights_by_alpha, initial_by_alpha = {}, {}
    for alpha in alphas:
        weights = ([1.0] * universe if alpha == 0.0 else
                   [f ** (-alpha) for f in freq])
        weights_by_alpha[alpha] = weights
        initial_by_alpha[alpha] = [sum(weights[x] for x in its) for its in item_lists]

    best_chosen = None
    best_cost = float("inf")
    rng = random.Random((universe << 16) ^ n ^ sum(costs))
    configs = [(a, p) for a in alphas for p in (1.08, 1.15, 1.21)]
    noises = (0.0, 0.05, 0.10, 0.15)
    trial = 0

    while time.monotonic() < deadline:
        alpha, power = configs[trial % len(configs)]
        weights = weights_by_alpha[alpha]
        gains = initial_by_alpha[alpha].copy()
        selected = [False] * n
        chosen = []
        covered = 0
        noise = noises[trial % len(noises)]

        while covered != full:
            best_score = -1.0
            best_i = -1
            for i in range(n):
                gain = gains[i]
                if selected[i] or gain <= 1e-10:
                    continue
                score = gain ** power / costs[i]
                if noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                break
            selected[best_i] = True
            chosen.append(best_i)
            new_items = masks[best_i] & ~covered
            covered |= masks[best_i]
            while new_items:
                bit = new_items & -new_items
                x = bit.bit_length() - 1
                value = weights[x]
                for j in by_item[x]:
                    gains[j] -= value
                new_items ^= bit

        trial += 1
        if covered == full:
            total = sum(costs[i] for i in chosen)
            if total < best_cost:
                best_cost = total
                best_chosen = chosen

    if best_chosen is None:
        # Robust fallback for unusual input.
        chosen = []
        covered = 0
        while covered != full:
            bi = max(range(n), key=lambda i: ((masks[i] & ~covered).bit_count() / costs[i]))
            if not (masks[bi] & ~covered):
                break
            chosen.append(bi)
            covered |= masks[bi]
        best_chosen = chosen

    chosen = set(best_chosen)

    # Remove redundant sets one at a time (so shared coverage is never lost).
    while True:
        counts = [0] * universe
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        redundant = None
        for i in chosen:
            bits = masks[i]
            is_redundant = True
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] <= 1:
                    is_redundant = False
                    break
                bits ^= b
            if is_redundant:
                redundant = i
                break
        if redundant is None:
            break
        chosen.remove(redundant)

    # Exact exchanges: remove two chosen sets and substitute one set that
    # covers every newly uncovered item at a lower cost.
    for _ in range(8):
        counts = [0] * universe
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        one = [0] * n
        two_mask = 0
        for x, count in enumerate(counts):
            if count == 2:
                two_mask |= 1 << x
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] == 1:
                    one[i] |= b
                bits ^= b

        members = list(chosen)
        best_saving = 0
        best_move = None
        for p, i in enumerate(members):
            mi = masks[i]
            for j in members[p + 1:]:
                missing = one[i] | one[j] | (mi & masks[j] & two_mask)
                if not missing:
                    saving = costs[i] + costs[j]
                    if saving > best_saving:
                        best_saving = saving
                        best_move = (i, j, -1)
                    continue
                bits = missing
                rare_item, rare_count = -1, n + 1
                while bits:
                    b = bits & -bits
                    x = b.bit_length() - 1
                    degree = len(by_item[x])
                    if degree < rare_count:
                        rare_count, rare_item = degree, x
                    bits ^= b
                removed_cost = costs[i] + costs[j]
                for k in by_item[rare_item]:
                    if k in chosen or costs[k] >= removed_cost - best_saving:
                        continue
                    if masks[k] & missing == missing:
                        saving = removed_cost - costs[k]
                        if saving > best_saving:
                            best_saving = saving
                            best_move = (i, j, k)
        if best_move is None:
            break
        i, j, k = best_move
        chosen.remove(i)
        chosen.remove(j)
        if k >= 0:
            chosen.add(k)

    # Try replacing one set by a greedy patch covering its exclusive items.
    for _ in range(4):
        counts = [0] * universe
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        best_saving = 0
        best_move = None
        for rem in tuple(chosen):
            missing = 0
            bits = masks[rem]
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] == 1:
                    missing |= b
                bits ^= b
            patch = []
            patch_cost = 0
            while missing:
                bi, bg = -1, 0
                for j in range(n):
                    if j in chosen or j == rem:
                        continue
                    gain = (masks[j] & missing).bit_count()
                    if gain and (bi < 0 or gain * costs[bi] > bg * costs[j]):
                        bi, bg = j, gain
                if bi < 0:
                    break
                patch.append(bi)
                patch_cost += costs[bi]
                missing &= ~masks[bi]
            if not missing:
                saving = costs[rem] - patch_cost
                if saving > best_saving:
                    best_saving = saving
                    best_move = (rem, patch)
        if best_move is None:
            break
        rem, patch = best_move
        chosen.remove(rem)
        chosen.update(patch)

    return list(chosen)
