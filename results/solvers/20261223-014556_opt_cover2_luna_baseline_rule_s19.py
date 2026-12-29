import random
import time


def solve(instance, time_limit):
    sets = instance["sets"]
    n = instance["universe"]
    m = len(sets)
    if n == 0:
        return []

    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    for its in items:
        mask = 0
        for x in its:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    by_cost = sorted(range(m), key=costs.__getitem__)
    start = time.perf_counter()
    deadline = start + max(0.02, float(time_limit) * 0.86)
    seed = sum((i + 1) * ord(c) for i, c in enumerate(str(instance.get("name", ""))))
    rng = random.Random(seed)

    # Four inverse-frequency element-weight classes provide alternative starts
    # that pay more attention to elements covered by relatively few input sets.
    freq = [0] * n
    for its in items:
        for x in its:
            freq[x] += 1
    order = sorted(range(n), key=freq.__getitem__)
    bins = [0] * n
    nb = 4
    sums = [0] * nb
    counts = [0] * nb
    for rank, x in enumerate(order):
        b = min(nb - 1, rank * nb // max(1, n))
        bins[x] = b
        sums[b] += freq[x]
        counts[b] += 1
    weights = [1.0 / (sums[b] / max(1, counts[b])) for b in range(nb)]
    global_bins = [0] * nb
    for x, b in enumerate(bins):
        global_bins[b] |= 1 << x
    grouped_masks = []
    for mask in masks:
        grouped_masks.append(tuple(mask & bm for bm in global_bins))

    def covered(chosen):
        result = 0
        for i in chosen:
            result |= masks[i]
        return result

    def greedy(alpha, power, rare=False):
        left = full
        chosen = []
        while left:
            bi = -1
            bs = float("inf")
            for i, mask in enumerate(masks):
                if rare:
                    gain = 0.0
                    for b in range(nb):
                        gain += weights[b] * (grouped_masks[i][b] & left).bit_count()
                else:
                    gain = (mask & left).bit_count()
                if gain:
                    score = costs[i] / (gain ** power)
                    if alpha:
                        score *= 1.0 + rng.random() * alpha
                    if score < bs:
                        bs, bi = score, i
            if bi < 0:
                return chosen
            chosen.append(bi)
            left &= ~masks[bi]
        return chosen

    def refine(original, pair_search):
        chosen = list(original)
        chosen_set = set(chosen)

        def private_masks():
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            result = {}
            for i in chosen:
                p = 0
                for x in items[i]:
                    if counts[x] == 1:
                        p |= 1 << x
                result[i] = p
            return result

        while True:
            priv = private_masks()
            redundant = [i for i in chosen if not priv[i]]
            if redundant:
                for i in redundant:
                    chosen.remove(i)
                    chosen_set.remove(i)
                continue
            best_gain = 0
            best_move = None
            for old in chosen:
                for new in by_cost:
                    if costs[new] >= costs[old]:
                        break
                    if new not in chosen_set and (masks[new] & priv[old]) == priv[old]:
                        gain = costs[old] - costs[new]
                        if gain > best_gain:
                            best_gain = gain
                            best_move = old, new
                        break
            if best_move is None:
                break
            old, new = best_move
            chosen.remove(old)
            chosen_set.remove(old)
            chosen.append(new)
            chosen_set.add(new)
            if covered(chosen) != full:
                return list(original)
            if time.perf_counter() >= deadline - 0.04:
                return chosen

        # Replace a selected set by a cheap greedy cover of its private items,
        # allowing multiple replacement sets.
        while time.perf_counter() < deadline - 0.15:
            best_gain = 0
            best_replacement = None
            base_unions = {}
            for old in chosen:
                union = 0
                for i in chosen:
                    if i != old:
                        union |= masks[i]
                base_unions[old] = union
            for old in chosen:
                left = masks[old] & ~base_unions[old]
                if not left:
                    continue
                replacements = []
                repl_cost = 0
                while left:
                    bi = -1
                    bs = float("inf")
                    for j, mask in enumerate(masks):
                        if j == old or j in chosen_set or j in replacements:
                            continue
                        gain = (mask & left).bit_count()
                        if gain:
                            score = costs[j] / (gain ** 1.15)
                            if score < bs:
                                bs, bi = score, j
                    if bi < 0:
                        replacements = []
                        break
                    replacements.append(bi)
                    repl_cost += costs[bi]
                    left &= ~masks[bi]
                    if repl_cost >= costs[old]:
                        replacements = []
                        break
                gain = costs[old] - repl_cost if replacements else 0
                if gain > best_gain:
                    best_gain = gain
                    best_replacement = old, replacements
            if best_replacement is None:
                break
            old, replacements = best_replacement
            chosen.remove(old)
            chosen_set.remove(old)
            chosen.extend(replacements)
            chosen_set.update(replacements)
            if covered(chosen) != full:
                return list(original)
            while True:
                priv = private_masks()
                redundant = [i for i in chosen if not priv[i]]
                if not redundant:
                    break
                for i in redundant:
                    chosen.remove(i)
                    chosen_set.remove(i)

        if not pair_search:
            return chosen

        # Pair exchanges, repaired by greedily adding sets to cover the items
        # made uncovered by removing the pair.
        for _ in range(2):
            if time.perf_counter() >= deadline - 0.20:
                break
            priv = private_masks()
            pair_options = []
            for ai in range(len(chosen)):
                a = chosen[ai]
                for bi in range(ai + 1, len(chosen)):
                    b = chosen[bi]
                    need = priv[a] | priv[b]
                    if need:
                        priority = (costs[a] + costs[b]) / (need.bit_count() + 1)
                        pair_options.append((priority, a, b, need))
            pair_options.sort(reverse=True, key=lambda t: t[0])
            if len(pair_options) > 420:
                head = pair_options[:220]
                tail = pair_options[220:]
                pair_options = head + rng.sample(tail, min(200, len(tail)))
            best_gain = 0
            best_move = None
            for _, a, b, need in pair_options:
                if time.perf_counter() >= deadline - 0.18:
                    break
                limit = costs[a] + costs[b]
                left = need
                replacements = []
                repl_cost = 0
                while left and repl_cost < limit:
                    bj = -1
                    bs = float("inf")
                    for j, mask in enumerate(masks):
                        if j in chosen_set or j in replacements:
                            continue
                        gain = (mask & left).bit_count()
                        if gain:
                            score = costs[j] / (gain ** 1.15)
                            if score < bs:
                                bs, bj = score, j
                    if bj < 0:
                        replacements = []
                        break
                    replacements.append(bj)
                    repl_cost += costs[bj]
                    left &= ~masks[bj]
                if not left and replacements and repl_cost < limit:
                    gain = limit - repl_cost
                    if gain > best_gain:
                        best_gain = gain
                        best_move = a, b, replacements
            if best_move is None:
                break
            a, b, replacements = best_move
            chosen = [i for i in chosen if i != a and i != b]
            chosen.extend(replacements)
            chosen_set = set(chosen)
            if covered(chosen) != full:
                return list(original)
            priv = private_masks()
            for old in list(chosen):
                if not priv[old]:
                    chosen.remove(old)
            chosen_set = set(chosen)

        if time.perf_counter() < deadline - 0.16:
            while time.perf_counter() < deadline - 0.10:
                priv = private_masks()
                best_gain = 0
                move = None
                for new, mask in enumerate(masks):
                    if new in chosen_set:
                        continue
                    a = b = -1
                    ca = cb = -1
                    for old in chosen:
                        if (mask & priv[old]) == priv[old]:
                            c = costs[old]
                            if c > ca:
                                a, ca, b, cb = old, c, a, ca
                            elif c > cb:
                                b, cb = old, c
                    gain = ca + cb - costs[new]
                    if b >= 0 and gain > best_gain:
                        best_gain = gain
                        move = a, b, new
                if move is None:
                    break
                a, b, new = move
                chosen = [i for i in chosen if i != a and i != b]
                chosen.append(new)
                chosen_set = set(chosen)
                if covered(chosen) != full:
                    return list(original)
                priv = private_masks()
                redundant = [i for i in chosen if not priv[i]]
                if redundant:
                    chosen = [i for i in chosen if priv[i]]
                    chosen_set = set(chosen)
        return chosen

    best = None
    best_cost = float("inf")
    run = 0
    while run == 0 or time.perf_counter() < deadline - 0.06:
        if run == 0:
            power, alpha, rare = 1.0, 0.0, False
        elif run == 1:
            power, alpha, rare = 1.1, 0.04, False
        elif run == 2:
            power, alpha, rare = 1.2, 0.06, False
        elif run == 3:
            power, alpha, rare = 1.1, 0.08, True
        elif run == 4:
            power, alpha, rare = 1.2, 0.05, True
        elif run == 5:
            power, alpha, rare = 1.25, 0.08, False
        else:
            power = 0.98 + 0.4 * rng.random()
            alpha = 0.02 + 0.18 * rng.random()
            rare = (rng.random() < 0.3)
        raw = greedy(alpha, power, rare)
        raw_cost = sum(costs[i] for i in raw)
        cand = raw
        if raw_cost < best_cost + max(100, best_cost * 0.06):
            cand = refine(raw, run < 2 or raw_cost < best_cost)
        if covered(cand) != full:
            cand = raw
        cand_cost = sum(costs[i] for i in cand)
        if cand_cost < best_cost:
            best, best_cost = list(cand), cand_cost
        run += 1

    if best is None or covered(best) != full:
        best = greedy(0.0, 1.0)
    return list(dict.fromkeys(best))
