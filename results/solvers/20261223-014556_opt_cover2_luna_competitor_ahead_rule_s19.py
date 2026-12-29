import math
import random
import time


def solve(instance, time_limit):
    n_univ = instance['universe']
    sets = instance['sets']
    n_sets = len(sets)
    if n_univ <= 0 or not n_sets:
        return []

    started = time.monotonic()
    deadline = started + max(0.2, float(time_limit) - 0.18)

    costs = [s['cost'] for s in sets]
    elems = [s['items'] for s in sets]
    masks = []
    freq = [0] * n_univ
    min_ratio = [float('inf')] * n_univ
    for i, ss in enumerate(sets):
        m = 0
        size = len(ss['items'])
        if size:
            per_item = costs[i] / size
            for x in ss['items']:
                if 0 <= x < n_univ:
                    m |= 1 << x
                    freq[x] += 1
                    min_ratio[x] = min(min_ratio[x], per_item)
        masks.append(m)

    full = (1 << n_univ) - 1
    weights = [
        None,
        [1.0 / math.sqrt(max(1, f)) for f in freq],
        [1.0 / max(1, f) for f in freq],
        [r if math.isfinite(r) else 1.0 for r in min_ratio],
        [(r if math.isfinite(r) else 1.0) / math.sqrt(max(1, f))
         for r, f in zip(min_ratio, freq)],
    ]

    def weighted_gain(mask, w):
        if w is None:
            return mask.bit_count()
        total = 0.0
        while mask:
            b = mask & -mask
            total += w[b.bit_length() - 1]
            mask ^= b
        return total

    def construct(alpha, eps, power):
        w = weights[alpha]
        uncovered = full
        chosen = []
        while uncovered:
            best = float('inf')
            candidates = []
            for i, m in enumerate(masks):
                new = m & uncovered
                if not new:
                    continue
                gain = weighted_gain(new, w)
                score = costs[i] / (gain ** power)
                if score < best:
                    best = score
                    candidates = [i]
                elif score <= best * (1.0 + eps):
                    candidates.append(i)
            if not candidates:
                return None
            i = random.choice(candidates)
            chosen.append(i)
            uncovered &= ~masks[i]
        return chosen

    def normalize(chosen):
        chosen = list(set(chosen))
        counts = [0] * n_univ
        for i in chosen:
            for x in elems[i]:
                if 0 <= x < n_univ:
                    counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in elems[i] if 0 <= x < n_univ):
                for x in elems[i]:
                    if 0 <= x < n_univ:
                        counts[x] -= 1
                chosen.remove(i)
        return chosen, counts, sum(costs[i] for i in chosen)

    def improve_by_insert(chosen, counts, total):
        # Insert one set and safely remove selected sets made redundant by it.
        rounds = 0
        while time.monotonic() < deadline:
            selected = set(chosen)
            unique = {}
            for i in chosen:
                u = 0
                for x in elems[i]:
                    if 0 <= x < n_univ and counts[x] == 1:
                        u |= 1 << x
                unique[i] = u
            order = sorted(chosen, key=lambda i: costs[i], reverse=True)

            best_delta = 0
            best_move = None
            for j, m in enumerate(masks):
                if j in selected:
                    continue
                eligible = [i for i in order
                            if unique[i] and (unique[i] & ~m) == 0]
                if not eligible:
                    continue
                upper = sum(costs[i] for i in eligible)
                if costs[j] >= upper:
                    continue
                removed_counts = {}
                remove = []
                savings = 0
                for i in eligible:
                    safe = True
                    for x in elems[i]:
                        if not (0 <= x < n_univ):
                            continue
                        base = counts[x] + (1 if (m >> x) & 1 else 0)
                        if base - removed_counts.get(x, 0) <= 1:
                            safe = False
                            break
                    if safe:
                        remove.append(i)
                        savings += costs[i]
                        for x in elems[i]:
                            if 0 <= x < n_univ:
                                removed_counts[x] = removed_counts.get(x, 0) + 1
                delta = costs[j] - savings
                if remove and delta < best_delta:
                    best_delta = delta
                    best_move = (j, remove)
            if best_move is None:
                break
            j, remove = best_move
            remove = set(remove)
            chosen = [i for i in chosen if i not in remove]
            chosen.append(j)
            chosen, counts, total = normalize(chosen)
            rounds += 1
            if rounds > n_sets:
                break
        return chosen, counts, total

    params = [
        (2, 0.025, 1.0), (1, 0.045, 1.0), (0, 0.075, 1.0),
        (3, 0.025, 1.0), (2, 0.06, 1.0), (4, 0.025, 1.0),
        (0, 0.035, 1.2), (1, 0.02, 1.0), (3, 0.06, 1.0),
        (0, 0.12, 1.0), (2, 0.04, 1.0), (0, 0.03, 1.0),
    ]

    first = construct(0, 0.025, 1.0)
    if first is None:
        return list(range(n_sets))
    best_chosen, best_counts, best_cost = normalize(first)
    best_chosen, best_counts, best_cost = improve_by_insert(
        best_chosen, best_counts, best_cost
    )

    pool = [(best_cost, best_chosen, best_counts)]
    trial = 0
    while time.monotonic() < deadline - 0.90 and trial < 60:
        alpha, eps, power = params[trial % len(params)]
        candidate = construct(alpha, eps, power)
        trial += 1
        if candidate is None:
            continue
        candidate, counts, total = normalize(candidate)
        pool.append((total, candidate, counts))
        if len(pool) > 10:
            pool.sort(key=lambda item: item[0])
            pool = pool[:8]

    pool.sort(key=lambda item: item[0])
    for raw_cost, candidate, counts in pool:
        if time.monotonic() >= deadline:
            break
        candidate, counts, total = improve_by_insert(candidate, counts, raw_cost)
        if total < best_cost:
            best_chosen, best_counts, best_cost = candidate, counts, total

    covered = 0
    for i in best_chosen:
        covered |= masks[i]
    if covered != full:
        return list(range(n_sets))
    return best_chosen
