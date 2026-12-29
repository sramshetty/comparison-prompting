import random
import time


def solve(instance, time_limit):
    """Weighted set cover heuristic: randomized greedy starts + exchange descent."""
    started = time.monotonic()
    try:
        limit = float(time_limit)
    except Exception:
        limit = 4.0
    # Leave room for the wrapper and JSON serialization after the search.
    deadline = started + max(0.05, min(3.72, max(0.05, limit - 0.18)))
    pair_deadline = deadline
    # Keep a short final phase for two-set exchanges, which can escape a
    # one-set-replacement local optimum.
    search_deadline = max(started + 0.05, deadline - min(1.50, max(0.0, limit * 0.38)))

    sets = instance["sets"]
    n = instance["universe"]
    m = len(sets)
    full = (1 << n) - 1
    costs = [s["cost"] for s in sets]
    masks = []
    for s in sets:
        mask = 0
        for x in s["items"]:
            mask |= 1 << x
        masks.append(mask)

    def total_cost(chosen):
        return sum(costs[i] for i in chosen)

    def prune(chosen):
        chosen = list(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            covered = 0
            for j in chosen:
                if j != i:
                    covered |= masks[j]
            if covered == full:
                chosen.remove(i)
        return chosen

    def greedy_start(alpha, noise, rng):
        factors = [1.0] * m if noise == 0 else [rng.uniform(1.0 - noise, 1.0 + noise) for _ in range(m)]
        weighted_costs = [costs[i] * factors[i] for i in range(m)]
        covered = 0
        chosen = []
        in_chosen = bytearray(m)
        while covered != full:
            best_i = -1
            best_val = float("inf")
            for i in range(m):
                if in_chosen[i]:
                    continue
                gain = (masks[i] & ~covered).bit_count()
                if gain:
                    val = weighted_costs[i] / (gain ** alpha)
                    if val < best_val:
                        best_val = val
                        best_i = i
            if best_i < 0:
                break
            chosen.append(best_i)
            in_chosen[best_i] = 1
            covered |= masks[best_i]
        return prune(chosen)

    def improve(chosen):
        """Repeated best one-set deletion followed by greedy repair."""
        chosen = list(chosen)
        while time.monotonic() < search_deadline - 0.025:
            chosen_set = set(chosen)
            base_cost = total_cost(chosen)
            k = len(chosen)
            prefix = [0] * (k + 1)
            for q, i in enumerate(chosen):
                prefix[q + 1] = prefix[q] | masks[i]
            suffix = [0] * (k + 1)
            for q in range(k - 1, -1, -1):
                suffix[q] = suffix[q + 1] | masks[chosen[q]]

            best_saving = 0
            best_solution = None
            aborted = False
            for q, removed in enumerate(chosen):
                if time.monotonic() >= search_deadline - 0.02:
                    aborted = True
                    break
                other_cover = prefix[q] | suffix[q + 1]
                remaining = full & ~other_cover
                if not remaining:
                    saving = costs[removed]
                    if saving > best_saving:
                        best_saving = saving
                        best_solution = chosen[:q] + chosen[q + 1:]
                    continue

                additions = []
                add_cost = 0
                possible = True
                while remaining:
                    if time.monotonic() >= search_deadline - 0.02:
                        aborted = True
                        possible = False
                        break
                    pick = -1
                    pick_ratio = float("inf")
                    for j in range(m):
                        if j == removed or j in chosen_set:
                            continue
                        gain = (masks[j] & remaining).bit_count()
                        if gain:
                            ratio = costs[j] / gain
                            if ratio < pick_ratio:
                                pick_ratio = ratio
                                pick = j
                    if pick < 0:
                        possible = False
                        break
                    additions.append(pick)
                    add_cost += costs[pick]
                    # No completion can improve once additions already cost as
                    # much as the removed set.
                    if add_cost >= costs[removed]:
                        possible = False
                        break
                    remaining &= ~masks[pick]
                if aborted:
                    break
                if not possible:
                    continue
                saving = costs[removed] - add_cost
                if saving > best_saving:
                    best_saving = saving
                    best_solution = [j for j in chosen if j != removed] + additions

            if best_solution is None:
                break
            chosen = prune(best_solution)
            if aborted:
                break
        return chosen

    # A deterministic starting cover ensures we always have a valid incumbent.
    rng = random.Random(739391)
    first = greedy_start(1.12, 0.0, rng)
    best = first
    best_cost = total_cost(best)
    if time.monotonic() < search_deadline:
        first = improve(first)
        c = total_cost(first)
        if c < best_cost:
            best, best_cost = first, c

    # Exponents above one modestly favor sets that retain broad coverage late in
    # the construction; cost jitter supplies diverse but still greedy starts.
    trials = [
        (1.30, 0.0), (1.20, 0.0), (1.40, 0.0), (1.08, 0.0),
        (1.15, 0.012), (1.30, 0.012), (1.40, 0.012),
        (1.10, 0.025), (1.25, 0.025), (1.35, 0.025),
        (1.18, 0.045), (1.32, 0.045),
    ]
    rng = random.Random(218071)
    for alpha, noise in trials:
        if time.monotonic() >= search_deadline - 0.07:
            break
        candidate = greedy_start(alpha, noise, rng)
        c = total_cost(candidate)
        if c < best_cost:
            best, best_cost = candidate, c
        candidate = improve(candidate)
        c = total_cost(candidate)
        if c < best_cost:
            best, best_cost = candidate, c

    # Search a ranked subset of two-set removals, then greedily refill the
    # uncovered elements.  Items covered exactly twice are the only additional
    # elements made private by each pair; this makes pair ranking inexpensive.
    while time.monotonic() < pair_deadline - 0.04:
        chosen = best
        k = len(chosen)
        selected = set(chosen)
        cover_count = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                cover_count[bit.bit_length() - 1] += 1
                bits ^= bit
        once = 0
        twice = 0
        for x, count in enumerate(cover_count):
            if count == 1:
                once |= 1 << x
            elif count == 2:
                twice |= 1 << x
        private = [masks[i] & once for i in chosen]

        pairs = []
        for a in range(k):
            ia = chosen[a]
            for b in range(a + 1, k):
                ib = chosen[b]
                missing = private[a] | private[b] | (masks[ia] & masks[ib] & twice)
                removed_cost = costs[ia] + costs[ib]
                # A loose lower-bound estimate for ranking promising pairs.
                estimate = removed_cost - 5.0 * missing.bit_count()
                if estimate > 0:
                    pairs.append((estimate, removed_cost, missing, ia, ib))
        pairs.sort(reverse=True, key=lambda x: x[0])

        base_cost = total_cost(chosen)
        pair_best_cost = base_cost
        pair_best = None
        evaluated = 0
        for estimate, removed_cost, missing, ia, ib in pairs:
            if evaluated >= 900 or time.monotonic() >= pair_deadline - 0.035:
                break
            evaluated += 1
            remaining = missing
            additions = []
            add_cost = 0
            possible = True
            while remaining:
                if time.monotonic() >= pair_deadline - 0.035:
                    possible = False
                    break
                pick = -1
                pick_ratio = float("inf")
                for j in range(m):
                    if j in selected:
                        continue
                    gain = (masks[j] & remaining).bit_count()
                    if gain:
                        ratio = costs[j] / gain
                        if ratio < pick_ratio:
                            pick_ratio = ratio
                            pick = j
                if pick < 0:
                    possible = False
                    break
                additions.append(pick)
                add_cost += costs[pick]
                if add_cost >= removed_cost:
                    possible = False
                    break
                remaining &= ~masks[pick]
            if not possible:
                continue
            new_cost = base_cost - removed_cost + add_cost
            if new_cost < pair_best_cost:
                pair_best_cost = new_cost
                pair_best = [j for j in chosen if j != ia and j != ib] + additions

        if pair_best is None:
            break
        best = prune(pair_best)
        best_cost = total_cost(best)
        # Take any remaining time to descend from the exchanged cover.
        search_deadline = pair_deadline
        improved = improve(best)
        improved_cost = total_cost(improved)
        if improved_cost < best_cost:
            best, best_cost = improved, improved_cost
        # Repeat pair exchange only if a useful amount of time remains.
        if time.monotonic() >= pair_deadline - 0.30:
            break

    return best
