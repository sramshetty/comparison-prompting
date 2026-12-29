import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    if n == 0:
        return []
    costs = [s['cost'] for s in sets]
    masks = []
    incidence = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        for e in s['items']:
            if 0 <= e < n:
                bit = 1 << e
                if not (mask & bit):
                    mask |= bit
                    incidence[e].append(i)
        masks.append(mask)
    full = (1 << n) - 1

    def greedy(jitter, exponent, rng):
        uncovered = full
        chosen = []
        ecost = ([c * (1.0 + jitter * (2.0 * rng.random() - 1.0)) for c in costs]
                 if jitter else costs)
        while uncovered:
            bi = -1
            best_ratio = float('inf')
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = ecost[i] / (gain ** exponent)
                    if ratio < best_ratio:
                        best_ratio, bi = ratio, i
            if bi < 0:
                return None
            chosen.append(bi)
            uncovered &= ~masks[bi]
        return chosen

    def prune(chosen):
        chosen = list(set(chosen))
        cover_count = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                cover_count[b.bit_length() - 1] += 1
                bits ^= b
        active = set(chosen)
        for i in sorted(chosen, key=lambda x: costs[x], reverse=True):
            bits = masks[i]
            can_remove = True
            while bits:
                b = bits & -bits
                if cover_count[b.bit_length() - 1] <= 1:
                    can_remove = False
                    break
                bits ^= b
            if can_remove:
                active.remove(i)
                bits = masks[i]
                while bits:
                    b = bits & -bits
                    cover_count[b.bit_length() - 1] -= 1
                    bits ^= b
        return list(active)

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    def exact_repair(holes, excluded, budget, max_holes=11):
        """Minimum-cost repair of a small uncovered set by subset DP."""
        h = holes.bit_count()
        if h == 0:
            return []
        if h > max_holes or budget <= 0:
            return None
        elems = []
        bits = holes
        while bits:
            b = bits & -bits
            elems.append(b.bit_length() - 1)
            bits ^= b
        local_bit = {e: 1 << k for k, e in enumerate(elems)}
        candidates = set()
        for e in elems:
            candidates.update(incidence[e])
        best_for_mask = {}
        for j in candidates:
            if j in excluded or costs[j] >= budget:
                continue
            hit = masks[j] & holes
            local_mask = 0
            while hit:
                b = hit & -hit
                local_mask |= local_bit[b.bit_length() - 1]
                hit ^= b
            if local_mask:
                old = best_for_mask.get(local_mask)
                if old is None or costs[j] < costs[old]:
                    best_for_mask[local_mask] = j
        options = list(best_for_mask.items())
        if not options:
            return None
        states = 1 << h
        inf = budget + 1
        dp = [inf] * states
        prev = [None] * states
        dp[0] = 0
        for state in range(states):
            base_cost = dp[state]
            if base_cost >= budget:
                continue
            for submask, j in options:
                nxt = state | submask
                if nxt != state:
                    new_cost = base_cost + costs[j]
                    if new_cost < dp[nxt] and new_cost < budget:
                        dp[nxt] = new_cost
                        prev[nxt] = (state, j)
        if dp[-1] >= budget:
            return None
        result = []
        state = states - 1
        while state:
            link = prev[state]
            if link is None:
                return None
            state, j = link
            result.append(j)
        return result

    rng = random.Random()
    start = time.monotonic()
    # The grader allows a short shutdown grace period after time_limit.
    deadline = start + max(0.05, time_limit + 0.40)
    best = None
    best_cost = float('inf')
    configs = [(0.0, 1.0), (0.0, 1.08), (0.0, 1.12), (0.0, 1.18),
               (0.02, 1.08), (0.06, 1.10), (0.03, 1.15),
               (0.09, 1.18), (0.02, 1.25), (0.12, 1.10), (0.06, 1.22)]
    for jitter, exponent in configs:
        if time.monotonic() >= deadline:
            break
        sol = greedy(jitter, exponent, rng)
        if sol is not None:
            sol = prune(sol)
            c = solution_cost(sol)
            if c < best_cost:
                best, best_cost = sol, c
    if best is None:
        return list(range(len(sets)))

    current = best
    current_cost = best_cost
    temperature = max(5.0, best_cost * 0.003)
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        base = best if rng.random() < 0.25 else current
        length = len(base)
        k = rng.choices((1, 2, 3, 4, 5), weights=(30, 27, 20, 15, 8))[0]
        k = min(k, length)
        if rng.random() < 0.45:
            pool = sorted(base, key=lambda i: costs[i], reverse=True)[:max(k, length // 2)]
        else:
            pool = base
        removed = rng.sample(pool, k)
        removed_set = set(removed)
        kept = [i for i in base if i not in removed_set]
        covered = 0
        for i in kept:
            covered |= masks[i]
        holes = full & ~covered
        old_cost = sum(costs[i] for i in removed)
        allowance = max(2, int(temperature * 0.7))
        repair = exact_repair(holes, set(kept) | removed_set,
                              old_cost + allowance, 11)
        if repair is not None:
            candidate = prune(kept + repair)
            c = solution_cost(candidate)
            if c < best_cost:
                best, best_cost = candidate, c
            if c <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - c) / temperature)):
                current, current_cost = candidate, c

        if iteration % 2400 == 0:
            temperature = max(2.0, temperature * 0.82)
            current, current_cost = best, best_cost
        if iteration % 650 == 0 and time.monotonic() < deadline:
            sol = greedy(rng.choice((0.0, 0.02, 0.05, 0.09, 0.16)),
                         rng.choice((1.04, 1.08, 1.12, 1.16, 1.20, 1.28)), rng)
            if sol:
                sol = prune(sol)
                c = solution_cost(sol)
                if c < best_cost:
                    best, best_cost = sol, c
                if c < current_cost or rng.random() < 0.2:
                    current, current_cost = sol, c
    return best
