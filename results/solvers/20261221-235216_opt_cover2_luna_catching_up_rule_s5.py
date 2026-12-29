import math
import random
import time


def solve(instance, time_limit):
    start = time.perf_counter()
    deadline = start + max(0.05, float(time_limit) - 0.20)
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    full = (1 << n) - 1
    costs = [int(s['cost']) for s in raw]
    masks = []
    incidence = [[] for _ in range(n)]
    degree = [0] * n
    for i, s in enumerate(raw):
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                bit = 1 << x
                b |= bit
        masks.append(b)
        z = b
        while z:
            bit = z & -z
            x = bit.bit_length() - 1
            incidence[x].append(i)
            degree[x] += 1
            z ^= bit

    powers = (0.70, 0.80, 0.90, 1.00, 1.10)
    low_cut = sorted(degree)[max(0, n // 3 - 1)]
    scarce = sum((1 << x) for x, d in enumerate(degree) if d <= low_cut)
    denominators = {p: [c ** p for c in costs] for p in powers}

    # Weighted greedy with optional noise and a tunable cost exponent. The
    # exponent variants create materially different covers to seed local search.
    def greedy(target, initial=0, jitter=0.0, rng=None, power=1.0, boost=0.0):
        rem = target & ~initial
        if not rem:
            return []
        den = denominators.get(power)
        if den is None:
            den = [c ** power for c in costs]
        out = []
        while rem:
            best_i = -1
            best_val = -1.0
            for i, b in enumerate(masks):
                gain = (b & rem).bit_count()
                if gain:
                    if boost:
                        gain += boost * (b & rem & scarce).bit_count()
                    val = gain / den[i]
                    if jitter:
                        val *= 1.0 + jitter * (2.0 * rng.random() - 1.0)
                    if val > best_val:
                        best_val = val
                        best_i = i
            if best_i < 0:
                return None
            out.append(best_i)
            rem &= ~masks[best_i]
        return out

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cnt = [0] * n
        for i in chosen:
            b = masks[i]
            while b:
                bit = b & -b
                cnt[bit.bit_length() - 1] += 1
                b ^= bit
        # Expensive redundant sets are most valuable to remove first.
        chosen.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in chosen:
            b = masks[i]
            z = b
            ok = True
            while z:
                bit = z & -z
                if cnt[bit.bit_length() - 1] <= 1:
                    ok = False
                    break
                z ^= bit
            if ok:
                z = b
                while z:
                    bit = z & -z
                    cnt[bit.bit_length() - 1] -= 1
                    z ^= bit
            else:
                kept.append(i)
        return kept

    def total(sol):
        return sum(costs[i] for i in sol)

    def pair_improve(sol):
        """Replace two selected sets by one set when that preserves coverage."""
        sol = list(sol)
        for _ in range(4):
            cnt = [0] * n
            for i in sol:
                z = masks[i]
                while z:
                    bit = z & -z
                    cnt[bit.bit_length() - 1] += 1
                    z ^= bit
            one = two = 0
            for x, c in enumerate(cnt):
                if c == 1:
                    one |= 1 << x
                elif c == 2:
                    two |= 1 << x
            old_cost = total(sol)
            ordered = sorted(sol, key=lambda i: costs[i], reverse=True)
            changed = False
            for ai, i in enumerate(ordered):
                bi_mask = masks[i]
                for j in ordered[ai + 1:]:
                    pair_cost = costs[i] + costs[j]
                    req = (bi_mask & one) | (masks[j] & one) | (bi_mask & masks[j] & two)
                    if not req:
                        continue
                    # Any replacement must be cheaper and contain all elements
                    # covered exclusively by this pair.
                    anchor = (req & -req).bit_length() - 1
                    for q in incidence[anchor]:
                        if costs[q] >= pair_cost or (masks[q] & req) != req:
                            continue
                        cand = prune([x for x in sol if x != i and x != j] + [q])
                        if total(cand) < old_cost:
                            sol = cand
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if not changed:
                break
        return sol

    def exact_repair(target, incumbent, node_limit=500):
        """Small bounded branch-and-bound set-cover repair for a LNS patch."""
        if not target:
            return []
        best = list(incumbent)
        best_cost = total(best)
        nodes = 0
        memo = {}

        def search(rem, cost, picked):
            nonlocal nodes, best, best_cost
            if not rem:
                if cost < best_cost:
                    best_cost = cost
                    best = picked[:]
                return
            if nodes >= node_limit or cost >= best_cost:
                return
            nodes += 1
            old = memo.get(rem)
            if old is not None and old <= cost:
                return
            memo[rem] = cost

            # Branch on the most constrained currently-uncovered element.
            z = rem
            chosen_x = -1
            chosen_opts = None
            while z:
                bit = z & -z
                x = bit.bit_length() - 1
                opts = [q for q in incidence[x]
                        if cost + costs[q] < best_cost and (masks[q] & rem)]
                if not opts:
                    return
                if chosen_opts is None or len(opts) < len(chosen_opts):
                    chosen_x = x
                    chosen_opts = opts
                    if len(opts) == 1:
                        break
                z ^= bit

            # Strong options first generally produce a useful upper bound early.
            chosen_opts.sort(key=lambda q: (costs[q] / max(1, (masks[q] & rem).bit_count()), costs[q]))
            for q in chosen_opts:
                search(rem & ~masks[q], cost + costs[q], picked + [q])
                if nodes >= node_limit:
                    break

        search(target, 0, [])
        return best

    rng = random.Random()
    best = greedy(full, rng=rng)
    if best is None:
        return list(range(m))
    best = pair_improve(prune(best))
    best_cost = total(best)
    current = best[:]
    current_cost = best_cost

    # Multiple cheap starts: these also help when the best first greedy cover
    # is trapped in a poor local basin.
    for setting in ((0.70, 0.0, 0.0), (0.80, 0.0, 0.0), (0.90, 0.0, 0.0),
                    (1.00, 0.10, 0.0), (0.75, 0.22, 0.0), (0.90, 0.22, 0.0),
                    (1.00, 0.28, 0.0), (0.80, 0.0, 0.5), (0.90, 0.0, 0.5)):
        if time.perf_counter() >= deadline:
            break
        power, level, boost = setting
        cand = greedy(full, jitter=level, rng=rng, power=power, boost=boost)
        if cand is not None:
            cand = prune(cand)
            c = total(cand)
            if c < best_cost:
                best, best_cost = cand, c
                current, current_cost = cand[:], c

    # Large-neighbourhood search: remove a group of selected sets, then rebuild
    # the uncovered portion. Annealing permits temporary uphill moves.
    iteration = 0
    while time.perf_counter() < deadline:
        iteration += 1
        if iteration % 9 == 0 or not current:
            base = best
        else:
            base = current

        # Identify sets with expensive private coverage; disrupting these is
        # more likely to expose a replaceable portion of the current solution.
        cnt = [0] * n
        for i in base:
            z = masks[i]
            while z:
                bit = z & -z
                cnt[bit.bit_length() - 1] += 1
                z ^= bit
        private = 0
        for x, c in enumerate(cnt):
            if c == 1:
                private |= 1 << x
        rank = {i: costs[i] / max(1, (masks[i] & private).bit_count()) ** 0.65 for i in base}

        # Mostly small exchanges, with occasional larger perturbations to
        # escape a locally consistent collection of sets.
        if rng.random() < 0.68:
            k = rng.randint(1, min(10, len(base)))
        elif rng.random() < 0.78:
            k = rng.randint(8, min(20, len(base)))
        else:
            k = rng.randint(16, min(30, max(16, len(base) // 3)))
        k = min(k, len(base))
        if rng.random() < 0.58:
            pool = sorted(base, key=lambda i: rank[i], reverse=True)
            pool = pool[:max(k, (len(pool) * 2) // 3)]
            rem_ids = set(rng.sample(pool, min(k, len(pool))))
        else:
            rem_ids = set(rng.sample(base, min(k, len(base))))
        retained = [i for i in base if i not in rem_ids]
        covered = 0
        for i in retained:
            covered |= masks[i]
        target = 0
        for i in rem_ids:
            target |= masks[i]
        target &= ~covered
        power = rng.choice((0.70, 0.80, 0.90, 1.00))
        add = greedy(target, initial=covered,
                     jitter=rng.choice((0.025, 0.07, 0.14, 0.24)),
                     rng=rng, power=power)
        if add is None:
            continue
        if iteration % 9 == 0 and target.bit_count() <= 58:
            add = exact_repair(target, add, node_limit=450)
        cand = prune(retained + add)
        c = total(cand)
        if c < best_cost:
            cand = pair_improve(cand)
            c = total(cand)
            if c < best_cost:
                best, best_cost = cand, c
        temp = 20.0 if iteration % 9 else 9.0
        if c <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - c) / temp)):
            current, current_cost = cand, c
        if iteration % 35 == 0 and current_cost > best_cost + 100:
            current, current_cost = best[:], best_cost

    return list(best)
