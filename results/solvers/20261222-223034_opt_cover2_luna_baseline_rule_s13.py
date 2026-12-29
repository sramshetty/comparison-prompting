import time
import random
import math


def solve(instance, time_limit):
    n_univ = instance['universe']
    sets = instance['sets']
    n = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
    full = (1 << n_univ) - 1

    # Discard exact duplicates and sets dominated by a no-more-expensive superset.
    order = sorted(range(n), key=lambda i: (costs[i], -masks[i].bit_count()))
    candidates, kept_masks, kept_costs = [], [], []
    for i in order:
        m, c = masks[i], costs[i]
        for km, kc in zip(kept_masks, kept_costs):
            if kc <= c and (m & ~km) == 0:
                break
        else:
            candidates.append(i)
            kept_masks.append(m)
            kept_costs.append(c)
    cm = [masks[i] for i in candidates]
    cc = [costs[i] for i in candidates]
    union = 0
    freq = [0] * n_univ
    for m in cm:
        union |= m
        x = m
        while x:
            b = x & -x
            freq[b.bit_length() - 1] += 1
            x ^= b
    if union != full:
        return list(range(n))

    # Frequency-weighted gains give a little extra priority to less common items.
    fs = sorted(freq)
    cuts = [fs[int(len(fs) * z)] for z in (0.20, 0.40, 0.60)]
    rare_masks = [0, 0, 0, 0]
    for e, f in enumerate(freq):
        b = 0 if f <= cuts[0] else (1 if f <= cuts[1] else (2 if f <= cuts[2] else 3))
        rare_masks[b] |= 1 << e
    rare_weights = (140, 115, 90, 75)

    start = time.monotonic()
    lim = max(0.05, min(float(time_limit), 4.0))
    deadline = start + lim * 0.98
    restart_deadline = start + lim * 0.32
    rng = random.Random(912381 + n_univ * 31 + n)

    def construct(noise=0.0, target=full, forbidden=None, rarity=False):
        rem = target
        picked = []
        banned = forbidden if forbidden is not None else set()
        while rem:
            best, bestval = -1, float('inf')
            for j, m in enumerate(cm):
                if j in banned:
                    continue
                x = m & rem
                if not x:
                    continue
                if rarity:
                    gain = sum((x & rare_masks[k]).bit_count() * rare_weights[k] for k in range(4))
                else:
                    gain = x.bit_count()
                val = cc[j] / gain
                if noise:
                    val *= rng.uniform(1.0 - noise, 1.0 + noise)
                if val < bestval:
                    bestval, best = val, j
            if best < 0:
                return None
            picked.append(best)
            rem &= ~cm[best]
        return picked

    def cost_of(sol):
        return sum(cc[j] for j in sol)

    def reduce_solution(sol):
        counts = [0] * n_univ
        for j in sol:
            m = cm[j]
            while m:
                b = m & -m
                counts[b.bit_length() - 1] += 1
                m ^= b
        alive = set(sol)
        for j in sorted(sol, key=lambda x: cc[x], reverse=True):
            if j not in alive:
                continue
            m = cm[j]
            while m:
                b = m & -m
                if counts[b.bit_length() - 1] <= 1:
                    break
                m ^= b
            else:
                m = cm[j]
                while m:
                    b = m & -m
                    counts[b.bit_length() - 1] -= 1
                    m ^= b
                alive.discard(j)
        return list(alive)

    def repair(sol, rounds=2):
        sol = reduce_solution(sol)
        for _ in range(rounds):
            improved = False
            rng.shuffle(sol)
            for old in list(sol):
                if old not in sol:
                    continue
                if time.monotonic() > deadline:
                    return sol
                covered_other = 0
                for j in sol:
                    if j != old:
                        covered_other |= cm[j]
                holes = cm[old] & ~covered_other
                if not holes:
                    sol.remove(old)
                    improved = True
                    continue
                blocked = set(sol)
                blocked.add(old)
                replacement = construct(target=holes, forbidden=blocked)
                if replacement is not None and cost_of(replacement) < cc[old]:
                    sol.remove(old)
                    sol.extend(replacement)
                    sol = reduce_solution(sol)
                    improved = True
            if not improved:
                break
        return sol

    best = construct()
    if best is None:
        return list(range(n))
    best = repair(best, 2)
    best_cost = cost_of(best)
    current = best[:]
    current_cost = best_cost
    pool = [best[:]]

    while time.monotonic() < restart_deadline and time.monotonic() < deadline:
        cand = construct(noise=rng.choice((0.04, 0.08, 0.13, 0.20, 0.30)), rarity=rng.random() < 0.40)
        if cand is None:
            continue
        cand = repair(cand, 1)
        c = cost_of(cand)
        if c < best_cost:
            best, best_cost = cand[:], c
        if len(pool) < 8 or c < best_cost + 120:
            pool.append(cand[:])
            if len(pool) > 8:
                pool.pop(1)
        if c < current_cost or rng.random() < 0.16:
            current, current_cost = cand, c

    steps = 0
    while time.monotonic() < deadline:
        steps += 1
        sol = current
        k = rng.choice((1, 2, 2, 3, 4, 6, 8, 12, 16, 22))
        k = min(k, len(sol))
        if rng.random() < 0.45:
            ranked = sorted(sol, key=lambda j: cc[j], reverse=True)
            head = ranked[:max(k, len(ranked) // 2)]
            destroyed = set(rng.sample(head, k))
        else:
            destroyed = set(rng.sample(sol, k))
        remain = [j for j in sol if j not in destroyed]
        covered = 0
        for j in remain:
            covered |= cm[j]
        holes = full & ~covered
        if holes:
            replacement = construct(noise=rng.choice((0.0, 0.04, 0.08, 0.15)), target=holes, forbidden=set(remain), rarity=rng.random() < 0.12)
            if replacement is None:
                continue
        else:
            replacement = []
        cand = reduce_solution(remain + replacement)
        c = cost_of(cand)
        if c < best_cost:
            best, best_cost = cand[:], c
        delta = c - current_cost
        elapsed = (time.monotonic() - start) / max(0.01, deadline - start)
        temp = max(4.0, 55.0 * (1.0 - min(1.0, elapsed)))
        if delta <= 0 or rng.random() < 0.12 * math.exp(-delta / temp):
            current, current_cost = cand, c
        if steps % 180 == 0 and current_cost > best_cost + 75:
            if pool and rng.random() < 0.5:
                current = rng.choice(pool)[:]
                current_cost = cost_of(current)
            else:
                current, current_cost = best[:], best_cost

    return sorted(candidates[j] for j in set(best))
