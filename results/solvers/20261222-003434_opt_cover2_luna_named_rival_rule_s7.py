import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    masks, costs, elems = [], [], []
    freq = [0] * n
    for s in sets:
        es = s['items']
        elems.append(es)
        mask = 0
        for x in es:
            if 0 <= x < n:
                mask |= 1 << x
                freq[x] += 1
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1
    ordered_freq = sorted(freq)
    q25 = ordered_freq[n // 4]
    q65 = ordered_freq[(n * 65) // 100]
    rarity_masks = [0, 0, 0]
    for x, f in enumerate(freq):
        tier = 0 if f > q65 else (1 if f > q25 else 2)
        rarity_masks[tier] |= 1 << x
    deadline = time.monotonic() + max(0.05, float(time_limit) * 0.88)
    rng = random.Random(21347 + n * 17 + m)

    def construct(alpha, noise, seed, rarity=None):
        r = random.Random(seed)
        covered = 0
        picked = []
        used = bytearray(m)
        while covered != full:
            missing = full ^ covered
            best_i = -1
            best_score = float('inf')
            if rarity is None:
                for i in range(m):
                    if used[i]:
                        continue
                    gain = (masks[i] & missing).bit_count()
                    if not gain:
                        continue
                    score = costs[i] / (gain ** alpha)
                    if noise:
                        score *= 1.0 + (2.0 * r.random() - 1.0) * noise
                    if score < best_score:
                        best_score, best_i = score, i
            else:
                wm0, wm1, wm2 = rarity_masks
                w0, w1, w2 = rarity
                for i in range(m):
                    if used[i]:
                        continue
                    mask = masks[i] & missing
                    gain = ((mask & wm0).bit_count() + w1 * (mask & wm1).bit_count()
                            + w2 * (mask & wm2).bit_count())
                    if not gain:
                        continue
                    score = costs[i] / (gain ** alpha)
                    if noise:
                        score *= 1.0 + (2.0 * r.random() - 1.0) * noise
                    if score < best_score:
                        best_score, best_i = score, i
            if best_i < 0:
                return picked
            used[best_i] = 1
            picked.append(best_i)
            covered |= masks[best_i]
        return picked

    def cost_of(sol):
        return sum(costs[i] for i in sol)

    def fill(uncovered, unavailable, budget, alpha=1.0):
        if not uncovered:
            return [], 0
        added = []
        total = 0
        blocked = bytearray(unavailable)
        while uncovered:
            best_i = -1
            best_score = float('inf')
            for j in range(m):
                if blocked[j] or costs[j] + total >= budget:
                    continue
                gain = (masks[j] & uncovered).bit_count()
                if gain:
                    score = costs[j] / (gain ** alpha)
                    if score < best_score:
                        best_score, best_i = score, j
            if best_i < 0:
                return None, None
            added.append(best_i)
            total += costs[best_i]
            blocked[best_i] = 1
            uncovered &= ~masks[best_i]
        return added, total

    def counts_for(sol):
        counts = [0] * n
        for i in sol:
            for x in elems[i]:
                counts[x] += 1
        return counts

    def prune(sol):
        sol = list(dict.fromkeys(sol))
        changed = True
        while changed:
            changed = False
            counts = counts_for(sol)
            for i in sol[:]:
                if all(counts[x] > 1 for x in elems[i]):
                    sol.remove(i)
                    changed = True
                    break
        return sol

    def add_drop(sol, counts, end_time):
        while time.monotonic() < end_time:
            selected = bytearray(m)
            for i in sol:
                selected[i] = 1
            owner = [-1] * n
            need = [0] * m
            for i in sol:
                for x in elems[i]:
                    if counts[x] == 1:
                        owner[x] = i
                        need[i] += 1
            best_j = -1
            best_drop = None
            best_gain = 0
            best_counts = None
            for j in range(m):
                if selected[j]:
                    continue
                hits = {}
                for x in elems[j]:
                    i = owner[x]
                    if i >= 0:
                        hits[i] = hits.get(i, 0) + 1
                cand = [i for i, h in hits.items() if h == need[i]]
                potential = sum(costs[i] for i in cand)
                if potential <= costs[j]:
                    continue
                tc = counts.copy()
                for x in elems[j]:
                    tc[x] += 1
                drop = []
                saving = 0
                for i in sorted(cand, key=lambda q: costs[q], reverse=True):
                    if all(tc[x] > 1 for x in elems[i]):
                        drop.append(i)
                        saving += costs[i]
                        for x in elems[i]:
                            tc[x] -= 1
                gain = saving - costs[j]
                if gain > best_gain:
                    best_gain = gain
                    best_j, best_drop, best_counts = j, drop, tc
            if best_j < 0:
                break
            dropped = set(best_drop)
            sol[:] = [i for i in sol if i not in dropped]
            sol.append(best_j)
            counts = best_counts
        return sol, counts

    def quick_improve(sol, end_time):
        sol = prune(sol)
        return add_drop(sol, counts_for(sol), end_time)[0]

    def pair_ejection(sol, counts, ranked, end_time, current_cost):
        selected = bytearray(m)
        for j in sol:
            selected[j] = 1
        best = None
        best_cost = current_cost
        for _, i in ranked[:14]:
            if time.monotonic() >= end_time:
                break
            u = 0
            for x in elems[i]:
                if counts[x] == 1:
                    u |= 1 << x
            if not u:
                continue
            usize = u.bit_count()
            firsts = []
            for a in range(m):
                if selected[a]:
                    continue
                gain = (masks[a] & u).bit_count()
                if 0 < gain < usize:
                    firsts.append((costs[a] / gain, a))
            firsts.sort()
            for _, a in firsts[:90]:
                rem = u & ~masks[a]
                bbest = -1
                cbest = float('inf')
                for b in range(m):
                    if b == a or selected[b] or costs[b] >= cbest:
                        continue
                    if masks[b] & rem == rem:
                        bbest, cbest = b, costs[b]
                if bbest >= 0 and costs[a] + cbest <= costs[i] * 2.5:
                    trial = prune([j for j in sol if j != i] + [a, bbest])
                    c = cost_of(trial)
                    if c < best_cost:
                        best, best_cost = trial, c
        return best

    def improve(sol, end_time, random_ruin=0):
        sol = prune(sol)
        counts = counts_for(sol)
        sol, counts = add_drop(sol, counts, end_time)
        while time.monotonic() < end_time:
            current_cost = cost_of(sol)
            counts = counts_for(sol)
            ranked = []
            for i in sol:
                u = sum(1 for x in elems[i] if counts[x] == 1)
                if u:
                    ranked.append((costs[i] / u, i))
            ranked.sort(reverse=True)
            best_candidate = None
            best_value = current_cost
            unavailable = bytearray(m)
            for j in sol:
                unavailable[j] = 1
            for _, i in ranked[:55]:
                if time.monotonic() >= end_time:
                    break
                uncovered = 0
                for x in elems[i]:
                    if counts[x] == 1:
                        uncovered |= 1 << x
                unavailable[i] = 1
                budget = min(current_cost, costs[i] * 2.7 + 1)
                repl, _ = fill(uncovered, unavailable, budget, 1.15)
                unavailable[i] = 0
                if repl is None:
                    continue
                trial = prune([j for j in sol if j != i] + repl)
                value = cost_of(trial)
                if value < best_value:
                    best_value = value
                    best_candidate = trial
            if best_candidate is not None:
                sol = best_candidate
                sol, counts = add_drop(sol, counts_for(sol), end_time)
                continue
            paired = pair_ejection(sol, counts, ranked, end_time, current_cost)
            if paired is not None:
                sol = paired
                sol, counts = add_drop(sol, counts_for(sol), end_time)
                continue
            if random_ruin and len(sol) >= 3:
                for _ in range(random_ruin):
                    if time.monotonic() >= end_time:
                        break
                    k = rng.choice((2, 2, 3, 3, 4))
                    rem = rng.sample(sol, min(k, len(sol)))
                    remset = set(rem)
                    remcost = sum(costs[j] for j in rem)
                    rc = [0] * n
                    for j in sol:
                        if j not in remset:
                            for x in elems[j]:
                                rc[x] += 1
                    uncovered = 0
                    for j in rem:
                        for x in elems[j]:
                            if rc[x] == 0:
                                uncovered |= 1 << x
                    if not uncovered:
                        sol = [j for j in sol if j not in remset]
                        break
                    unavailable = bytearray(m)
                    for j in sol:
                        if j not in remset:
                            unavailable[j] = 1
                    repl, c = fill(uncovered, unavailable, remcost, 1.15)
                    if repl is not None and c < remcost:
                        sol = [j for j in sol if j not in remset] + repl
                        break
                else:
                    break
                sol, counts = add_drop(sol, counts_for(sol), end_time)
                continue
            break
        return sol

    pool = []
    seen = set()
    alphas = (1.15, 1.2, 1.1, 1.25, 1.0, 1.3, 1.15, 1.05, 1.22, 1.12,
              1.18, 1.1)
    noises = (0.10, 0.22, 0.32, 0.14, 0.38, 0.25, 0.05, 0.30, 0.18, 0.42,
              0.16, 0.28)
    rarities = (None,) * 9 + ((1, 2, 4), (1, 1, 3), (1, 2, 5))
    tries = 0
    while time.monotonic() < deadline - 1.2:
        ix = tries % len(alphas)
        s = construct(alphas[ix], noises[ix], rng.randrange(1 << 30), rarities[ix])
        s = quick_improve(s, min(deadline - 1.0, time.monotonic() + 0.012))
        sig = tuple(sorted(s))
        if sig not in seen:
            seen.add(sig)
            pool.append((cost_of(s), s))
            pool.sort(key=lambda x: x[0])
            if len(pool) > 8:
                pool.pop()
        tries += 1
    if not pool:
        s = construct(1.15, 0.1, 1)
        pool = [(cost_of(s), s)]
    best = min(pool, key=lambda x: x[0])[1]
    for _, candidate in pool:
        if time.monotonic() >= deadline - 0.35:
            break
        cap = min(0.25, max(0.04, (deadline - time.monotonic()) / max(1, len(pool))))
        candidate = improve(candidate, time.monotonic() + cap, random_ruin=10)
        if cost_of(candidate) < cost_of(best):
            best = candidate
    best = improve(best, deadline, random_ruin=60)
    return list(dict.fromkeys(best))
