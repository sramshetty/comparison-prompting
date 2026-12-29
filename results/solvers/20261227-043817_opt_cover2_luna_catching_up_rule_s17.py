import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if not n:
        return []

    masks, costs, elems = [], [], []
    degree = [0] * n
    for s in sets:
        it = tuple(set(s['items']))
        elems.append(it)
        mask = 0
        for x in it:
            if 0 <= x < n:
                mask |= 1 << x
                degree[x] += 1
        masks.append(mask)
        costs.append(s['cost'])
    ranked = sorted(range(n), key=lambda x: degree[x])
    rare = 0
    low = ranked[:n // 2]
    high = ranked[n // 2:]
    for x in low:
        rare |= 1 << x
    common = ((1 << n) - 1) ^ rare
    lo_avg = sum(degree[x] for x in low) / max(1, len(low))
    hi_avg = sum(degree[x] for x in high) / max(1, len(high))
    avg = sum(degree) / max(1, n)
    rw, cw = (avg / max(1, lo_avg)) ** 0.4, (avg / max(1, hi_avg)) ** 0.4
    group_masks = [(mask & rare, mask & common) for mask in masks]

    full = (1 << n) - 1
    rng = random.Random()
    start = time.perf_counter()
    budget = max(0.05, min(float(time_limit) * 0.91, float(time_limit) - 0.18))
    deadline = start + budget
    search_deadline = deadline - min(0.50, budget * 0.18)
    cost_order = sorted(range(m), key=lambda j: costs[j])

    def prune(chosen):
        if len(chosen) < 2:
            return chosen
        cnt = [0] * n
        for j in chosen:
            for x in elems[j]:
                if x < n:
                    cnt[x] += 1
        order = sorted(chosen, key=lambda j: costs[j], reverse=True)
        alive = set(chosen)
        for j in order:
            if j in alive and all(x >= n or cnt[x] > 1 for x in elems[j]):
                alive.remove(j)
                for x in elems[j]:
                    if x < n:
                        cnt[x] -= 1
        return list(alive)

    def fill(seed, noise=0.0, alpha=1.0, forbidden=None, weighted=False):
        chosen = list(seed)
        used = set(chosen)
        if forbidden is None:
            forbidden = ()
        covered = 0
        for j in chosen:
            covered |= masks[j]
        uncovered = full ^ covered
        while uncovered:
            best = None
            best_score = float('inf')
            for j, mask in enumerate(masks):
                if j in forbidden or not mask:
                    continue
                if weighted:
                    gm = group_masks[j]
                    gain = rw * (gm[0] & uncovered).bit_count() + cw * (gm[1] & uncovered).bit_count()
                else:
                    gain = (mask & uncovered).bit_count()
                if not gain:
                    continue
                score = costs[j] / (gain ** alpha)
                if noise and score <= best_score * (1.0 + noise):
                    score *= rng.uniform(1.0, 1.0 + noise)
                if score < best_score:
                    best_score = score
                    best = j
            if best is None:
                return None
            if best not in used:
                chosen.append(best)
                used.add(best)
            uncovered &= ~masks[best]
        return prune(chosen)

    def one_for_one(chosen, stop_time):
        chosen = list(chosen)
        while time.perf_counter() < stop_time:
            cnt = [0] * n
            present = set(chosen)
            for j in chosen:
                for x in elems[j]:
                    if x < n:
                        cnt[x] += 1
            best_saving = 0
            best_move = None
            for j in chosen:
                need = 0
                for x in elems[j]:
                    if x < n and cnt[x] == 1:
                        need |= 1 << x
                if not need:
                    continue
                cj = costs[j]
                for q in cost_order:
                    cq = costs[q]
                    if cq >= cj:
                        break
                    if q not in present and (masks[q] & need) == need:
                        saving = cj - cq
                        if saving > best_saving:
                            best_saving = saving
                            best_move = (j, q)
                        break
            if best_move is None:
                break
            j, q = best_move
            chosen = [q if x == j else x for x in chosen]
            chosen = prune(chosen)
        return chosen

    def one_to_two(chosen, stop_time):
        chosen = list(chosen)
        while time.perf_counter() < stop_time:
            cnt = [0] * n
            present = set(chosen)
            for j in chosen:
                for x in elems[j]:
                    if x < n:
                        cnt[x] += 1
            best_saving = 0
            best_move = None
            for old in chosen:
                need = 0
                for x in elems[old]:
                    if x < n and cnt[x] == 1:
                        need |= 1 << x
                if not need:
                    continue
                oldcost = costs[old]
                cand = []
                for q in cost_order:
                    if costs[q] >= oldcost:
                        break
                    if q not in present:
                        g = masks[q] & need
                        if g:
                            cand.append((costs[q], q, masks[q]))
                pair_cost = oldcost
                pair = None
                for a in range(len(cand)):
                    ca, qa, ma = cand[a]
                    if ca + cand[0][0] >= pair_cost:
                        break
                    for b in range(a + 1, len(cand)):
                        cb, qb, mb = cand[b]
                        sm = ca + cb
                        if sm >= pair_cost:
                            break
                        if (ma | mb) & need == need:
                            pair_cost = sm
                            pair = (qa, qb)
                            break
                if pair is not None and oldcost - pair_cost > best_saving:
                    best_saving = oldcost - pair_cost
                    best_move = (old, pair[0], pair[1])
            if best_move is None:
                break
            old, q1, q2 = best_move
            chosen = [x for x in chosen if x != old]
            chosen.extend((q1, q2))
            chosen = prune(chosen)
        return chosen

    def two_to_one(chosen, stop_time):
        chosen = list(chosen)
        while time.perf_counter() < stop_time:
            cnt = [0] * n
            present = set(chosen)
            for j in chosen:
                for x in elems[j]:
                    if x < n:
                        cnt[x] += 1
            order = sorted(chosen, key=lambda j: costs[j], reverse=True)[:55]
            best_saving = 0
            best_move = None
            for ai in range(len(order)):
                a = order[ai]
                for bi in range(ai + 1, len(order)):
                    b = order[bi]
                    need = 0
                    bitems = set(elems[b])
                    for x in elems[a]:
                        if cnt[x] == 1 or (cnt[x] == 2 and x in bitems):
                            need |= 1 << x
                    for x in elems[b]:
                        if cnt[x] == 1:
                            need |= 1 << x
                    if not need:
                        continue
                    paircost = costs[a] + costs[b]
                    for q in cost_order:
                        cq = costs[q]
                        if cq >= paircost:
                            break
                        if q not in present and (masks[q] & need) == need:
                            saving = paircost - cq
                            if saving > best_saving:
                                best_saving = saving
                                best_move = (a, b, q)
                            break
            if best_move is None:
                break
            a, b, q = best_move
            chosen = [x for x in chosen if x != a and x != b]
            chosen.append(q)
            chosen = prune(chosen)
        return chosen

    def total(ch):
        return sum(costs[j] for j in ch)

    best = fill([], 0.0, 1.18, weighted=True)
    if best is None:
        return list(range(m))
    best_cost = total(best)
    pool = [(best_cost, best[:])]

    while time.perf_counter() < search_deadline:
        elapsed = time.perf_counter() - start
        if elapsed < budget * 0.65:
            seed = []
            forbidden = ()
            noise = rng.choice((0.0, 0.04, 0.08, 0.13, 0.18))
            alpha = rng.choice((1.08, 1.14, 1.20, 1.26, 1.32))
            weighted = rng.random() < 0.32
        else:
            current = best[:]
            k = len(current)
            if rng.random() < 0.48:
                remove_count = 1 if rng.random() < 0.65 else rng.randint(2, min(5, k))
                cnt = [0] * n
                for j in current:
                    for x in elems[j]:
                        if x < n:
                            cnt[x] += 1
                priority = []
                for j in current:
                    unique_count = sum(1 for x in elems[j] if x < n and cnt[x] == 1)
                    priority.append((costs[j] / (1 + unique_count), j))
                priority.sort(reverse=True)
                cand_pool = [j for _, j in priority[:max(remove_count, (len(priority) + 1) // 2)]]
                removed = rng.sample(cand_pool, min(remove_count, len(cand_pool)))
            else:
                remove_count = max(1, int(k * rng.uniform(0.04, 0.30)))
                removed = rng.sample(current, min(remove_count, k))
            forbidden = set(removed)
            seed = [j for j in current if j not in forbidden]
            noise = rng.choice((0.0, 0.04, 0.08, 0.13))
            alpha = rng.choice((1.08, 1.16, 1.24, 1.32))
            weighted = rng.random() < 0.25
        cand = fill(seed, noise, alpha, forbidden, weighted)
        if cand is not None:
            c = total(cand)
            if c < best_cost:
                best, best_cost = cand, c
            if c <= best_cost + 250:
                cset = set(cand)
                similar = None
                for z, (pc, ps) in enumerate(pool):
                    overlap = len(cset & set(ps)) / max(1, len(cset | set(ps)))
                    if overlap > 0.90:
                        similar = z
                        break
                if similar is None:
                    pool.append((c, cand[:]))
                elif c < pool[similar][0]:
                    pool[similar] = (c, cand[:])
                pool.sort(key=lambda v: v[0])
                pool = pool[:5]

    pool.append((best_cost, best[:]))
    pool.sort(key=lambda v: v[0])
    unique = []
    for pc, ps in pool:
        pset = set(ps)
        if all(len(pset & set(us)) / max(1, len(pset | set(us))) <= 0.90 for _, us in unique):
            unique.append((pc, ps))
        if len(unique) >= 4:
            break
    for pos, (pc, ps) in enumerate(unique):
        now = time.perf_counter()
        if now >= deadline:
            break
        stop = now + (deadline - now) / (len(unique) - pos)
        x1 = now + (stop - now) * 0.25
        x2 = now + (stop - now) * 0.68
        trial = one_for_one(ps, x1)
        trial = one_to_two(trial, x2)
        trial = two_to_one(trial, stop)
        tc = total(trial)
        if tc < best_cost:
            best, best_cost = trial, tc
    return best
