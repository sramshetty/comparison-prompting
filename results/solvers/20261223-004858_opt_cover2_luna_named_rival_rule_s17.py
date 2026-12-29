import time
import random
import math


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    full = (1 << n) - 1
    masks = []
    items = []
    costs = []
    freq = [0] * n
    for s in sets:
        a = s['items']
        items.append(a)
        costs.append(s['cost'])
        mask = 0
        for x in a:
            mask |= 1 << x
            freq[x] += 1
        masks.append(mask)

    alive = [True] * m
    seen = {}
    for i in sorted(range(m), key=lambda j: costs[j]):
        if masks[i] in seen:
            alive[i] = False
        else:
            seen[masks[i]] = i
    candidates = [i for i in range(m) if alive[i] and masks[i]]
    meanfreq = sum(freq) / max(1, n)
    raremask = commonmask = 0
    for x, f in enumerate(freq):
        if f < 0.78 * meanfreq:
            raremask |= 1 << x
        elif f > 1.25 * meanfreq:
            commonmask |= 1 << x

    start = time.perf_counter()
    budget = max(0.05, min(float(time_limit), 4.0) - 0.28)
    greedy_deadline = start + budget * 0.61
    deadline = start + budget
    rng = random.Random(137 + n * 17 + m)
    best_sol = None
    best_cost = float('inf')

    def prune(sel):
        counts = [0] * n
        for i in sel:
            for x in items[i]:
                counts[x] += 1
        chosen = set(sel)
        for i in sorted(sel, key=lambda j: (costs[j], len(items[j])), reverse=True):
            if i in chosen and all(counts[x] > 1 for x in items[i]):
                chosen.remove(i)
                for x in items[i]:
                    counts[x] -= 1
        return list(chosen), counts

    def single_descent(sel, counts, total, until):
        while time.perf_counter() < until:
            chosen = set(sel)
            changed = False
            for old in sorted(sel, key=lambda i: costs[i], reverse=True):
                if time.perf_counter() >= until:
                    break
                missing = 0
                for x in items[old]:
                    if counts[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue
                # First try a true one-for-one exchange; the greedy repair
                # below can otherwise miss a cheap direct superset.
                direct = -1
                direct_cost = costs[old]
                for j in candidates:
                    if j != old and j not in chosen and costs[j] < direct_cost and (masks[j] & missing) == missing:
                        direct = j
                        direct_cost = costs[j]
                if direct >= 0:
                    todo = 0
                    adds = [direct]
                    addcost = costs[direct]
                else:
                    todo = missing
                    adds = []
                    addcost = 0
                    while todo:
                        best = -1
                        best_ratio = 0.0
                        for j in candidates:
                            if j == old or j in chosen or costs[j] + addcost >= costs[old]:
                                continue
                            gain = (masks[j] & todo).bit_count()
                            if gain:
                                ratio = gain / costs[j]
                                if ratio > best_ratio:
                                    best_ratio = ratio
                                    best = j
                        if best < 0:
                            break
                        adds.append(best)
                        addcost += costs[best]
                        todo &= ~masks[best]
                if not todo and addcost < costs[old]:
                    for x in items[old]:
                        counts[x] -= 1
                    sel.remove(old)
                    for j in adds:
                        sel.append(j)
                        for x in items[j]:
                            counts[x] += 1
                    total += addcost - costs[old]
                    changed = True
                    break
            if not changed:
                break
        return sel, counts, total

    def anneal(sel, counts, total, until):
        current = sel[:]
        cur_counts = counts[:]
        cur_cost = total
        best = current[:]
        best_val = cur_cost
        anneal_start = time.perf_counter()
        duration = max(0.001, until - anneal_start)
        attempts = 0
        while time.perf_counter() < until:
            attempts += 1
            if len(current) < 2:
                break
            k = rng.choices((2, 3, 4, 5, 7, 9, 12, 16, 20), weights=(2, 3, 4, 4, 4, 3, 2, 2, 1))[0]
            k = min(k, len(current))
            if rng.random() < 0.45:
                pool = sorted(current, key=lambda j: costs[j], reverse=True)[:max(k + 2, len(current) // 3)]
            else:
                pool = current
            removed = rng.sample(pool, k)
            rset = set(removed)
            rem_cost = sum(costs[i] for i in removed)
            rem_counts = {}
            for i in removed:
                for x in items[i]:
                    rem_counts[x] = rem_counts.get(x, 0) + 1
            missing = 0
            for x, c in rem_counts.items():
                if c == cur_counts[x]:
                    missing |= 1 << x
            if not missing:
                continue

            forbidden = set(current) - rset
            todo = missing
            adds = []
            addcost = 0
            # For small destroy neighborhoods, explicitly search one- and
            # two-set repairs; greedy repair can miss a complementary pair.
            if k <= 4:
                ranked = []
                direct = -1
                direct_cost = rem_cost
                for j in candidates:
                    if j in forbidden or costs[j] >= rem_cost:
                        continue
                    gain = (masks[j] & missing).bit_count()
                    if not gain:
                        continue
                    if (masks[j] & missing) == missing and costs[j] < direct_cost:
                        direct, direct_cost = j, costs[j]
                    ranked.append((gain / costs[j], j))
                ranked.sort(reverse=True)
                ranked = [j for _r, j in ranked[:55]]
                pair = None
                pair_cost = rem_cost
                if direct >= 0:
                    pair = [direct]
                    pair_cost = direct_cost
                for ai in range(len(ranked)):
                    a = ranked[ai]
                    ca = costs[a]
                    if ca >= pair_cost:
                        continue
                    need = missing & ~masks[a]
                    if not need:
                        continue
                    for b in ranked[ai + 1:]:
                        cb = costs[b]
                        if ca + cb >= pair_cost:
                            continue
                        if masks[b] & need == need:
                            pair = [a, b]
                            pair_cost = ca + cb
                if pair is not None:
                    adds = pair
                    addcost = pair_cost
                    todo = 0
            # Greedy repair is a fallback for larger replacement covers.
            progress = (time.perf_counter() - anneal_start) / duration
            max_up = 0.0
            while todo:
                best_i = -1
                best_ratio = 0.0
                for j in candidates:
                    if j in forbidden or j in adds or addcost + costs[j] > rem_cost + max_up:
                        continue
                    gain = (masks[j] & todo).bit_count()
                    if gain:
                        ratio = gain / costs[j]
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_i = j
                if best_i < 0:
                    break
                adds.append(best_i)
                addcost += costs[best_i]
                todo &= ~masks[best_i]
            if todo:
                continue
            delta = addcost - rem_cost
            if delta >= 0:
                continue

            for i in removed:
                for x in items[i]:
                    cur_counts[x] -= 1
            current = [i for i in current if i not in rset]
            for j in adds:
                current.append(j)
                for x in items[j]:
                    cur_counts[x] += 1
            cur_cost += delta
            current, cur_counts, cur_cost = single_descent(current, cur_counts, cur_cost, until)
            # Remove any newly redundant sets to keep the neighborhood compact.
            if attempts % 5 == 0:
                current, cur_counts = prune(current)
                cur_cost = sum(costs[i] for i in current)
            if cur_cost < best_val:
                best_val = cur_cost
                best = current[:]
        return best, best_val

    run = 0
    while run < 500 and time.perf_counter() < greedy_deadline:
        noise = 0.0 if run == 0 else (0.035 if run < 7 else (0.09 if run < 18 else 0.17))
        alpha = (0.0, 0.4, 1.0, 2.0)[run % 4]
        pool = candidates
        uncovered = full
        selected = []
        while uncovered:
            best = -1
            bestscore = -1.0
            for i in pool:
                overlap = masks[i] & uncovered
                gain = overlap.bit_count()
                if not gain:
                    continue
                if alpha:
                    gain += alpha * (overlap & raremask).bit_count()
                    gain -= 0.28 * alpha * (overlap & commonmask).bit_count()
                score = gain / costs[i]
                if noise:
                    score *= 1.0 + noise * (2.0 * rng.random() - 1.0)
                if score > bestscore:
                    bestscore = score
                    best = i
            if best < 0:
                break
            selected.append(best)
            uncovered &= ~masks[best]
        if not uncovered:
            selected, _counts = prune(selected)
            total = sum(costs[i] for i in selected)
            if total < best_cost:
                best_cost = total
                best_sol = selected[:]
        run += 1

    if best_sol is not None:
        counts = [0] * n
        for i in best_sol:
            for x in items[i]:
                counts[x] += 1
        best_sol, counts, best_cost = single_descent(best_sol, counts, best_cost, deadline)
        best_sol, best_cost = anneal(best_sol, counts, best_cost, deadline)
        return best_sol

    uncovered = full
    ans = []
    while uncovered:
        i = max(range(m), key=lambda j: (masks[j] & uncovered).bit_count() / costs[j])
        if not (masks[i] & uncovered):
            break
        ans.append(i)
        uncovered &= ~masks[i]
    return ans
