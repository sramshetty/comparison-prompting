import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    masks, costs, items = [], [], []
    for s in sets:
        its = s['items']
        items.append(its)
        mask = 0
        for x in its:
            mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])
    full = (1 << n) - 1
    deadline = time.monotonic() + max(0.05, time_limit - 0.12)
    rng = random.Random()
    coverers = [[] for _ in range(n)]
    for i, its in enumerate(items):
        for x in its:
            coverers[x].append(i)
    frequencies = [len(a) for a in coverers]
    order = sorted(range(n), key=lambda x: frequencies[x])
    # Four frequency tiers approximate inverse-frequency element weights while
    # retaining fast bitset gain calculations.
    tier_masks = []
    for q in range(4):
        lo, hi = q * n // 4, (q + 1) * n // 4
        bm = 0
        for x in order[lo:hi]:
            bm |= 1 << x
        tier_masks.append(bm)
    mean_freq = sum(frequencies) / n
    tier_freq = [sum(frequencies[x] for x in order[q*n//4:(q+1)*n//4]) / max(1, len(order[q*n//4:(q+1)*n//4])) for q in range(4)]

    def construct(noise, alpha, rarity):
        covered = 0
        chosen = []
        while covered != full:
            missing = full ^ covered
            best = float('inf')
            viable = []
            for i, mask in enumerate(masks):
                if rarity:
                    gain = 0.0
                    for q in range(4):
                        gain += (mask & missing & tier_masks[q]).bit_count() * (mean_freq / tier_freq[q]) ** rarity
                else:
                    gain = (mask & missing).bit_count()
                if gain:
                    ratio = costs[i] / (gain ** alpha)
                    if ratio < best:
                        best = ratio
                    viable.append((i, ratio))
            if not viable:
                return None
            if noise <= 0:
                idx = min(viable, key=lambda p: p[1])[0]
            else:
                cutoff = best * (1.0 + noise)
                rcl = [i for i, ratio in viable if ratio <= cutoff]
                idx = rng.choice(rcl)
            chosen.append(idx)
            covered |= masks[idx]
        return chosen

    def clean(chosen):
        chosen = list(dict.fromkeys(chosen))
        cnt = [0] * n
        for i in chosen:
            for x in items[i]:
                cnt[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                for x in items[i]:
                    cnt[x] -= 1
                chosen.remove(i)
        return chosen, cnt

    def patch(missing, available, limit_cost):
        todo = missing
        extra = []
        paid = 0
        while todo:
            best_ratio = float('inf')
            best_i = -1
            for j in available:
                gain = (masks[j] & todo).bit_count()
                if gain:
                    ratio = costs[j] / gain
                    if ratio < best_ratio:
                        best_ratio, best_i = ratio, j
            if best_i < 0:
                return None
            paid += costs[best_i]
            if paid >= limit_cost:
                return None
            extra.append(best_i)
            todo &= ~masks[best_i]
        return extra

    def improve(chosen, cnt, local_deadline):
        chosen_set = set(chosen)
        while time.monotonic() < local_deadline:
            available = [j for j in range(m) if j not in chosen_set]
            available.sort(key=lambda j: costs[j])
            uniq = {}
            for i in chosen:
                mask = 0
                for x in items[i]:
                    if cnt[x] == 1:
                        mask |= 1 << x
                uniq[i] = mask
            best_delta = 0
            move = None
            extras = None
            for j in available:
                removed = [i for i in chosen if uniq[i] and not (uniq[i] & ~masks[j])]
                if removed:
                    # Removing several sets at once can uncover an element
                    # shared only by those sets, even if it is not unique to
                    # any one of them. Ensure the added set covers those too.
                    rcount = {}
                    for i in removed:
                        for x in items[i]:
                            rcount[x] = rcount.get(x, 0) + 1
                    safe = True
                    for x, num in rcount.items():
                        if cnt[x] == num and not ((masks[j] >> x) & 1):
                            safe = False
                            break
                    if safe:
                        delta = sum(costs[i] for i in removed) - costs[j]
                        if delta > best_delta:
                            best_delta, move, extras = delta, tuple(removed), [j]
            for i in chosen:
                miss = uniq[i]
                if not miss:
                    continue
                rembits = [x for x in items[i] if (miss >> x) & 1]
                if not rembits:
                    continue
                pivot = min(rembits, key=lambda x: len(coverers[x]))
                for j in coverers[pivot]:
                    if j in chosen_set or costs[j] >= costs[i]:
                        continue
                    rem = miss & ~masks[j]
                    if not rem:
                        delta = costs[i] - costs[j]
                        if delta > best_delta:
                            best_delta, move, extras = delta, (i,), [j]
                        continue
                    budget = costs[i] - costs[j]
                    if budget <= 0:
                        continue
                    for k in available:
                        if costs[k] >= budget:
                            break
                        if k != j and (masks[k] & rem) == rem:
                            delta = costs[i] - costs[j] - costs[k]
                            if delta > best_delta:
                                best_delta, move, extras = delta, (i,), [j, k]
                            break
                repl = patch(miss, available, costs[i])
                if repl is not None:
                    delta = costs[i] - sum(costs[j] for j in repl)
                    if delta > best_delta:
                        best_delta, move, extras = delta, (i,), repl
            if move is None:
                break
            for i in move:
                chosen_set.remove(i)
                for x in items[i]:
                    cnt[x] -= 1
            for j in extras:
                if j not in chosen_set:
                    chosen_set.add(j)
                    for x in items[j]:
                        cnt[x] += 1
            chosen, cnt = clean(list(chosen_set))
            chosen_set = set(chosen)
        return chosen

    params = [(0.03, 1.0, 0.0), (0.07, 1.0, 0.0), (0.13, 1.0, 0.0),
              (0.04, 1.08, 0.0), (0.10, 1.08, 0.0),
              (0.04, 1.16, 0.0), (0.12, 1.16, 0.0),
              (0.05, 1.08, 0.25), (0.12, 1.08, 0.25),
              (0.06, 1.08, 0.50), (0.12, 1.08, 0.50)]
    # First sample a range of constructive greedy variants, then spend the
    # remaining budget polishing the best few rather than letting one local
    # search consume the entire call.
    construct_until = min(deadline - 0.45, time.monotonic() + max(0.35, min(0.9, time_limit * 0.22)))
    candidates = []
    run = 0
    while time.monotonic() < construct_until:
        noise, alpha, rarity = params[run % len(params)]
        run += 1
        chosen = construct(noise, alpha, rarity)
        if chosen is None:
            continue
        chosen, cnt = clean(chosen)
        c = sum(costs[i] for i in chosen)
        key = tuple(sorted(chosen))
        if all(key != old[1] for old in candidates):
            candidates.append((c, key, chosen, cnt))
            candidates.sort(key=lambda v: v[0])
            del candidates[8:]
    if not candidates:
        return list(range(m))
    best_choice = candidates[0][2]
    best_cost = candidates[0][0]
    # Search the strongest distinct constructions. A short capped descent lets
    # us compare several basins and still retain a safety margin to the limit.
    for rank, (c, key, candidate, cnt) in enumerate(candidates[:7]):
        if time.monotonic() >= deadline - 0.03:
            break
        per_try = 0.48 if rank < 4 else 0.30
        stop = min(deadline - 0.02, time.monotonic() + per_try)
        result = improve(candidate, cnt, stop)
        rcost = sum(costs[i] for i in result)
        covered = 0
        for i in result:
            covered |= masks[i]
        if covered == full and rcost < best_cost:
            best_cost, best_choice = rcost, result
    covered = 0
    for i in best_choice:
        covered |= masks[i]
    return best_choice if covered == full else list(range(m))
