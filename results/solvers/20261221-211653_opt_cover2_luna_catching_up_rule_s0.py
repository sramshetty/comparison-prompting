import time, random, math


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        x = 0
        for a in s['items']:
            x |= 1 << a
        masks.append(x)
    full = (1 << n) - 1
    by_item = [[] for _ in range(n)]
    for j, mask in enumerate(masks):
        z = mask
        while z:
            b = z & -z
            by_item[b.bit_length()-1].append(j)
            z -= b
    # Elements occurring in fewer sets are less flexible. Occasionally use
    # a small bonus for covering these early in greedy constructions.
    degrees = [len(x) for x in by_item]
    rare_order = sorted(range(n), key=lambda e: degrees[e])
    rare_mask = 0
    for e in rare_order[:max(1, n // 4)]:
        rare_mask |= 1 << e

    start = time.monotonic()
    deadline = start + max(.05, min(float(time_limit), 4.0) - .20)
    rng = random.Random(918273 + n * 37 + m)
    best, best_cost = None, float('inf')

    def iter_bits(mask):
        while mask:
            b = mask & -mask
            yield b
            mask -= b

    def prune(chosen):
        counts_by_element = [0] * n
        for i in chosen:
            z = masks[i]
            while z:
                b = z & -z
                counts_by_element[b.bit_length()-1] += 1
                z -= b
        chosen = set(chosen)
        for i in sorted(chosen, key=lambda q: costs[q], reverse=True):
            z = masks[i]
            if all(counts_by_element[b.bit_length()-1] > 1 for b in iter_bits(z)):
                chosen.remove(i)
                while z:
                    b = z & -z
                    counts_by_element[b.bit_length()-1] -= 1
                    z -= b
        return chosen

    def total(chosen):
        return sum(costs[i] for i in chosen)

    def greedy(alpha, sigma, rare_boost):
        pert = [c * math.exp(rng.uniform(-sigma, sigma)) for c in costs]
        uncovered = full
        chosen = set()
        while uncovered:
            pick = -1
            best_score = float('inf')
            for j, mask in enumerate(masks):
                gainmask = mask & uncovered
                gain = gainmask.bit_count()
                if gain:
                    value = gain + rare_boost * (gainmask & rare_mask).bit_count()
                    score = pert[j] / (value ** alpha)
                    if score < best_score:
                        best_score, pick = score, j
            if pick < 0:
                return None
            chosen.add(pick)
            uncovered &= ~masks[pick]
        return prune(chosen)

    def reverse_greedy(sigma):
        counts_by_element = [0] * n
        for mask in masks:
            z = mask
            while z:
                b = z & -z
                counts_by_element[b.bit_length()-1] += 1
                z -= b
        order = sorted(range(m), key=lambda i: costs[i] * math.exp(rng.uniform(-sigma, sigma)) / (max(1, masks[i].bit_count()) ** .65), reverse=True)
        chosen = set(range(m))
        for i in order:
            z = masks[i]
            if all(counts_by_element[b.bit_length()-1] > 1 for b in iter_bits(z)):
                chosen.remove(i)
                while z:
                    b = z & -z
                    counts_by_element[b.bit_length()-1] -= 1
                    z -= b
        return chosen

    while time.monotonic() < deadline - 1.65:
        if rng.random() < .30:
            sol = reverse_greedy(rng.uniform(.0, .32))
        else:
            if best is None:
                alpha, sigma, rb = 1.0, 0.0, 0.0
            else:
                alpha = rng.uniform(.80, 1.20)
                sigma = rng.uniform(.05, .36)
                rb = rng.uniform(0.0, 1.0)
            sol = greedy(alpha, sigma, rb)
        if sol is not None:
            c = total(sol)
            if c < best_cost:
                best, best_cost = sol, c

    if best is None:
        return list(range(m))

    def improve(sol, endtime):
        sol = set(sol)
        while time.monotonic() < endtime:
            counts_by_element = [0] * n
            for i in sol:
                z = masks[i]
                while z:
                    b = z & -z
                    counts_by_element[b.bit_length()-1] += 1
                    z -= b
            best_move, best_delta = None, 0
            ordered = sorted(sol, key=lambda q: costs[q], reverse=True)
            for j in range(m):
                if j in sol:
                    continue
                temp = counts_by_element[:]
                z = masks[j]
                while z:
                    b = z & -z
                    temp[b.bit_length()-1] += 1
                    z -= b
                rem = []
                saving = 0
                for i in ordered:
                    q = masks[i]
                    if all(temp[b.bit_length()-1] > 1 for b in iter_bits(q)):
                        rem.append(i)
                        saving += costs[i]
                        while q:
                            b = q & -q
                            temp[b.bit_length()-1] -= 1
                            q -= b
                delta = saving - costs[j]
                if delta > best_delta:
                    best_delta = delta
                    best_move = (j, rem)
            if best_move:
                j, rem = best_move
                sol.add(j)
                sol.difference_update(rem)
                continue

            changed = False
            order = sorted(sol, key=lambda i: costs[i], reverse=True)
            for i in order:
                if time.monotonic() >= endtime:
                    break
                exclusive = 0
                z = masks[i]
                while z:
                    b = z & -z
                    if counts_by_element[b.bit_length()-1] == 1:
                        exclusive |= b
                    z -= b
                if not exclusive:
                    continue
                anchor = (exclusive & -exclusive).bit_length()-1
                best_repl = None
                best_repl_cost = costs[i]
                for j in by_item[anchor]:
                    if j in sol or costs[j] >= best_repl_cost:
                        continue
                    rem = exclusive & ~masks[j]
                    if not rem:
                        best_repl, best_repl_cost = (j,), costs[j]
                        continue
                    q = rem
                    target, deg = -1, m + 1
                    while q:
                        b = q & -q
                        e = b.bit_length()-1
                        if len(by_item[e]) < deg:
                            target, deg = e, len(by_item[e])
                        q -= b
                    for k in by_item[target]:
                        if k == j or k in sol:
                            continue
                        pc = costs[j] + costs[k]
                        if pc < best_repl_cost and not (rem & ~masks[k]):
                            best_repl, best_repl_cost = (j, k), pc
                if best_repl is None:
                    need = exclusive
                    repl = []
                    replcost = 0
                    while need:
                        pick, gainbest = -1, 0
                        for j in range(m):
                            if j in sol or j == i or j in repl:
                                continue
                            gain = (masks[j] & need).bit_count()
                            ratio = gain / max(costs[j], 1e-12)
                            if gain and ratio > gainbest:
                                pick, gainbest = j, ratio
                        if pick < 0:
                            break
                        repl.append(pick)
                        replcost += costs[pick]
                        need &= ~masks[pick]
                        if replcost >= costs[i]:
                            break
                    if not need and repl and replcost < costs[i]:
                        best_repl = tuple(repl)
                if best_repl:
                    sol.remove(i)
                    sol.update(best_repl)
                    changed = True
                    break
            if not changed:
                break
        return prune(sol)

    best = improve(best, min(deadline, time.monotonic() + .65))
    best_cost = total(best)
    current = set(best)
    current_cost = best_cost
    lns_start = time.monotonic()
    lns_span = max(.01, deadline - lns_start)
    while time.monotonic() < deadline - .025:
        base = list(current)
        if len(base) < 2:
            break
        if rng.random() < .18:
            k = rng.randint(max(2, len(base)//8), max(2, min(len(base)-1, len(base)//3)))
        else:
            k = rng.randint(1, max(2, min(len(base)-1, len(base)//12)))
        counts_by_element = [0] * n
        for i in base:
            z = masks[i]
            while z:
                b = z & -z
                counts_by_element[b.bit_length()-1] += 1
                z -= b
        ranked = []
        for i in base:
            z = masks[i]
            private = 0
            while z:
                b = z & -z
                private += counts_by_element[b.bit_length()-1] == 1
                z -= b
            weight = max(1e-12, costs[i] / (private + 1.0)) ** .65
            key = -math.log(max(1e-12, rng.random())) / weight
            ranked.append((key, i))
        ranked.sort()
        removed = {i for _, i in ranked[:k]}
        sol = set(base) - removed
        covered = 0
        for i in sol:
            covered |= masks[i]
        uncovered = full & ~covered
        pert = [c * math.exp(rng.uniform(-.16, .16)) for c in costs]
        alpha = rng.uniform(.86, 1.14)
        rb = rng.uniform(0.0, .8)
        while uncovered:
            pick, best_score = -1, float('inf')
            for j, mask in enumerate(masks):
                gainmask = mask & uncovered
                gain = gainmask.bit_count()
                if gain:
                    value = gain + rb * (gainmask & rare_mask).bit_count()
                    score = pert[j] / (value ** alpha)
                    if score < best_score:
                        pick, best_score = j, score
            if pick < 0:
                sol = None
                break
            sol.add(pick)
            uncovered &= ~masks[pick]
        if sol is None:
            continue
        sol = prune(sol)
        c = total(sol)
        if c < best_cost:
            best, best_cost = sol, c
            best = improve(best, min(deadline, time.monotonic() + .07))
            best_cost = total(best)
        elapsed = time.monotonic() - lns_start
        temp = 9.0 + 42.0 * max(0.0, 1.0 - elapsed / lns_span)
        if c <= current_cost or rng.random() < math.exp(min(0.0, (current_cost-c) / temp)):
            current, current_cost = sol, c
        if rng.random() < .035:
            current, current_cost = set(best), best_cost
    return sorted(best)
