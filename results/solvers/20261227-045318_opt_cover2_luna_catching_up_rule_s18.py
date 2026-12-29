import random
import time
import math


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    start = time.monotonic()
    masks = []
    costs = []
    for s in raw:
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
    full = (1 << n) - 1
    best_for_mask = {}
    for i, b in enumerate(masks):
        if b and (b not in best_for_mask or costs[i] < costs[best_for_mask[b]]):
            best_for_mask[b] = i
    active = list(best_for_mask.values())
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def greedy(seed, alpha, noise, mode=0):
        r = random.Random(seed)
        uncovered = full
        chosen = []
        while uncovered:
            best_score = float('inf')
            cand = -1
            ties = []
            for i in active:
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                score = costs[i] / (gain ** alpha)
                if noise:
                    score *= 1.0 + r.uniform(-noise, noise)
                if score < best_score:
                    best_score = score
                    cand = i
                    ties = [i]
                elif score <= best_score * (1.0 + (0.002 if mode == 0 else 0.035)):
                    ties.append(i)
            if cand < 0:
                return None
            if mode and len(ties) > 1:
                pick = r.choice(ties[:min(len(ties), 5)])
            else:
                pick = cand
            chosen.append(pick)
            uncovered &= ~masks[pick]
        return chosen

    def total(sol):
        return sum(costs[i] for i in sol)

    best = None
    best_cost = float('inf')
    candidates = []
    runno = 0
    greedy_deadline = start + max(0.05, time_limit * 0.28)
    while runno < 60 and time.monotonic() < greedy_deadline:
        if runno == 0:
            alpha, noise, mode = 1.0, 0.0, 0
        else:
            alpha = (0.88, 0.94, 1.0, 1.06, 1.12)[runno % 5]
            noise = (0.015, 0.04, 0.075, 0.12)[runno % 4]
            mode = 1
        sol = greedy(rng.randrange(1 << 30), alpha, noise, mode)
        runno += 1
        if sol is None:
            continue
        c = total(sol)
        if c < best_cost:
            best, best_cost = sol, c
        if len(candidates) < 4 or c < candidates[-1][0]:
            candidates.append((c, sol))
            candidates.sort(key=lambda x: x[0])
            candidates = candidates[:4]
    if best is None:
        return list(range(m))

    def exact_repair(missing, limit, endtime):
        # Solve the small private-element replacement problem exactly. In a
        # one-set exchange the number of uncovered elements is usually small.
        bits = []
        x = missing
        while x:
            lb = x & -x
            bits.append(lb.bit_length() - 1)
            x -= lb
        q = len(bits)
        if q == 0 or q > 13:
            return None
        pos = {x: j for j, x in enumerate(bits)}
        patterns = {}
        for j in active:
            c = costs[j]
            if c >= limit:
                continue
            inter = masks[j] & missing
            if not inter:
                continue
            pat = 0
            while inter:
                lb = inter & -inter
                pat |= 1 << pos[lb.bit_length() - 1]
                inter -= lb
            old = patterns.get(pat)
            if old is None or c < old[0]:
                patterns[pat] = (c, j)
        if not patterns:
            return []
        # Discard restricted sets that are no cheaper than a strict superset.
        size = 1 << q
        supcost = [float('inf')] * size
        for pat, (c, _) in patterns.items():
            supcost[pat] = c
        for bit in range(q):
            step = 1 << bit
            for pat in range(size):
                if not (pat & step) and supcost[pat | step] < supcost[pat]:
                    supcost[pat] = supcost[pat | step]
        keep = {}
        for pat, entry in patterns.items():
            c = entry[0]
            dominated = False
            for bit in range(q):
                if not (pat & (1 << bit)) and supcost[pat | (1 << bit)] <= c:
                    dominated = True
                    break
            if not dominated:
                keep[pat] = entry
        patterns = keep
        bybit = [[] for _ in range(q)]
        for pat, (c, j) in patterns.items():
            b = pat
            while b:
                lb = b & -b
                bybit[lb.bit_length() - 1].append((pat, c, j))
                b -= lb
        memo = {0: (0, ())}
        calls = [0]
        aborted = [False]
        def dp(rem):
            if rem in memo:
                return memo[rem]
            calls[0] += 1
            if calls[0] & 255 == 0 and (time.monotonic() >= endtime or calls[0] > 12000):
                aborted[0] = True
                return (limit, ())
            # Branch on the least flexible uncovered element.
            bb = rem
            chosen = None
            bestfreq = 10**9
            while bb:
                lb = bb & -bb
                e = lb.bit_length() - 1
                freq = len(bybit[e])
                if freq < bestfreq:
                    bestfreq, chosen = freq, e
                bb -= lb
            bestval = limit
            bestseq = ()
            for pat, c, j in bybit[chosen]:
                after = rem & ~pat
                sub, seq = dp(after)
                val = c + sub
                if val < bestval:
                    bestval, bestseq = val, seq + (j,)
                    if val == c:
                        break
            memo[rem] = (bestval, bestseq)
            return memo[rem]
        value, seq = dp((1 << q) - 1)
        if aborted[0]:
            return None
        if value >= limit:
            return []
        # Remove accidental duplicate indices (different patterns can share a
        # source set only when represented with different restrictions, which
        # cannot happen here, but keep the result robust).
        return list(dict.fromkeys(seq))

    def improve(sol, endtime):
        sol = list(dict.fromkeys(sol))
        changed = True
        passes = 0
        while changed and time.monotonic() < endtime and passes < 4:
            passes += 1
            changed = False
            counts = [0] * n
            for i in sol:
                b = masks[i]
                while b:
                    lb = b & -b
                    counts[lb.bit_length() - 1] += 1
                    b -= lb
            order = []
            for i in sol:
                priv = 0
                b = masks[i]
                while b:
                    lb = b & -b
                    if counts[lb.bit_length() - 1] == 1:
                        priv += 1
                    b -= lb
                order.append((costs[i] / max(1, priv), i))
            order.sort(reverse=True)
            for _, drop in order:
                if time.monotonic() >= endtime:
                    break
                if drop not in sol:
                    continue
                missing = 0
                b = masks[drop]
                while b:
                    lb = b & -b
                    if counts[lb.bit_length() - 1] == 1:
                        missing |= lb
                    b -= lb
                if not missing:
                    sol.remove(drop)
                    b = masks[drop]
                    while b:
                        lb = b & -b
                        counts[lb.bit_length() - 1] -= 1
                        b -= lb
                    changed = True
                    continue
                additions = exact_repair(missing, costs[drop], endtime)
                if additions is None:
                    rem = missing
                    additions = []
                    while rem:
                        bi = -1
                        bs = float('inf')
                        for j in active:
                            if j == drop:
                                continue
                            gain = (masks[j] & rem).bit_count()
                            if gain:
                                sc = costs[j] / gain
                                if sc < bs:
                                    bs, bi = sc, j
                        if bi < 0:
                            additions = []
                            break
                        additions.append(bi)
                        rem &= ~masks[bi]
                    if rem:
                        additions = []
                if additions and sum(costs[j] for j in additions) < costs[drop]:
                    sol.remove(drop)
                    b = masks[drop]
                    while b:
                        lb = b & -b
                        counts[lb.bit_length() - 1] -= 1
                        b -= lb
                    for j in additions:
                        if j not in sol:
                            sol.append(j)
                            b = masks[j]
                            while b:
                                lb = b & -b
                                counts[lb.bit_length() - 1] += 1
                                b -= lb
                    changed = True
        return sol

    def pair_improve(sol, endtime):
        sol = list(sol)
        for _ in range(8):
            if time.monotonic() >= endtime or len(sol) < 2:
                break
            counts = [0] * n
            for i in sol:
                b = masks[i]
                while b:
                    lb = b & -b
                    counts[lb.bit_length() - 1] += 1
                    b -= lb
            once = [0] * len(sol)
            twice = 0
            for p, i in enumerate(sol):
                b = masks[i]
                while b:
                    lb = b & -b
                    x = lb.bit_length() - 1
                    if counts[x] == 1:
                        once[p] |= lb
                    elif counts[x] == 2:
                        twice |= lb
                    b -= lb
            pairs = []
            for a in range(len(sol)):
                ia = sol[a]
                for b in range(a + 1, len(sol)):
                    ib = sol[b]
                    missing = once[a] | once[b] | (masks[ia] & masks[ib] & twice)
                    if not missing:
                        pairs.append((10000 + costs[ia] + costs[ib], a, b, missing))
                    else:
                        potential = costs[ia] + costs[ib] - 2.15 * missing.bit_count()
                        if potential > 3:
                            pairs.append((potential, a, b, missing))
            pairs.sort(reverse=True)
            limit = min(220, len(pairs))
            todo = pairs[:limit]
            if len(pairs) > limit:
                todo += rng.sample(pairs[limit:], min(25, len(pairs) - limit))
            best_move = None
            best_saving = 0
            for _, a, b, missing in todo:
                if time.monotonic() >= endtime:
                    break
                ia, ib = sol[a], sol[b]
                old = costs[ia] + costs[ib]
                rem = missing
                adds = []
                while rem:
                    bi = -1
                    bs = float('inf')
                    for j in active:
                        gain = (masks[j] & rem).bit_count()
                        if gain:
                            sc = costs[j] / gain
                            if sc < bs:
                                bs, bi = sc, j
                    if bi < 0:
                        adds = []
                        break
                    adds.append(bi)
                    rem &= ~masks[bi]
                if not rem:
                    saving = old - sum(costs[j] for j in adds)
                    if saving > best_saving:
                        best_saving = saving
                        best_move = (a, b, adds)
                        if saving >= 15:
                            break
            if best_move is None:
                break
            a, b, adds = best_move
            for k in sorted((a, b), reverse=True):
                sol.pop(k)
            for j in adds:
                if j not in sol:
                    sol.append(j)
        return sol

    def anneal(initial, endtime):
        # Destroy-and-repair search. Accepting a few uphill moves lets the
        # construction jump between different set-cover basins.
        current = list(initial)
        cur_cost = total(current)
        incumbent = list(current)
        inc_cost = cur_cost
        iteration = 0
        while time.monotonic() < endtime:
            iteration += 1
            k = rng.choices((1, 2, 3, 4, 5, 7, 9), weights=(12, 20, 22, 18, 14, 9, 5))[0]
            if k >= len(current):
                k = max(1, len(current) // 5)
            # A mix of uniform deletions and a slight preference for expensive sets.
            if rng.random() < 0.6:
                dropped = rng.sample(current, min(k, len(current)))
            else:
                weighted = sorted(current, key=lambda i: costs[i], reverse=True)
                pool = weighted[:max(k * 3, 1)]
                dropped = rng.sample(pool, min(k, len(pool)))
            drop_set = set(dropped)
            keep = [i for i in current if i not in drop_set]
            covered = 0
            for i in keep:
                covered |= masks[i]
            rem = full & ~covered
            additions = []
            alpha = rng.choice((0.88, 0.96, 1.0, 1.04, 1.12))
            noise = rng.choice((0.0, 0.04, 0.10, 0.18))
            while rem:
                bi = -1
                bs = float('inf')
                for j in active:
                    gain = (masks[j] & rem).bit_count()
                    if gain:
                        sc = costs[j] / (gain ** alpha)
                        if noise:
                            sc *= 1.0 + rng.uniform(-noise, noise)
                        if sc < bs:
                            bs, bi = sc, j
                if bi < 0:
                    additions = []
                    break
                additions.append(bi)
                rem &= ~masks[bi]
            if rem:
                continue
            new = keep + additions
            new_cost = total(new)
            if new_cost < inc_cost:
                incumbent, inc_cost = new, new_cost
            delta = new_cost - cur_cost
            temp = 4.0 + 10.0 * (0.5 + 0.5 * math.sin(iteration * 0.11))
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                current, cur_cost = new, new_cost
        return incumbent

    end = start + max(0.05, time_limit * 0.91)
    # Bound each phase so neighborhood repair cannot starve the restart search.
    for c, sol in candidates[:2]:
        if time.monotonic() >= end:
            break
        phase_end = min(end, time.monotonic() + max(0.08, time_limit * 0.09))
        refined = improve(sol, phase_end)
        c2 = total(refined)
        if c2 < best_cost:
            best, best_cost = refined, c2
    if time.monotonic() < end:
        pair_end = min(end, time.monotonic() + max(0.08, time_limit * 0.09))
        paired = pair_improve(best, pair_end)
        if total(paired) < best_cost:
            best, best_cost = paired, total(paired)
    if time.monotonic() < end:
        annealed = anneal(best, end)
        if total(annealed) < best_cost:
            best = annealed
            best_cost = total(best)
    return best
