import random
import time


def solve(instance, time_limit):
    start = time.monotonic()
    nitems = instance['universe']
    raw = instance['sets']
    n = len(raw)
    full = (1 << nitems) - 1
    seen = {}
    for i, s in enumerate(raw):
        m = 0
        for x in s['items']:
            if 0 <= x < nitems:
                m |= 1 << x
        if not m:
            continue
        c = s['cost']
        old = seen.get(m)
        if old is None or c < old[0]:
            seen[m] = (c, i)
    orig = [(c, i, m, m.bit_count()) for m, (c, i) in seen.items()]
    if not orig:
        return []

    # Eliminate identical/dominated sets.
    bycost = sorted(orig, key=lambda x: (x[0], -x[3]))
    kept = []
    for c, idx, m, sz in bycost:
        dominated = False
        for c2, _, m2, sz2 in kept:
            if c2 > c:
                break
            if sz2 >= sz and (m2 | m) == m2:
                dominated = True
                break
        if not dominated:
            kept.append((c, idx, m, sz))
    costs = [x[0] for x in kept]
    orig_idx = [x[1] for x in kept]
    masks = [x[2] for x in kept]
    k = len(masks)

    inc = [[] for _ in range(nitems)]
    freq = [0] * nitems
    mincost = [float('inf')] * nitems
    for j, m in enumerate(masks):
        c = costs[j]
        while m:
            bit = m & -m
            e = bit.bit_length() - 1
            inc[e].append(j)
            freq[e] += 1
            if c < mincost[e]:
                mincost[e] = c
            m -= bit

    def make_bands(importance):
        order = sorted(range(nitems), key=lambda e: importance[e])
        bands = [0] * 8
        for rank, e in enumerate(order):
            b = min(7, rank * 8 // nitems)
            bands[b] |= 1 << e
        return bands

    meanf = sum(freq) / max(1, nitems)
    medianmin = sorted(mincost)[nitems // 2]
    bandsets = [None]
    # Item-level scarcity and the estimated expense of covering an item.
    bandsets.append(make_bands([(meanf / max(1, f)) ** .5 for f in freq]))
    bandsets.append(make_bands([(v / max(1., medianmin)) for v in mincost]))
    bandsets.append(make_bands([(meanf / max(1, freq[e])) ** .45 *
                                (mincost[e] / max(1., medianmin)) ** .40
                                for e in range(nitems)]))
    bandsets.append(make_bands([(meanf / max(1, freq[e])) ** .7 *
                                (mincost[e] / max(1., medianmin)) ** .65
                                for e in range(nitems)]))
    profiles = [(.70, .78, .86, .94, 1.02, 1.14, 1.35, 1.75),
                (.45, .60, .78, .94, 1.05, 1.28, 1.75, 2.5)]

    def improve(sel):
        sel = set(sel)
        while True:
            counts = [0] * nitems
            for j in sel:
                m = masks[j]
                while m:
                    bit = m & -m
                    counts[bit.bit_length() - 1] += 1
                    m -= bit
            gone = False
            for j in sorted(sel, key=lambda x: costs[x], reverse=True):
                m = masks[j]
                redundant = True
                while m:
                    bit = m & -m
                    if counts[bit.bit_length() - 1] == 1:
                        redundant = False
                        break
                    m -= bit
                if redundant:
                    sel.remove(j)
                    gone = True
                    break
            if not gone:
                break
        for _ in range(4):
            counts = [0] * nitems
            for j in sel:
                m = masks[j]
                while m:
                    bit = m & -m
                    counts[bit.bit_length() - 1] += 1
                    m -= bit
            changed = False
            for j in sorted(sel, key=lambda x: costs[x], reverse=True):
                need = 0
                m = masks[j]
                while m:
                    bit = m & -m
                    if counts[bit.bit_length() - 1] == 1:
                        need |= bit
                    m -= bit
                if not need:
                    continue
                r = need
                rare = -1
                while r:
                    bit = r & -r
                    e = bit.bit_length() - 1
                    if rare < 0 or len(inc[e]) < len(inc[rare]):
                        rare = e
                    r -= bit
                best = -1
                bc = costs[j]
                for q in inc[rare]:
                    if q not in sel and costs[q] < bc and (masks[q] & need) == need:
                        best, bc = q, costs[q]
                if best >= 0:
                    sel.remove(j)
                    sel.add(best)
                    changed = True
                    break
                rem = need
                add = []
                addcost = 0
                while rem and addcost < costs[j]:
                    cand = set()
                    r = rem
                    while r:
                        bit = r & -r
                        cand.update(inc[bit.bit_length() - 1])
                        r -= bit
                    bq, bg = -1, 0
                    for q in cand:
                        if q in sel or q in add or costs[q] >= costs[j] - addcost:
                            continue
                        gain = (masks[q] & rem).bit_count()
                        if gain and (bq < 0 or costs[q] / gain < costs[bq] / bg):
                            bq, bg = q, gain
                    if bq < 0:
                        break
                    add.append(bq)
                    addcost += costs[bq]
                    rem &= ~masks[bq]
                if not rem and addcost < costs[j]:
                    sel.remove(j)
                    sel.update(add)
                    changed = True
                    break
            if not changed:
                break
            while True:
                counts = [0] * nitems
                for q in sel:
                    m = masks[q]
                    while m:
                        bit = m & -m
                        counts[bit.bit_length() - 1] += 1
                        m -= bit
                gone = False
                for q in sorted(sel, key=lambda x: costs[x], reverse=True):
                    m = masks[q]
                    ok = True
                    while m:
                        bit = m & -m
                        if counts[bit.bit_length() - 1] == 1:
                            ok = False
                            break
                        m -= bit
                    if ok:
                        sel.remove(q)
                        gone = True
                        break
                if not gone:
                    break
        return sel

    def greedy(seed, alpha, noise, mode, profile, rng):
        sel = list(seed)
        used = bytearray(k)
        covered = 0
        for j in sel:
            used[j] = 1
            covered |= masks[j]
        uncovered = full & ~covered
        if mode:
            band_masks = bandsets[mode]
            weights = profiles[profile]
        while uncovered:
            bj = -1
            bscore = float('inf')
            if mode:
                bms = [uncovered & bm for bm in band_masks]
                for j in range(k):
                    if used[j]:
                        continue
                    m = masks[j]
                    gain = 0.
                    for b in range(8):
                        gain += weights[b] * (m & bms[b]).bit_count()
                    if gain <= 0:
                        continue
                    score = costs[j] / (gain ** alpha)
                    if noise:
                        score *= 1. + rng.uniform(-noise, noise)
                    if score < bscore:
                        bj, bscore = j, score
            else:
                for j in range(k):
                    if used[j]:
                        continue
                    gain = (masks[j] & uncovered).bit_count()
                    if not gain:
                        continue
                    score = costs[j] / (gain ** alpha)
                    if noise:
                        score *= 1. + rng.uniform(-noise, noise)
                    if score < bscore:
                        bj, bscore = j, score
            if bj < 0:
                return None
            used[bj] = 1
            sel.append(bj)
            uncovered &= ~masks[bj]
        return sel

    rng = random.Random((nitems * 1000003 + n * 9176 + sum(costs)) & 0xffffffff)
    best_sel = None
    best_cost = float('inf')
    params = [(1., 0., 0, 0), (1., .1, 0, 0), (1., .23, 0, 0),
              (.82, .13, 0, 0), (.94, .15, 0, 0), (1.1, .15, 0, 0),
              (1.3, .17, 0, 0), (.72, .15, 0, 0),
              (1., .12, 1, 0), (.92, .14, 1, 0), (1.1, .15, 1, 0),
              (1., .12, 2, 0), (1., .14, 3, 0), (1., .14, 4, 1)]
    pidx = 0
    deadline = start + min(time_limit * .86, max(.1, time_limit - .42))
    while time.monotonic() < deadline:
        if pidx < len(params):
            alpha, noise, mode, profile = params[pidx]
            seed = []
            pidx += 1
        else:
            alpha = rng.choice((.72, .82, .92, 1., 1.08, 1.2, 1.4, 1.6))
            noise = rng.choice((.08, .15, .24, .38, .52))
            mode = rng.choice((0, 0, 1, 2, 3, 4))
            profile = rng.randrange(2)
            if best_sel and rng.random() < .82:
                seedset = set(best_sel)
                fraction = rng.choice((.12, .20, .30, .42, .56, .70))
                cnt = [0] * nitems
                for q in best_sel:
                    m = masks[q]
                    while m:
                        bit = m & -m
                        cnt[bit.bit_length()-1] += 1
                        m -= bit
                rank = []
                for q in seedset:
                    m = masks[q]
                    priv = 0
                    while m:
                        bit = m & -m
                        if cnt[bit.bit_length()-1] == 1:
                            priv += 1
                        m -= bit
                    rank.append((costs[q] / max(1, priv), q))
                cutoff = sorted(x[0] for x in rank)[int((1-fraction)*(len(rank)-1))] if rank else 0
                for utility, q in rank:
                    if rng.random() < fraction * .32 or (utility >= cutoff and rng.random() < fraction * 1.25):
                        seedset.discard(q)
                seed = list(seedset)
            else:
                seed = []
        result = greedy(seed, alpha, noise, mode, profile, rng)
        if result is None:
            continue
        result = improve(result)
        value = sum(costs[j] for j in result)
        if value < best_cost:
            best_cost, best_sel = value, result
    if best_sel is None:
        return list(range(n))
    return [orig_idx[j] for j in best_sel]
