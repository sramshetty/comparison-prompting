import time, random, heapq, os
P=lambda k,d: d


def solve(instance, time_limit):
    t0 = time.time()
    deadline = t0 + time_limit - 0.4
    n = instance["universe"]
    S = instance["sets"]
    m = len(S)
    cost = [s["cost"] for s in S]
    items = [list(set(s["items"])) for s in S]
    cov = [[] for _ in range(n)]
    for j, it in enumerate(items):
        for e in it:
            cov[e].append(j)
    rnd = random.Random(int(P("SEED",12345)))

    def greedy(score_cost, noise, base=None):
        # base: list of chosen sets (kept)
        cnt = [0] * n
        chosen = set()
        unc = n
        if base:
            for j in base:
                chosen.add(j)
                for e in items[j]:
                    if cnt[e] == 0:
                        unc -= 1
                    cnt[e] += 1
        gain = [0] * m
        for j in range(m):
            if j not in chosen:
                gain[j] = sum(1 for e in items[j] if cnt[e] == 0)
        while unc > 0:
            best = None
            bs = 0
            for j in range(m):
                g = gain[j]
                if g > 0:
                    c = score_cost[j]
                    sc = (c if c > 1e-9 else 1e-9) / g
                    if noise:
                        sc *= 1 + noise * rnd.random()
                    if best is None or sc < bs:
                        best, bs = j, sc
            chosen.add(best)
            for e in items[best]:
                if cnt[e] == 0:
                    unc -= 1
                    for k in cov[e]:
                        gain[k] -= 1
                cnt[e] += 1
        return chosen, cnt

    def prune(chosen, cnt):
        for j in sorted(chosen, key=lambda j: -cost[j]):
            if all(cnt[e] > 1 for e in items[j]):
                chosen.discard(j)
                for e in items[j]:
                    cnt[e] -= 1

    def total(ch):
        return sum(cost[j] for j in ch)

    ch, cnt = greedy(cost, 0)
    prune(ch, cnt)
    best = set(ch)
    bestc = total(best)

    # Lagrangian subgradient
    u = [min(cost[j] / len(items[j]) for j in cov[e]) for e in range(n)]
    lag_end = t0 + (deadline - t0) * P('LAG',0.05)
    lam = 1.0
    bestL = 0
    noimp = 0
    it_no = 0
    while time.time() < lag_end:
        it_no += 1
        rc = [cost[j] - sum(u[e] for e in items[j]) for j in range(m)]
        L = sum(u) + sum(r for r in rc if r < 0)
        if L > bestL + 1e-9:
            bestL = L
            noimp = 0
        else:
            noimp += 1
            if noimp >= 8:
                lam *= 0.7
                noimp = 0
        sub = [1] * n
        for j in range(m):
            if rc[j] < 0:
                for e in items[j]:
                    sub[e] -= 1
        nrm = sum(s * s for s in sub)
        if nrm == 0:
            break
        step = lam * (bestc - L) / nrm
        for e in range(n):
            u[e] = max(0.0, u[e] + step * sub[e])
        if it_no % 5 == 0:
            rcp = [max(r, 0) + 0.0 for r in rc]
            c2, cn2 = greedy(rcp, 0.0)
            prune(c2, cn2)
            cc = total(c2)
            if cc < bestc:
                best, bestc = set(c2), cc
        if lam < 1e-3:
            break

    # LNS (bitmask based)
    try:
        (5).bit_count()
        pc = int.bit_count
    except AttributeError:
        pc = lambda x: bin(x).count("1")
    mk = []
    for j in range(m):
        x = 0
        for e in items[j]:
            x |= 1 << e
        mk.append(x)
    full = (1 << n) - 1
    covmask = []
    for e in range(n):
        x = 0
        covmask.append(cov[e])
    rcfinal = [max(cost[j] - sum(u[e] for e in items[j]), 0) + 1e-6 for j in range(m)]
    mixed = [0.5 * cost[j] + 0.5 * rcfinal[j] for j in range(m)]
    rr = rnd.random
    cur = list(best)
    curc = bestc
    NZ = 4
    nzs = [[1 + nl * rr() for _ in range(2 * m)] for nl in (0.1, 0.3, 0.6)]
    powtabs = {}
    rng = range(m)
    maxsz = max(len(x) for x in items)
    Tstart = P('T', 0.06) * curc
    lns_start = time.time()
    span = max(deadline - lns_start, 1e-3)
    it = 0
    klo, khi = P('KLO', 15), P('KHI', 60)
    plo, phi = P('PLO', 1.1), P('PHI', 1.3)
    mixp = P('MIX', 0.0)
    exp = 2.718281828
    BQ = P('BQ', 1.0)
    PB = P('PB', 1.0)
    BW = P('BW', 0.5)
    bad = [0.0] * m
    def calcbad(ch):
        L = len(ch)
        pre = [0] * (L + 1)
        for i in range(L):
            pre[i + 1] = pre[i] | mk[ch[i]]
        suf = 0
        for i in range(L - 1, -1, -1):
            j = ch[i]
            bad[j] = cost[j] / (1 + pc(mk[j] & ~(pre[i] | suf))) ** BQ
            suf |= mk[j]
    calcbad(cur)
    LOC = int(P('LOC', 0))
    IMP = P('IMP', 1.01)
    TE = P("TE", 3)
    while True:
        now = time.time()
        if now >= deadline:
            break
        it += 1
        frac = (now - lns_start) / span
        T = Tstart * (1 - frac) ** TE
        k = int(rnd.uniform(klo, khi))
        if LOC:
            near = mk[cur[int(rr() * len(cur))]]
            if LOC > 1:
                near |= mk[cur[int(rr() * len(cur))]]
            sco = [(pc(mk[j] & near) * (0.5 + rr()), j) for j in cur]
            sco.sort(reverse=True)
            rem = [j for _, j in sco[:k]]
        elif rr() < PB:
            sco = [(bad[j] * (BW + rr()), j) for j in cur]
            sco.sort(reverse=True)
            rem = [j for _, j in sco[:k]]
        else:
            rem = rnd.sample(cur, min(k, len(cur)))
        rs = set(rem)
        keep = [j for j in cur if j not in rs]
        cov_m = 0
        for j in keep:
            cov_m |= mk[j]
        unc = full & ~cov_m
        sc = cost if rr() < mixp else mixed
        pw = rnd.uniform(plo, phi)
        nz = rnd.choice(nzs)
        off = rnd.randrange(m)
        nzl = nz[off:off + m]
        pt = powtabs.get(pw)
        pt = [0.0] + [g ** pw for g in range(1, maxsz + 1)]
        heap = [(sc[j] * nzl[j] / pt[g], j) for j in rng if (g := pc(mk[j] & unc))]
        heapq.heapify(heap)
        ch = keep
        while unc:
            kk, j = heapq.heappop(heap)
            g2 = pc(mk[j] & unc)
            if g2 == 0:
                continue
            k2 = sc[j] * nzl[j] / pt[g2]
            if k2 != kk:
                heapq.heappush(heap, (k2, j))
                continue
            ch.append(j)
            unc &= ~mk[j]
        # prune redundant
        while True:
            L = len(ch)
            pre = [0] * (L + 1)
            for i in range(L):
                pre[i + 1] = pre[i] | mk[ch[i]]
            suf = 0
            found = -1
            fc = -1
            for i in range(L - 1, -1, -1):
                j = ch[i]
                x = mk[j]
                if cost[j] > fc and not (x & ~(pre[i] | suf)):
                    found = i
                    fc = cost[j]
                suf |= x
            if found < 0:
                break
            ch.pop(found)
        cc = sum([cost[j] for j in ch])
        if cc < bestc * IMP:
            while True:
                L = len(ch)
                pre = [0] * (L + 1)
                for i in range(L):
                    pre[i + 1] = pre[i] | mk[ch[i]]
                suf = 0
                done = True
                for i in range(L - 1, -1, -1):
                    j = ch[i]
                    uq = mk[j] & ~(pre[i] | suf)
                    cj = cost[j]
                    if uq:
                        e = (uq & -uq).bit_length() - 1
                        bj = -1
                        bc = cj
                        for c in cov[e]:
                            if cost[c] < bc and not (uq & ~mk[c]):
                                bj = c
                                bc = cost[c]
                        if bj >= 0:
                            ch[i] = bj
                            cc += bc - cj
                            done = False
                            break
                    suf |= mk[j]
                if done:
                    break
        d = cc - curc
        if d <= 0 or (T > 0 and rr() < pow(exp, -d / T)):
            cur, curc = ch, cc
            if PB > 0:
                calcbad(cur)
            if cc < bestc:
                best, bestc = list(ch), cc
    return sorted(best)
