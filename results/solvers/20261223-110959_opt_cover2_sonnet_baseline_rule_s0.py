import time, random, math, heapq


def solve(instance, time_limit, budget=None, seed=1, P=None):
    t0 = time.time()
    p = dict(GEO=1, AL0=1.25, AL1=1.25, NZ=0.2, KFMIN=0.2, KFMAX=0.5, RB=0.85, TF=2, TE=3)
    if P:
        p.update(P)
    TF = p["TF"]; NZ = p["NZ"]; KMIN = p.get("KMIN", 2); KMAX = p.get("KMAX", 7); KF = 'KFMIN' in p; KFMIN = p.get('KFMIN', 0); KFMAX = p.get('KFMAX', 0); GEO = p.get('GEO', 0); TE = p.get('TE', 1.0); AL0 = p.get('AL0', 1.0); AL1 = p.get('AL1', 1.4)
    total = (budget or max(0.2, min(time_limit - 0.5, 3.5)))
    deadline = t0 + total * p.get('FR', 1.0)
    n = instance["universe"]
    S = [list(set(s["items"])) for s in instance["sets"]]
    C = [s["cost"] for s in instance["sets"]]
    m = len(S)
    ES = [[] for _ in range(n)]
    for j, its in enumerate(S):
        for i in its:
            ES[i].append(j)
    rnd = random.Random(seed)
    rr = rnd.random
    hpush = heapq.heappush; hpop = heapq.heappop

    from collections import Counter
    from itertools import chain
    gain = [0] * m
    ESget = ES.__getitem__
    maxg = max(len(x) for x in S) + 2

    def repair(cnt, chosen, unc, noise, AL):
        cn = Counter(chain.from_iterable(map(ESget, unc)))
        pw = [0.0] + [g ** -AL for g in range(1, maxg)]
        heap = []
        for j, g in cn.items():
            gain[j] = g
            heap.append((C[j] * pw[g] * (1 + noise * rr()), j, g))
        heapq.heapify(heap)
        remaining = len(unc)
        try:
            while remaining:
                s, j, g0 = hpop(heap)
                g = gain[j]
                if g == 0 or j in chosen:
                    continue
                if g != g0:
                    hpush(heap, (C[j] * pw[g] * (1 + noise * rr()), j, g))
                    continue
                chosen.add(j)
                for i in S[j]:
                    if cnt[i] == 0:
                        remaining -= 1
                        for j2 in ES[i]:
                            gain[j2] -= 1
                    cnt[i] += 1
        finally:
            for j in cn:
                gain[j] = 0

    def prune(cnt, chosen):
        for j in sorted(chosen, key=lambda j: -C[j]):
            for i in S[j]:
                if cnt[i] < 2:
                    break
            else:
                chosen.discard(j)
                for i in S[j]:
                    cnt[i] -= 1

    cnt = [0] * n; cur = set()
    repair(cnt, cur, list(range(n)), 0, 1.0)
    prune(cnt, cur)
    curc = sum(C[j] for j in cur)
    best = set(cur); bestc = curc
    T0 = TF * curc / max(1, len(cur))
    T = T0
    it = 0
    RB = p.get('RB', 0); rbdone = False
    while True:
        it += 1
        if (it & 7) == 0:
            now = time.time()
            if now >= deadline:
                break
            if RB and not rbdone and (now - t0) > RB * (deadline - t0):
                rbdone = True
                cur = set(best); curc = bestc; cnt = [0] * n
                for j in cur:
                    for i in S[j]:
                        cnt[i] += 1
            T = T0 * (TE / T0) ** ((now - t0) / (deadline - t0)) if GEO else T0 * (1 - (now - t0) / (deadline - t0))
        lst = list(cur)
        if KF:
            k = int(len(lst) * (KFMIN + (KFMAX - KFMIN) * rr())) + 1
        else:
            k = int(KMIN + (KMAX - KMIN + 1) * rr())
        removed = set()
        removed.add(lst[int(rr() * len(lst))])
        tries = 0
        while len(removed) < k and tries < 30:
            tries += 1
            rl = list(removed)
            jj = rl[int(rr() * len(rl))]
            sj = S[jj]
            i = sj[int(rr() * len(sj))]
            nb = [j for j in ES[i] if j in cur and j not in removed]
            if nb:
                removed.add(nb[int(rr() * len(nb))])
        while len(removed) < k:
            removed.add(lst[int(rr() * len(lst))])
        new = set(cur); ncnt = cnt[:]
        unc = []
        for j in removed:
            new.discard(j)
            for i in S[j]:
                ncnt[i] -= 1
                if ncnt[i] == 0:
                    unc.append(i)
        repair(ncnt, new, unc, NZ, AL0 + (AL1 - AL0) * rr())
        prune(ncnt, new)
        nc = sum(C[j] for j in new)
        d = nc - curc
        if d <= 0 or (T > 0 and rr() < math.exp(-d / T)):
            cur, cnt, curc = new, ncnt, nc
            if nc < bestc:
                best, bestc = set(new), nc
    solve.its = it
    return sorted(best)
