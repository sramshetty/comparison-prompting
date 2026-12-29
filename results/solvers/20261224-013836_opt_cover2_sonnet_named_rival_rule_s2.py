import math
import os
import random
import time


def solve(instance, time_limit):
    t0 = time.time()
    deadline = t0 + max(0.3, min(time_limit - 0.35, time_limit * 0.93))
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    cost = [s["cost"] for s in sets]
    items = [list(set(s["items"])) for s in sets]
    itemset = [frozenset(it) for it in items]
    es = [[] for _ in range(n)]
    for j in range(m):
        for e in items[j]:
            es[e].append(j)
    if n == 0:
        return []
    rng = random.Random(int(os.environ.get("SEED", "777")))

    # ---- initial greedy ----
    cov = [0] * n
    sol = []
    gain0 = [len(items[j]) for j in range(m)]
    left = n
    while left:
        bj = -1
        bv = 1e18
        for j in range(m):
            g = gain0[j]
            if g > 0:
                v = cost[j] / g
                if v < bv:
                    bv = v
                    bj = j
        sol.append(bj)
        for e in items[bj]:
            if not cov[e]:
                cov[e] = 1
                left -= 1
                for k in es[e]:
                    gain0[k] -= 1
    cnt0 = [0] * n
    for j in sol:
        for e in items[j]:
            cnt0[e] += 1
    for j in sorted(sol, key=lambda j: -cost[j]):
        if all(cnt0[e] > 1 for e in items[j]):
            sol.remove(j)
            for e in items[j]:
                cnt0[e] -= 1
    bestcost = sum(cost[j] for j in sol)
    bestsol = list(sol)

    # ---- penalty simulated annealing ----
    cnt = [0] * n
    own = [0] * n
    insol = [False] * m
    loss = [0] * m
    w = [1.0] * n
    ul = list(range(n))
    upos = list(range(n))
    Sl = []
    spos = [0] * m
    ccost = 0

    def add(k):
        nonlocal ccost
        insol[k] = True
        spos[k] = len(Sl)
        Sl.append(k)
        ccost += cost[k]
        l = 0
        for e in items[k]:
            c = cnt[e]
            cnt[e] = c + 1
            own[e] += k
            if c == 0:
                p = upos[e]
                last = ul.pop()
                if last != e:
                    ul[p] = last
                    upos[last] = p
                l += w[e]
            elif c == 1:
                loss[own[e] - k] -= w[e]
        loss[k] = l

    def rem(k):
        nonlocal ccost
        insol[k] = False
        p = spos[k]
        last = Sl.pop()
        if last != k:
            Sl[p] = last
            spos[last] = p
        ccost -= cost[k]
        for e in items[k]:
            c = cnt[e] - 1
            cnt[e] = c
            own[e] -= k
            if c == 0:
                upos[e] = len(ul)
                ul.append(e)
            elif c == 1:
                loss[own[e]] += w[e]

    for j in sol:
        add(j)

    LAM = float(os.environ.get("LAM", "15"))
    avgc = sum(cost) / m
    T0 = float(os.environ.get("T0", "0.15")) * avgc
    T1 = float(os.environ.get("T1", "0.06")) * avgc
    TARGET = int(os.environ.get("TGT", "8"))
    PA = float(os.environ.get("PA", "0.5"))
    PR = float(os.environ.get("PR", "0.3"))
    IPA = 1.0 / PA
    IPR = 1.0 / PR
    PAR = PA + PR
    QF = float(os.environ.get('QF', '0.9'))
    TQ = T1 * float(os.environ.get('TQ', '0.5'))
    WG = float(os.environ.get('WG', '1.01'))
    WCAP = float(os.environ.get('WCAP', '2'))
    WD = float(os.environ.get('WD', '0.5'))
    clock = time.time
    tstart = clock()
    total = deadline - tstart
    T = T0
    step = 0
    rand = rng.random
    randrange = rng.randrange
    exp = math.exp
    DEBUG = os.environ.get("DBG")

    def repair_eval():
        added = []
        while ul:
            gain = {}
            for e in ul:
                for j in es[e]:
                    gain[j] = gain.get(j, 0) + 1
            bk = -1
            bv = 1e18
            for j, g in gain.items():
                v = cost[j] / g
                if v < bv:
                    bv = v
                    bk = j
            add(bk)
            added.append(bk)
        removed = []
        for j in sorted(Sl, key=lambda j: -cost[j]):
            if loss[j] < 1e-9:
                rem(j)
                removed.append(j)
        c = ccost
        sl = list(Sl) if c < bestcost else None
        for j in reversed(removed):
            add(j)
        for j in reversed(added):
            rem(j)
        return c, sl

    nrep = 0
    while True:
        step += 1
        if (step & 1023) == 0:
            now = clock()
            if now >= deadline:
                break
            fr = (now - tstart) / total
            T = T0 * (T1 / T0) ** fr if fr < QF else TQ
            nu = len(ul)
            if WG > 1.0:
                for e in ul:
                    if w[e] < WCAP:
                        w[e] *= WG
                if (step & 0xffff) == 0:
                    for e in range(n):
                        w[e] = 1.0 + (w[e] - 1.0) * WD
                    for j in range(m):
                        loss[j] = 0.0
                    for j in Sl:
                        l = 0.0
                        for e in items[j]:
                            if cnt[e] == 1:
                                l += w[e]
                        loss[j] = l
            if nu > TARGET:
                LAM *= 1.01
            elif nu < TARGET:
                LAM *= 0.99
            if (step & 0x3fff) == 0 and ul and nu < 40:
                nrep += 1
                c, sl = repair_eval()
                if sl is not None and c < bestcost:
                    bestcost = c
                    bestsol = sl
        r = rand()
        if r < PA:
            if ul:
                lst = es[ul[int(r * IPA * len(ul))]]
                j = lst[int(rand() * len(lst))]
            else:
                j = int(rand() * m)
        elif r < PAR and Sl:
            j = Sl[int((r - PA) * IPR * len(Sl))]
        else:
            j = int(rand() * m)
        if insol[j]:
            d = LAM * loss[j] - cost[j]
            if d <= 0 or d < 12 * T and rand() < exp(-d / T):
                rem(j)
            else:
                continue
        else:
            if ul:
                ij = itemset[j]
                g = 0
                for e in ul:
                    if e in ij:
                        g += w[e]
                d = cost[j] - LAM * g
            else:
                d = cost[j]
            if d <= 0 or d < 12 * T and rand() < exp(-d / T):
                add(j)
            else:
                continue
        if not ul and ccost < bestcost:
            bestcost = ccost
            bestsol = list(Sl)
    if ul:
        c, sl = repair_eval()
        if sl is not None and c < bestcost:
            bestcost = c
            bestsol = sl
    if DEBUG:
        import sys
        print("steps", step, bestcost, LAM, nrep, file=sys.stderr)
    return bestsol
