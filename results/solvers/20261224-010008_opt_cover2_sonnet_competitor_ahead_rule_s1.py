import time, random, math, os


def _prep(instance):
    U = instance['universe']
    S = [list(set(s['items'])) for s in instance['sets']]
    C = [s['cost'] for s in instance['sets']]
    cov = [[] for _ in range(U)]
    for j, it in enumerate(S):
        for e in it:
            cov[e].append(j)
    return U, S, C, cov


def _repair(U, S, C, cov, sol, cnt):
    unc = [e for e in range(U) if cnt[e] == 0]
    gain = {}
    for e in unc:
        for j in cov[e]:
            gain[j] = gain.get(j, 0) + 1
    uncs = set(unc)
    while uncs:
        best = -1; bs = 1e18
        for j, k in gain.items():
            sc = C[j] / k
            if sc < bs:
                bs = sc; best = j
        sol.add(best)
        for e in S[best]:
            cnt[e] += 1
            if e in uncs:
                uncs.discard(e)
                for j in cov[e]:
                    g = gain[j] - 1
                    if g:
                        gain[j] = g
                    else:
                        del gain[j]


def _prune(S, C, sol, cnt):
    for j in sorted(sol, key=C.__getitem__, reverse=True):
        for e in S[j]:
            if cnt[e] == 1:
                break
        else:
            sol.discard(j)
            for e in S[j]:
                cnt[e] -= 1


def greedy(data):
    U, S, C, cov = data
    sol = set(); cnt = [0] * U
    _repair(U, S, C, cov, sol, cnt)
    _prune(S, C, sol, cnt)
    return sol


def sa(data, init, lam, Ta, Tb, deadline, seed, tour=0):
    U, S, C, cov = data
    m = len(S)
    RAT = [C[j] / len(S[j]) for j in range(m)]
    rnd = random.Random(seed)
    rr = rnd.random
    exp = math.exp
    sol = set(init)
    cnt = [0] * U
    for j in sol:
        for e in S[j]:
            cnt[e] += 1
    cost = sum(C[j] for j in sol)
    bestsol = set(sol); bestc = cost
    ins = [False] * m
    lst = list(sol)
    pos = {}
    for i, j in enumerate(lst):
        ins[j] = True; pos[j] = i
    unc = 0
    start = time.time()
    span = max(deadline - start, 1e-3)
    lT = math.log(Tb / Ta)
    T = Ta
    nit = 0
    while True:
        if nit & 255 == 0:
            now = time.time()
            if now >= deadline:
                break
            T = Ta * exp(lT * (now - start) / span)
        nit += 1
        r = rr()
        if r < 0.7 and lst:
            j = lst[int(rr() * len(lst))]
            Sj = S[j]
            e = Sj[int(rr() * len(Sj))]
            cv = cov[e]
            j2 = cv[int(rr() * len(cv))]
            if tour:
                j3 = cv[int(rr() * len(cv))]
                if RAT[j3] < RAT[j2]: j2 = j3
            if ins[j2]:
                continue
            S2 = S[j2]
            d = 0
            for x in Sj:
                c = cnt[x] - 1
                cnt[x] = c
                if c == 0: d += 1
            for x in S2:
                c = cnt[x]
                if c == 0: d -= 1
                cnt[x] = c + 1
            dE = C[j2] - C[j] + lam * d
            if dE <= 0 or rr() < exp(-dE / T):
                unc += d; cost += C[j2] - C[j]
                ins[j] = False; ins[j2] = True
                p = pos.pop(j); lst[p] = j2; pos[j2] = p
            else:
                for x in S2: cnt[x] -= 1
                for x in Sj: cnt[x] += 1
                continue
        elif r < 0.85:
            e = int(rr() * U)
            cv = cov[e]
            j2 = cv[int(rr() * len(cv))]
            if ins[j2]:
                continue
            d = 0
            for x in S[j2]:
                if cnt[x] == 0: d -= 1
            dE = C[j2] + lam * d
            if dE <= 0 or rr() < exp(-dE / T):
                for x in S[j2]: cnt[x] += 1
                unc += d; cost += C[j2]
                ins[j2] = True; pos[j2] = len(lst); lst.append(j2)
            else:
                continue
        else:
            if not lst: continue
            j = lst[int(rr() * len(lst))]
            d = 0
            for x in S[j]:
                if cnt[x] == 1: d += 1
            dE = -C[j] + lam * d
            if dE <= 0 or rr() < exp(-dE / T):
                for x in S[j]: cnt[x] -= 1
                unc += d; cost -= C[j]
                ins[j] = False
                p = pos.pop(j); last = lst.pop()
                if last != j:
                    lst[p] = last; pos[last] = p
            else:
                continue
        if unc == 0 and cost < bestc:
            bestc = cost; bestsol = set(lst)
    s2 = set(lst); c2 = cnt[:]
    _repair(U, S, C, cov, s2, c2); _prune(S, C, s2, c2)
    c = sum(C[j] for j in s2)
    if c < bestc:
        bestc = c; bestsol = s2
    return bestc, bestsol


def _ncpu():
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def _worker(conn, data, lam, tour):
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            init, ta, tb, dl, seed = msg
            c, sl = sa(data, init, lam, ta, tb, dl, seed, tour)
            conn.send((c, sorted(sl)))
    except BaseException:
        pass


def solve(instance, time_limit, **kw):
    sol = _solve(instance, time_limit, **kw)
    U = instance['universe']
    cv = set()
    for j in sol:
        cv.update(instance['sets'][j]['items'])
    if len(cv) != U:
        sol = sorted(greedy(_prep(instance)))
    return sol


def _solve(instance, time_limit, NW=None, lam=8, Ta=3.0, Tb=0.8, R=60, tour=0, seed0=0, TOP=0.5):
    import random as rr
    cur = {}
    t0 = time.time()
    end = t0 + time_limit - 0.55
    data = _prep(instance)
    g = greedy(data)
    gc = sum(data[2][j] for j in g)
    nw = NW if NW else min(16, _ncpu())
    best = (gc, g)
    ctx = None
    if nw > 1:
        try:
            import multiprocessing as mp
            ctx = mp.get_context('fork')
        except Exception:
            ctx = None
    if ctx is None:
        c, s = sa(data, g, lam, Ta, Tb, end - 0.05, 1, tour)
        if c < best[0]: best = (c, s)
        return sorted(best[1])
    workers = []
    for _ in range(nw):
        a, b = ctx.Pipe(duplex=True)
        p = ctx.Process(target=_worker, args=(b, data, lam, tour))
        p.daemon = True
        p.start()
        b.close()
        workers.append((p, a))
    try:
        tstart = time.time()
        for r in range(R):
            rend = tstart + (end - tstart) * (r + 1) / R
            ta = Ta * (Tb / Ta) ** (r / R)
            tb = Ta * (Tb / Ta) ** ((r + 1) / R)
            if r == 0 or not cur:
                inits = [sorted(best[1])] * nw
            else:
                order = sorted(cur, key=lambda i: cur[i][0])
                ntop = max(1, int(len(order) * TOP))
                inits = [None] * nw
                for rank, i in enumerate(order):
                    inits[i] = cur[i][1] if rank < ntop else cur[order[int(rr.random() * ntop)]][1]
                for i in range(nw):
                    if inits[i] is None:
                        inits[i] = sorted(best[1])
            cur = {}
            for i, (p, a) in enumerate(workers):
                try:
                    a.send((inits[i], ta, tb, rend - 0.05, seed0 + 100 * r + i))
                except Exception:
                    pass
            for i, (p, a) in enumerate(workers):
                try:
                    left = rend + 0.1 - time.time()
                    if a.poll(max(0.0, left)):
                        c, s = a.recv()
                        cur[i] = (c, s)
                        if c < best[0]:
                            best = (c, set(s))
                except Exception:
                    pass
    finally:
        for p, a in workers:
            try:
                a.send(None)
            except Exception:
                pass
            if p.is_alive():
                p.terminate()
    return sorted(best[1])
