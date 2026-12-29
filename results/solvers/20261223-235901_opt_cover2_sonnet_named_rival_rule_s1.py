import time, random, math, sys, os
P_MARGIN = 0.4


class Prob:
    pass


def prepare(instance, P, t_lag_end):
    pr = Prob()
    n = pr.n = instance["universe"]
    S = pr.S = [sorted(set(s["items"])) for s in instance["sets"]]
    C = pr.C = [s["cost"] for s in instance["sets"]]
    m = pr.m = len(S)
    cov0 = [[] for _ in range(n)]
    for j, its in enumerate(S):
        for e in its:
            cov0[e].append(j)
    pr.cov0 = cov0
    M = pr.M = []
    for its in S:
        x = 0
        for e in its:
            x |= 1 << e
        M.append(x)
    # greedy UB
    cn = [0] * n
    mask = (1 << n) - 1
    unc = list(range(n))
    g0 = 0
    while mask:
        e = unc.pop()
        if cn[e]:
            continue
        bj = min((C[j] / (mask & M[j]).bit_count(), j) for j in cov0[e])[1]
        g0 += C[bj]
        for x in S[bj]:
            cn[x] += 1
        mask &= ~M[bj]
    pr.g0 = g0
    # Lagrangian
    u = [min(C[j] / len(S[j]) for j in cov0[e]) for e in range(n)]
    UB = g0 * P['ub']
    step = 2.0
    bestlb = 0.0
    noimp = 0
    bu = u[:]
    it = 0
    while it < 400 and time.time() < t_lag_end:
        it += 1
        g = u.__getitem__
        lb = sum(u)
        cn = [0] * n
        for j in range(m):
            rc = C[j] - sum(map(g, S[j]))
            if rc < 0:
                lb += rc
                for e in S[j]:
                    cn[e] += 1
        if lb > bestlb + 1e-9:
            bestlb = lb
            noimp = 0
            bu = u[:]
        else:
            noimp += 1
            if noimp >= 12:
                step *= 0.5
                noimp = 0
        g2 = 0
        for c in cn:
            g2 += (1 - c) * (1 - c)
        if g2 == 0:
            break
        lam = step * (UB - lb) / g2
        for e in range(n):
            v = u[e] + lam * (1 - cn[e])
            u[e] = v if v > 0 else 0.0
    pr.u = bu
    g = bu.__getitem__
    pr.rcs = [C[j] - sum(map(g, S[j])) for j in range(m)]
    pr.lb = bestlb
    return pr


def ils(pr, P, allowed, init, t_end, rnd, trace=None, Tf=None):
    n, S, C, M, cov0 = pr.n, pr.S, pr.C, pr.M, pr.cov0
    rr = rnd.random
    alpha = P['alpha']
    pw = P['pw']
    if allowed is None:
        allowed = [j for j in range(pr.m) if pr.rcs[j] <= P['theta']]
    aset = set(allowed)
    cov = [[j for j in cov0[e] if j in aset] for e in range(n)]
    for e in range(n):
        if not cov[e]:
            cov[e] = list(cov0[e])
    adj = [C[j] - alpha * (C[j] - pr.rcs[j]) for j in range(pr.m)]
    covp = [[(j, adj[j], M[j]) for j in cov[e]] for e in range(n)]
    noise_max = P['noise']

    ban = bytearray(pr.m)
    def repair(ch, cnt, noise, unc=None):
        if unc is None:
            unc = [e for e in range(n) if cnt[e] == 0]
        if not unc:
            return
        mask = 0
        for e in unc:
            mask |= 1 << e
        randrange = rnd.randrange
        while mask:
            i = randrange(len(unc))
            e = unc[i]
            if cnt[e]:
                unc[i] = unc[-1]
                unc.pop()
                continue
            if noise:
                bj = min([(c / (mask & mm).bit_count() ** pw * (1 + noise * rr()), j)
                          for j, c, mm in covp[e] if not ban[j]])[1]
            else:
                bj = min([(c / (mask & mm).bit_count() ** pw, j)
                          for j, c, mm in covp[e] if not ban[j]])[1]
            ch.add(bj)
            for x in S[bj]:
                cnt[x] += 1
            mask &= ~M[bj]

    def remove_redundant(ch, cnt):
        order = sorted(ch, key=lambda j: -C[j] * (1 + 0.1 * rr()))
        for j in order:
            for e in S[j]:
                if cnt[e] <= 1:
                    break
            else:
                ch.discard(j)
                for e in S[j]:
                    cnt[e] -= 1

    chosen = set(init) if init else set()
    cnt = [0] * n
    for j in chosen:
        for e in S[j]:
            cnt[e] += 1
    repair(chosen, cnt, 0)
    remove_redundant(chosen, cnt)
    cur = sum(C[j] for j in chosen)
    best = cur
    bestset = set(chosen)
    T = cur * (Tf if Tf is not None else P['T'])
    exp = math.exp
    kmax = P['kmax']
    nb = P['nb']
    iters = 0
    bmode = P['bmode']
    while True:
        if (iters & 15) == 0 and time.time() >= t_end:
            break
        iters += 1
        ch = set(chosen)
        c2 = cnt[:]
        lst = list(ch)
        k = rnd.randint(1, kmax)
        seed = rnd.choice(lst)
        its = S[seed]
        near = set()
        for e in rnd.sample(its, min(len(its), nb)):
            for j in cov0[e]:
                if j in ch:
                    near.add(j)
        near.discard(seed)
        near = list(near)
        rnd.shuffle(near)
        rem = [seed] + near[:k - 1]
        for j in rem:
            ch.discard(j)
            for e in S[j]:
                c2[e] -= 1
        unc = []
        for j in rem:
            for e in S[j]:
                if c2[e] == 0:
                    unc.append(e)
        if bmode:
            for j in (rem if bmode == 2 else rem[:1]):
                ban[j] = 1
        try:
            repair(ch, c2, noise_max * rr(), unc)
        except ValueError:
            for j in rem:
                ban[j] = 0
            repair(ch, c2, noise_max * rr(), unc)
        if bmode:
            for j in rem:
                ban[j] = 0
        remove_redundant(ch, c2)
        nc = sum(C[j] for j in ch)
        if nc <= cur or rr() < exp((cur - nc) / T):
            chosen, cnt, cur = ch, c2, nc
            if nc < best:
                best = nc
                bestset = set(ch)
    return best, bestset, iters


DEFAULT = dict(noise=0.3, kmax=60, nb=15, theta=15, alpha=0.5, T=0.008, Tend=0.003, tport=0.5, ub=0.93, pw=1.0,
               lagfrac=0.1, workers=None, maxw=8, first=0.3, slice=0.5, indep=0, bmode=0)


_G = {}


def _worker(args):
    init, seed, t_end, Tf = args
    pr = _G['pr']
    P = _G['P']
    rnd = random.Random(seed)
    b, bs, it = ils(pr, P, None, init, t_end, rnd, None, Tf)
    return b, sorted(bs), it


def solve(instance, time_limit, params=None, seed=12345):
    t_start = time.time()
    try:
        res = _solve(instance, time_limit, params, seed)
        if _valid(instance, res):
            return res
    except Exception:
        pass
    return _fallback(instance)


def _valid(instance, res):
    cov = set()
    for j in res:
        cov.update(instance['sets'][j]['items'])
    return len(cov) == instance['universe']


def _fallback(instance):
    n = instance['universe']
    sets = instance['sets']
    un = set(range(n))
    ch = []
    while un:
        bj = min(range(len(sets)), key=lambda j: sets[j]['cost'] / max(1e-9, len(un.intersection(sets[j]['items']))) if un.intersection(sets[j]['items']) else 1e18)
        ch.append(bj)
        un -= set(sets[bj]['items'])
    return ch


def _solve(instance, time_limit, params=None, seed=12345):
    t0 = time.time()
    deadline = t0 + time_limit - P_MARGIN
    P = dict(DEFAULT)
    if params:
        P.update(params)
    dbg = params is not None
    pr = prepare(instance, P, t0 + (deadline - t0) * P['lagfrac'])
    W = P['workers']
    if W is None:
        try:
            W = len(os.sched_getaffinity(0))
        except Exception:
            W = os.cpu_count() or 1
        W = min(W, P['maxw'])
    pool = None
    if W > 1:
        try:
            import multiprocessing as mp
            _G['pr'] = pr
            _G['P'] = P
            pool = mp.get_context('fork').Pool(W)
        except Exception:
            pool = None
    if pool is None:
        rnd = random.Random(seed)
        best, bs, it = ils(pr, P, None, None, deadline, rnd)
        if dbg:
            print('single it', it, 'best', best, file=sys.stderr)
        return sorted(bs)
    C = pr.C
    best = None
    bestset = None
    rounds = 0
    try:
        init = None
        first = True
        while True:
            now = time.time()
            rem = deadline - now
            if rem < 0.08:
                break
            if first:
                sl = min(rem, rem * P['first'])
            else:
                sl = min(rem, P['slice'])
                if rem - sl < 0.15:
                    sl = rem
            t_end = now + sl
            fr = (now - t0) / (deadline - t0)
            Tb = P['T'] * (P['Tend'] / P['T']) ** fr
            tasks = [(init, seed * 1000 + rounds * 64 + w, t_end,
                      Tb * (1 + P['tport'] * (2.0 * w / max(1, W - 1) - 1))) for w in range(W)]
            asyncs = [pool.apply_async(_worker, (t,)) for t in tasks]
            res = []
            for a in asyncs:
                try:
                    res.append(a.get(timeout=max(0.05, t_end + 0.3 - time.time())))
                except Exception:
                    pass
            rounds += 1
            if res:
                r = min(res, key=lambda x: x[0])
                if best is None or r[0] <= best:
                    best, bestset = r[0], r[1]
                init = bestset
                if first and P['indep']:
                    pass
            first = False
            if dbg:
                print('round', rounds, round(time.time() - t0, 2), best, [x[0] for x in res], file=sys.stderr)
    finally:
        try:
            pool.terminate()
        except Exception:
            pass
    if bestset is None:
        rnd = random.Random(seed)
        best, bs, it = ils(pr, P, None, None, time.time() + 0.1, rnd)
        bestset = sorted(bs)
    return sorted(bestset)
