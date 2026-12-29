import time, random, math, os, json, select


def solve(instance, time_limit):
    t0 = time.time()
    deadline = t0 + time_limit - 0.45
    n = instance['universe']
    S = instance['sets']
    m = len(S)
    cost = [s['cost'] for s in S]
    masks = []
    cont = [[] for _ in range(n)]
    for i, s in enumerate(S):
        x = 0
        for e in s['items']:
            x |= 1 << e
            cont[e].append(i)
        masks.append(x)
    full = (1 << n) - 1
    bc = int.bit_count
    contT = [sorted((cost[i] / len(S[i]['items']), cost[i], masks[i], i) for i in cont[e])
             for e in range(n)]

    def cover_of(lst):
        c = 0
        for i in lst:
            c |= masks[i]
        return c

    def prune(ch):
        while True:
            c1 = 0
            c2 = 0
            for i in ch:
                mk = masks[i]
                c2 |= c1 & mk
                c1 |= mk
            bad = -1
            bw = -1
            for i in ch:
                if not (masks[i] & ~c2) and cost[i] > bw:
                    bw = cost[i]
                    bad = i
            if bad < 0:
                return
            ch.remove(bad)

    # initial greedy (deterministic, shared)
    g0 = []
    cov = 0
    while cov != full:
        unc = full & ~cov
        best = -1
        bv = 1e18
        for i in range(m):
            g = bc(masks[i] & unc)
            if g:
                v = cost[i] / g
                if v < bv:
                    bv = v
                    best = i
        g0.append(best)
        cov |= masks[best]
    prune(g0)

    def search(seed, T0, KM, PN, deadline, child):
        rnd = random.Random(seed)
        rr = rnd.random

        def repair(ch, cov, noise):
            while True:
                unc = full & ~cov
                if not unc:
                    return cov
                r = int(rr() * n)
                x = unc >> r
                if x:
                    e = (x & -x).bit_length() - 1 + r
                else:
                    e = (unc & -unc).bit_length() - 1
                best = -1
                bv = 1e18
                if noise is not None:
                    off = int(rr() * m)
                    for q, c, mk, i in contT[e]:
                        if q >= bv:
                            break
                        v = c / bc(mk & unc) * noise[i + off]
                        if v < bv:
                            bv = v
                            best = i
                else:
                    for q, c, mk, i in contT[e]:
                        if q >= bv:
                            break
                        v = c / bc(mk & unc)
                        if v < bv:
                            bv = v
                            best = i
                ch.append(best)
                cov |= masks[best]

        ch = list(g0)
        cur = sum(cost[i] for i in ch)
        best_sol = list(ch)
        best_cost = cur
        noises = [None] + [[1 + a * rr() for _ in range(2 * m)] for a in (0.3, 0.6, 1.0)]
        it = 0
        T = T0
        tstart = time.time()
        cpu0 = time.process_time()
        checked = False
        span = deadline - tstart
        while True:
            if (it & 15) == 0:
                now = time.time()
                if now > deadline:
                    break
                T = T0 * (1 - (now - tstart) / span)
                if child and not checked and now - tstart > 0.3:
                    checked = True
                    ratio = (time.process_time() - cpu0) / (now - tstart)
                    if ratio < 0.65:
                        return None
            it += 1
            k = rnd.randint(2, KM)
            L = len(ch)
            if k > L:
                k = L
            if rr() < PN:
                sd = masks[ch[int(rr() * L)]]
                near = [i for i in ch if masks[i] & sd]
                rnd.shuffle(near)
                rem = near[:k]
                if len(rem) < k:
                    rest = [i for i in ch if i not in rem]
                    rem += rnd.sample(rest, min(k - len(rem), len(rest)))
            else:
                rem = rnd.sample(ch, k)
            rs = set(rem)
            new = [i for i in ch if i not in rs]
            cv = cover_of(new)
            repair(new, cv, noises[int(rr() * 4)])
            prune(new)
            nc = 0
            for i in new:
                nc += cost[i]
            if nc <= cur or (T > 0 and rr() < math.exp((cur - nc) / T)):
                ch = new
                cur = nc
                if cur < best_cost:
                    best_cost = cur
                    best_sol = list(ch)
        if os.environ.get("DBG"):
            print("seed", seed, it, best_cost)
        return best_sol

    configs = [(20, 25, 0.5), (30, 25, 0.5), (45, 25, 0.5), (20, 15, 0.5),
               (30, 30, 0.3), (30, 20, 0.7)]
    try:
        nw = int(os.environ.get("NW", min(os.cpu_count() or 1, 6)))
    except Exception:
        nw = 1
    if not hasattr(os, "fork"):
        nw = 1
    kids = []
    for w in range(1, nw):
        try:
            rfd, wfd = os.pipe()
            pid = os.fork()
        except Exception:
            break
        if pid == 0:
            try:
                os.close(rfd)
                cfg = configs[w % len(configs)]
                res = search(1000 + w, cfg[0], cfg[1], cfg[2], deadline, True)
                if res is not None:
                    data = json.dumps(res).encode()
                    os.write(wfd, data)
                os.close(wfd)
            finally:
                os._exit(0)
        os.close(wfd)
        kids.append((pid, rfd))
    cfg = configs[0]
    best = search(1000, cfg[0], cfg[1], cfg[2], deadline, False)
    best_cost = sum(cost[i] for i in best)
    hard = deadline + 0.3
    for pid, rfd in kids:
        buf = b""
        try:
            while True:
                tl = hard - time.time()
                if tl <= 0:
                    break
                rd, _, _ = select.select([rfd], [], [], tl)
                if not rd:
                    break
                chunk = os.read(rfd, 65536)
                if not chunk:
                    break
                buf += chunk
            res = json.loads(buf.decode())
            if isinstance(res, list) and cover_of(res) == full:
                c = sum(cost[i] for i in set(res))
                if c < best_cost:
                    best_cost = c
                    best = res
        except Exception:
            pass
        try:
            os.close(rfd)
        except Exception:
            pass
        try:
            os.kill(pid, 9)
        except Exception:
            pass
        try:
            os.waitpid(pid, 0)
        except Exception:
            pass
    return best
