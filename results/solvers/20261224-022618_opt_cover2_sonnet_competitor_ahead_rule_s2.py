import random, time, math, os, sys


def prep(instance):
    U = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    cost = [s["cost"] for s in sets]
    items = [list(set(s["items"])) for s in sets]
    bits = [1 << e for e in range(U)]
    masks = []
    for its in items:
        m = 0
        for e in its:
            m |= bits[e]
        masks.append(m)
    esets = [[] for _ in range(U)]
    for i, its in enumerate(items):
        for e in its:
            esets[e].append(i)
    return (U, n, cost, items, bits, masks, esets)


def run_sa(data, deadline, t_start, seed, params, sync_fracs=(), sync_fn=None):
    U, n, cost, items, bits, masks, esets = data
    rng = random.Random(seed)
    rnd = rng.random
    P0, P1, T0, T1, PADD, PSWAP = params
    full = (1 << U) - 1
    pc = int.bit_count
    exp = math.exp
    total_t = deadline - t_start
    isz = [len(it) for it in items]
    esz = [len(es) for es in esets]

    cnt = [0] * U
    x = [False] * n
    chosen = []
    pos = [-1] * n
    unl = list(range(U))
    upos = list(range(U))
    A1 = 0
    A2 = 0
    S1 = 0
    unc = full
    ccost = 0
    best = None
    bestc = 10 ** 18
    T = T0
    P = P0
    it = 0
    th_add = PADD
    th_swap = PADD + PSWAP
    si = 0
    ns = len(sync_fracs)
    while True:
        it += 1
        if (it & 1023) == 0:
            now = time.time()
            if now >= deadline:
                break
            fr = (now - t_start) / total_t
            T = T0 * (T1 / T0) ** fr
            P = P0 + (P1 - P0) * fr
            if si < ns and fr >= sync_fracs[si]:
                si += 1
                newst = sync_fn(ccost + P * len(unl), list(chosen))
                if newst is not None:
                    chosen = list(newst)
                    cnt = [0] * U
                    x = [False] * n
                    pos = [-1] * n
                    A1 = 0
                    A2 = 0
                    ccost = 0
                    for p_, j in enumerate(chosen):
                        x[j] = True
                        pos[j] = p_
                        ccost += cost[j]
                        mj = masks[j]
                        A2 |= A1 & mj
                        A1 |= mj
                        for e in items[j]:
                            cnt[e] += 1
                    unl = [e for e in range(U) if cnt[e] == 0]
                    upos = [0] * U
                    for p_, e in enumerate(unl):
                        upos[e] = p_
                    S1 = A1 ^ A2
                    unc = full ^ A1
        r0 = rnd()
        if r0 < th_add:
            if not unl:
                continue
            e = unl[int(rnd() * len(unl))]
            es = esets[e]
            j = es[int(rnd() * esz[e])]
            if x[j]:
                continue
            mj = masks[j]
            d = cost[j] - P * pc(mj & unc)
            if d <= 0 or rnd() < exp(-d / T):
                x[j] = True
                pos[j] = len(chosen)
                chosen.append(j)
                A2 |= A1 & mj
                A1 |= mj
                for e in items[j]:
                    c = cnt[e]
                    cnt[e] = c + 1
                    if c == 0:
                        p = upos[e]
                        last = unl.pop()
                        if last != e:
                            unl[p] = last
                            upos[last] = p
                S1 = A1 ^ A2
                unc = full ^ A1
                ccost += cost[j]
        elif r0 < th_swap:
            j = chosen[int(rnd() * len(chosen))] if chosen else -1
            if j < 0:
                continue
            e = items[j][int(rnd() * isz[j])]
            if cnt[e] != 1:
                continue
            k = esets[e][int(rnd() * esz[e])]
            if x[k]:
                continue
            mj = masks[j]
            mk = masks[k]
            pj = mj & S1
            d = cost[k] - cost[j] + P * (pc(pj) - pc((unc | pj) & mk))
            if d <= 0 or rnd() < exp(-d / T):
                # remove j
                x[j] = False
                p = pos[j]
                last = chosen.pop()
                if last != j:
                    chosen[p] = last
                    pos[last] = p
                c2 = 0
                for e in items[j]:
                    c = cnt[e] - 1
                    cnt[e] = c
                    if c == 1:
                        c2 |= bits[e]
                    elif c == 0:
                        upos[e] = len(unl)
                        unl.append(e)
                A1 &= ~pj
                A2 &= ~c2
                # add k
                x[k] = True
                pos[k] = len(chosen)
                chosen.append(k)
                A2 |= A1 & mk
                A1 |= mk
                for e in items[k]:
                    c = cnt[e]
                    cnt[e] = c + 1
                    if c == 0:
                        p = upos[e]
                        last = unl.pop()
                        if last != e:
                            unl[p] = last
                            upos[last] = p
                S1 = A1 ^ A2
                unc = full ^ A1
                ccost += cost[k] - cost[j]
        else:
            if not chosen:
                continue
            j = chosen[int(rnd() * len(chosen))]
            mj = masks[j]
            d = P * pc(mj & S1) - cost[j]
            if d <= 0 or rnd() < exp(-d / T):
                x[j] = False
                p = pos[j]
                last = chosen.pop()
                if last != j:
                    chosen[p] = last
                    pos[last] = p
                c2 = 0
                pj = mj & S1
                for e in items[j]:
                    c = cnt[e] - 1
                    cnt[e] = c
                    if c == 1:
                        c2 |= bits[e]
                    elif c == 0:
                        upos[e] = len(unl)
                        unl.append(e)
                A1 &= ~pj
                A2 &= ~c2
                S1 = A1 ^ A2
                unc = full ^ A1
                ccost -= cost[j]
        if not unl and ccost < bestc:
            bestc = ccost
            best = list(chosen)

    # completion of final state + prune
    if unl:
        un = list(unl)
        gain = {}
        for e in un:
            for j in esets[e]:
                gain[j] = gain.get(j, 0) + 1
        uncset = set(un)
        while uncset:
            b = min((j for j, g in gain.items() if g > 0), key=lambda j: cost[j] / gain[j])
            chosen.append(b)
            for e in items[b]:
                cnt[e] += 1
                if e in uncset:
                    uncset.discard(e)
                    for j in esets[e]:
                        if j in gain:
                            gain[j] -= 1
            del gain[b]
    cs = set(chosen)
    for j in sorted(cs, key=lambda x: -cost[x]):
        if all(cnt[e] > 1 for e in items[j]):
            cs.discard(j)
            for e in items[j]:
                cnt[e] -= 1
    fc = sum(cost[j] for j in cs)
    if os.environ.get("DBG"):
        print("iters", it, bestc, "final", fc, file=sys.stderr)
    if best is None or fc < bestc:
        best = list(cs)
        bestc = fc
    return bestc, best


def avail_cores():
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, p = f.read().split()[:2]
            if q != "max":
                n = min(n, max(1, int(int(q) / int(p))))
    except Exception:
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            q = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            p = int(f.read())
        if q > 0:
            n = min(n, max(1, q // p))
    except Exception:
        pass
    return n


def spin():
    x = 0
    for i in range(150000):
        x += i & 3
    return x


def calibrate(nw):
    # returns number of workers that can truly run in parallel (<= nw)
    t = time.time()
    spin()
    t1 = time.time() - t
    while nw > 1:
        t = time.time()
        pids = []
        for _ in range(nw - 1):
            pid = os.fork()
            if pid == 0:
                spin()
                os._exit(0)
            pids.append(pid)
        spin()
        for pid in pids:
            os.waitpid(pid, 0)
        tn = time.time() - t
        if tn < 1.5 * t1 + 0.004:
            return nw
        nw //= 2
    return 1


def _send(fd, text):
    data = (text + "\n").encode()
    while data:
        k = os.write(fd, data)
        data = data[k:]


_bufs = {}


def _recv(fd, deadline):
    import select
    buf = _bufs.get(fd, b"")
    while b"\n" not in buf:
        tl = deadline - time.time()
        if tl <= 0:
            _bufs[fd] = buf
            return None
        rd, _, _ = select.select([fd], [], [], tl)
        if not rd:
            _bufs[fd] = buf
            return None
        chunk = os.read(fd, 65536)
        if not chunk:
            _bufs[fd] = b""
            return "EOF"
        buf += chunk
    line, rest = buf.split(b"\n", 1)
    _bufs[fd] = rest
    return line.decode()


def _parse(lst):
    return [int(v) for v in lst.split(",")] if lst else []


def solve(instance, time_limit):
    t0 = time.time()
    cap = float(os.environ.get("CAP", 4.0))
    total_t = min(time_limit, cap) - float(os.environ.get("MARGIN", 0.2))
    g = lambda k, v: float(os.environ.get(k, v))
    params = (g("P0", 8.0), g("P1", 20.0), g("T0", 10.0), g("T1", 2.0), g("PADD", 0.5), g("PSWAP", 0.35))
    seed = int(os.environ.get("SEED", 1))
    sync_fracs = [float(v) for v in os.environ.get("SYNC", "0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.93").split(",") if v]
    data = prep(instance)
    nw = int(os.environ.get("NW", 0))
    if nw <= 0:
        nw = 1
        try:
            nw = min(avail_cores(), 8)
            if nw > 1 and hasattr(os, "fork"):
                nw = calibrate(nw)
        except Exception:
            nw = 1
    deadline = t0 + total_t
    workers = []
    if nw > 1:
        try:
            for w in range(nw):
                ur, uw = os.pipe()   # worker -> parent
                dr, dw = os.pipe()   # parent -> worker
                pid = os.fork()
                if pid == 0:
                    try:
                        os.close(ur)
                        os.close(dw)

                        def sync_fn(E, ch):
                            _send(uw, "E:%r:%s" % (E, ",".join(map(str, ch))))
                            line = _recv(dr, time.time() + 0.25)
                            if line and line.startswith("S:"):
                                return _parse(line[2:])
                            return None

                        c, sol = run_sa(data, deadline, t0, seed * 1000 + w, params, sync_fracs, sync_fn)
                        _send(uw, "F:%d:%s" % (c, ",".join(map(str, sol))))
                    finally:
                        os._exit(0)
                os.close(uw)
                os.close(dr)
                workers.append((pid, ur, dw))
        except Exception:
            pass
    if not workers:
        bc, best = run_sa(data, deadline, t0, seed, params)
        return sorted(best)
    nwk = len(workers)
    alive = [True] * nwk
    for fr in sync_fracs:
        tsync = t0 + fr * total_t
        hard = tsync + 0.15
        states = []
        for i, (pid, ur, dw) in enumerate(workers):
            if not alive[i]:
                continue
            line = _recv(ur, hard)
            if line == "EOF":
                alive[i] = False
                continue
            if line is None or not line.startswith("E:"):
                continue
            _, E, lst = line.split(":", 2)
            states.append((float(E), i, lst))
        states.sort()
        h = max(1, (len(states) + 1) // 2)
        for rank, (E, i, lst) in enumerate(states):
            try:
                if rank < h:
                    _send(workers[i][2], "K")
                else:
                    _send(workers[i][2], "S:" + states[(rank - h) % h][2])
            except Exception:
                alive[i] = False
    bc = 10 ** 18
    best = None
    hard = deadline + 0.4
    for i, (pid, ur, dw) in enumerate(workers):
        if not alive[i]:
            continue
        line = _recv(ur, hard)
        while line is not None and line != "EOF" and not line.startswith("F:"):
            line = _recv(ur, hard)
        try:
            if line and line.startswith("F:"):
                _, cs, lst = line.split(":", 2)
                c = int(cs)
                if lst and c < bc:
                    bc = c
                    best = _parse(lst)
        except Exception:
            pass
    for pid, ur, dw in workers:
        try:
            os.kill(pid, 9)
        except Exception:
            pass
        try:
            os.waitpid(pid, 0)
        except Exception:
            pass
    if best is None:
        bc, best = run_sa(data, time.time() + 0.3, time.time(), seed, params)
    return sorted(best)
