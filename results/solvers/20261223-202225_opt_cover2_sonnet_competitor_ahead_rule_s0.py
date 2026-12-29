import time, random, math, os, sys, json, select

CONFIGS = [
    (10, 5, 1.5, 18),
    (12, 6, 1.5, 20),
    (10, 5, 1.2, 18),
    (9, 5, 1.2, 16),
    (11, 5, 1.0, 20),
    (12, 6, 2.0, 20),
    (10, 6, 1.5, 18),
    (10, 4, 1.5, 18),
]


def _prep(instance):
    n = instance["universe"]
    sets = instance["sets"]
    cost = [s["cost"] for s in sets]
    items = [list(set(s["items"])) for s in sets]
    cont = [[] for _ in range(n)]
    for j, it in enumerate(items):
        for e in it:
            cont[e].append(j)
    return n, len(sets), cost, items, cont


def _run(data, seed, cfg, t_end):
    n, m, cost, items, cont = data
    rnd = random.Random(seed)
    rr = rnd.random
    P, TA, TB, PB = cfg
    PA = P

    cnt = [0] * n
    csum = [0] * n
    gain = [len(x) for x in items]
    loss = [0] * m
    inS = [False] * m
    Slist = []
    Spos = [0] * m
    nunc = n
    cur = 0

    def add(j):
        nonlocal cur, nunc
        inS[j] = True
        Spos[j] = len(Slist)
        Slist.append(j)
        cur += cost[j]
        l = 0
        for e in items[j]:
            c = cnt[e]
            if c == 0:
                for k in cont[e]:
                    gain[k] -= 1
                l += 1
                nunc -= 1
                csum[e] = j
            elif c == 1:
                loss[csum[e]] -= 1
                csum[e] += j
            else:
                csum[e] += j
            cnt[e] = c + 1
        loss[j] = l

    def rem(j):
        nonlocal cur, nunc
        inS[j] = False
        p = Spos[j]
        last = Slist.pop()
        if last != j:
            Slist[p] = last
            Spos[last] = p
        cur -= cost[j]
        for e in items[j]:
            c = cnt[e] - 1
            cnt[e] = c
            csum[e] -= j
            if c == 0:
                for k in cont[e]:
                    gain[k] += 1
                nunc += 1
            elif c == 1:
                loss[csum[e]] += 1
        loss[j] = 0

    def repair():
        while nunc:
            bj = -1
            bv = 1e18
            for j in range(m):
                g = gain[j]
                if g > 0 and not inS[j]:
                    v = cost[j] / g
                    if v < bv:
                        bv = v
                        bj = j
            add(bj)
        for j in sorted(Slist, key=lambda x: -cost[x]):
            if loss[j] == 0:
                rem(j)

    repair()
    best_cost = cur
    best_sol = list(Slist)

    exp = math.exp
    start = time.time()
    dur = max(1e-3, t_end - start)
    T = TA
    cut = 12 * T
    it = 0
    ratio = TB / TA
    pr = PB / PA
    P = PA
    while True:
        if (it & 1023) == 0:
            now = time.time()
            if now >= t_end:
                break
            fr = (now - start) / dur
            T = TA * ratio ** fr
            cut = 12 * T
            P = PA * pr ** fr
        it += 1
        j = int(rr() * m)
        if inS[j]:
            d = -cost[j] + P * loss[j]
        else:
            d = cost[j] - P * gain[j]
        if d <= 0 or (d < cut and rr() < exp(-d / T)):
            if inS[j]:
                rem(j)
            else:
                add(j)
            if nunc == 0 and cur < best_cost:
                best_cost = cur
                best_sol = list(Slist)
    repair()
    if cur < best_cost:
        best_cost = cur
        best_sol = list(Slist)
    return best_cost, sorted(best_sol)


def solve(instance, time_limit):
    t0 = time.time()
    data = _prep(instance)
    t_end = t0 + time_limit - 0.45
    try:
        ncpu = len(os.sched_getaffinity(0))
    except Exception:
        ncpu = os.cpu_count() or 1
    nw = max(1, min(ncpu, 8))
    kids = []
    if nw > 1 and hasattr(os, "fork"):
        for w in range(1, nw):
            try:
                r, wfd = os.pipe()
                pid = os.fork()
            except Exception:
                break
            if pid == 0:
                try:
                    os.close(r)
                    c, sol = _run(data, 1000 + w, CONFIGS[w % len(CONFIGS)], t_end)
                    with os.fdopen(wfd, "w") as f:
                        f.write(json.dumps([c, sol]))
                except BaseException:
                    pass
                os._exit(0)
            os.close(wfd)
            kids.append((pid, r))
    best = _run(data, 1, CONFIGS[0], t_end)
    hard = t0 + time_limit + 0.25
    for pid, r in kids:
        buf = b""
        try:
            while True:
                tl = hard - time.time()
                if tl <= 0:
                    break
                rd, _, _ = select.select([r], [], [], tl)
                if not rd:
                    break
                chunk = os.read(r, 65536)
                if not chunk:
                    break
                buf += chunk
            os.close(r)
        except Exception:
            pass
        try:
            c, sol = json.loads(buf.decode())
            if c < best[0]:
                best = (c, sol)
        except Exception:
            pass
    for pid, r in kids:
        try:
            os.kill(pid, 9)
        except Exception:
            pass
        try:
            os.waitpid(pid, 0)
        except Exception:
            pass
    return best[1]
