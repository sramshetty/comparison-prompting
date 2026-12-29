import os
import random
import time
import math
import heapq

P0 = 6.0
T0 = 4.0
T1 = 2.0
RAMP = 6.0
RP = 0.4


def _prep(instance):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    cost = [s["cost"] for s in sets]
    items = [sorted(set(s["items"])) for s in sets]
    cov = [[] for _ in range(n)]
    masks = []
    for j, it in enumerate(items):
        v = 0
        for e in it:
            v |= 1 << e
            cov[e].append(j)
        masks.append(v)
    return n, m, cost, items, cov, masks


def _anneal(n, m, cost, cov, masks, deadline, seed):
    full = (1 << n) - 1
    rnd = random.Random(seed)
    rr = rnd.random
    K = 8
    planes = [0] * K
    chosen = []
    pos = [-1] * m
    cur = 0
    unc = full
    only1 = 0
    bc = int.bit_count
    exp = math.exp
    ts = time.time()
    tl = max(0.05, deadline - ts)
    alpha = T1 / T0
    temp = T0
    P = P0
    steps = 0
    best = None
    bestc = 1 << 60
    while True:
        if steps & 1023 == 0:
            fr = (time.time() - ts) / tl
            if fr >= 1:
                break
            temp = T0 * alpha ** fr
            P = P0 * RAMP ** fr
        steps += 1
        r = rr()
        if chosen and r < RP:
            j = chosen[int(rr() * len(chosen))]
        elif unc:
            sh = int(rr() * n)
            x = unc >> sh
            if not x:
                x = unc
                sh = 0
            e = sh + (x & -x).bit_length() - 1
            cl = cov[e]
            j = cl[int(rr() * len(cl))]
        else:
            j = int(rr() * m)
        mk = masks[j]
        if pos[j] < 0:
            d = cost[j] - P * bc(mk & unc)
            if d > 0 and rr() >= exp(-d / temp):
                continue
            pos[j] = len(chosen)
            chosen.append(j)
            c = mk
            for k in range(K):
                p = planes[k]
                planes[k] = p ^ c
                c &= p
                if not c:
                    break
            cur += cost[j]
        else:
            d = P * bc(mk & only1) - cost[j]
            if d > 0 and rr() >= exp(-d / temp):
                continue
            i = pos[j]
            last = chosen.pop()
            if last != j:
                chosen[i] = last
                pos[last] = i
            pos[j] = -1
            b = mk
            for k in range(K):
                p = planes[k]
                planes[k] = p ^ b
                b &= ~p
                if not b:
                    break
            cur -= cost[j]
        ge2 = 0
        for k in range(1, K):
            ge2 |= planes[k]
        p0 = planes[0]
        unc = full & ~(p0 | ge2)
        only1 = p0 & ~ge2
        if not unc and cur < bestc:
            bestc = cur
            best = list(chosen)
    return best, bestc, list(chosen)


def _finish(n, cost, items, cov, sol):
    """Make `sol` feasible greedily and prune redundant sets."""
    cnt = [0] * n
    ch = set(sol)
    for j in ch:
        for e in items[j]:
            cnt[e] += 1
    unc = set(e for e in range(n) if cnt[e] == 0)
    while unc:
        gain = {}
        for e in unc:
            for j in cov[e]:
                gain[j] = gain.get(j, 0) + 1
        best = None
        bv = 1e18
        for j, g in gain.items():
            v = cost[j] / g
            if v < bv:
                bv = v
                best = j
        ch.add(best)
        for e in items[best]:
            cnt[e] += 1
            unc.discard(e)
    for j in sorted(ch, key=lambda j: -cost[j]):
        if all(cnt[e] > 1 for e in items[j]):
            ch.discard(j)
            for e in items[j]:
                cnt[e] -= 1
    return sorted(ch)


def _worker(conn, args):
    try:
        n, m, cost, items, cov, masks, deadline, seed = args
        best, bestc, last = _anneal(n, m, cost, cov, masks, deadline, seed)
        sol = _finish(n, cost, items, cov, best if best is not None else last)
        c = sum(cost[j] for j in sol)
        if best is not None and bestc < c:
            sol, c = sorted(best), bestc
        conn.send((c, sol))
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def solve(instance, time_limit):
    t0 = time.time()
    budget = min(time_limit, 4.0) - 0.55
    deadline = t0 + budget
    n, m, cost, items, cov, masks = _prep(instance)

    procs = []
    nw = 0
    if os.environ.get("NOPAR") is None:
        try:
            cores = len(os.sched_getaffinity(0))
        except Exception:
            cores = os.cpu_count() or 1
        nw = max(0, min(cores - 1, 5))
        if cores < 3:
            nw = 0
    if nw:
        try:
            import multiprocessing as mp
            ctx = mp.get_context("fork")
            for w in range(nw):
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=_worker, args=(b, (n, m, cost, items, cov, masks, deadline - 0.1, 100 + w)))
                p.daemon = True
                p.start()
                b.close()
                procs.append((p, a))
        except Exception:
            pass

    best, bestc, last = _anneal(n, m, cost, cov, masks, deadline - 0.1 if procs else deadline, 1)
    sol = _finish(n, cost, items, cov, best if best is not None else last)
    c = sum(cost[j] for j in sol)
    if best is not None and bestc < c:
        sol, c = sorted(best), bestc

    for p, conn in procs:
        try:
            wait = deadline + 0.25 - time.time()
            if wait > 0 and conn.poll(wait):
                rc, rs = conn.recv()
                if rc < c:
                    sol, c = rs, rc
        except Exception:
            pass
    for p, conn in procs:
        try:
            p.terminate()
        except Exception:
            pass
    return sol
