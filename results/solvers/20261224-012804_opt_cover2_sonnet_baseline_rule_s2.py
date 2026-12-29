import time, random, math, os


def solve(instance, time_limit):
    t0 = time.time()
    end = t0 + min(time_limit, 4.0) - 0.45
    n = instance["universe"]
    sl = [list(set(s["items"])) for s in instance["sets"]]
    sets = [frozenset(s) for s in sl]
    cost = [s["cost"] for s in instance["sets"]]
    m = len(sets)
    cont = [[] for _ in range(n)]
    for j, s in enumerate(sl):
        for e in s:
            cont[e].append(j)
    rnd = random.Random(int(os.environ.get("SEED", "1")))
    rr = rnd.random
    randrange = rnd.randrange

    cnt = [0] * n
    unc = set(range(n))
    ul = list(range(n))
    up = list(range(n))
    one = set()
    sol = []          # list
    pos = [-1] * m

    def add(j):
        pos[j] = len(sol)
        sol.append(j)
        for e in sl[j]:
            c = cnt[e]
            cnt[e] = c + 1
            if c == 0:
                unc.discard(e); one.add(e)
                p = up[e]; l = ul.pop()
                if l != e:
                    ul[p] = l; up[l] = p
            elif c == 1:
                one.discard(e)

    def rem(j):
        p = pos[j]
        last = sol.pop()
        if last != j:
            sol[p] = last
            pos[last] = p
        pos[j] = -1
        for e in sl[j]:
            c = cnt[e] - 1
            cnt[e] = c
            if c == 0:
                unc.add(e); one.discard(e)
                up[e] = len(ul); ul.append(e)
            elif c == 1:
                one.add(e)

    def greedy_fix():
        while unc:
            best = -1; bv = 1e18
            e = next(iter(unc))
            for j in cont[e]:
                v = cost[j] / len(unc & sets[j])
                if v < bv:
                    bv = v; best = j
            add(best)

    def prune():
        for j in sorted(sol, key=lambda j: -cost[j]):
            if not (one & sets[j]):
                rem(j)

    greedy_fix(); prune()
    cur = sum(cost[j] for j in sol)
    best = cur; bestsol = list(sol)
    P = float(os.environ.get("P", "3"))
    T0 = float(os.environ.get("T0", "5"))
    T1 = float(os.environ.get("T1", "1.5"))
    T = T0
    curP = cur  # penalized objective: cost + P*len(unc)
    it = 0
    exp = math.exp
    PA = float(os.environ.get("PA","0.5"))
    NR = int(os.environ.get('NR','0'))
    NS = int(os.environ.get('NS','4'))
    MASK = int(os.environ.get('MASK','4095'))
    UP = float(os.environ.get('UP','1.02')); DN = 2 - UP
    while True:
        if (it & MASK) == 0:
            now = time.time()
            if now > end:
                break
            frac = (now - t0) / (end - t0)
            T = T0 * (T1 / T0) ** frac
            if unc: P *= UP
            else: P = max(1.0, P * DN)
        it += 1
        if unc and rr() < PA:
            e = ul[randrange(len(ul))]
            cj = cont[e]
            j = cj[randrange(len(cj))]
            if pos[j] >= 0:
                continue
            d = cost[j] - P * len(unc & sets[j])
            for _ in range(NS):
                j2 = cj[randrange(len(cj))]
                if pos[j2] < 0:
                    d2 = cost[j2] - P * len(unc & sets[j2])
                    if d2 < d:
                        d = d2; j = j2
            if d <= 0 or rr() < exp(-d / T):
                add(j); cur += cost[j]
                if not unc and cur < best:
                    best = cur; bestsol = list(sol)
        else:
            if not sol:
                continue
            j = sol[randrange(len(sol))]
            d = -cost[j] + P * len(one & sets[j])
            for _ in range(NR):
                j2 = sol[randrange(len(sol))]
                d2 = -cost[j2] + P * len(one & sets[j2])
                if d2 < d:
                    d = d2; j = j2
            if d <= 0 or rr() < exp(-d / T):
                rem(j); cur -= cost[j]
                if not unc and cur < best:
                    best = cur; bestsol = list(sol)
    if os.environ.get("DBG"): print(it, best, cur, len(unc), P)
    # final cleanup of the best solution
    for e in range(n):
        cnt[e] = 0
    chosen = list(bestsol)
    for j in chosen:
        for e in sl[j]:
            cnt[e] += 1
    for j in sorted(chosen, key=lambda j: -cost[j]):
        if all(cnt[e] > 1 for e in sl[j]):
            for e in sl[j]:
                cnt[e] -= 1
            chosen.remove(j)
    return chosen
