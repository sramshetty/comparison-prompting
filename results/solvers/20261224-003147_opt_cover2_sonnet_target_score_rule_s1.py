import time, random, math


def solve(instance, time_limit, seed=1, params=None):
    t_start = time.time()
    deadline = t_start + min(time_limit, 100.0) - 0.3
    U = instance["universe"]
    S = instance["sets"]
    m = len(S)
    items = [list(set(s["items"])) for s in S]
    cost = [s["cost"] for s in S]
    cov = [[] for _ in range(U)]
    for j, it in enumerate(items):
        for e in it:
            cov[e].append(j)
    rng = random.Random(seed)
    rand = rng.random
    log = math.log
    pr = dict(T0=6.0, T1=2.0, P=24.0, ad=0.01, pu=0.5, pc=0.75, dn=1.0,
              shp=2.0, rmask=255, rk=12, wmin=3.0)
    if params:
        pr.update(params)

    def prune(chosen_set, cnt):
        for j in sorted(chosen_set, key=lambda j: -cost[j]):
            ok = True
            for e in items[j]:
                if cnt[e] < 2:
                    ok = False
                    break
            if ok:
                chosen_set.discard(j)
                for e in items[j]:
                    cnt[e] -= 1

    def fill(ch, c2, u2):
        while u2:
            gain = {}
            for e in u2:
                for j in cov[e]:
                    gain[j] = gain.get(j, 0) + 1
            bj = min(gain, key=lambda j: cost[j] / gain[j])
            ch.add(bj)
            for e in items[bj]:
                c2[e] += 1
                u2.discard(e)

    ch0 = set()
    cnt0 = [0] * U
    fill(ch0, cnt0, set(range(U)))
    prune(ch0, cnt0)
    best = sum(cost[j] for j in ch0)
    bestsol = sorted(ch0)

    x = [False] * m
    cnt = [0] * U
    chosen = list(ch0)
    pos = [0] * m
    for i, j in enumerate(chosen):
        x[j] = True
        pos[j] = i
        for e in items[j]:
            cnt[e] += 1
    unc = []
    upos = [0] * U
    cur = sum(cost[j] for j in chosen)
    P = pr["P"]
    ad = pr["ad"]
    dn = pr["dn"]
    pu = pr["pu"]
    pc = pr["pc"]
    shp = pr["shp"]
    rmask = pr["rmask"]
    rk = pr["rk"]
    wmin = pr["wmin"]
    sc = sum(cost) / m / 40.0
    T0 = pr["T0"] * sc
    T1 = pr["T1"] * sc
    w = [P] * U
    start = time.time()
    span = max(1e-6, deadline - start)
    T = T0
    it = 0
    fdec = 1.0 / (1 + ad * dn) ** 4
    fgro = 1 + ad

    def try_repair():
        ch = set(chosen)
        c2 = cnt[:]
        fill(ch, c2, set(unc))
        prune(ch, c2)
        return sum(cost[j] for j in ch), ch

    while True:
        it += 1
        if not (it & rmask):
            if unc:
                if len(unc) <= rk:
                    c, ch = try_repair()
                    if c < best:
                        best = c
                        bestsol = sorted(ch)
            else:
                ch = set(chosen)
                c2 = cnt[:]
                prune(ch, c2)
                c = sum(cost[j] for j in ch)
                if c < best:
                    best = c
                    bestsol = sorted(ch)
            if not (it & 1023):
                now = time.time()
                if now > deadline:
                    break
                fr = (now - start) / span
                T = T1 + (T0 - T1) * (1 - fr) ** shp
                for e in unc:
                    w[e] *= fgro
                if not (it & 4095) and not unc:
                    w = [v * fdec if v * fdec > wmin else wmin for v in w]
        r = rand()
        if unc and r < pu:
            c = cov[unc[int(rand() * len(unc))]]
            j = c[int(rand() * len(c))]
        elif r < pc and chosen:
            j = chosen[int(rand() * len(chosen))]
        else:
            j = int(rand() * m)
        L = T * -log(1.0 - rand())
        if x[j]:
            lim = cost[j] + L
            n1 = 0
            for e in items[j]:
                if cnt[e] == 1:
                    n1 += w[e]
                    if n1 > lim:
                        break
            else:
                x[j] = False
                for e in items[j]:
                    cnt[e] -= 1
                    if cnt[e] == 0:
                        upos[e] = len(unc)
                        unc.append(e)
                i = pos[j]
                last = chosen.pop()
                if last != j:
                    chosen[i] = last
                    pos[last] = i
                cur -= cost[j]
        else:
            need = cost[j] - L
            ok = need <= 0
            if not ok:
                n0 = 0
                for e in items[j]:
                    if cnt[e] == 0:
                        n0 += w[e]
                        if n0 >= need:
                            ok = True
                            break
            if ok:
                x[j] = True
                for e in items[j]:
                    if cnt[e] == 0:
                        i = upos[e]
                        last = unc.pop()
                        if last != e:
                            unc[i] = last
                            upos[last] = i
                    cnt[e] += 1
                pos[j] = len(chosen)
                chosen.append(j)
                cur += cost[j]
        if not unc and cur < best:
            best = cur
            bestsol = sorted(chosen)
    return bestsol
