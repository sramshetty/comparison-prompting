import random
import time


def solve(instance, time_limit, seed=1, tt=4, ke=1, th=0.97, add_mode=0, pick2=0, al=1.0, tr=6, eps=0.001, sm=0, rho=0.5, w0=1, dw=1):
    t0 = time.time()
    deadline = t0 + min(time_limit * 0.97, time_limit - 0.12)
    n = instance["universe"]
    S = [list(set(s["items"])) for s in instance["sets"]]
    C = [s["cost"] for s in instance["sets"]]
    m = len(S)
    CA = [c ** al for c in C]
    cov = [[] for _ in range(n)]
    for j, it in enumerate(S):
        for e in it:
            cov[e].append(j)
    rnd = random.Random(seed)
    rand = rnd.random

    cnt = [0] * n
    cs = [set() for _ in range(n)]
    w = [w0] * n
    loss = [0] * m
    inS = [False] * m
    chosen = []
    pos = {}
    Ss = [frozenset(x) for x in S]
    uncs = set(range(n))
    unc = list(range(n))   # list of uncovered
    upos = list(range(n))  # index in unc or -1

    def add(j):
        inS[j] = True
        for e in S[j]:
            c = cnt[e]
            if c == 0:
                loss[j] += w[e]
                uncs.discard(e)
                i = upos[e]
                last = unc.pop()
                if last != e:
                    unc[i] = last
                    upos[last] = i
                upos[e] = -1
            elif c == 1:
                for o in cs[e]:
                    loss[o] -= w[e]
            cnt[e] = c + 1
            cs[e].add(j)
        pos[j] = len(chosen)
        chosen.append(j)

    def rem(j):
        inS[j] = False
        for e in S[j]:
            cs[e].discard(j)
            c = cnt[e] - 1
            cnt[e] = c
            if c == 1:
                for o in cs[e]:
                    loss[o] += w[e]
            elif c == 0:
                uncs.add(e)
                upos[e] = len(unc)
                unc.append(e)
        loss[j] = 0
        i = pos.pop(j)
        last = chosen.pop()
        if last != j:
            chosen[i] = last
            pos[last] = i

    # greedy construction
    gain = [len(s) for s in S]
    cur = 0
    while unc:
        bj = -1
        bs = 1e18
        for j in range(m):
            g = gain[j]
            if g:
                sc = C[j] / g
                if sc < bs:
                    bs = sc
                    bj = j
        add(bj)
        cur += C[bj]
        for e in S[bj]:
            if cnt[e] == 1:
                for k in cov[e]:
                    gain[k] -= 1
    # prune
    for j in sorted(chosen, key=lambda x: -C[x]):
        if loss[j] == 0:
            rem(j)
            cur -= C[j]
    best_cost = cur
    best = list(chosen)

    tabu_add = [0] * m
    tabu_rem = [0] * m
    chosen_tabu = []
    it = 0
    while True:
        it += 1
        if (it & 63) == 0 and time.time() >= deadline:
            break
        if sm and it % sm == 0:
            for x in range(n):
                v = int(w[x] * rho)
                w[x] = v if v > 1 else 1
            for j in chosen:
                l = 0
                for x in S[j]:
                    if cnt[x] == 1:
                        l += w[x]
                loss[j] = l
        if not unc:
            for j in sorted([x for x in chosen if loss[x] <= 0], key=lambda x: -C[x]):
                if loss[j] <= 0:
                    rem(j)
                    cur -= C[j]
            if cur < best_cost:
                best_cost = cur
                best = list(chosen)
            # remove best set
            bj = -1
            bs = -1e18
            for j in chosen:
                sc = C[j] / (loss[j] + eps) if add_mode == 0 else C[j] - loss[j]
                if sc > bs:
                    bs = sc
                    bj = j
            rem(bj)
            cur -= C[bj]
            tabu_add[bj] = it + tt + int(rand() * 5)
            continue
        # add step
        bj = -1
        bs = -1e18
        for _ in range(ke):
          e = unc[int(rand() * len(unc))]
          if pick2:
              e2 = unc[int(rand() * len(unc))]
              if len(cov[e2]) < len(cov[e]):
                  e = e2
          for j in cov[e]:
            if tabu_add[j] > it:
                continue
            g = 0
            for x in Ss[j].intersection(unc):
                g += w[x]
            sc = g / CA[j]
            if sc > bs:
                bs = sc
                bj = j
        if bj < 0:
            bj = cov[e][int(rand() * len(cov[e]))]
        add(bj)
        cur += C[bj]
        tabu_rem[bj] = it + 1 + int(rand() * tr)
        chosen_tabu.append(bj)
        if len(chosen_tabu) > tr:
            chosen_tabu.pop(0)
        # remove step
        bk = -1
        bs = -1e18
        sc = [CA[j] / (loss[j] + eps) for j in chosen]
        sc[pos[bj]] = -1.0
        for j in chosen_tabu:
            if tabu_rem[j] > it and j in pos:
                sc[pos[j]] = -1.0
        bk = chosen[sc.index(max(sc))]
        if bk >= 0 and cur > th * best_cost:
            rem(bk)
            cur -= C[bk]
            tabu_add[bk] = it + tt + int(rand() * 5)
        # weights
        for x in unc:
            w[x] += dw
            for o in cs[x]:
                pass
        # (uncovered elements have no owners; loss unaffected)
    return sorted(best)
