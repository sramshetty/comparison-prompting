import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    coverers = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        x = 0
        for e in s['items']:
            x |= 1 << e
            coverers[e].append(i)
        masks.append(x)
    for a in coverers:
        a.sort(key=lambda j: costs[j])

    start = time.monotonic()
    budget = max(0.15, min(4.35, float(time_limit) + 0.35))
    seed = sum((i + 1) * ord(c) for i, c in enumerate(str(instance.get('name', '')))) + 31 * n + m + 5
    rng = random.Random(seed)

    def greedy(alpha=1.0, noise=0.0, rcl=0.0, forbidden=None, target=None,
               initial=()):
        if target is None:
            target = full
        else:
            target &= full
        chosen = list(initial)
        covered = 0
        for i in chosen:
            covered |= masks[i]
        if forbidden is None:
            forbidden = set(chosen)
        while True:
            missing = target & ~covered
            if not missing:
                return chosen
            best = None
            bestv = float('inf')
            vals = []
            for i, mask in enumerate(masks):
                if i in forbidden:
                    continue
                gain = (mask & missing).bit_count()
                if not gain:
                    continue
                v = costs[i] / (gain ** alpha)
                if noise:
                    v *= 1.0 + rng.uniform(-noise, noise)
                vals.append((v, i))
                if v < bestv:
                    bestv, best = v, i
            if best is None:
                return None
            if rcl:
                cutoff = bestv * (1.0 + rcl)
                candidates = [i for v, i in vals if v <= cutoff]
                best = rng.choice(candidates)
            chosen.append(best)
            covered |= masks[best]

    def cost_of(chosen):
        return sum(costs[i] for i in set(chosen))

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cov = 0
        for i in chosen:
            cov |= masks[i]
        changed = True
        while changed:
            changed = False
            for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
                rest = 0
                for j in chosen:
                    if j != i:
                        rest |= masks[j]
                if rest == cov:
                    chosen.remove(i)
                    cov = rest
                    changed = True
        return chosen

    def improve(chosen, passes=1, repair=True):
        chosen = prune(chosen)
        for _ in range(passes):
            changed = False
            order = sorted(list(chosen), key=lambda i: costs[i], reverse=True)
            for old in order:
                if old not in chosen:
                    continue
                rest = 0
                for j in chosen:
                    if j != old:
                        rest |= masks[j]
                need = full & ~rest
                if not need:
                    chosen.remove(old)
                    changed = True
                    continue
                oldcost = costs[old]
                rep = None
                repcost = oldcost
                for i, mask in enumerate(masks):
                    if costs[i] < repcost and (need & ~mask) == 0:
                        rep, repcost = i, costs[i]
                if rep is not None:
                    chosen.remove(old)
                    if rep not in chosen:
                        chosen.append(rep)
                    chosen = prune(chosen)
                    changed = True
                    continue

                pivot = None
                bestdeg = m + 1
                z = need
                while z:
                    bit = z & -z
                    e = bit.bit_length() - 1
                    deg = len(coverers[e])
                    if deg < bestdeg:
                        pivot, bestdeg = e, deg
                    z -= bit
                pair = None
                paircost = oldcost
                for a in coverers[pivot]:
                    ca = costs[a]
                    if ca >= paircost:
                        break
                    if a == old:
                        continue
                    rem = need & ~masks[a]
                    if not rem:
                        continue
                    e2 = None
                    d2 = m + 1
                    z = rem
                    while z:
                        bit = z & -z
                        e = bit.bit_length() - 1
                        deg = len(coverers[e])
                        if deg < d2:
                            e2, d2 = e, deg
                        z -= bit
                    for b in coverers[e2]:
                        if b == a or b == old:
                            continue
                        cb = costs[b]
                        if ca + cb >= paircost:
                            break
                        if (rem & ~masks[b]) == 0:
                            pair, paircost = (a, b), ca + cb
                            break
                if pair is not None:
                    chosen.remove(old)
                    chosen.extend(pair)
                    chosen = prune(chosen)
                    changed = True
                    continue
                if repair:
                    banned = set(chosen)
                    banned.discard(old)
                    extra = greedy(alpha=1.05, forbidden=banned, target=need)
                    if extra is not None and cost_of(extra) < oldcost:
                        chosen.remove(old)
                        chosen.extend(extra)
                        chosen = prune(chosen)
                        changed = True
            if not changed:
                break
        return chosen

    starters = []
    for a in (1.0, 1.15, 1.2, 1.3):
        s = greedy(alpha=a)
        if s is not None:
            starters.append(prune(s))
    starters.sort(key=cost_of)
    if not starters:
        return list(range(m))
    best = improve(starters[0], 2)
    if len(starters) > 1 and cost_of(starters[1]) < cost_of(best) * 1.04:
        alt = improve(starters[1], 1)
        if cost_of(alt) < cost_of(best):
            best = alt
    bestcost = cost_of(best)
    current = list(best)
    currentcost = bestcost
    configs = [(1.0, 0.0, .05), (1.0, 0.0, .12), (1.0, 0.0, .22),
               (1.0, .12, 0.0), (1.12, 0.0, .12), (1.2, 0.0, .10),
               (1.3, 0.0, .10), (1.4, 0.0, .08), (1.55, 0.0, .06)]
    it = 0
    while time.monotonic() - start < budget:
        it += 1
        temperature = 35.0
        if it % 3 != 0:
            base = best if rng.random() < .55 else current
            k = len(base)
            count = max(1, min(k, int(k * rng.uniform(.08, .50))))
            pool = list(base)
            removed = set()
            for _ in range(count):
                weights = [max(1, costs[i]) for i in pool]
                z = rng.randrange(sum(weights))
                for p, w in enumerate(weights):
                    z -= w
                    if z < 0:
                        removed.add(pool.pop(p))
                        break
            keep = [i for i in base if i not in removed]
            cand = greedy(alpha=rng.choice([1.0, 1.1, 1.2, 1.3, 1.4]),
                          rcl=rng.choice([0.0, .08, .16, .25]),
                          forbidden=set(keep), initial=keep)
            if cand is None:
                continue
            cand = prune(cand)
            if cost_of(cand) < bestcost * 1.035 and it % 2 == 0:
                cand = improve(cand, 1, repair=(it % 4 == 0))
            temperature = 120.0
        else:
            a, no, rc = configs[(it // 3) % len(configs)]
            cand = greedy(alpha=a, noise=no, rcl=rc)
            if cand is None:
                continue
            if cost_of(cand) < bestcost * 1.06:
                cand = improve(cand, 1, repair=(it % 2 == 0))
        c = cost_of(cand)
        if c < bestcost:
            best, bestcost = list(cand), c
        if c < currentcost or rng.random() < math.exp(-max(0, c-currentcost) / temperature):
            current, currentcost = list(cand), c
    return best
