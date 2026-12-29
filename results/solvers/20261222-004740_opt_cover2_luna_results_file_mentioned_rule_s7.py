import random
import time
import math


def solve(instance, time_limit):
    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) - 0.20)
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    freq = [0] * n
    mincost = [float('inf')] * n
    for j, its in enumerate(items):
        mask = 0
        for e in its:
            if 0 <= e < n:
                mask |= 1 << e
                freq[e] += 1
                if costs[j] < mincost[e]:
                    mincost[e] = costs[j]
        masks.append(mask)

    # Weighted gains prioritize elements that have fewer/less attractive covers.
    # Quantized element weights keep scoring cheap (a handful of bit_count calls).
    def weight_groups(strength):
        raw = [((mincost[e] if mincost[e] != float('inf') else 1) / max(1, freq[e])) ** strength for e in range(n)]
        avg = sum(raw) / n if n else 1.0
        raw = [x / avg for x in raw]
        order = sorted(range(n), key=raw.__getitem__)
        groups = [0] * 6
        gmask = [0] * 6
        for rank, e in enumerate(order):
            b = min(5, rank * 6 // max(1, n))
            groups[b] += raw[e]
            gmask[b] |= 1 << e
        gval = [groups[b] / max(1, (n + 5 - b) // 6) for b in range(6)]
        # Recompute means for uneven bin boundaries.
        counts = [mask.bit_count() for mask in gmask]
        gval = [groups[b] / counts[b] if counts[b] else 0.0 for b in range(6)]
        return gmask, gval

    weighted = [weight_groups(0.5), weight_groups(1.0)]
    rng = random.Random()

    def weighted_gain(useful, mode):
        gm, gv = weighted[mode]
        return sum(gv[b] * (useful & gm[b]).bit_count() for b in range(6))

    def prune(chosen):
        cnt = [0] * n
        for j in chosen:
            for e in items[j]:
                if 0 <= e < n:
                    cnt[e] += 1
        changed = True
        while changed:
            changed = False
            for j in reversed(chosen[:]):
                if all(cnt[e] > 1 for e in items[j] if 0 <= e < n):
                    for e in items[j]:
                        if 0 <= e < n:
                            cnt[e] -= 1
                    chosen.remove(j)
                    changed = True
        return chosen

    def greedy(alpha=0.0, power=1.0, noise=0.0, mode=None):
        covered = 0
        chosen = []
        used = bytearray(m)
        while covered != full:
            best = float('inf')
            vals = []
            unseen = ~covered
            for j, mask in enumerate(masks):
                if used[j]:
                    continue
                useful = mask & unseen
                if not useful:
                    continue
                gain = useful.bit_count() if mode is None else weighted_gain(useful, mode)
                ratio = costs[j] / (gain ** power)
                if noise:
                    ratio *= rng.uniform(1.0, 1.0 + noise)
                if ratio < best:
                    best = ratio
                vals.append((ratio, j))
            if not vals:
                break
            opts = [j for r, j in vals if r <= best * (1.0 + alpha) + 1e-12]
            j = rng.choice(opts) if len(opts) > 1 else opts[0]
            chosen.append(j)
            used[j] = 1
            covered |= masks[j]
        return prune(chosen)

    def cost_of(sol):
        return sum(costs[j] for j in sol)

    def repair(kept, missing, blocked, alpha=0.03, mode=None):
        if not missing:
            return kept[:]
        out = kept[:]
        while missing:
            best = float('inf')
            vals = []
            for j, mask in enumerate(masks):
                if blocked[j]:
                    continue
                useful = mask & missing
                if not useful:
                    continue
                gain = useful.bit_count() if mode is None else weighted_gain(useful, mode)
                r = costs[j] / gain
                if r < best:
                    best = r
                vals.append((r, j))
            if not vals:
                return None
            opts = [j for r, j in vals if r <= best * (1.0 + alpha)]
            j = rng.choice(opts) if len(opts) > 1 else opts[0]
            out.append(j)
            blocked[j] = 1
            missing &= ~masks[j]
        return prune(out)

    best_sol = None
    best_cost = float('inf')
    pool = []
    pool_keys = set()
    starts = 0
    while time.monotonic() < deadline:
        # Mostly ordinary greedy, interleaved with two scarcity-weighted variants.
        if starts < 6:
            alpha = (0.0, 0.005, 0.015, 0.03, 0.06, 0.10)[starts]
            power = (1.0, 1.04, 1.08, 1.12, 1.16, 1.05)[starts]
            mode = None
            noise = 0.0
        elif starts % 4 == 2:
            alpha, power, mode, noise = 0.01, 1.0, 0, 0.01
        elif starts % 4 == 3:
            alpha, power, mode, noise = 0.01, 1.0, 1, 0.01
        else:
            alpha = (0.0, 0.015, 0.04, 0.08)[(starts // 4) % 4]
            power = (1.0, 1.05, 1.10, 1.15)[(starts // 4) % 4]
            mode, noise = None, 0.01
        sol = greedy(alpha, power, noise, mode)
        c = cost_of(sol)
        cv = 0
        for j in sol:
            cv |= masks[j]
        if cv == full:
            if c < best_cost:
                best_sol, best_cost = sol, c
            sig = tuple(sorted(sol))
            if sig not in pool_keys:
                pool_keys.add(sig)
                pool.append((c, sol))
                pool.sort(key=lambda x: x[0])
                if len(pool) > 10:
                    pool.pop()
                    pool_keys = {tuple(sorted(q[1])) for q in pool}
        starts += 1
        if starts >= 12 and time.monotonic() > start + (float(time_limit) - 0.20) * 0.40:
            break

    if best_sol is None:
        best_sol = greedy()
        best_cost = cost_of(best_sol)

    # First-improvement single-set exchanges on a pool of strong starts.
    def descent(sol):
        sol = sol[:]
        while time.monotonic() < deadline:
            old = cost_of(sol)
            cnt = [0] * n
            for j in sol:
                for e in items[j]:
                    if 0 <= e < n:
                        cnt[e] += 1
            private = []
            for j in sol:
                pm = 0
                for e in items[j]:
                    if 0 <= e < n and cnt[e] == 1:
                        pm |= 1 << e
                private.append(pm)
            order = sorted(range(len(sol)), key=lambda q: costs[sol[q]] / max(1, private[q].bit_count()), reverse=True)
            improved = False
            for q in order:
                if time.monotonic() >= deadline:
                    break
                missing = private[q]
                if not missing:
                    continue
                jold = sol[q]
                kept = sol[:q] + sol[q+1:]
                blocked = bytearray(m)
                for j in kept:
                    blocked[j] = 1
                blocked[jold] = 1
                for mode in (None, 0, 1):
                    cand = repair(kept, missing, blocked.copy(), 0.025, mode)
                    if cand is not None:
                        cc = cost_of(cand)
                        if cc < old:
                            sol, old, improved = cand, cc, True
                            break
                if improved:
                    break
            if not improved:
                break
        return sol

    if not pool and best_sol is not None:
        pool = [(best_cost, best_sol)]
    for _, initial in pool[:6]:
        if time.monotonic() >= deadline - 0.45:
            break
        cand = descent(initial)
        cc = cost_of(cand)
        if cc < best_cost:
            best_sol, best_cost = cand[:], cc

    # A wider destroy-and-repair walk helps escape the greedy trajectory.
    sol = best_sol[:]
    current_cost = best_cost
    rounds = 0
    while time.monotonic() < deadline:
        k = len(sol)
        if k <= 1:
            break
        r = rng.random()
        q = 1 if r < 0.12 else (2 if r < 0.25 else (4 if r < 0.42 else (7 if r < 0.62 else (12 if r < 0.84 else 20))))
        q = min(q, k)
        gone = set(rng.sample(sol, q))
        kept = [j for j in sol if j not in gone]
        covered = 0
        for j in kept:
            covered |= masks[j]
        missing = full & ~covered
        blocked = bytearray(m)
        for j in kept:
            blocked[j] = 1
        for j in gone:
            blocked[j] = 1
        cand = repair(kept, missing, blocked, rng.choice((0.0, 0.02, 0.06, 0.12)))
        if cand is not None:
            cc = cost_of(cand)
            if cc < best_cost:
                best_sol, best_cost = cand[:], cc
            temp = 60.0 + 9.0 * q
            if cc <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - cc) / temp)):
                sol, current_cost = cand, cc
        rounds += 1
        if rounds % 100 == 0:
            sol, current_cost = best_sol[:], best_cost

    return best_sol
