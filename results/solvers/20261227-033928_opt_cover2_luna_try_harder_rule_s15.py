import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n <= 0:
        return []
    costs = [s['cost'] for s in sets]
    items, masks = [], []
    freq = [0] * n
    inv_eff = [0.0] * n
    for s in sets:
        es = list(set(x for x in s['items'] if 0 <= x < n))
        items.append(es)
        mask = 0
        for x in es:
            mask |= 1 << x
            freq[x] += 1
            inv_eff[x] += 1.0 / max(1, s['cost'])
        masks.append(mask)
    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.01, float(time_limit) - 0.07)
    seed = (n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff
    rng = random.Random(seed)

    def make_buckets(raw, k=8):
        order = sorted(range(n), key=lambda x: raw[x])
        bm, weights = [], []
        for b in range(k):
            lo, hi = b * n // k, (b + 1) * n // k
            if lo == hi:
                continue
            mask = 0
            for x in order[lo:hi]:
                mask |= 1 << x
            bm.append(mask)
            weights.append(sum(raw[x] for x in order[lo:hi]) / (hi - lo))
        return bm, weights

    bsets = [None]
    for p in (0.25, 0.65, 1.0, 1.5):
        bsets.append(make_buckets([1.0 / max(1, freq[x]) ** p for x in range(n)]))
    for p in (0.5, 1.0, 1.7):
        bsets.append(make_buckets([1.0 / max(1e-12, inv_eff[x]) ** p for x in range(n)]))

    def gain(mask, un, bw):
        if bw is None:
            return (mask & un).bit_count()
        bm, ws = bw
        return sum(w * (mask & un & b).bit_count() for b, w in zip(bm, ws))

    def clean(sol):
        sol = list(dict.fromkeys(sol))
        cnt = [0] * n
        for i in sol:
            for x in items[i]:
                cnt[x] += 1
        active = set(sol)
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                active.remove(i)
                for x in items[i]:
                    cnt[x] -= 1
        return list(active)

    def greedy(bw=None, noise=0.0, alpha=1.0):
        un, chosen, used = full, [], bytearray(m)
        while un:
            br, bi, near = float('inf'), -1, []
            for i, mask in enumerate(masks):
                if used[i]:
                    continue
                g = gain(mask, un, bw)
                if g <= 0:
                    continue
                r = costs[i] / (g ** alpha)
                if noise:
                    r *= rng.uniform(1.0 - noise, 1.0 + noise)
                if r < br:
                    br, bi = r, i
                if noise:
                    near.append((r, i))
            if bi < 0:
                return None
            if noise:
                choices = [i for r, i in near if r <= br * (1 + noise * 0.55)]
                bi = rng.choice(choices) if choices else bi
            chosen.append(bi)
            used[bi] = 1
            un &= ~masks[bi]
        return clean(chosen)

    def scost(sol):
        return sum(costs[i] for i in sol)

    def repair(sol, removed, bw=None, randomized=False, alpha=1.0):
        gone = set(removed)
        target = sum(costs[i] for i in gone)
        cnt = [0] * n
        for i in sol:
            for x in items[i]:
                cnt[x] += 1
        un = 0
        for i in gone:
            for x in items[i]:
                cnt[x] -= 1
                if cnt[x] == 0:
                    un |= 1 << x
        if not un:
            return None
        blocked = bytearray(m)
        for i in gone:
            blocked[i] = 1
        best_add, result = target, None
        for i, mask in enumerate(masks):
            if not blocked[i] and costs[i] < best_add and (mask & un) == un:
                best_add = costs[i]
                result = clean([j for j in sol if j not in gone] + [i])
        adds, add_cost, holes = [], 0, un
        local_blocked = bytearray(blocked)
        while holes:
            br, bi, near = float('inf'), -1, []
            for i, mask in enumerate(masks):
                if local_blocked[i]:
                    continue
                g = gain(mask, holes, bw)
                if g <= 0:
                    continue
                r = costs[i] / (g ** alpha)
                if randomized:
                    r *= rng.uniform(0.97, 1.03)
                if r < br:
                    br, bi = r, i
                if randomized:
                    near.append((r, i))
            if bi < 0:
                break
            if randomized:
                choices = [i for r, i in near if r <= br * 1.035]
                bi = rng.choice(choices) if choices else bi
            local_blocked[bi] = 1
            adds.append(bi)
            add_cost += costs[bi]
            if add_cost >= best_add:
                break
            holes &= ~masks[bi]
        if not holes and add_cost < best_add:
            result = clean([i for i in sol if i not in gone] + adds)
        return result

    best = greedy()
    if best is None:
        return list(range(m))
    best_cost = scost(best)
    current = best

    init_count = 0
    while time.monotonic() < deadline and init_count < 100:
        bw = bsets[init_count] if init_count < 7 else rng.choice(bsets)
        alpha = rng.choice((0.9, 1.0, 1.08, 1.15, 1.22))
        trial = greedy(bw, rng.choice((0.012, 0.025, 0.045, 0.075, 0.11)), alpha)
        init_count += 1
        if trial is not None:
            c = scost(trial)
            if c < best_cost:
                best, best_cost = trial, c
                current = trial

    while time.monotonic() < deadline:
        changed = False
        order = list(current)
        rng.shuffle(order)
        for i in order:
            if time.monotonic() >= deadline:
                break
            bw = rng.choice((None, bsets[1], bsets[2], bsets[3]))
            trial = repair(current, [i], bw, randomized=(rng.random() < 0.3),
                           alpha=rng.choice((1.0, 1.0, 1.12)))
            if trial is not None:
                c = scost(trial)
                if c < scost(current):
                    current = trial
                    changed = True
                    if c < best_cost:
                        best, best_cost = trial, c
        for attempt in range(55):
            if time.monotonic() >= deadline or len(current) < 2:
                break
            if attempt < 43:
                k = rng.choices((2, 3, 4, 5), weights=(0.48, 0.30, 0.17, 0.05))[0]
            else:
                k = rng.randint(6, min(12, len(current)))
            group = rng.sample(current, min(k, len(current)))
            bw = rng.choice((None, None, bsets[1], bsets[2], bsets[3], bsets[5]))
            alpha = rng.choice((1.0, 1.0, 1.1, 1.2))
            trial = repair(current, group, bw, randomized=(rng.random() < 0.45), alpha=alpha)
            if trial is not None:
                c = scost(trial)
                if c < scost(current):
                    current = trial
                    changed = True
                    if c < best_cost:
                        best, best_cost = trial, c
        if changed:
            current = clean(current)
        else:
            if time.monotonic() < deadline:
                trial = greedy(rng.choice(bsets), rng.choice((0.02, 0.05, 0.09)),
                               rng.choice((1.0, 1.1, 1.2)))
                if trial is not None and scost(trial) < best_cost:
                    best, best_cost = trial, scost(trial)
                    current = trial
                else:
                    current = best
    return best
