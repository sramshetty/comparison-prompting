import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    costs = [s['cost'] for s in raw]
    elems = [s['items'] for s in raw]
    masks = []
    for es in elems:
        mask = 0
        for e in es:
            mask |= 1 << e
        masks.append(mask)
    allmask = (1 << n) - 1
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)
    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit) * 0.90, float(time_limit) - 0.35))

    def greedy(noise):
        unc = allmask
        chosen = []
        in_sol = bytearray(m)
        mult = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(m)] if noise else None
        while unc:
            bi = -1
            br = float('inf')
            for j, mask in enumerate(masks):
                if in_sol[j]:
                    continue
                gain = (mask & unc).bit_count()
                if gain:
                    ratio = costs[j] * (mult[j] if mult else 1.0) / gain
                    if ratio < br:
                        br, bi = ratio, j
            if bi < 0:
                return None
            chosen.append(bi)
            in_sol[bi] = 1
            unc &= ~masks[bi]
        return chosen

    def prune(chosen):
        chosen = list(chosen)
        counts = [0] * n
        for j in chosen:
            for e in elems[j]:
                counts[e] += 1
        order = chosen[:]
        rng.shuffle(order)
        keep = set(chosen)
        for j in order:
            if all(counts[e] > 1 for e in elems[j]):
                keep.remove(j)
                for e in elems[j]:
                    counts[e] -= 1
        return keep

    def local_improve(chosen):
        selected = set(chosen)
        for _ in range(10):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for j in selected:
                for e in elems[j]:
                    counts[e] += 1
            exclusive = {}
            for j in selected:
                u = 0
                for e in elems[j]:
                    if counts[e] == 1:
                        u |= 1 << e
                exclusive[j] = u
            best_save = 0
            best_add = -1
            best_drop = None
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                drop = []
                dropped = bytearray(n)
                saving = -costs[j]
                for i, u in exclusive.items():
                    if u & ~mask:
                        continue
                    safe = True
                    for e in elems[i]:
                        if counts[e] - dropped[e] - 1 + ((mask >> e) & 1) <= 0:
                            safe = False
                            break
                    if safe:
                        drop.append(i)
                        saving += costs[i]
                        for e in elems[i]:
                            dropped[e] += 1
                if saving > best_save:
                    best_save, best_add, best_drop = saving, j, drop
            if best_add < 0:
                break
            selected.difference_update(best_drop)
            selected.add(best_add)
            selected = prune(selected)
        for _ in range(5):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for j in selected:
                for e in elems[j]:
                    counts[e] += 1
            best_save = 0
            best_remove = None
            best_add = None
            order = list(selected)
            rng.shuffle(order)
            for rem in order:
                target = 0
                for e in elems[rem]:
                    if counts[e] == 1:
                        target |= 1 << e
                if not target:
                    best_remove, best_add, best_save = rem, [], costs[rem]
                    break
                todo = target
                adds = []
                addcost = 0
                used = bytearray(m)
                while todo:
                    bi = -1
                    br = float('inf')
                    for j, mask in enumerate(masks):
                        if j == rem or j in selected or used[j]:
                            continue
                        gain = (mask & todo).bit_count()
                        if gain:
                            ratio = costs[j] / gain
                            if ratio < br:
                                br, bi = ratio, j
                    if bi < 0 or addcost + costs[bi] >= costs[rem]:
                        adds = None
                        break
                    used[bi] = 1
                    adds.append(bi)
                    addcost += costs[bi]
                    todo &= ~masks[bi]
                if adds is not None:
                    save = costs[rem] - addcost
                    if save > best_save:
                        best_save, best_remove, best_add = save, rem, adds
            if best_remove is None or best_save <= 0:
                break
            selected.remove(best_remove)
            selected.update(best_add)
            selected = prune(selected)
        return selected

    best = None
    bestcost = float('inf')
    run = 0
    while time.monotonic() < deadline:
        noise = (0.04, 0.10, 0.18)[run % 3]
        candidate = greedy(noise)
        run += 1
        if candidate is None:
            break
        candidate = prune(candidate)
        cc = sum(costs[j] for j in candidate)
        if cc < bestcost:
            improved = local_improve(candidate)
            ic = sum(costs[j] for j in improved)
            if ic < cc:
                candidate, cc = list(improved), ic
            if cc < bestcost:
                best, bestcost = candidate, cc
    return sorted(best if best is not None else [])
