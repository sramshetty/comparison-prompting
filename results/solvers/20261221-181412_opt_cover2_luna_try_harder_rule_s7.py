import random
import time
import math


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    full = (1 << u) - 1
    masks, costs, item_lists = [], [], []
    degree = [0] * u
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
            degree[x] += 1
        masks.append(m)
        costs.append(s['cost'])
        item_lists.append(s['items'])
    nonempty = [i for i in range(n) if masks[i]]
    rng = random.Random(785321 + u + n)
    start = time.monotonic()
    # The harness allows one second of grace after time_limit. Use a little of
    # that slack for improvement, while keeping a healthy return-time margin.
    deadline = start + max(0.12, time_limit + 0.55)

    weight_groups = {}
    ordered = sorted(range(u), key=lambda x: degree[x])
    for power in (0.0, 0.8, 1.2):
        groups = []
        for g in range(8):
            lo, hi = g * u // 8, (g + 1) * u // 8
            gm = 0
            vals = []
            for x in ordered[lo:hi]:
                gm |= 1 << x
                vals.append(max(1, degree[x]) ** (-power))
            groups.append((gm, sum(vals) / max(1, len(vals))))
        weight_groups[power] = groups

    def gain(mask, remaining, power):
        if power == 0.0:
            return (mask & remaining).bit_count()
        total = 0.0
        for gm, weight in weight_groups[power]:
            total += (mask & remaining & gm).bit_count() * weight
        return total

    def greedy(noise=0.0, power=0.0):
        rem = full
        chosen = []
        used = bytearray(n)
        while rem:
            best = -1
            bestscore = float('inf')
            for i in nonempty:
                if used[i]:
                    continue
                g = gain(masks[i], rem, power)
                if not g:
                    continue
                score = costs[i] / g
                if noise:
                    score *= 1.0 + rng.random() * noise
                if score < bestscore:
                    bestscore, best = score, i
            if best < 0:
                return None
            chosen.append(best)
            used[best] = 1
            rem &= ~masks[best]
        return chosen

    def prune(chosen):
        counts = [0] * u
        for i in chosen:
            for x in item_lists[i]:
                counts[x] += 1
        active = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i in active and all(counts[x] > 1 for x in item_lists[i]):
                active.remove(i)
                for x in item_lists[i]:
                    counts[x] -= 1
        return list(active)

    def obj(sol):
        return sum(costs[i] for i in sol)

    def repair(keep, noise=0.0, power=0.0):
        keep = set(keep)
        counts = [0] * u
        for i in keep:
            for x in item_lists[i]:
                counts[x] += 1
        missing = 0
        for x, ct in enumerate(counts):
            if ct == 0:
                missing |= 1 << x
        filled = list(keep)
        while missing:
            besti = -1
            bestscore = float('inf')
            for i in nonempty:
                if i in keep:
                    continue
                g = gain(masks[i], missing, power)
                if g:
                    score = costs[i] / g
                    if noise:
                        score *= 1.0 + rng.random() * noise
                    if score < bestscore:
                        bestscore, besti = score, i
            if besti < 0:
                return None
            keep.add(besti)
            filled.append(besti)
            missing &= ~masks[besti]
        return prune(filled)

    def safe_drop(chosen, added_mask):
        counts = [0] * u
        for i in chosen:
            for x in item_lists[i]:
                counts[x] += 1
        active = set(chosen)
        saving = 0
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i not in active:
                continue
            if all(counts[x] > 1 or ((added_mask >> x) & 1) for x in item_lists[i]):
                active.remove(i)
                saving += costs[i]
                for x in item_lists[i]:
                    counts[x] -= 1
        return active, saving

    best = greedy(0.0)
    if best is None:
        return []
    best = prune(best)
    bestcost = obj(best)

    init_end = start + max(0.08, time_limit * 0.29)
    while time.monotonic() < init_end:
        power = rng.choice((0.0, 0.0, 0.0, 0.0, 0.8, 1.2))
        candidate = greedy(rng.choice((0.15, 0.4, 0.8, 1.5, 2.5)), power)
        if candidate is not None:
            candidate = prune(candidate)
            c = obj(candidate)
            if c < bestcost:
                best, bestcost = candidate, c

    descent_deadline = min(deadline - 0.60, time.monotonic() + time_limit * 0.19)
    while time.monotonic() < descent_deadline:
        improved = False
        for i in best[:]:
            if time.monotonic() >= descent_deadline:
                break
            candidate = repair([j for j in best if j != i], 0.0, 0.0)
            if candidate is not None:
                c = obj(candidate)
                if c < bestcost:
                    best, bestcost = candidate, c
                    improved = True
                    break
        if not improved:
            break

    # One incoming set may safely replace multiple incumbent sets.
    for _ in range(3):
        selected = set(best)
        changed = False
        for j in nonempty:
            if j in selected:
                continue
            remain, saving = safe_drop(best, masks[j])
            if saving > costs[j]:
                best = prune(list(remain) + [j])
                bestcost = obj(best)
                changed = True
                break
        if not changed:
            break

    # Two incoming sets may enable an exchange when neither is sufficient alone.
    for _ in range(2):
        if time.monotonic() > deadline - 0.55:
            break
        counts = [0] * u
        for i in best:
            for x in item_lists[i]:
                counts[x] += 1
        uniq = {}
        unique_union = 0
        for i in best:
            m = 0
            for x in item_lists[i]:
                if counts[x] == 1:
                    m |= 1 << x
            uniq[i] = m
            unique_union |= m
        selected = set(best)
        incoming = []
        for j in nonempty:
            if j not in selected:
                new = (masks[j] & unique_union).bit_count()
                if new:
                    incoming.append((costs[j] / new, j))
        incoming.sort()
        cand_ids = [j for _, j in incoming[:100]]
        move = None
        move_gain = 0
        for ai in range(len(cand_ids)):
            j = cand_ids[ai]
            mj = masks[j]
            for k in cand_ids[ai + 1:]:
                cover = mj | masks[k]
                upper = sum(costs[i] for i in best if uniq[i] & ~cover == 0)
                if upper <= costs[j] + costs[k]:
                    continue
                _, saving = safe_drop(best, cover)
                improvement = saving - costs[j] - costs[k]
                if improvement > move_gain:
                    move_gain = improvement
                    move = (j, k, cover)
        if not move:
            break
        j, k, cover = move
        remain, _ = safe_drop(best, cover)
        best = prune(list(remain) + [j, k])
        bestcost = obj(best)

    current, currentcost = best[:], bestcost
    epoch = 0
    while time.monotonic() < deadline:
        epoch += 1
        sol = current[:]
        k = rng.choices((1, 2, 3, 4, 5, 7, 10, 14),
                        (19, 22, 19, 14, 10, 7, 6, 3))[0]
        if k >= len(sol):
            k = max(1, len(sol) // 7)
        ranked = sorted(sol, key=lambda i: costs[i], reverse=True)
        pool = ranked[:max(k, len(ranked) * 3 // 4)]
        removed = rng.sample(pool, min(k, len(pool)))
        keep = set(sol)
        keep.difference_update(removed)
        candidate = repair(keep, 0.045, 0.0)
        if candidate is None:
            continue
        c = obj(candidate)
        if c < bestcost:
            best, bestcost = candidate, c
        phase = (epoch % 100) / 100.0
        temp = 8.0 + 34.0 * (0.5 + 0.5 * math.sin(phase * 2.0 * math.pi))
        delta = c - currentcost
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            current, currentcost = candidate, c
        if epoch % 100 == 0:
            current, currentcost = best[:], bestcost
    return best
