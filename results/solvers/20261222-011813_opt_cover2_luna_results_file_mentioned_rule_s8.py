import random
import time


def solve(instance, time_limit):
    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit) * 0.92, 3.65))
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    costs = [s['cost'] for s in sets]
    masks = []
    by_item = [[] for _ in range(u)]
    for i, s in enumerate(sets):
        m = 0
        for x in s['items']:
            if 0 <= x < u:
                m |= 1 << x
        masks.append(m)
        mm = m
        while mm:
            bit = mm & -mm
            by_item[bit.bit_length() - 1].append(i)
            mm ^= bit
    full = (1 << u) - 1
    freq = [len(v) for v in by_item]
    avgfreq = sum(freq) / u
    use_rare = avgfreq >= 50
    q1 = sorted(freq)[max(0, u // 4 - 1)]
    q2 = sorted(freq)[max(0, u // 2 - 1)]
    rare1 = rare2 = 0
    for x, f in enumerate(freq):
        if f <= q1: rare1 |= 1 << x
        elif f <= q2: rare2 |= 1 << x
    rng = random.Random(827361)
    local_rng = random.Random(912341)

    def greedy(noise=True, weighted=False):
        rem = full
        selected = []
        flag = bytearray(n)
        while rem:
            best = -1
            bestval = float('inf')
            for i, m in enumerate(masks):
                if flag[i]:
                    continue
                gain = (m & rem).bit_count()
                if weighted:
                    gain += (m & rem & rare2).bit_count() + 2 * (m & rem & rare1).bit_count()
                if not gain:
                    continue
                val = costs[i] / gain
                if noise:
                    val *= 0.94 + 0.12 * rng.random()
                if val < bestval:
                    bestval = val
                    best = i
            if best < 0:
                return None
            selected.append(best)
            flag[best] = 1
            rem &= ~masks[best]
        return selected

    best_sol = None
    best_cost = 10**30
    attempt = 0
    while time.monotonic() < deadline - 0.65 and attempt < 30:
        sol = greedy(noise=(attempt != 0), weighted=(use_rare and attempt % 4 == 1))
        attempt += 1
        if sol is None:
            continue
        c = sum(costs[i] for i in sol)
        if c < best_cost:
            best_cost, best_sol = c, sol
    if best_sol is None:
        return list(range(n))

    def coverage_info(sol):
        counts = [0] * u
        for i in sol:
            mm = masks[i]
            while mm:
                bit = mm & -mm
                counts[bit.bit_length() - 1] += 1
                mm ^= bit
        once = twice = 0
        for x, c in enumerate(counts):
            if c == 1:
                once |= 1 << x
            elif c == 2:
                twice |= 1 << x
        return counts, once, twice

    def strip_redundant(sol):
        counts, _, _ = coverage_info(sol)
        keep = set(sol)
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            mm = masks[i]
            redundant = True
            while mm:
                bit = mm & -mm
                if counts[bit.bit_length() - 1] <= 1:
                    redundant = False
                    break
                mm ^= bit
            if redundant:
                keep.remove(i)
                mm = masks[i]
                while mm:
                    bit = mm & -mm
                    counts[bit.bit_length() - 1] -= 1
                    mm ^= bit
        return list(keep)

    def repair(target, banned, exact=False):
        if not target:
            return [], 0
        cand = []
        seen = set()
        mm = target
        while mm:
            bit = mm & -mm
            for j in by_item[bit.bit_length() - 1]:
                if j not in banned and j not in seen:
                    seen.add(j)
                    cand.append(j)
            mm ^= bit
        added = []
        addset = set()
        addcost = 0
        rem = target
        while rem:
            best = -1
            bestval = float('inf')
            for j in cand:
                if j in addset:
                    continue
                gain = (masks[j] & rem).bit_count()
                if gain:
                    val = costs[j] / gain
                    if val < bestval:
                        bestval = val
                        best = j
            if best < 0:
                return None
            added.append(best)
            addset.add(best)
            addcost += costs[best]
            rem &= ~masks[best]

        # For the small private-item gaps created by removing one set, check
        # whether one or two alternative sets give a cheaper exact repair.
        if (exact and target.bit_count() <= 12 and len(cand) <= 250) or (target.bit_count() <= 6 and len(cand) <= 70):
            best_adds, best_cost = added, addcost
            # Deduplicate equal target intersections, retaining only the
            # cheapest representative of each pattern.
            patterns = {}
            for j in cand:
                part = masks[j] & target
                if part:
                    old = patterns.get(part)
                    if old is None or costs[j] < costs[old]:
                        patterns[part] = j
            pats = [(part, j, costs[j]) for part, j in patterns.items()]
            pats.sort(key=lambda z: z[2])
            for part, j, cj in pats:
                if part == target and cj < best_cost:
                    best_adds, best_cost = [j], cj
                if cj >= best_cost:
                    continue
                for part2, j2, c2 in pats:
                    if cj + c2 >= best_cost:
                        break
                    if j != j2 and (part | part2) == target:
                        best_adds, best_cost = [j, j2], cj + c2
                        break
            return best_adds, best_cost
        return added, addcost

    best_sol = strip_redundant(best_sol)
    rounds = 0
    while time.monotonic() < deadline - 0.03 and rounds < 20:
        rounds += 1
        chosen = set(best_sol)
        _, once, twice = coverage_info(best_sol)
        best_move = None
        best_saving = 0
        stop = False
        for i in best_sol:
            if time.monotonic() >= deadline - 0.03:
                stop = True
                break
            target = masks[i] & once
            if not target:
                if costs[i] > best_saving:
                    best_saving = costs[i]
                    best_move = ((i,), [])
                continue
            result = repair(target, {i}, exact=True)
            if result is not None:
                adds, addcost = result
                saving = costs[i] - addcost
                if saving > best_saving:
                    best_saving = saving
                    best_move = ((i,), adds)
        if not stop and time.monotonic() < deadline - 0.08:
            ordered = list(best_sol)
            (local_rng if use_rare else rng).shuffle(ordered)
            pairs_done = 0
            pair_limit = 5000
            for a, i in enumerate(ordered):
                for j in ordered[a + 1:]:
                    if pairs_done >= pair_limit or time.monotonic() >= deadline - 0.03:
                        stop = True
                        break
                    pairs_done += 1
                    removed_cost = costs[i] + costs[j]
                    if removed_cost <= best_saving:
                        continue
                    target = ((masks[i] | masks[j]) & once) | (masks[i] & masks[j] & twice)
                    if not target:
                        best_saving = removed_cost
                        best_move = ((i, j), [])
                        continue
                    result = repair(target, {i, j})
                    if result is not None:
                        adds, addcost = result
                        saving = removed_cost - addcost
                        if saving > best_saving:
                            best_saving = saving
                            best_move = ((i, j), adds)
                if stop:
                    break
        if best_move is None:
            break
        removed, adds = best_move
        best_sol = strip_redundant(list(chosen.difference(removed).union(adds)))
    return list(dict.fromkeys(best_sol))
