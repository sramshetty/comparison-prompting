import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    if not n:
        return []
    masks, costs = [], []
    by_item = [[] for _ in range(n)]
    max_size = 0
    for i, s in enumerate(sets):
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
        max_size = max(max_size, b.bit_count())
        q = b
        while q:
            low = q & -q
            by_item[low.bit_length() - 1].append(i)
            q ^= low
    # Weighted variants prioritize elements with fewer available coverings.
    freq_order = sorted(range(n), key=lambda x: len(by_item[x]))
    rare_mask = normal_mask = common_mask = 0
    for rank, x in enumerate(freq_order):
        bit = 1 << x
        if rank < n // 4:
            rare_mask |= bit
        elif rank >= 3 * n // 4:
            common_mask |= bit
        else:
            normal_mask |= bit
    full = (1 << n) - 1
    deadline = time.monotonic() + max(0.05, min(float(time_limit) + 0.45, 4.50))
    rng = random.Random(193841 + n * 13 + m)
    best, bestcost = None, float('inf')
    trial = 0

    def greedy(mode):
        weighted = mode in (3, 4)
        randomized = mode in (1, 2, 4)
        covered = 0
        chosen = []
        selected = bytearray(m)
        while covered != full:
            left = full ^ covered
            top = float('inf')
            ties = []
            for i, b in enumerate(masks):
                if selected[i]:
                    continue
                fresh = b & left
                if not fresh:
                    continue
                if weighted:
                    gain = (fresh & rare_mask).bit_count() * 5 + (fresh & normal_mask).bit_count() * 4 + (fresh & common_mask).bit_count() * 3
                else:
                    gain = fresh.bit_count()
                ratio = costs[i] / gain
                if randomized:
                    ratio *= rng.uniform(0.90, 1.10)
                if ratio < top:
                    top, ties = ratio, [i]
                elif ratio == top:
                    ties.append(i)
            if not ties:
                return None
            i = ties[0] if len(ties) == 1 else rng.choice(ties)
            selected[i] = 1
            chosen.append(i)
            covered |= masks[i]
        return chosen

    def prune(chosen):
        chosen = list(chosen)
        counts = [0] * n
        for i in chosen:
            q = masks[i]
            while q:
                low = q & -q
                counts[low.bit_length() - 1] += 1
                q ^= low
        chosen.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in chosen:
            q = masks[i]
            removable = True
            while q:
                low = q & -q
                if counts[low.bit_length() - 1] <= 1:
                    removable = False
                    break
                q ^= low
            if removable:
                q = masks[i]
                while q:
                    low = q & -q
                    counts[low.bit_length() - 1] -= 1
                    q ^= low
            else:
                kept.append(i)
        return kept

    def target_candidates(target, blocked):
        seen = bytearray(m)
        out = []
        q = target
        while q:
            low = q & -q
            for j in by_item[low.bit_length() - 1]:
                if not seen[j] and j not in blocked:
                    seen[j] = 1
                    out.append(j)
            q ^= low
        return out

    def covers_target(target, blocked):
        rare = None
        q = target
        while q:
            low = q & -q
            arr = by_item[low.bit_length() - 1]
            if rare is None or len(arr) < len(rare):
                rare = arr
            q ^= low
        if rare is None:
            return []
        return [j for j in rare if j not in blocked and (masks[j] & target) == target]

    def improve(chosen):
        chosen = prune(chosen)
        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            changed = False
            chosen_set = set(chosen)
            for old in sorted(chosen, key=lambda i: costs[i], reverse=True):
                if time.monotonic() >= deadline:
                    break
                if old not in chosen_set:
                    continue
                others = 0
                for j in chosen_set:
                    if j != old:
                        others |= masks[j]
                target = masks[old] & ~others
                if not target:
                    chosen_set.remove(old)
                    changed = True
                    continue
                left, repl, repl_cost = target, [], 0
                while left:
                    bi, br = -1, float('inf')
                    for j in target_candidates(left, chosen_set):
                        r = costs[j] / (masks[j] & left).bit_count()
                        if r < br:
                            br, bi = r, j
                    if bi < 0:
                        break
                    repl.append(bi)
                    repl_cost += costs[bi]
                    left &= ~masks[bi]
                if not left and repl_cost < costs[old]:
                    chosen_set.remove(old)
                    chosen_set.update(repl)
                    changed = True
            chosen = list(chosen_set)
            if not changed:
                break

        for _ in range(8):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for i in chosen:
                q = masks[i]
                while q:
                    low = q & -q
                    counts[low.bit_length() - 1] += 1
                    q ^= low
            unique = 0
            for x, c in enumerate(counts):
                if c == 1:
                    unique |= 1 << x
            private = {i: masks[i] & unique for i in chosen}
            selected = set(chosen)
            best_move, best_saving = None, 0
            for z, mz in enumerate(masks):
                if z in selected:
                    continue
                remove = [i for i in chosen if private[i] and (private[i] & mz) == private[i]]
                if not remove:
                    continue
                saving = sum(costs[i] for i in remove) - costs[z]
                if saving <= best_saving:
                    continue
                remove_set = set(remove)
                remaining_coverage = removed_coverage = 0
                for i in chosen:
                    if i in remove_set:
                        removed_coverage |= masks[i]
                    else:
                        remaining_coverage |= masks[i]
                uncovered = removed_coverage & ~remaining_coverage
                if uncovered & ~mz == 0:
                    best_saving, best_move = saving, (remove, z)
            if best_move is None:
                break
            remove, z = best_move
            rem = set(remove)
            chosen = [i for i in chosen if i not in rem] + [z]
            chosen = prune(chosen)

        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for i in chosen:
                q = masks[i]
                while q:
                    low = q & -q
                    counts[low.bit_length() - 1] += 1
                    q ^= low
            once = twice = 0
            for x, c in enumerate(counts):
                if c == 1:
                    once |= 1 << x
                elif c == 2:
                    twice |= 1 << x
            ranked = []
            for ai, i in enumerate(chosen):
                mi = masks[i]
                for j in chosen[ai + 1:]:
                    target = ((mi | masks[j]) & once) | (mi & masks[j] & twice)
                    size = target.bit_count()
                    if 0 < size <= 42:
                        paircost = costs[i] + costs[j]
                        ranked.append((-(paircost / size), i, j, target, paircost))
            ranked.sort()
            selected = set(chosen)
            best_exchange, best_saving = None, 0
            for _, i, j, target, paircost in ranked[:70]:
                if time.monotonic() >= deadline:
                    break
                left, replacements, replacement_cost = target, [], 0
                blocked = selected.copy()
                while left:
                    bi, br = -1, float('inf')
                    for z in target_candidates(left, blocked):
                        ratio = costs[z] / (masks[z] & left).bit_count()
                        if ratio < br:
                            br, bi = ratio, z
                    if bi < 0:
                        break
                    replacements.append(bi)
                    blocked.add(bi)
                    replacement_cost += costs[bi]
                    left &= ~masks[bi]
                if not left and paircost - replacement_cost > best_saving:
                    best_saving = paircost - replacement_cost
                    best_exchange = (i, j, replacements)
            if best_exchange is None:
                break
            i, j, replacements = best_exchange
            chosen = [x for x in chosen if x != i and x != j] + replacements
            chosen = prune(chosen)

        chosen = prune(chosen)
        for _ in range(6):
            if time.monotonic() >= deadline:
                break
            k = len(chosen)
            if k < 2:
                break
            counts = [0] * n
            for i in chosen:
                q = masks[i]
                while q:
                    low = q & -q
                    counts[low.bit_length() - 1] += 1
                    q ^= low
            once = twice = 0
            for x, c in enumerate(counts):
                if c == 1:
                    once |= 1 << x
                elif c == 2:
                    twice |= 1 << x
            selected = set(chosen)
            best_pair, saving = None, 0
            for ai, i in enumerate(chosen):
                if time.monotonic() >= deadline:
                    break
                mi = masks[i]
                for j in chosen[ai + 1:]:
                    mj = masks[j]
                    target = ((mi | mj) & once) | (mi & mj & twice)
                    paircost = costs[i] + costs[j]
                    if not target:
                        if paircost > saving:
                            saving, best_pair = paircost, (i, j, -1)
                    elif target.bit_count() <= max_size:
                        for z in covers_target(target, selected):
                            if costs[z] < paircost and paircost - costs[z] > saving:
                                saving, best_pair = paircost - costs[z], (i, j, z)
            if best_pair is None:
                break
            i, j, z = best_pair
            chosen = [x for x in chosen if x != i and x != j]
            if z >= 0:
                chosen.append(z)
            chosen = prune(chosen)
        return chosen

    while time.monotonic() < deadline:
        mode = trial % 5
        sol = greedy(mode)
        trial += 1
        if sol is None:
            break
        sol = improve(sol)
        c = sum(costs[i] for i in sol)
        if c < bestcost:
            best, bestcost = sol, c
    return list(best) if best is not None else list(range(m))
