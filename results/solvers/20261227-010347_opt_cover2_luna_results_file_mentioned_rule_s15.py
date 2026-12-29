import random
import time
import math


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    full = (1 << u) - 1
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    by_item = [[] for _ in range(u)]
    for i, it in enumerate(items):
        m = 0
        for x in it:
            if 0 <= x < u:
                m |= 1 << x
                by_item[x].append(i)
        masks.append(m)

    order = sorted(range(n), key=lambda i: costs[i])
    deadline = time.monotonic() + max(0.05, time_limit - 0.20)
    local_end = deadline - 0.70
    rng = random.Random(847291 + u * 31 + n)

    def greedy(mode, noise):
        denom = [c ** mode for c in costs]
        chosen = []
        unc = full
        while unc:
            best = -1.0
            pool = []
            for i in range(n):
                gain = (masks[i] & unc).bit_count()
                if not gain: continue
                score = gain / denom[i]
                if noise: score *= 1.0 + rng.uniform(-noise, noise)
                if score > best:
                    best = score
                    pool = [i]
                elif score >= best * 0.997:
                    pool.append(i)
            if not pool: return None
            i = pool[rng.randrange(len(pool))]
            chosen.append(i)
            unc &= ~masks[i]
        return chosen

    def cover_target(target, blocked, limit):
        rem = target
        used = set(blocked)
        additions = []
        total = 0
        while rem and total < limit:
            bi = -1
            bs = 0.0
            if rem.bit_count() <= 24:
                candidates = set()
                bits = rem
                while bits:
                    bit = bits & -bits
                    x = bit.bit_length() - 1
                    candidates.update(by_item[x])
                    bits ^= bit
                scan = sorted(candidates)
            else:
                scan = range(n)
            for j in scan:
                if j in used or costs[j] >= limit - total: continue
                gain = (masks[j] & rem).bit_count()
                if gain:
                    score = gain / costs[j]
                    if score > bs: bs, bi = score, j
            if bi < 0: return None
            additions.append(bi)
            used.add(bi)
            total += costs[bi]
            rem &= ~masks[bi]
        if rem or total >= limit: return None
        return total, additions

    def prune_and_exchange(chosen, do_pairs=True):
        chosen = list(dict.fromkeys(chosen))
        changed = True
        while changed:
            changed = False
            counts = [0] * u
            for i in chosen:
                for x in items[i]: counts[x] += 1
            for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
                if all(counts[x] > 1 for x in items[i]):
                    chosen.remove(i)
                    for x in items[i]: counts[x] -= 1
                    changed = True

        while time.monotonic() < local_end - 0.06:
            selected = set(chosen)
            counts = [0] * u
            for i in chosen:
                for x in items[i]: counts[x] += 1
            privates = {}
            once = twice = thrice = 0
            for x, c in enumerate(counts):
                if c == 1: once |= 1 << x
                elif c == 2: twice |= 1 << x
                elif c == 3: thrice |= 1 << x
            for i in chosen:
                pm = 0
                for x in items[i]:
                    if counts[x] == 1: pm |= 1 << x
                privates[i] = pm

            best_move = None
            for old in chosen:
                pm = privates[old]
                if not pm:
                    best_move = (costs[old], (old,), ())
                    break
                oldcost = costs[old]
                for j in order:
                    if costs[j] >= oldcost: break
                    if j not in selected and masks[j] & pm == pm:
                        saving = oldcost - costs[j]
                        if best_move is None or saving > best_move[0]:
                            best_move = (saving, (old,), (j,))
                        break
            if best_move is not None:
                _, olds, news = best_move
                for old in olds: chosen.remove(old)
                chosen.extend(news)
                continue
            if not do_pairs or time.monotonic() >= local_end - 0.10: break

            repair_move = None
            for old in chosen:
                if time.monotonic() >= local_end - 0.12: break
                target = privates[old]
                if target:
                    result = cover_target(target, selected, costs[old])
                    if result:
                        total, additions = result
                        saving = costs[old] - total
                        if repair_move is None or saving > repair_move[0]:
                            repair_move = (saving, (old,), additions)
            if repair_move:
                _, olds, news = repair_move
                for old in olds: chosen.remove(old)
                chosen.extend(news)
                continue

            ordered_chosen = sorted(chosen, key=lambda i: costs[i], reverse=True)
            top = ordered_chosen[:min(14, len(ordered_chosen))]
            groups = [(top[a], top[b]) for a in range(len(top)) for b in range(a + 1, len(top))]
            for _ in range(45):
                if len(chosen) >= 2: groups.append(tuple(rng.sample(chosen, 2)))
            for _ in range(12):
                if len(chosen) >= 3: groups.append(tuple(rng.sample(chosen, 3)))
            group_move = None
            for group in groups:
                if time.monotonic() >= local_end - 0.12: break
                if len(group) == 2:
                    a, b = group
                    target = privates[a] | privates[b] | ((masks[a] & masks[b]) & twice)
                else:
                    a, b, c = group
                    ma, mb, mc = masks[a], masks[b], masks[c]
                    one_group = ((ma & ~mb & ~mc) | (mb & ~ma & ~mc) | (mc & ~ma & ~mb)) & once
                    two_group = ((ma & mb & ~mc) | (ma & mc & ~mb) | (mb & mc & ~ma)) & twice
                    target = one_group | two_group | (ma & mb & mc & thrice)
                if not target: continue
                budget = sum(costs[x] for x in group)
                result = cover_target(target, selected, budget)
                if result:
                    total, additions = result
                    saving = budget - total
                    if group_move is None or saving > group_move[0]:
                        group_move = (saving, group, additions)
            if group_move is None: break
            _, olds, news = group_move
            for old in olds: chosen.remove(old)
            chosen.extend(news)
        return chosen

    best = None
    best_cost = float('inf')
    trial = 0
    while trial == 0 or time.monotonic() < local_end - 0.35:
        if trial == 0:
            mode, noise = 1.0, 0.0
        else:
            mode = rng.choice((0.90, 0.96, 1.0, 1.04, 1.10))
            noise = rng.choice((0.0, 0.025, 0.06, 0.11))
        raw = greedy(mode, noise)
        if raw is not None:
            raw_cost = sum(costs[i] for i in raw)
            if raw_cost < best_cost * 1.04 or best is None:
                improved = prune_and_exchange(raw, do_pairs=(trial < 8 or raw_cost < best_cost * 1.01))
                c = sum(costs[i] for i in improved)
                if c < best_cost: best, best_cost = improved, c
        trial += 1

    if best is None: return list(range(n))
    current = best[:]
    current_cost = best_cost
    it = 0
    while time.monotonic() < deadline - 0.04:
        if current_cost > best_cost + 35 or it % 45 == 0:
            current = best[:]
            current_cost = best_cost
        k = min(rng.choice((3, 4, 5, 6, 8, 10, 12, 15)), len(current) - 1)
        if k < 1: break
        removed = set(rng.sample(current, k))
        remaining = [i for i in current if i not in removed]
        covered = 0
        for i in remaining: covered |= masks[i]
        rem = full & ~covered
        added = []
        used = set(remaining)
        newcost = sum(costs[i] for i in remaining)
        while rem:
            bi = -1
            bs = 0.0
            for j in range(n):
                if j in used: continue
                gain = (masks[j] & rem).bit_count()
                if gain:
                    score = gain / costs[j]
                    score *= 1.0 + rng.uniform(-0.10, 0.10)
                    if score > bs: bs, bi = score, j
            if bi < 0: break
            added.append(bi)
            used.add(bi)
            newcost += costs[bi]
            rem &= ~masks[bi]
        if not rem:
            candidate = remaining + added
            # Remove any sets made redundant by subsequent refill selections.
            counts = [0] * u
            for i in candidate:
                for x in items[i]: counts[x] += 1
            for i in sorted(candidate, key=lambda j: costs[j], reverse=True):
                if all(counts[x] > 1 for x in items[i]):
                    candidate.remove(i)
                    newcost -= costs[i]
                    for x in items[i]: counts[x] -= 1
            if newcost < best_cost: best, best_cost = candidate, newcost
            delta = newcost - current_cost
            temp = max(1.5, 8.0 * (1.0 - (it % 150) / 180.0))
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                current, current_cost = candidate, newcost
        it += 1
    return best
