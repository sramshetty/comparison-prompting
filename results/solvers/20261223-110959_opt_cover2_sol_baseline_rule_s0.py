import heapq
import random
import time


def solve(instance, time_limit):
    clock = time.perf_counter
    started = clock()
    deadline = started + max(0, time_limit - 0.045)
    search_end = deadline - min(.31, .10 * time_limit)
    rng = random.Random(4331)
    randrange = rng.randrange
    random_number = rng.random
    n = instance['universe']
    sets = instance['sets']
    costs = [s['cost'] for s in sets]
    masks = [0] * len(sets)
    rows = [[] for _ in range(n)]
    free = []
    free_cover = 0
    bits = [1 << e for e in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        for e in s['items']:
            mask |= bits[e]
        masks[i] = mask
        if costs[i] <= 0:
            free.append(i)
            free_cover |= mask
    full = ((1 << n) - 1) ^ free_cover
    if not full:
        return free

    # Ignore the items already covered for free, and merge identical columns.
    cheapest_column = {}
    for i, mask in enumerate(masks):
        mask &= full
        masks[i] = mask
        if costs[i] <= 0 or not mask:
            continue
        j = cheapest_column.get(mask)
        if j is None or costs[i] < costs[j]:
            cheapest_column[mask] = i
    cols = sorted(cheapest_column.values())
    for i in cols:
        u = masks[i]
        while u:
            b = u & -u
            rows[b.bit_length() - 1].append(i)
            u ^= b
    if any((full & bits[e]) and not row for e, row in enumerate(rows)):
        return list(range(len(sets)))

    # A lazy greedy cover gives us a usable incumbent before any local search.
    inv = [1.0 / max(1, c) for c in costs]
    pop, push = heapq.heappop, heapq.heappush
    heap = [(-masks[i].bit_count() * inv[i], i) for i in cols]
    heapq.heapify(heap)
    uncovered = full
    initial = []
    while uncovered and heap:
        old, i = pop(heap)
        mask = masks[i]
        priority = -(mask & uncovered).bit_count() * inv[i]
        if old == priority:
            initial.append(i)
            uncovered &= ~mask
        elif priority:
            push(heap, (priority, i))

    # Parallel binary counters (one bit per item), used to find exactly-once
    # coverage. Extra planes are only touched for counts of sixteen or more.
    a = b = c = d = 0
    high = []
    unique, uncovered = 0, full
    current, value = [], 0

    def add(i):
        nonlocal a, b, c, d, unique, uncovered, value
        current.append(i)
        value += costs[i]
        mask = masks[i]
        uncovered &= ~mask
        x = mask & a
        a ^= mask
        y = x & b
        b ^= x
        x = y & c
        c ^= y
        y = x & d
        d ^= x
        k = 0
        while y:
            if k == len(high):
                high.append(y)
                break
            x = high[k] & y
            high[k] ^= y
            y = x
            k += 1
        not_one = b | c | d
        for plane in high:
            not_one |= plane
        unique = a & ~not_one

    def drop(p):
        nonlocal a, b, c, d, unique, uncovered, value
        i = current[p]
        current[p] = current[-1]
        current.pop()
        value -= costs[i]
        mask = masks[i]
        uncovered |= unique & mask
        a ^= mask
        x = mask & a
        b ^= x
        y = x & b
        c ^= y
        x = y & c
        d ^= x
        y = x & d
        k = 0
        while y:
            high[k] ^= y
            y &= high[k]
            k += 1
        not_one = b | c | d
        for plane in high:
            not_one |= plane
        unique = a & ~not_one
        return i

    def restart(base, kick=0):
        nonlocal a, b, c, d, unique, uncovered, current, value
        a = b = c = d = 0
        high.clear()
        unique, uncovered = 0, full
        current, value = [], 0
        for j in base:
            add(j)
        if kick:
            positions = rng.sample(range(len(current)), min(kick, len(current)))
            for p in sorted(positions, reverse=True):
                forbidden_add[drop(p)] = step + 2

    step = 0
    restart(initial)
    for p in range(len(current) - 1, -1, -1):
        if not (unique & masks[current[p]]):
            drop(p)
    best, bestval = current[:], value
    forbidden_add = [0] * len(sets)
    forbidden_drop = [0] * len(sets)
    quality = [float('inf')] * len(sets)
    next_epoch = 0
    epoch = -1
    config = (
        # gain exponent, loss exponent, unique bonus, budget offset, sample
        (.90, 1.05, .08, 0, 36),
        (.90, .93, .05, -4, 39),
        (.86, 1.02, .04, 1, 43),
        (.94, 1.06, .06, -9, 35),
        (.87, 1.10, .05, -4, 46),
        (.92, 1.00, .04, -2, 36),
    )
    row_data = rows

    # Strategic oscillation: delete low-loss sets near/over the budget, and
    # repair around an uncovered pivot. Keep the best feasible state separately.
    while step % 64 or clock() < search_end:
        step += 1
        if step >= next_epoch:
            epoch += 1
            ap, dp, bonus, offset, sample = config[epoch % len(config)]
            next_epoch = step + (55000 if epoch == 0 else randrange(26000, 45000))
            standard_remove = [x ** dp for x in inv]
            high_remove = [x ** (dp + .18) for x in inv]
            add_scale = [x ** ap for x in inv]
            if epoch and epoch % 3 == 0:
                cutoff = bestval + 55
                active = {i for i in cols if quality[i] <= cutoff}
                active.update(best)
                # Recombine sets from good covers, with a few fresh columns to
                # avoid sealing off promising directions.
                active.update(i for i in cols if random_number() < .06)
                row_data = [tuple((i, masks[i], add_scale[i]) for i in row if i in active) for row in rows]
            else:
                row_data = [tuple((i, masks[i], add_scale[i]) for i in row) for row in rows]
            if epoch:
                restart(best, randrange(3, 12))

        if not uncovered:
            for p in range(len(current) - 1, -1, -1):
                if not unique & masks[current[p]]:
                    drop(p)
            if value < bestval:
                best, bestval = current[:], value
            if value <= bestval + 175:
                for i in current:
                    if value < quality[i]:
                        quality[i] = value

        if current and (value >= bestval + offset or not uncovered or step % 251 == 0):
            for _ in range(1 + (not uncovered)):
                length = len(current)
                if not length:
                    break
                start = randrange(length)
                stop = start + min(sample, length)
                group = current[start:stop]
                if stop > length:
                    group += current[:stop-length]
                remove_scale = high_remove if value > bestval + 50 else standard_remove
                best_p = -1
                loss = float('inf')
                for p, i in enumerate(group, start):
                    if step < forbidden_drop[i]:
                        continue
                    q = ((masks[i] & unique).bit_count() + .2) * remove_scale[i]
                    if q < loss:
                        best_p, loss = p, q
                if best_p >= 0:
                    if best_p >= length:
                        best_p -= length
                    forbidden_add[drop(best_p)] = step + 2

        if uncovered:
            r = randrange(n)
            shifted = uncovered >> r
            pivot = ((shifted & -shifted) << r) if shifted else (uncovered & -uncovered)
            options = row_data[pivot.bit_length() - 1]
            winner = -1
            score = -1.0
            for i, mask, scale in options:
                if step >= forbidden_add[i]:
                    q = ((mask & uncovered).bit_count() + bonus * (mask & unique).bit_count()) * scale
                    if q > score:
                        winner, score = i, q
            if winner < 0:
                winner = min(options, key=lambda x: costs[x[0]])[0]
            add(winner)
            forbidden_drop[winner] = step + 5

    if not uncovered:
        for p in range(len(current) - 1, -1, -1):
            if not (unique & masks[current[p]]):
                drop(p)
        if value < bestval:
            best = current
    if clock() < deadline:
        best = _polish(best, cols, masks, costs, rows, full, deadline, rng)
    return best + free


def _polish(best, columns, masks, costs, rows, full, deadline, rng):
    """Try cheap, bounded exact repairs of one- and two-set deletions."""
    clock = time.perf_counter
    rows = [sorted(row, key=costs.__getitem__) for row in rows]
    cheapest = [costs[row[0]] if row else float('inf') for row in rows]
    floor = min(costs[i] for i in columns)
    nodes = 0

    def repair(todo, budget, depth):
        nonlocal nodes
        nodes -= 1
        if nodes < 0:
            return None
        hard = -1
        t = todo
        while t:
            bit = t & -t
            e = bit.bit_length() - 1
            if cheapest[e] > hard:
                hard, pivot = cheapest[e], e
            t ^= bit
        if hard > budget:
            return None
        answer = None
        seen = set()
        for i in rows[pivot]:
            ci = costs[i]
            if ci > budget or nodes <= 0:
                break
            left = todo & ~masks[i]
            if not left:
                return [i]
            if depth > 1 and ci + floor <= budget and left not in seen:
                seen.add(left)
                sub = repair(left, budget - ci, depth - 1)
                if sub is not None:
                    budget = ci + sum(costs[k] for k in sub) - 1
                    answer = [i] + sub
        return answer

    def prune(solution):
        # Expensive redundant sets are discarded first.
        solution = sorted(solution, key=costs.__getitem__, reverse=True)
        suffix = [0] * (len(solution) + 1)
        for p in range(len(solution) - 1, -1, -1):
            suffix[p] = suffix[p + 1] | masks[solution[p]]
        result = []
        kept = 0
        for p, i in enumerate(solution):
            if (kept | suffix[p + 1]) != full:
                kept |= masks[i]
                result.append(i)
        return result

    random_number = rng.random
    while clock() < deadline:
        once = twice = thrice = 0
        for i in best:
            mask = masks[i]
            thrice |= twice & mask
            twice |= once & mask
            once |= mask
        once ^= twice
        twice ^= thrice
        uniques = [(masks[i] & once, i) for i in best]
        order = sorted(uniques, key=lambda p: (p[0].bit_count() + .4) / costs[p[1]])
        improved = False
        # A single addition can sometimes replace several incumbent sets.
        threshold = min(costs[i] for i in best) if best else 0
        rare = [(u, i) for u, i in order if u.bit_count() <= 4]
        old_cost = sum(costs[i] for i in best)
        for p, i in enumerate(columns):
            if p % 32 == 0 and clock() >= deadline:
                return best
            if costs[i] <= threshold and not (masks[i] & once):
                continue
            complement = ~masks[i]
            if sum(costs[j] for u, j in rare if not (u & complement)) > costs[i]:
                candidate = prune(best + [i])
                if sum(costs[j] for j in candidate) < old_cost:
                    best = candidate
                    improved = True
                    break
        if improved:
            continue

        length = len(order)
        for p in range(length + min(3200, length * 28)):
            if clock() >= deadline:
                return best
            if p < length:
                todo, i = order[p]
                j = -1
                removed_cost = costs[i]
            else:
                todo, i = order[int(length * random_number() ** 2.5)]
                more, j = order[int(length * random_number() ** 2.5)]
                if i == j:
                    continue
                todo |= more | (twice & masks[i] & masks[j])
                removed_cost = costs[i] + costs[j]
            if todo.bit_count() > 15:
                continue
            nodes = 95
            extra = repair(todo, removed_cost - 1, 3 if j == -1 else 4) if todo else []
            if extra is not None:
                best = prune([k for k in best if k != i and k != j] + extra)
                improved = True
                break
        if not improved:
            break
    return best
