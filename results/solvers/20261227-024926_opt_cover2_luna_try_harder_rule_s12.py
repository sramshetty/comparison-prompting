import heapq
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    by_item = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        for v in s['items']:
            mask |= 1 << v
            by_item[v].append(i)
        masks.append(mask)

    deadline = time.monotonic() + max(0.01, min(float(time_limit), 4.5) - 0.25)
    rng = random.Random(999)

    def greedy(covered, forbidden, exponent=1.0, noise=0.0, candidates=None):
        """Lazy greedy: an old gain gives a valid lower bound on its ratio."""
        uncovered = full ^ covered
        chosen = []
        if not uncovered:
            return chosen, covered
        factors = ([rng.uniform(1.0-noise, 1.0+noise) for _ in range(m)]
                   if noise else None)
        ids = range(m) if candidates is None else candidates
        heap = []
        for i in ids:
            if not forbidden[i]:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    fac = factors[i] if factors is not None else 1.0
                    heap.append((costs[i] / (gain ** exponent) * fac, i))
        heapq.heapify(heap)
        while uncovered:
            while heap:
                _, i = heapq.heappop(heap)
                if forbidden[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                fac = factors[i] if factors is not None else 1.0
                actual = costs[i] / (gain ** exponent) * fac
                while heap and forbidden[heap[0][1]]:
                    heapq.heappop(heap)
                if heap and actual > heap[0][0]:
                    heapq.heappush(heap, (actual, i))
                    continue
                chosen.append(i)
                forbidden[i] = True
                covered |= masks[i]
                uncovered = full ^ covered
                break
            else:
                return None, covered
        return chosen, covered

    def cost_of(ch):
        return sum(costs[i] for i in ch)

    def prune(ch):
        ch = list(dict.fromkeys(ch))
        counts = [0] * n
        for i in ch:
            x = masks[i]
            while x:
                bit = x & -x
                counts[bit.bit_length()-1] += 1
                x -= bit
        for i in sorted(ch, key=lambda j: costs[j], reverse=True):
            x = masks[i]
            while x:
                bit = x & -x
                if counts[bit.bit_length()-1] <= 1:
                    break
                x -= bit
            else:
                x = masks[i]
                while x:
                    bit = x & -x
                    counts[bit.bit_length()-1] -= 1
                    x -= bit
                ch.remove(i)
        cv = 0
        for idx in ch:
            cv |= masks[idx]
        if cv != full:
            raise RuntimeError('prune produced invalid cover')
        return ch

    def improve(ch, endtime):
        """Try one-set deletions/replacements and add-one-set exchanges."""
        changed = True
        while changed and time.monotonic() < endtime:
            changed = False
            counts = [0] * n
            for i in ch:
                x = masks[i]
                while x:
                    bit = x & -x
                    counts[bit.bit_length()-1] += 1
                    x -= bit
            unique = 0
            for v, count in enumerate(counts):
                if count == 1:
                    unique |= 1 << v
            for drop in sorted(ch, key=lambda i: costs[i], reverse=True):
                holes = masks[drop] & unique
                if not holes:
                    ch = [i for i in ch if i != drop]
                    changed = True
                    break
                forbidden = [False] * m
                for i in ch:
                    forbidden[i] = True
                candidates = set()
                x = holes
                while x:
                    bit = x & -x
                    candidates.update(by_item[bit.bit_length()-1])
                    x -= bit
                add, _ = greedy(full ^ holes, forbidden, 1.2, 0.0, candidates)
                if add is not None and sum(costs[i] for i in add) < costs[drop]:
                    ch = prune([i for i in ch if i != drop] + add)
                    changed = True
                    break
                if time.monotonic() >= endtime:
                    break
            if changed or time.monotonic() >= endtime:
                continue

            # A single new set may cover the unique portions of multiple sets.
            unique_parts = [(i, masks[i] & unique) for i in ch]
            selected = set(ch)
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                removed = [i for i, u in unique_parts if u and (u & mask) == u]
                if removed and sum(costs[i] for i in removed) > costs[j]:
                    rem = set(removed)
                    raw = [i for i in ch if i not in rem] + [j]
                    cover = 0
                    for idx in raw:
                        cover |= masks[idx]
                    if cover == full:
                        proposal = prune(raw)
                        if cost_of(proposal) < cost_of(ch):
                            ch = proposal
                            changed = True
                            break
                if time.monotonic() >= endtime:
                    break
        return ch

    best = None
    best_cost = float('inf')
    # Multistart randomized greedy.
    for start in range(22):
        if time.monotonic() >= deadline:
            break
        if start == 0:
            exponent, noise = 1.0, 0.0
        elif start == 1:
            exponent, noise = 1.2, 0.0
        else:
            exponent = (1.2, 1.1, 1.3, 1.0)[(start-2) % 4]
            noise = (0.035, 0.07, 0.12, 0.18)[(start//4) % 4]
        ch, _ = greedy(0, [False] * m, exponent, noise)
        if ch is not None:
            ch = prune(ch)
            c = cost_of(ch)
            if c < best_cost:
                best, best_cost = ch, c
    if best is None:
        return list(range(m))

    best = improve(best, min(deadline, time.monotonic() + 0.35))
    best_cost = cost_of(best)
    current = best[:]
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 5 == 0:
            k = rng.randint(max(3, len(current)//7), max(4, len(current)//2))
        else:
            k = rng.randint(3, max(4, len(current)//15))
        if k >= len(current):
            k = max(1, len(current)-1)
        ordered = sorted(current, key=lambda i: costs[i], reverse=True)
        pool = ordered[:max(k, len(ordered)//2)] if rng.random() < 0.65 else current
        rem = set(rng.sample(pool, min(k, len(pool))))
        remaining = [i for i in current if i not in rem]
        covered = 0
        forbidden = [False] * m
        for i in remaining:
            covered |= masks[i]
            forbidden[i] = True
        exponent = rng.choice((1.0, 1.0, 1.1, 1.2, 1.3))
        noise = rng.choice((0.0, 0.04, 0.09))
        add, _ = greedy(covered, forbidden, exponent, noise)
        if add is None:
            continue
        trial = prune(remaining + add)
        tc = cost_of(trial)
        if tc < current_cost:
            current, current_cost = trial, tc
            current = improve(current, min(deadline, time.monotonic() + 0.12))
            current_cost = cost_of(current)
            if current_cost < best_cost:
                best, best_cost = current[:], current_cost
        elif rng.random() < 0.035 and tc <= current_cost * 1.025:
            current, current_cost = trial, tc

    return best
