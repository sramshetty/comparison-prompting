import heapq
import math
import random
import time


def solve(instance, time_limit):
    started = time.monotonic()
    deadline = started + max(0.15, time_limit - 0.22)
    n = instance['universe']
    raw = instance['sets']
    m0 = len(raw)

    # Compact duplicate sets (retaining the least-cost representative).
    masks, costs, originals, itemlists = [], [], [], []
    bymask = {}
    for oi, s in enumerate(raw):
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                b |= 1 << x
        if not b:
            continue
        old = bymask.get(b)
        if old is not None:
            if s['cost'] < costs[old]:
                costs[old] = s['cost']
                originals[old] = oi
            continue
        idx = len(masks)
        bymask[b] = idx
        masks.append(b)
        costs.append(s['cost'])
        originals.append(oi)
        # Derive a distinct, range-checked list directly from the bit mask.
        xs = []
        bb = b
        while bb:
            bit = bb & -bb
            xs.append(bit.bit_length() - 1)
            bb -= bit
        itemlists.append(xs)
    m = len(masks)
    full = (1 << n) - 1
    rng = random.Random((n * 1000003 + m0 * 9176) & 0xffffffff)

    incidence = [[] for _ in range(n)]
    for i, xs in enumerate(itemlists):
        for x in xs:
            incidence[x].append(i)

    def prune(sol):
        sol = list(dict.fromkeys(sol))
        counts = [0] * n
        for i in sol:
            for x in itemlists[i]:
                counts[x] += 1
        for i in sorted(sol, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in itemlists[i]):
                for x in itemlists[i]:
                    counts[x] -= 1
                sol.remove(i)
        return sol

    def total(sol):
        return sum(costs[i] for i in sol)

    def construct(noise=0.0, rarity=0.0):
        factors = [rng.uniform(1.0-noise, 1.0+noise) if noise else 1.0 for _ in range(m)]
        if rarity:
            weights = [1.0 / (len(incidence[x]) ** rarity) for x in range(n)]
            gains = [sum(weights[x] for x in xs) for xs in itemlists]
        else:
            weights = None
            gains = [len(xs) for xs in itemlists]
        versions = [0] * m
        chosen = [False] * m
        heap = [(costs[i] * factors[i] / gains[i], i, 0) for i in range(m) if gains[i] > 0]
        heapq.heapify(heap)
        uncovered = full
        sol = []
        while uncovered:
            while heap:
                key, i, ver = heapq.heappop(heap)
                if not chosen[i] and ver == versions[i] and gains[i] > 0:
                    break
            else:
                return None
            chosen[i] = True
            sol.append(i)
            new = masks[i] & uncovered
            uncovered &= ~new
            touched = []
            marks = set()
            while new:
                bit = new & -new
                x = bit.bit_length() - 1
                new -= bit
                w = weights[x] if weights is not None else 1.0
                for j in incidence[x]:
                    if not chosen[j] and gains[j] > 0:
                        gains[j] -= w
                        if j not in marks:
                            marks.add(j)
                            touched.append(j)
            for j in touched:
                if gains[j] < 1e-12:
                    gains[j] = 0.0
                versions[j] += 1
                if gains[j] > 0:
                    heapq.heappush(heap, (costs[j] * factors[j] / gains[j], j, versions[j]))
        return prune(sol)

    def repair(base, missing, noise=0.0):
        add = []
        factors = [rng.uniform(1.0-noise, 1.0+noise) if noise else 1.0 for _ in range(m)]
        while missing:
            best = -1
            bestkey = None
            for i, b in enumerate(masks):
                gain = (b & missing).bit_count()
                if gain:
                    key = costs[i] * factors[i] / gain
                    if bestkey is None or key < bestkey:
                        bestkey, best = key, i
            if best < 0:
                return None
            add.append(best)
            missing &= ~masks[best]
        return base + add

    best = None
    bestcost = 10**30
    run = 0
    construction_deadline = min(deadline - 0.85, started + max(0.45, time_limit * 0.70))
    while time.monotonic() < construction_deadline and run < 400:
        if run == 0:
            sol = construct()
        else:
            noise = 0.06 + (run % 9) * 0.035
            rarity = [0.0, 0.0, 0.25, 0.5, 0.75][run % 5]
            sol = construct(noise, rarity)
        run += 1
        if sol is not None:
            c = total(sol)
            if c < bestcost:
                best, bestcost = sol, c
    if best is None:
        return list(range(m0))

    # Exhaustive one-set exchange descent.
    current = best
    current_cost = bestcost
    while time.monotonic() < deadline - 0.45:
        counts = [0] * n
        for i in current:
            for x in itemlists[i]:
                counts[x] += 1
        move, move_cost = None, current_cost
        for pos, rem in enumerate(current):
            missing = 0
            for x in itemlists[rem]:
                if counts[x] == 1:
                    missing |= 1 << x
            base = current[:pos] + current[pos+1:]
            for noise in (0.0, 0.16):
                patched = repair(base, missing, noise)
                if patched is not None:
                    candidate = prune(patched)
                    cc = total(candidate)
                    if cc < move_cost:
                        move, move_cost = candidate, cc
        if move is None:
            break
        current, current_cost = move, move_cost
        if current_cost < bestcost:
            best, bestcost = current, current_cost

    # Large-neighborhood destroy/repair with simulated annealing. Removing a
    # handful of sets together can escape minima that single exchanges cannot.
    current = best[:]
    current_cost = bestcost
    temperature = max(22.0, bestcost * 0.012)
    steps = 0
    while time.monotonic() < deadline - 0.12:
        if len(current) < 2:
            break
        k = rng.randint(2, min(9, len(current)))
        positions = rng.sample(range(len(current)), k)
        removed = set(positions)
        base = [v for j, v in enumerate(current) if j not in removed]
        counts = [0] * n
        for i in current:
            for x in itemlists[i]:
                counts[x] += 1
        missing = 0
        for j in positions:
            for x in itemlists[current[j]]:
                if counts[x] == 1:
                    missing |= 1 << x
        if missing:
            patched = repair(base, missing, 0.20)
            if patched is not None:
                candidate = prune(patched)
                cc = total(candidate)
                if cc < bestcost:
                    best, bestcost = candidate, cc
                if cc <= current_cost or rng.random() < math.exp((current_cost-cc) / temperature):
                    current, current_cost = candidate, cc
        steps += 1
        if steps % 30 == 0:
            temperature = max(4.0, temperature * 0.88)

    answer = [originals[i] for i in best]
    # Defensive completion in case malformed input contains duplicate items
    # or other unusualities not reflected by the compact bit masks.
    covered = set()
    for i in answer:
        covered.update(raw[i]['items'])
    missing_items = set(range(n)) - covered
    while missing_items:
        pick = None
        pickkey = None
        for oi, s in enumerate(raw):
            gain = sum(1 for x in set(s['items']) if x in missing_items)
            if gain:
                key = s['cost'] / gain
                if pickkey is None or key < pickkey:
                    pickkey, pick = key, oi
        if pick is None:
            return list(range(m0))
        answer.append(pick)
        covered.update(raw[pick]['items'])
        missing_items = set(range(n)) - covered
    return answer
