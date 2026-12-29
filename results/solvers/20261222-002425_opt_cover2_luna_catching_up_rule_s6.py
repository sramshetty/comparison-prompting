import time, random


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    items = [s['items'] for s in sets]
    costs = [s['cost'] for s in sets]
    masks = []
    for it in items:
        mask = 0
        for x in it:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    rng = random.Random(7291)
    start = time.monotonic()
    deadline = start + min(3.65, max(0.05, time_limit * 0.90))

    def prune(chosen):
        chosen = list(set(chosen))
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        # Removing expensive redundant sets first tends to retain the cheaper cover.
        for i in sorted(chosen, key=lambda i: costs[i], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                chosen.remove(i)
        return chosen

    def greedy(uncovered, banned, noise=0.0, power=1.0):
        chosen = []
        while uncovered:
            best = float('inf')
            bi = -1
            for i, mask in enumerate(masks):
                if i in banned:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    r = costs[i] / (gain ** power)
                    if noise:
                        r *= 1.0 + noise * rng.random()
                    if r < best:
                        best, bi = r, i
            if bi < 0:
                return None
            chosen.append(bi)
            uncovered &= ~masks[bi]
        return chosen

    def cost(sol):
        return sum(costs[i] for i in sol)

    def augment(sol):
        # Try adding one set if it permits removing a set of currently covered sets.
        sol = prune(sol)
        while True:
            counts = [0] * n
            chosen = set(sol)
            for i in sol:
                for x in items[i]:
                    counts[x] += 1
            private = {}
            for i in sol:
                p = 0
                for x in items[i]:
                    if counts[x] == 1:
                        p |= 1 << x
                private[i] = p
            ordered = sorted(sol, key=lambda i: costs[i], reverse=True)
            best_i = -1
            best_remove = None
            best_gain = 0
            for j, mask in enumerate(masks):
                if j in chosen:
                    continue
                qualifiers = [i for i in ordered if (private[i] & ~mask) == 0]
                if not qualifiers:
                    continue
                # Simulate removal in order, as two individually removable sets
                # can otherwise jointly uncover an element.
                temp = counts[:]
                for x in items[j]:
                    temp[x] += 1
                removed = []
                savings = 0
                for i in qualifiers:
                    if all(temp[x] > 1 for x in items[i]):
                        removed.append(i)
                        savings += costs[i]
                        for x in items[i]:
                            temp[x] -= 1
                gain = savings - costs[j]
                if gain > best_gain:
                    best_gain, best_i, best_remove = gain, j, removed
            if best_i < 0:
                break
            gone = set(best_remove)
            sol = [i for i in sol if i not in gone]
            sol.append(best_i)
        return sol

    best = greedy(full, set(), 0.0, 1.0)
    if best is None:
        return list(range(m))
    best = augment(best)
    bestc = cost(best)

    # Diverse greedy construction, with mild randomization and several gain powers.
    for q in range(10000):
        if time.monotonic() >= start + (deadline - start) * 0.42:
            break
        noise = (0.02, 0.07, 0.14, 0.25, 0.4)[q % 5]
        power = (1.0, 1.12, 1.22, 1.32, 1.15)[q % 5]
        sol = greedy(full, set(), noise, power)
        if sol is not None:
            sol = augment(sol)
            c = cost(sol)
            if c < bestc:
                best, bestc = sol, c

    # Destroy/rebuild local search allows coordinated swaps of several sets.
    current = best[:]
    curc = bestc
    iter_no = 0
    while time.monotonic() < deadline:
        iter_no += 1
        if iter_no % 90 == 0:
            current, curc = best[:], bestc
        if iter_no % 12 == 0:
            k = rng.randint(4, min(10, max(4, len(current)//9)))
        else:
            k = rng.randint(1, min(4, len(current)))
        removed = rng.sample(current, min(k, len(current)))
        removed_set = set(removed)
        base = [i for i in current if i not in removed_set]
        uncovered = 0
        for i in removed:
            uncovered |= masks[i]
        covered_mask = 0
        for i in base:
            covered_mask |= masks[i]
        uncovered &= ~covered_mask
        add = greedy(uncovered, set(base), (0.0, 0.04, 0.10, 0.2)[iter_no % 4],
                     (1.0, 1.12, 1.22, 1.3)[iter_no % 4])
        if add is None:
            continue
        trial = prune(base + add)
        tc = cost(trial)
        if tc < bestc + 100:
            trial = augment(trial)
            tc = cost(trial)
        if tc < bestc:
            best, bestc = trial, tc
        if tc < curc or (tc == curc and rng.random() < 0.15):
            current, curc = trial, tc
    return best
