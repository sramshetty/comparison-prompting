import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    rows = instance['sets']
    m = len(rows)
    items = [s['items'] for s in rows]
    costs = [s['cost'] for s in rows]

    # Python integer bitsets make coverage/gain computations fast.
    masks = []
    for row in items:
        mask = 0
        for x in row:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1

    start = time.monotonic()
    # The external runner allows a one-second grace period after time_limit.
    budget = max(0.10, min(float(time_limit) * 1.08, float(time_limit) + 0.32))
    deadline = start + budget
    init_deadline = start + min(1.30, budget * 0.36)
    rng = random.Random(928341)

    def prune(chosen):
        """Delete redundant sets, trying expensive sets first."""
        count = [0] * n
        for j in chosen:
            for x in items[j]:
                count[x] += 1
        keep = set(chosen)
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if all(count[x] > 1 for x in items[j]):
                keep.remove(j)
                for x in items[j]:
                    count[x] -= 1
        return list(keep)

    def fill(uncovered, chosen, alpha, jitter, random_ties=False):
        """Greedily repair a partial cover."""
        selected = set(chosen)
        noise = [1.0 + rng.uniform(-jitter, jitter) for _ in range(m)]
        while uncovered:
            best = -1
            best_ratio = float('inf')
            alternatives = []
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[j] * noise[j] / (gain ** alpha)
                    if ratio < best_ratio:
                        best_ratio, best = ratio, j
                        alternatives = [j]
                    elif random_ties and ratio <= best_ratio * 1.025:
                        alternatives.append(j)
            if best < 0:
                return []
            if random_ties and len(alternatives) > 1:
                best = rng.choice(alternatives)
            chosen.append(best)
            selected.add(best)
            uncovered &= ~masks[best]
        return chosen

    def greedy(seed, alpha, jitter):
        """A randomized greedy set-cover run."""
        rr = random.Random(seed)
        noise = [1.0 + rr.uniform(-jitter, jitter) for _ in range(m)]
        uncovered = full
        chosen = []
        while uncovered:
            best = -1
            best_ratio = float('inf')
            for j, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[j] * noise[j] / (gain ** alpha)
                    if ratio < best_ratio:
                        best_ratio, best = ratio, j
            if best < 0:
                return []
            chosen.append(best)
            uncovered &= ~masks[best]
        return prune(chosen)

    # Start from a small portfolio of differently biased greedy covers.
    finalists = []
    seen = set()
    run = 0
    while time.monotonic() < init_deadline:
        if run == 0:
            alpha, jitter = 1.0, 0.0
        else:
            alpha = rng.choice((0.75, 0.9, 1.0, 1.2, 1.4, 1.7))
            jitter = rng.choice((0.03, 0.07, 0.12, 0.20, 0.30))
        cand = greedy(1957 + run, alpha, jitter)
        if cand:
            key = frozenset(cand)
            if key not in seen:
                seen.add(key)
                finalists.append((sum(costs[j] for j in cand), cand))
                finalists.sort(key=lambda z: z[0])
                finalists = finalists[:5]
                seen = {frozenset(x[1]) for x in finalists}
        run += 1

    if not finalists:
        return list(range(m))
    finalists.sort(key=lambda z: z[0])
    best_cost, best = finalists[0]
    current_cost, current = best_cost, best[:]

    # Large-neighborhood search: remove part of a cover and greedily repair it.
    iteration = 0
    last_best = time.monotonic()
    lns_deadline = deadline - min(0.35, budget * 0.10)
    while time.monotonic() < lns_deadline:
        if iteration % 9 == 8 and len(finalists) > 1:
            _, source = rng.choice(finalists[1:])
        else:
            source = current
        source = source[:]
        fraction = rng.uniform(0.08, 0.28)
        remove_count = max(1, int(len(source) * fraction))
        # Bias destruction toward costly sets, with random variation.
        weights = [max(1.0, float(costs[j])) ** rng.choice((0.0, 0.5, 1.0)) for j in source]
        removed = set()
        for _ in range(min(remove_count, len(source))):
            total = sum(weights[k] for k, j in enumerate(source) if j not in removed)
            r = rng.random() * total
            acc = 0.0
            for k, j in enumerate(source):
                if j in removed:
                    continue
                acc += weights[k]
                if acc >= r:
                    removed.add(j)
                    break
        kept = [j for j in source if j not in removed]
        covered = 0
        for j in kept:
            covered |= masks[j]
        uncovered = full & ~covered
        alpha = rng.choice((0.85, 0.95, 1.0, 1.05, 1.15, 1.3))
        jitter = rng.choice((0.0, 0.05, 0.12, 0.22, 0.35))
        cand = fill(uncovered, kept, alpha, jitter, random_ties=(iteration % 3 == 0))
        iteration += 1
        if not cand:
            continue
        cand = prune(cand)
        c = sum(costs[j] for j in cand)
        if c < best_cost:
            best_cost, best = c, cand[:]
            finalists.append((c, cand[:]))
            finalists.sort(key=lambda z: z[0])
            finalists = finalists[:5]
            last_best = time.monotonic()
        # Mildly accept non-improving covers to diversify subsequent repairs.
        if c < current_cost:
            current_cost, current = c, cand
        else:
            temp = max(1.0, best_cost * 0.004)
            if rng.random() < math.exp(min(0.0, (current_cost - c) / temp)):
                current_cost, current = c, cand
        if time.monotonic() - last_best > 0.7:
            current_cost, current = best_cost, best[:]
            last_best = time.monotonic()

    # Finish with direct one-for-many and many-for-one exchanges.
    def polish(chosen, stop):
        chosen = prune(chosen)
        selected = set(chosen)
        while time.monotonic() < stop:
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            exclusive = {}
            for i in chosen:
                e = 0
                for x in items[i]:
                    if counts[x] == 1:
                        e |= 1 << x
                exclusive[i] = e

            # Insert one unused set and remove all sets it safely makes redundant.
            options = []
            for j in range(m):
                if j in selected:
                    continue
                jm = masks[j]
                drops = []
                saving = 0
                for i in chosen:
                    if exclusive[i] & ~jm == 0:
                        drops.append(i)
                        saving += costs[i]
                gain = saving - costs[j]
                if gain > 0:
                    options.append((gain, j, drops))
            options.sort(reverse=True, key=lambda z: z[0])
            exchange = None
            for _, j, drops in options:
                dropped = {}
                for i in drops:
                    for x in items[i]:
                        dropped[x] = dropped.get(x, 0) + 1
                jm = masks[j]
                # Shared items can otherwise be lost if every covering set is dropped.
                if all(counts[x] - d + ((jm >> x) & 1) > 0 for x, d in dropped.items()):
                    exchange = (j, drops)
                    break
            if exchange is not None:
                j, drops = exchange
                for i in drops:
                    chosen.remove(i)
                    selected.remove(i)
                chosen.append(j)
                selected.add(j)
                chosen = prune(chosen)
                selected = set(chosen)
                continue

            # Replace an expensive set by a greedily built cheaper collection.
            replaced = False
            for old in sorted(chosen, key=lambda q: costs[q], reverse=True):
                remain = exclusive[old]
                if not remain:
                    continue
                additions = []
                addcost = 0
                while remain:
                    best_j = -1
                    best_ratio = float('inf')
                    for j, mask in enumerate(masks):
                        if j in selected:
                            continue
                        gain = (mask & remain).bit_count()
                        if gain:
                            ratio = costs[j] / gain
                            if ratio < best_ratio:
                                best_ratio, best_j = ratio, j
                    if best_j < 0:
                        break
                    additions.append(best_j)
                    addcost += costs[best_j]
                    remain &= ~masks[best_j]
                    if addcost >= costs[old]:
                        break
                if not remain and addcost < costs[old]:
                    chosen.remove(old)
                    selected.remove(old)
                    for j in additions:
                        chosen.append(j)
                        selected.add(j)
                    chosen = prune(chosen)
                    selected = set(chosen)
                    replaced = True
                    break
            if not replaced:
                break
        return chosen

    remaining = deadline - time.monotonic()
    if remaining > 0.02:
        best = polish(best, time.monotonic() + max(0.01, remaining - 0.015))
    return best
