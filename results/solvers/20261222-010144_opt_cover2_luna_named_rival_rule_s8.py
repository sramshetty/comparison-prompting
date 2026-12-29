import random
import time


def solve(instance, time_limit):
    """Construct covers greedily, then improve them with exchanges and LNS."""
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    costs = [s["cost"] for s in sets]
    # Normalize rows to actual sets, even if an input happens to repeat an item.
    items = [list(dict.fromkeys(s["items"])) for s in sets]
    masks = []
    for row in items:
        b = 0
        for x in row:
            b |= 1 << x
        masks.append(b)
    full = (1 << n) - 1

    def greedy(rng, noise, uncovered=None, chosen=None):
        if uncovered is None:
            uncovered = full
        answer = [] if chosen is None else list(chosen)
        selected = bytearray(m)
        for i in answer:
            selected[i] = 1
        while uncovered:
            bi = -1
            bv = float("inf")
            for i, mask in enumerate(masks):
                if selected[i]:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    v = costs[i] / gain
                    if noise:
                        v *= 1.0 + noise * (2.0 * rng.random() - 1.0)
                    if v < bv:
                        bv, bi = v, i
            if bi < 0:
                break
            selected[bi] = 1
            answer.append(bi)
            uncovered &= ~masks[bi]
        return answer

    def counts_for(chosen):
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        return counts

    def prune(chosen):
        chosen = set(chosen)
        counts = counts_for(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] >= 2 for x in items[i]):
                chosen.remove(i)
                for x in items[i]:
                    counts[x] -= 1
        return chosen

    def exchange(chosen):
        chosen = set(chosen)
        while True:
            counts = counts_for(chosen)
            critical = {i: sum(1 << x for x in items[i] if counts[x] == 1)
                        for i in chosen}
            best_saving, best_j, best_removed = 0, -1, None
            for j, mask in enumerate(masks):
                if j in chosen:
                    continue
                eligible = []
                possible = -costs[j]
                for i, unique in critical.items():
                    if unique & ~mask == 0:
                        eligible.append(i)
                        possible += costs[i]
                if possible <= best_saving:
                    continue
                eligible.sort(key=lambda i: costs[i], reverse=True)
                for x in items[j]:
                    counts[x] += 1
                removed = []
                saving = -costs[j]
                for i in eligible:
                    if all(counts[x] >= 2 for x in items[i]):
                        removed.append(i)
                        saving += costs[i]
                        for x in items[i]:
                            counts[x] -= 1
                for i in removed:
                    for x in items[i]:
                        counts[x] += 1
                for x in items[j]:
                    counts[x] -= 1
                if saving > best_saving:
                    best_saving, best_j, best_removed = saving, j, removed
            if best_j < 0:
                return chosen
            chosen.difference_update(best_removed)
            chosen.add(best_j)
            chosen = prune(chosen)

    started = time.monotonic()
    budget = max(0.05, float(time_limit) - 0.65)
    deadline = started + budget
    rng = random.Random(89173 + n + m)
    noises = (0.0, 0.04, 0.08, 0.13, 0.20, 0.30, 0.45, 0.65, 0.10, 0.25, 0.8)
    best, best_cost = None, float("inf")
    trial = 0
    greedy_deadline = started + min(budget * 0.40, max(0.05, budget - 0.85))
    while trial == 0 or time.monotonic() < greedy_deadline:
        candidate = exchange(prune(greedy(rng, noises[trial % len(noises)])))
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        trial += 1

    current = set(best)
    current_cost = best_cost
    removal_sizes = (5, 10, 15, 20, 30, 40, 55)
    while time.monotonic() < deadline:
        r = min(len(current) - 1, rng.choice(removal_sizes))
        if r <= 0:
            break
        removed = rng.sample(tuple(current), r)
        remaining = current.difference(removed)
        covered = 0
        for i in remaining:
            covered |= masks[i]
        missing = full & ~covered
        noise = rng.choice((0.05, 0.12, 0.22, 0.35))
        candidate = exchange(prune(greedy(rng, noise, missing, remaining)))
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        if value < current_cost:
            current, current_cost = set(candidate), value
        elif value < current_cost + 100 and rng.random() < 0.06:
            current, current_cost = set(candidate), value

    cover = 0
    for i in best:
        cover |= masks[i]
    if cover != full:
        return list(range(m))
    return sorted(best)
