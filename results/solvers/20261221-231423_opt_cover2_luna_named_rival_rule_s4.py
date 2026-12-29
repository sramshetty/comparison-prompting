import heapq
import math
import random
import time


def solve(instance, time_limit):
    """Randomized greedy construction followed by destroy/repair local search."""
    start = time.monotonic()
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n == 0:
        return []

    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    for xs in items:
        mask = 0
        for x in xs:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    budget = max(0.0, float(time_limit) - 0.38)
    deadline = start + budget
    if budget <= 0.02:
        return _basic_greedy(n, items, costs, masks, full)

    def is_cover(chosen):
        covered = 0
        for i in chosen:
            if not 0 <= i < m:
                return False
            covered |= masks[i]
        return covered == full

    def cover_greedily(uncovered, blocked, noise, gain_power=1.0, cost_power=1.0):
        """Greedy completion. Decreasing marginal gains make heap keys optimistic."""
        if not uncovered:
            return []
        factors = [random.uniform(1.0 - noise, 1.0 + noise) for _ in range(m)]
        heap = []
        for i, mask in enumerate(masks):
            if i in blocked:
                continue
            gain = (mask & uncovered).bit_count()
            if gain:
                score = (gain ** gain_power) / (costs[i] ** cost_power) * factors[i]
                heap.append((-score, i, gain))
        heapq.heapify(heap)
        chosen = []
        while uncovered:
            while heap:
                _, i, old_gain = heapq.heappop(heap)
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                score = (gain ** gain_power) / (costs[i] ** cost_power) * factors[i]
                if gain != old_gain:
                    heapq.heappush(heap, (-score, i, gain))
                    continue
                chosen.append(i)
                uncovered &= ~masks[i]
                break
            else:
                return None
        return chosen

    def total_cost(chosen):
        return sum(costs[i] for i in chosen)

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
                chosen.remove(i)
        return chosen

    def one_set_replacements(chosen, rounds=2):
        """Add one set and delete all sets made redundant by it."""
        chosen = prune(chosen)
        for _ in range(rounds):
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            exclusive = {}
            for i in chosen:
                u = 0
                for x in items[i]:
                    if counts[x] == 1:
                        u |= 1 << x
                exclusive[i] = u
            chosen_set = set(chosen)
            best_gain, best_j, best_remove = 0, None, None
            for j, mask in enumerate(masks):
                if j in chosen_set:
                    continue
                remove = [i for i in chosen if exclusive[i] and not (exclusive[i] & ~mask)]
                if not remove:
                    continue
                gain = sum(costs[i] for i in remove) - costs[j]
                if gain > best_gain:
                    best_gain, best_j, best_remove = gain, j, remove
            if best_j is None:
                break
            gone = set(best_remove)
            chosen = [i for i in chosen if i not in gone]
            chosen.append(best_j)
            chosen = prune(chosen)
        return chosen

    def make_greedy(noise, gp=1.0, cp=1.0):
        c = cover_greedily(full, set(), noise, gp, cp)
        if c is None:
            return None
        c = one_set_replacements(prune(c))
        return c if is_cover(c) else None

    best = None
    best_cost = float("inf")
    current = None
    current_cost = float("inf")
    portfolio = [(1.0, 1.0), (0.9, 1.0), (1.1, 1.0), (1.0, 0.9), (1.0, 1.1)]
    k = 0
    init_end = start + budget * 0.40
    while time.monotonic() < init_end:
        gp, cp = portfolio[k % len(portfolio)]
        noise = random.choice((0.0, 0.004, 0.012, 0.025, 0.05, 0.09))
        c = make_greedy(noise, gp, cp)
        k += 1
        if c is None:
            continue
        value = total_cost(c)
        if value < best_cost:
            best, best_cost = c, value
        if current is None or value < current_cost:
            current, current_cost = c, value

    if best is None:
        return _basic_greedy(n, items, costs, masks, full)
    current = list(best)
    current_cost = best_cost

    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if not current:
            current = list(best)
            current_cost = best_cost

        frac = random.choice((0.008, 0.02, 0.04, 0.07, 0.12, 0.20, 0.32, 0.48))
        count = max(1, int(len(current) * frac))
        if random.random() < 0.60:
            removed = set(random.sample(current, min(count, len(current))))
        else:
            cnt = [0] * n
            for i in current:
                for x in items[i]:
                    cnt[x] += 1
            weights = []
            for i in current:
                unique = sum(cnt[x] == 1 for x in items[i])
                weights.append((costs[i] / (1 + unique)) ** 0.65)
            removed = set()
            for _ in range(count):
                total = sum(weights)
                r = random.random() * total
                acc = 0.0
                pos = len(weights) - 1
                for q, w in enumerate(weights):
                    acc += w
                    if acc >= r:
                        pos = q
                        break
                removed.add(current[pos])
                weights[pos] = 0.0

        base = [i for i in current if i not in removed]
        covered = 0
        for i in base:
            covered |= masks[i]
        gap = full & ~covered
        add = cover_greedily(gap, set(base), random.choice((0.0, 0.006, 0.02, 0.05)))
        if add is None:
            continue
        candidate = one_set_replacements(prune(base + add), rounds=1)
        if not is_cover(candidate):
            continue
        value = total_cost(candidate)
        if value < best_cost:
            best, best_cost = candidate, value

        if value <= current_cost:
            current, current_cost = candidate, value
        else:
            elapsed = time.monotonic() - start
            temperature = 24.0 * max(0.12, 1.0 - elapsed / max(budget, 0.01))
            if random.random() < math.exp((current_cost - value) / temperature):
                current, current_cost = candidate, value

        if iteration % 45 == 0:
            current, current_cost = list(best), best_cost
        elif iteration % 19 == 0 and random.random() < 0.25:
            c = make_greedy(random.choice((0.0, 0.01, 0.04, 0.08)))
            if c is not None:
                v = total_cost(c)
                if v < best_cost:
                    best, best_cost = c, v
                if v < current_cost:
                    current, current_cost = c, v

    if best is None or not is_cover(best):
        return _basic_greedy(n, items, costs, masks, full)
    return best


def _basic_greedy(n, items, costs, masks, full):
    """Fast valid fallback used only for tiny time budgets."""
    m = len(items)
    heap = []
    for i, mask in enumerate(masks):
        gain = mask.bit_count()
        if gain:
            heap.append((-gain / costs[i], i, gain))
    heapq.heapify(heap)
    uncovered = full
    chosen = []
    while uncovered:
        while heap:
            _, i, old = heapq.heappop(heap)
            gain = (masks[i] & uncovered).bit_count()
            if not gain:
                continue
            if gain != old:
                heapq.heappush(heap, (-gain / costs[i], i, gain))
                continue
            chosen.append(i)
            uncovered &= ~masks[i]
            break
        else:
            return list(range(m))
    counts = [0] * n
    for i in chosen:
        for x in items[i]:
            counts[x] += 1
    for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
        if all(counts[x] > 1 for x in items[i]):
            for x in items[i]:
                counts[x] -= 1
            chosen.remove(i)
    return chosen