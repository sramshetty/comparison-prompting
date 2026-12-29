import time
import random
import heapq


def solve(instance, time_limit):
    n = len(instance['sets'])
    m = instance['universe']
    if m == 0:
        return []
    costs = [max(1, s['cost']) for s in instance['sets']]
    masks = []
    item_lists = []
    for i, s in enumerate(instance['sets']):
        its = list(set(x for x in s['items'] if 0 <= x < m))
        item_lists.append(its)
        mask = 0
        for x in its:
            mask |= 1 << x
        masks.append(mask)

    full = (1 << m) - 1
    end = time.monotonic() + max(0.05, float(time_limit) * 0.93)
    rng = random.Random()
    best = None
    best_cost = 10**30

    def clean(sel):
        counts = [0] * m
        for i in sel:
            for x in item_lists[i]:
                counts[x] += 1
        order = sorted(sel, key=lambda i: (costs[i] / max(1, len(item_lists[i])), -costs[i]), reverse=True)
        chosen = set(sel)
        for i in order:
            if all(counts[x] > 1 for x in item_lists[i]):
                chosen.remove(i)
                for x in item_lists[i]:
                    counts[x] -= 1
        return chosen

    def greedy(uncovered, selected, noise=0.0):
        # Lazy heap greedy: marginal gain only ever decreases, so stale heap
        # priorities are upper bounds and need refreshing only when they reach top.
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(n)] if noise else None
        if factors is None:
            factors = [1.0] * n
        heap = [(-(masks[j].bit_count() / costs[j] * factors[j]), j) for j in range(n) if j not in selected]
        heapq.heapify(heap)
        while uncovered:
            if time.monotonic() >= end:
                return None
            while heap:
                neg, j = heapq.heappop(heap)
                if j in selected:
                    continue
                score = ((masks[j] & uncovered).bit_count() / costs[j]) * factors[j]
                if heap and score + 1e-14 < -heap[0][0]:
                    heapq.heappush(heap, (-score, j))
                    continue
                if score <= 0:
                    return None
                selected.add(j)
                uncovered &= ~masks[j]
                break
            else:
                return None
        return selected

    # Randomized greedy constructions.
    runs = 0
    while time.monotonic() < end:
        noise = 0.0 if runs == 0 else rng.choice((0.025, 0.05, 0.09, 0.14, 0.21, 0.30, 0.42))
        selected = greedy(full, set(), noise)
        runs += 1
        if selected is None:
            break
        candidate = clean(selected)
        c = sum(costs[i] for i in candidate)
        if c < best_cost:
            best, best_cost = candidate, c
        if runs >= 2 and time.monotonic() > end - max(0.35, time_limit * 0.55):
            break

    if best is None:
        return list(range(n))

    def exchange_1_to_2():
        nonlocal best, best_cost
        chosen = set(best)
        counts = [0] * m
        for i in chosen:
            for x in item_lists[i]:
                counts[x] += 1
        unchosen = sorted((j for j in range(n) if j not in chosen), key=lambda j: costs[j])
        for i in sorted(chosen, key=lambda z: -costs[z]):
            if time.monotonic() >= end:
                return False
            unique = 0
            for x in item_lists[i]:
                if counts[x] == 1:
                    unique |= 1 << x
            if not unique:
                continue
            ci = costs[i]
            cand = []
            for j in unchosen:
                if costs[j] >= ci:
                    break
                if masks[j] & unique:
                    cand.append(j)
                    if len(cand) >= 55:
                        break
            found = None
            for ai, a in enumerate(cand):
                ca = costs[a]
                if ca + costs[cand[0]] >= ci:
                    break
                for b in cand[ai + 1:]:
                    if ca + costs[b] >= ci:
                        break
                    if ((masks[a] | masks[b]) & unique) == unique:
                        found = (a, b)
                        break
                if found:
                    break
            if found:
                trial = set(chosen)
                trial.remove(i)
                trial.update(found)
                trial = clean(trial)
                value = sum(costs[j] for j in trial)
                if value < best_cost:
                    best, best_cost = trial, value
                    return True
        return False

    for _ in range(5):
        if not exchange_1_to_2():
            break

    iteration = 0
    while time.monotonic() < end:
        iteration += 1
        sel = set(best)
        order = list(sel)
        if not order:
            break
        counts = [0] * m
        for i in sel:
            for x in item_lists[i]:
                counts[x] += 1
        unique_count = {i: sum(1 for x in item_lists[i] if counts[x] == 1) for i in sel}
        if iteration % 2 == 0:
            k = rng.randint(8, min(35, len(order))) if len(order) >= 5 else len(order)
        else:
            k = rng.randint(1, min(4, len(order)))
        if rng.random() < 0.65:
            # Expensive sets with few exclusive elements are promising to
            # remove and rebuild around.
            order.sort(key=lambda i: costs[i] / (unique_count[i] + 1.0), reverse=True)
            cand_pool = order[:max(k, min(len(order), 2 * k + 5))]
            removed = rng.sample(cand_pool, min(k, len(cand_pool)))
        else:
            removed = rng.sample(order, min(k, len(order)))
        uncovered = 0
        for x, v in enumerate(counts):
            if v == 0:
                uncovered |= 1 << x
        for i in removed:
            sel.remove(i)
            for x in item_lists[i]:
                counts[x] -= 1
                if counts[x] == 0:
                    uncovered |= 1 << x
        new = greedy(uncovered, sel, rng.choice((0.0, 0.04, 0.08, 0.14)))
        if new is None:
            break
        trial = clean(sel)
        c = sum(costs[i] for i in trial)
        if c < best_cost:
            best, best_cost = trial, c
            for _ in range(2):
                if not exchange_1_to_2():
                    break

    return sorted(best)
