import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    items = [list(dict.fromkeys(s['items'])) for s in sets]
    masks = []
    freq = [0] * n
    for it in items:
        x = 0
        for v in it:
            x |= 1 << v
            freq[v] += 1
        masks.append(x)

    # Rarer elements get a little extra priority in some constructions.
    order = sorted(range(n), key=lambda x: freq[x])
    nb = 6
    buckets = [0] * nb
    for rank, x in enumerate(order):
        buckets[min(nb - 1, rank * nb // n)] |= 1 << x
    p_values = (0.0, 0.5, 1.0, 1.5, 2.0)
    weights = {}
    for p in p_values:
        if p == 0:
            weights[p] = None
        else:
            weights[p] = [
                sum((1.0 / freq[x]) ** p for x in order[b * n // nb:min(n, (b + 1) * n // nb)]) /
                max(1, min(n, (b + 1) * n // nb) - b * n // nb)
                for b in range(nb)
            ]

    start = time.monotonic()
    budget = max(0.05, min(float(time_limit) * 0.87, float(time_limit) - 0.25))
    rng = random.Random((n * 1000003 + m * 97 + sum(costs)) & 0xffffffff)

    def gain_score(new_bits, p):
        if p == 0 or not new_bits:
            return new_bits.bit_count()
        w = weights[p]
        return sum((new_bits & buckets[b]).bit_count() * w[b] for b in range(nb))

    def greedy(covered, chosen, alpha=1.0, p=0.0, noise=0.0):
        chosen_set = set(chosen)
        while covered != full:
            best = -1.0
            ties = []
            for i, mask in enumerate(masks):
                if i in chosen_set:
                    continue
                new_bits = mask & ~covered
                if not new_bits:
                    continue
                gain = gain_score(new_bits, p)
                score = (gain ** alpha) / costs[i] if costs[i] else float('inf')
                if noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score > best:
                    best = score
                    ties = [i]
                elif score == best:
                    ties.append(i)
            if not ties:
                return None
            i = rng.choice(ties)
            chosen.append(i)
            chosen_set.add(i)
            covered |= masks[i]
        return chosen

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        ans = list(chosen)
        for i in sorted(ans, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                ans.remove(i)
                for x in items[i]:
                    counts[x] -= 1
        return ans

    def add_replace(chosen):
        chosen = list(chosen)
        for _ in range(3):
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            selected = set(chosen)
            order_chosen = sorted(chosen, key=lambda i: costs[i], reverse=True)
            best_saving = 0
            best_j = -1
            best_remove = None
            for j in range(m):
                if j in selected:
                    continue
                temp = counts.copy()
                for x in items[j]:
                    temp[x] += 1
                removed = []
                saving = -costs[j]
                for i in order_chosen:
                    if all(temp[x] > 1 for x in items[i]):
                        removed.append(i)
                        saving += costs[i]
                        for x in items[i]:
                            temp[x] -= 1
                if saving > best_saving:
                    best_saving, best_j, best_remove = saving, j, removed
            if best_j < 0:
                break
            for i in best_remove:
                chosen.remove(i)
            chosen.append(best_j)
        return chosen

    best_sol = None
    best_cost = 10**30
    pool = []

    def remember(sol, value):
        nonlocal pool
        key = set(sol)
        for pos, (old_cost, old_sol) in enumerate(pool):
            old = set(old_sol)
            overlap = len(key & old) / max(1, min(len(key), len(old)))
            if overlap > 0.88:
                if value < old_cost:
                    pool[pos] = (value, list(sol))
                break
        else:
            pool.append((value, list(sol)))
        pool.sort(key=lambda x: x[0])
        pool = pool[:6]

    run_id = 0
    while time.monotonic() - start < budget * 0.34:
        alpha = (0.95, 1.05, 1.15, 1.25, 1.35, 1.45)[run_id % 6]
        p = (0.0, 0.5, 1.0, 1.5, 2.0)[(run_id // 2) % 5]
        noise = (0.0, 0.08, 0.16, 0.24)[(run_id // 3) % 4]
        got = greedy(0, [], alpha, p, noise)
        if got is not None:
            got = prune(got)
            val = sum(costs[i] for i in got)
            remember(got, val)
            if val < best_cost:
                best_sol, best_cost = got, val
        run_id += 1

    if best_sol is None:
        return greedy(0, [], 1.0, 0.0, 0.0) or []

    current = list(best_sol)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() - start < budget:
        if iteration % 45 == 44:
            if len(pool) > 1 and rng.random() < 0.45:
                current_cost, candidate = rng.choice(pool)
                current = list(candidate)
            else:
                current = list(best_sol)
                current_cost = best_cost

        size = len(current)
        if not size:
            break
        if rng.random() < 0.14:
            cnt = [0] * n
            for i in current:
                for x in items[i]:
                    cnt[x] += 1
            unique = {i: sum(cnt[x] == 1 for x in items[i]) for i in current}
            order_bad = sorted(current, key=lambda i: costs[i] / (unique[i] + 0.25), reverse=True)
            k = rng.randint(1, min(5, len(order_bad)))
            removed = order_bad[:k]
        else:
            k = rng.choices((1, 2, 3, 4, 5, 7, 10), (22, 19, 17, 15, 12, 9, 6))[0]
            k = min(k, size)
            removed = rng.sample(current, k)

        removed_set = set(removed)
        trial = [i for i in current if i not in removed_set]
        covered = 0
        for i in trial:
            covered |= masks[i]
        alpha = rng.choice((0.9, 1.0, 1.1, 1.2, 1.3, 1.4))
        p = rng.choice(p_values)
        repaired = greedy(covered, trial, alpha, p, 0.15)
        iteration += 1
        if repaired is None:
            continue
        repaired = prune(repaired)
        value = sum(costs[i] for i in repaired)
        if value < best_cost:
            best_sol, best_cost = list(repaired), value
            remember(best_sol, best_cost)
            improved = add_replace(best_sol)
            improved_cost = sum(costs[i] for i in improved)
            if improved_cost < best_cost:
                best_sol, best_cost = improved, improved_cost
                remember(best_sol, best_cost)
        temp = max(3.0, 25.0 * (1.0 - (time.monotonic() - start) / budget))
        if value <= current_cost or rng.random() < math.exp((current_cost - value) / temp):
            current, current_cost = repaired, value

    return add_replace(best_sol)
