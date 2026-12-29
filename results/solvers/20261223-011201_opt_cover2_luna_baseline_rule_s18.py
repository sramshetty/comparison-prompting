import time
import random
import math


def solve(instance, time_limit):
    universe = instance['universe']
    sets = instance['sets']
    n = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    item_sets = [set(row) for row in items]
    masks = []
    for s in sets:
        m = 0
        for x in s['items']:
            m |= 1 << x
        masks.append(m)
    full = (1 << universe) - 1
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit) * 0.78, float(time_limit) - 0.35))
    deadline = start + budget
    rng = random.Random(918271)

    def greedy(perturbed=False):
        covered = 0
        chosen = []
        used = bytearray(n)
        noise = [rng.uniform(.94, 1.06) for _ in range(n)] if perturbed else None
        exponent = rng.uniform(1.0, 1.23) if perturbed else 1.0
        while covered != full:
            unc = full ^ covered
            best, bestval = -1, float('inf')
            for i, m in enumerate(masks):
                if used[i]:
                    continue
                gain = (m & unc).bit_count()
                if gain:
                    val = costs[i] / (gain ** exponent)
                    if noise is not None:
                        val *= noise[i]
                    if val < bestval:
                        best, bestval = i, val
            if best < 0:
                break
            used[best] = 1
            chosen.append(best)
            covered |= masks[best]
        return chosen

    def improve(chosen, until):
        chosen = list(chosen)
        counts = [0] * universe
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        chosen.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in chosen:
            if all(counts[x] > 1 for x in items[i]):
                for x in items[i]:
                    counts[x] -= 1
            else:
                kept.append(i)
        chosen = kept
        while time.monotonic() < until:
            in_sol = bytearray(n)
            for i in chosen:
                in_sol[i] = 1
            chosen.sort(key=lambda i: costs[i], reverse=True)
            unique = {}
            for i in chosen:
                e = 0
                for x in items[i]:
                    if counts[x] == 1:
                        e |= 1 << x
                unique[i] = e
            best_j, best_removed, best_saving = -1, None, 0
            for j, jm in enumerate(masks):
                if in_sol[j]:
                    continue
                candidate_items = item_sets[j]
                delta = {}
                removed = []
                saving = -costs[j]
                for i in chosen:
                    e = unique[i]
                    if (jm & e) != e:
                        continue
                    safe = True
                    for x in items[i]:
                        if counts[x] + delta.get(x, 0) + (x in candidate_items) <= 1:
                            safe = False
                            break
                    if safe:
                        removed.append(i)
                        saving += costs[i]
                        for x in items[i]:
                            delta[x] = delta.get(x, 0) - 1
                if saving > best_saving:
                    best_j, best_removed, best_saving = j, removed, saving
            if best_j < 0:
                break
            rem = set(best_removed)
            chosen = [i for i in chosen if i not in rem]
            for i in rem:
                for x in items[i]:
                    counts[x] -= 1
            chosen.append(best_j)
            for x in items[best_j]:
                counts[x] += 1
            again = True
            while again:
                again = False
                for i in list(chosen):
                    if all(counts[x] > 1 for x in items[i]):
                        chosen.remove(i)
                        for x in items[i]:
                            counts[x] -= 1
                        again = True
        return chosen

    def total(chosen):
        return sum(costs[i] for i in chosen)

    construction_end = start + budget * .72
    best = improve(greedy(), min(deadline, start + .45))
    best_cost = total(best)
    while time.monotonic() < construction_end:
        cand = improve(greedy(True), min(deadline, time.monotonic() + .09))
        c = total(cand)
        if c < best_cost:
            best, best_cost = cand, c

    current = list(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 25 == 0:
            k = rng.randint(8, max(9, min(24, len(current) // 4 + 1)))
        else:
            k = rng.randint(1, min(10, len(current)))
        removed = set(rng.sample(current, min(k, len(current))))
        cand = [i for i in current if i not in removed]
        covered = 0
        used = bytearray(n)
        for i in cand:
            covered |= masks[i]
            used[i] = 1
        exponent = rng.uniform(1.0, 1.15)
        while covered != full:
            unc = full ^ covered
            best_i, best_v = -1, float('inf')
            for i, m in enumerate(masks):
                if used[i]:
                    continue
                gain = (m & unc).bit_count()
                if gain:
                    v = costs[i] / (gain ** exponent) * rng.uniform(.97, 1.03)
                    if v < best_v:
                        best_i, best_v = i, v
            if best_i < 0:
                break
            used[best_i] = 1
            cand.append(best_i)
            covered |= masks[best_i]
        if covered != full:
            continue
        cnt = [0] * universe
        for i in cand:
            for x in items[i]:
                cnt[x] += 1
        cand.sort(key=lambda i: costs[i], reverse=True)
        p = 0
        while p < len(cand):
            i = cand[p]
            if all(cnt[x] > 1 for x in items[i]):
                for x in items[i]:
                    cnt[x] -= 1
                cand.pop(p)
            else:
                p += 1
        c = total(cand)
        if c < best_cost:
            cand = improve(cand, min(deadline, time.monotonic() + .10))
            c = total(cand)
            if c < best_cost:
                best, best_cost = cand, c
        temp = (18.0, 10.0, 5.0)[min(2, iteration // 120)]
        if c <= current_cost or rng.random() < math.exp((current_cost - c) / temp):
            current, current_cost = cand, c
    return best
