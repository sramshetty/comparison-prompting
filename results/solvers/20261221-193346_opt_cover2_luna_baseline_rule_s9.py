import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    elems = []
    elem_sets = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        xs = s['items']
        elems.append(xs)
        mask = 0
        for x in xs:
            mask |= 1 << x
            elem_sets[x].append(i)
        masks.append(mask)

    start = time.monotonic()
    budget = max(0.05, float(time_limit) - 0.16)
    greedy_end = start + budget * 0.35
    seed = (n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff
    rng = random.Random(seed)
    best_sol = None
    best_cost = float('inf')
    trial = 0

    def clean(sol):
        # Remove redundant selections, then attempt a few cheaper 1-for-1 swaps.
        cnt = [0] * n
        for i in sol:
            for x in elems[i]:
                cnt[x] += 1
        chosen = set(sol)
        for i in sorted(sol, key=lambda z: costs[z], reverse=True):
            if all(cnt[x] > 1 for x in elems[i]):
                chosen.remove(i)
                for x in elems[i]:
                    cnt[x] -= 1
        for _ in range(2):
            changed = False
            for old in sorted(chosen, key=lambda z: costs[z], reverse=True):
                missing = [x for x in elems[old] if cnt[x] == 1]
                if not missing:
                    chosen.remove(old)
                    for x in elems[old]:
                        cnt[x] -= 1
                    changed = True
                    break
                pivot = min(missing, key=lambda x: len(elem_sets[x]))
                for j in elem_sets[pivot]:
                    if j not in chosen and costs[j] < costs[old] and all((masks[j] >> x) & 1 for x in missing):
                        chosen.remove(old)
                        chosen.add(j)
                        for x in elems[old]:
                            cnt[x] -= 1
                        for x in elems[j]:
                            cnt[x] += 1
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                break
        return sorted(chosen)

    def greedy_cover(sol, uncovered, alpha=1.0, noise=0.0):
        chosen = set(sol)
        while uncovered:
            best_ratio = float('inf')
            ratios = []
            for i, mask in enumerate(masks):
                if i in chosen:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / (gain ** alpha)
                    ratios.append((ratio, i))
                    if ratio < best_ratio:
                        best_ratio = ratio
            if not ratios:
                return None
            pool = [p for p in ratios if p[0] <= best_ratio * (1.0 + noise)]
            pool.sort()
            pool = pool[:min(6, len(pool))]
            if len(pool) == 1:
                i = pool[0][1]
            else:
                weights = [1.0 / (1.0 + k * (0.8 + noise)) for k in range(len(pool))]
                r = rng.random() * sum(weights)
                k = 0
                while k + 1 < len(weights) and r >= weights[k]:
                    r -= weights[k]
                    k += 1
                i = pool[k][1]
            chosen.add(i)
            sol.append(i)
            uncovered &= ~masks[i]
        return sol

    # A diverse collection of weighted-greedy covers forms the initial population.
    alpha_options = (0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4)
    noise_options = (0.0, 0.01, 0.025, 0.05, 0.08, 0.12)
    while time.monotonic() < greedy_end:
        trial += 1
        uncovered = full
        sol = []
        alpha = alpha_options[(trial - 1) % len(alpha_options)]
        noise = noise_options[trial % len(noise_options)]
        while uncovered:
            best_ratio = float('inf')
            ratios = []
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / (gain ** alpha)
                    ratios.append((ratio, i))
                    if ratio < best_ratio:
                        best_ratio = ratio
            if not ratios:
                return list(range(m))
            pool = [p for p in ratios if p[0] <= best_ratio * (1.0 + noise)]
            pool.sort()
            pool = pool[:min(8, len(pool))]
            if len(pool) == 1:
                i = pool[0][1]
            else:
                weights = [1.0 / (1.0 + k * (0.6 + noise)) for k in range(len(pool))]
                r = rng.random() * sum(weights)
                k = 0
                while k + 1 < len(weights) and r >= weights[k]:
                    r -= weights[k]
                    k += 1
                i = pool[k][1]
            sol.append(i)
            uncovered &= ~masks[i]
        sol = clean(sol)
        value = sum(costs[i] for i in sol)
        if value < best_cost:
            best_cost, best_sol = value, sol

    if best_sol is None:
        return list(range(m))

    # Try strict 1-set removal/reconstruction first.
    while time.monotonic() < start + budget * 0.40:
        cnt = [0] * n
        for i in best_sol:
            for x in elems[i]:
                cnt[x] += 1
        improved = False
        for old in sorted(best_sol, key=lambda i: costs[i], reverse=True):
            missing = 0
            for x in elems[old]:
                if cnt[x] == 1:
                    missing |= 1 << x
            if not missing:
                continue
            base = [i for i in best_sol if i != old]
            for alpha in (1.0, 1.12):
                candidate = greedy_cover(base[:], missing, alpha, 0.015)
                if candidate is None:
                    continue
                value = sum(costs[i] for i in candidate)
                if value < best_cost:
                    candidate = clean(candidate)
                    value = sum(costs[i] for i in candidate)
                    if value < best_cost:
                        best_cost, best_sol = value, candidate
                        improved = True
                        break
            if improved or time.monotonic() >= start + budget * 0.40:
                break
        if not improved:
            break

    # Random destroy-and-repair rounds allow changes involving several sets.
    current_sol = best_sol[:]
    current_cost = best_cost
    step = 0
    while time.monotonic() < start + budget:
        step += 1
        cnt = [0] * n
        for i in current_sol:
            for x in elems[i]:
                cnt[x] += 1
        ranked = []
        for i in current_sol:
            private = sum(cnt[x] == 1 for x in elems[i])
            ranked.append((costs[i] / max(1, private), i))
        ranked.sort(reverse=True)
        kremove = rng.randint(2, max(3, min(10, len(current_sol) // 8 + 2)))
        if rng.random() < 0.35:
            remove = [i for _, i in ranked[:kremove]]
        else:
            limit = min(len(ranked), max(kremove, len(ranked) // 3))
            remove = [i for _, i in rng.sample(ranked[:limit], min(kremove, limit))]
        rset = set(remove)
        base = [i for i in current_sol if i not in rset]
        covered = 0
        for i in base:
            covered |= masks[i]
        repaired = greedy_cover(base, full & ~covered,
                                rng.choice((0.98, 1.05, 1.13, 1.22)),
                                rng.choice((0.0, 0.015, 0.04)))
        if repaired is None:
            continue
        repaired = clean(repaired)
        value = sum(costs[i] for i in repaired)
        if value < best_cost:
            best_cost, best_sol = value, repaired
            current_sol, current_cost = repaired[:], value
        else:
            # A little simulated annealing keeps the neighborhood moving.
            temp = max(8.0, current_cost * 0.004)
            if value < current_cost or (value <= current_cost + temp and rng.random() < 0.35):
                current_sol, current_cost = repaired, value
            elif step % 12 == 0:
                current_sol, current_cost = best_sol[:], best_cost
    return best_sol
