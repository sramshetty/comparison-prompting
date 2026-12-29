import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    masks, costs, items = [], [], []
    cover_sets = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        b = 0
        for x in s['items']:
            b |= 1 << x
            cover_sets[x].append(j)
        masks.append(b)
        costs.append(s['cost'])
        items.append(s['items'])
    full = (1 << n) - 1
    deadline = time.monotonic() + max(0.05, time_limit - 0.18)
    rng = random.Random(8675309)

    def prune(chosen):
        chosen = list(chosen)
        while True:
            counts = [0] * n
            for j in chosen:
                for x in items[j]:
                    counts[x] += 1
            redundant = [j for j in chosen
                         if not any(counts[x] == 1 for x in items[j])]
            if not redundant:
                return chosen
            chosen.remove(max(redundant, key=lambda j: costs[j]))

    def make_greedy(power, noise, trial_cost=None):
        if trial_cost is None:
            trial_cost = costs
        remain = full
        available = [True] * m
        gains = [b.bit_count() for b in masks]
        chosen = []
        while remain:
            opts = []
            minrat = float('inf')
            for j in range(m):
                if available[j] and gains[j] > 0:
                    rat = trial_cost[j] / (gains[j] ** power)
                    if rat < minrat:
                        minrat = rat
                    opts.append((j, rat))
            if not opts:
                return None
            if noise <= 0:
                j = min(opts, key=lambda z: z[1])[0]
            else:
                cutoff = minrat * (1.0 + noise)
                candidates = [j for j, rat in opts if rat <= cutoff]
                j = rng.choice(candidates)
            chosen.append(j)
            available[j] = False
            bits = masks[j] & remain
            while bits:
                bit = bits & -bits
                x = bit.bit_length() - 1
                for q in cover_sets[x]:
                    if available[q]:
                        gains[q] -= 1
                bits ^= bit
            remain &= ~masks[j]
        return prune(chosen)

    def repair_missing(missing, in_solution, power):
        rem = missing
        repair = []
        best_single = None
        initial_gains = {}
        bits = rem
        while bits:
            bit = bits & -bits
            x = bit.bit_length() - 1
            for q in cover_sets[x]:
                if q not in in_solution:
                    initial_gains[q] = initial_gains.get(q, 0) + 1
            bits ^= bit
        if not initial_gains:
            return None
        need = missing.bit_count()
        singles = [q for q, g in initial_gains.items() if g == need]
        if singles:
            best_single = min(singles, key=lambda q: costs[q])

        while rem:
            gains = {}
            bits = rem
            while bits:
                bit = bits & -bits
                x = bit.bit_length() - 1
                for q in cover_sets[x]:
                    if q not in in_solution:
                        gains[q] = gains.get(q, 0) + 1
                bits ^= bit
            if not gains:
                return [best_single] if best_single is not None else None
            pick = min(gains, key=lambda q: costs[q] / (gains[q] ** power))
            repair.append(pick)
            rem &= ~masks[pick]
        if best_single is not None and costs[best_single] < sum(costs[q] for q in repair):
            return [best_single]
        return repair

    def improve(chosen):
        chosen = list(chosen)
        while time.monotonic() < deadline:
            in_solution = set(chosen)
            counts = [0] * n
            for j in chosen:
                for x in items[j]:
                    counts[x] += 1
            unique = {}
            for j in chosen:
                b = 0
                for x in items[j]:
                    if counts[x] == 1:
                        b |= 1 << x
                unique[j] = b

            best_group = None
            best_repair = None
            best_saving = 0
            for j in chosen:
                missing = unique[j]
                if not missing:
                    continue
                power = rng.choice((1.0, 1.15, 1.3))
                repair = repair_missing(missing, in_solution, power)
                if repair is not None:
                    saving = costs[j] - sum(costs[q] for q in repair)
                    if saving > best_saving:
                        best_saving, best_group, best_repair = saving, (j,), repair

            if best_group is None and time.monotonic() < deadline:
                rough_adds = []
                for q in range(m):
                    if q in in_solution:
                        continue
                    group = [j for j in chosen
                             if unique[j] and (unique[j] & ~masks[q]) == 0]
                    if len(group) < 2:
                        continue
                    group_set = set(group)
                    group_mask = 0
                    outside_mask = 0
                    for j in group:
                        group_mask |= masks[j]
                    for j in chosen:
                        if j not in group_set:
                            outside_mask |= masks[j]
                    missing = group_mask & ~outside_mask
                    saving = sum(costs[j] for j in group) - costs[q]
                    if saving > 0:
                        rough_adds.append((saving, q))
                    if missing & ~masks[q]:
                        continue
                    if saving > best_saving:
                        best_saving, best_group, best_repair = saving, tuple(group), [q]
                if best_group is None and rough_adds:
                    rough_adds.sort(reverse=True)
                    for _, q in rough_adds[:25]:
                        trial = prune(chosen + [q])
                        trial_cost = sum(costs[x] for x in trial)
                        saving = sum(costs[x] for x in chosen) - trial_cost
                        if q in trial and saving > best_saving:
                            removed = tuple(x for x in chosen if x not in set(trial))
                            best_saving, best_group, best_repair = saving, removed, [q]

            if best_group is None and time.monotonic() < deadline:
                for group_size, samples, limit in ((2, 350, 80), (3, 700, 160), (4, 900, 150)):
                    if len(chosen) < group_size:
                        continue
                    candidates = []
                    seen = set()
                    for _ in range(samples):
                        if time.monotonic() >= deadline:
                            break
                        group = tuple(sorted(rng.sample(chosen, group_size)))
                        if group in seen:
                            continue
                        seen.add(group)
                        group_set = set(group)
                        group_mask = 0
                        for j in group:
                            group_mask |= masks[j]
                        outside_mask = 0
                        for j in chosen:
                            if j not in group_set:
                                outside_mask |= masks[j]
                        missing = group_mask & ~outside_mask
                        if missing:
                            metric = sum(costs[j] for j in group) / missing.bit_count()
                            candidates.append((metric, group, missing))
                    candidates.sort(reverse=True, key=lambda z: z[0])
                    for _, group, missing in candidates[:limit]:
                        if time.monotonic() >= deadline:
                            break
                        power = rng.choice((1.0, 1.15, 1.3))
                        repair = repair_missing(missing, in_solution, power)
                        if repair is None:
                            continue
                        saving = sum(costs[j] for j in group) - sum(costs[q] for q in repair)
                        if saving > best_saving:
                            best_saving, best_group, best_repair = saving, group, repair
            if best_group is None:
                break
            remove = set(best_group)
            chosen = [j for j in chosen if j not in remove]
            chosen.extend(best_repair)
            chosen = prune(chosen)
        return chosen

    def random_parameters(run):
        if run == 1:
            return 1.15, 0.0, None
        if run % 6 == 0:
            power = rng.choice((1.0, 1.1, 1.2, 1.3))
            sigma = rng.choice((0.01, 0.02, 0.03))
            perturbed = [c * math.exp(rng.gauss(0.0, sigma)) for c in costs]
            return power, 0.0, perturbed
        if run % 7 == 0:
            return rng.choice((0.95, 1.0, 1.1, 1.2, 1.3)), 0.0, None
        return rng.choice((0.95, 1.0, 1.08, 1.15, 1.22, 1.3, 1.38)), rng.uniform(0.025, 0.17), None

    pool, pool_keys = [], set()
    best, best_cost = None, float('inf')
    construction_end = time.monotonic() + max(0.25, (deadline - time.monotonic()) * 0.42)
    run = 0
    while time.monotonic() < construction_end:
        run += 1
        power, noise, trial_cost = random_parameters(run)
        candidate = make_greedy(power, noise, trial_cost)
        if candidate is None:
            continue
        c = sum(costs[j] for j in candidate)
        key = tuple(sorted(candidate))
        if key in pool_keys:
            continue
        pool_keys.add(key)
        pool.append((c, candidate))
        pool.sort(key=lambda z: z[0])
        if len(pool) > 14:
            removed = pool.pop()
            pool_keys.discard(tuple(sorted(removed[1])))
        if c < best_cost:
            best, best_cost = candidate, c

    if not pool and best is None:
        best = make_greedy(1.0, 0.0)

    for _, candidate in pool:
        if time.monotonic() >= deadline:
            break
        result = improve(candidate)
        c = sum(costs[j] for j in result)
        if c < best_cost:
            best, best_cost = result, c

    while time.monotonic() < deadline:
        run += 1
        power, noise, trial_cost = random_parameters(run)
        candidate = make_greedy(power, noise, trial_cost)
        if candidate is None:
            continue
        c = sum(costs[j] for j in candidate)
        if c > best_cost + 250:
            continue
        result = improve(candidate)
        c = sum(costs[j] for j in result)
        if c < best_cost:
            best, best_cost = result, c

    return best if best is not None else list(range(m))
