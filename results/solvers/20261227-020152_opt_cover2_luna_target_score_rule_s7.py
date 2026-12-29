import time
import random


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    full = (1 << n) - 1
    masks = []
    costs = [s['cost'] for s in sets]
    for s in sets:
        b = 0
        for x in s['items']:
            b |= 1 << x
        masks.append(b)

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cnt = [0] * n
        for i in chosen:
            for x in sets[i]['items']:
                cnt[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in sets[i]['items']):
                for x in sets[i]['items']:
                    cnt[x] -= 1
                chosen.remove(i)
        return chosen, cnt

    def greedy(power, seed, noise):
        rng = random.Random(seed)
        mult = [rng.uniform(1.0-noise, 1.0+noise) for _ in range(m)]
        covered = 0
        remaining = set(range(m))
        chosen = []
        while covered != full:
            best = float('inf')
            bi = -1
            randomized = noise > 0 and rng.random() < 0.3
            opts = [] if randomized else None
            for i in remaining:
                gain = (masks[i] & ~covered).bit_count()
                if gain:
                    val = costs[i] * mult[i] / (gain ** power)
                    if val < best:
                        best = val
                        bi = i
                    if randomized:
                        opts.append((val, i))
            if bi < 0:
                return None
            if randomized:
                near = [i for v, i in opts if v <= best * (1.0 + noise * 0.8)]
                bi = rng.choice(near)
            chosen.append(bi)
            remaining.remove(bi)
            covered |= masks[bi]
        return chosen

    def repair(kept, holes, power):
        if holes == 0:
            return kept
        taken = set(kept)
        got = 0
        added = []
        while got != holes:
            need = holes & ~got
            best = float('inf')
            bi = -1
            for i in range(m):
                if i in taken:
                    continue
                gain = (masks[i] & need).bit_count()
                if gain:
                    score = costs[i] / (gain ** power)
                    if score < best:
                        best, bi = score, i
            if bi < 0:
                return None
            taken.add(bi)
            added.append(bi)
            got |= masks[bi]
        return kept + added

    start = time.monotonic()
    deadline = start + max(.02, time_limit * .96)
    rng = random.Random(82923)
    best, _ = prune(greedy(1.0, 0, 0.0))
    best_cost = sum(costs[i] for i in best)

    # Diversified, near-greedy complete covers.
    restart_end = start + (deadline-start) * .99
    seed = 1
    while time.monotonic() < restart_end:
        power = rng.uniform(0.90, 1.35)
        noise = rng.choice((0.0, 0.01, 0.025, 0.05, 0.08, 0.12))
        cand = greedy(power, seed, noise)
        seed += 1
        if cand:
            cand, _ = prune(cand)
            value = sum(costs[i] for i in cand)
            if value < best_cost:
                best, best_cost = cand, value

    # Ruin-and-recreate allows several incumbent sets to be exchanged jointly.
    current = list(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        k = rng.choices((2, 3, 4, 5, 7, 9, 12), (18, 22, 20, 17, 12, 7, 4))[0]
        if k >= len(current):
            k = max(1, len(current) // 4)
        if rng.random() < 0.60:
            cnt = [0] * n
            for j in current:
                for x in sets[j]['items']:
                    cnt[x] += 1
            quality = []
            for j in current:
                unique = sum(1 for x in sets[j]['items'] if cnt[x] == 1)
                quality.append((costs[j] / max(1, unique), j))
            quality.sort(reverse=True)
            pool = [j for _, j in quality[:max(k, min(len(current), 2*k))]]
            removed = rng.sample(pool, min(k, len(pool)))
        else:
            removed = rng.sample(current, min(k, len(current)))
        removed_set = set(removed)
        kept = [j for j in current if j not in removed_set]
        covered = 0
        for j in kept:
            covered |= masks[j]
        cand = repair(kept, full & ~covered,
                      rng.choice((1.0, 1.08, 1.16, 1.24, 1.32)))
        if cand is None:
            continue
        cand, _ = prune(cand)
        value = sum(costs[i] for i in cand)
        if value < best_cost:
            best, best_cost = cand, value
        if value < current_cost or (value == current_cost and rng.random() < 0.15):
            current, current_cost = cand, value
        elif iteration % 100 == 0 and best_cost < current_cost:
            current, current_cost = list(best), best_cost

    return best
