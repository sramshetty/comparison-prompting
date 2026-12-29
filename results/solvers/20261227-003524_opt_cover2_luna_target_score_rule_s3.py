import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for arr in items:
        mask = 0
        for x in arr:
            mask |= 1 << x
        masks.append(mask)

    deadline = time.monotonic() + max(0.05, min(float(time_limit), 3.72))
    rng = random.Random(918273 + n + m)

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        while True:
            changed = False
            chosen.sort(key=lambda i: costs[i], reverse=True)
            for i in chosen[:]:
                if all(counts[x] > 1 for x in items[i]):
                    for x in items[i]:
                        counts[x] -= 1
                    chosen.remove(i)
                    changed = True
            if not changed:
                return chosen

    def is_valid(chosen):
        cover = 0
        for i in chosen:
            cover |= masks[i]
        return cover == full

    def greedy(noise=None, power=1.0):
        left = full
        chosen = []
        present = bytearray(m)
        while left:
            bi = -1
            bv = -1.0
            for i, mask in enumerate(masks):
                if present[i]:
                    continue
                gain = (mask & left).bit_count()
                if gain:
                    score = gain ** power / (costs[i] * (noise[i] if noise is not None else 1.0))
                    if score > bv:
                        bv, bi = score, i
            if bi < 0:
                return chosen
            chosen.append(bi)
            present[bi] = 1
            left &= ~masks[bi]
        return prune(chosen)

    best = None
    best_cost = float('inf')
    powers = (1.0, 1.1, 1.18, 1.23, 1.25, 1.3, 1.35, 1.05, 1.16, 1.22)
    sigmas = (0.01, 0.025, 0.05, 0.075, 0.10)
    for run in range(80):
        if time.monotonic() >= deadline - 1.05:
            break
        sigma = sigmas[run % len(sigmas)]
        noise = [rng.lognormvariate(0.0, sigma) for _ in range(m)]
        sol = greedy(noise, powers[run % len(powers)])
        c = sum(costs[i] for i in sol)
        if c < best_cost:
            best, best_cost = sol, c
    if best is None:
        best = greedy()
        best_cost = sum(costs[i] for i in best)

    # Improve by one-set exchanges and small destroy/recreate neighborhoods.
    while time.monotonic() < deadline - 0.04:
        counts = [0] * n
        for i in best:
            for x in items[i]:
                counts[x] += 1
        unique = {}
        for i in best:
            u = 0
            for x in items[i]:
                if counts[x] == 1:
                    u |= 1 << x
            unique[i] = u

        chosen_set = set(best)
        best_trial = None
        trial_cost = best_cost
        # A new set can replace one or more chosen sets if it covers their
        # exclusive elements. Check the actual trial cover as well, as overlaps
        # among removed sets may otherwise make the replacement unsafe.
        for j in range(m):
            if j in chosen_set:
                continue
            removed = [i for i in best if unique[i] & ~masks[j] == 0]
            if not removed or sum(costs[i] for i in removed) <= costs[j]:
                continue
            remset = set(removed)
            trial = prune([i for i in best if i not in remset] + [j])
            if not is_valid(trial):
                continue
            c = sum(costs[i] for i in trial)
            if c < trial_cost:
                best_trial, trial_cost = trial, c
        if best_trial is not None:
            best, best_cost = best_trial, trial_cost
            continue

        order = sorted(best, key=lambda i: costs[i], reverse=True)
        cand = order[:min(36, len(order))]
        count2 = 0
        count3 = 0
        for x, v in enumerate(counts):
            if v == 2:
                count2 |= 1 << x
            elif v == 3:
                count3 |= 1 << x

        improved = False
        pair_trials = 0
        for ai in range(len(cand)):
            if time.monotonic() >= deadline - 0.10 or pair_trials >= 140:
                break
            i = cand[ai]
            for j in cand[ai + 1:]:
                pair_trials += 1
                if pair_trials > 140 or time.monotonic() >= deadline - 0.10:
                    break
                # Items covered only by this pair become uncovered upon removal.
                missing = unique[i] | unique[j] | (masks[i] & masks[j] & count2)
                if not missing:
                    continue
                trial = [q for q in best if q != i and q != j]
                present = bytearray(m)
                for q in trial:
                    present[q] = 1
                left = missing
                while left:
                    bi = -1
                    bv = -1.0
                    for q, mask in enumerate(masks):
                        if present[q] or q == i or q == j:
                            continue
                        gain = (mask & left).bit_count()
                        if gain:
                            val = gain / costs[q]
                            if val > bv:
                                bv, bi = val, q
                    if bi < 0:
                        break
                    trial.append(bi)
                    present[bi] = 1
                    left &= ~masks[bi]
                if left:
                    continue
                trial = prune(trial)
                if not is_valid(trial):
                    continue
                c = sum(costs[q] for q in trial)
                if c < best_cost:
                    best, best_cost = trial, c
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Three-set ejection is useful when the best replacement requires more
        # than two existing sets to change.
        triple = order[:min(13, len(order))]
        triple_trials = 0
        for ai in range(len(triple)):
            if time.monotonic() >= deadline - 0.10 or triple_trials >= 60:
                break
            i = triple[ai]
            for bj in range(ai + 1, len(triple)):
                j = triple[bj]
                for ck in range(bj + 1, len(triple)):
                    triple_trials += 1
                    if triple_trials > 60 or time.monotonic() >= deadline - 0.10:
                        break
                    k = triple[ck]
                    missing = (unique[i] | unique[j] | unique[k] |
                               (masks[i] & masks[j] & count2) |
                               (masks[i] & masks[k] & count2) |
                               (masks[j] & masks[k] & count2) |
                               (masks[i] & masks[j] & masks[k] & count3))
                    if not missing:
                        continue
                    trial = [q for q in best if q != i and q != j and q != k]
                    present = bytearray(m)
                    for q in trial:
                        present[q] = 1
                    left = missing
                    while left:
                        bi = -1
                        bv = -1.0
                        for q, mask in enumerate(masks):
                            if present[q] or q == i or q == j or q == k:
                                continue
                            gain = (mask & left).bit_count()
                            if gain:
                                val = gain / costs[q]
                                if val > bv:
                                    bv, bi = val, q
                        if bi < 0:
                            break
                        trial.append(bi)
                        present[bi] = 1
                        left &= ~masks[bi]
                    if left:
                        continue
                    trial = prune(trial)
                    if not is_valid(trial):
                        continue
                    c = sum(costs[q] for q in trial)
                    if c < best_cost:
                        best, best_cost = trial, c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            # Randomized larger destroy/recreate trials escape fixed small-swap
            # local minima. Only strictly cheaper repaired covers are retained.
            source = order[:max(12, (4 * len(order)) // 5)]
            for _ in range(100):
                if time.monotonic() >= deadline - 0.035:
                    break
                kremove = rng.randint(2, min(9, len(source)))
                removed = set(rng.sample(source, kremove))
                trial = [q for q in best if q not in removed]
                present = bytearray(m)
                cover = 0
                for q in trial:
                    present[q] = 1
                    cover |= masks[q]
                left = full & ~cover
                noise = [rng.lognormvariate(0.0, 0.12) for _ in range(m)]
                while left:
                    bi = -1
                    bv = -1.0
                    for q, mask in enumerate(masks):
                        if present[q]:
                            continue
                        gain = (mask & left).bit_count()
                        if gain:
                            val = gain / (costs[q] * noise[q])
                            if val > bv:
                                bv, bi = val, q
                    if bi < 0:
                        break
                    trial.append(bi)
                    present[bi] = 1
                    left &= ~masks[bi]
                if left:
                    continue
                trial = prune(trial)
                c = sum(costs[q] for q in trial)
                if c < best_cost:
                    best, best_cost = trial, c
                    improved = True
                    break
            if not improved:
                break

    if not is_valid(best):
        return greedy()
    return best
