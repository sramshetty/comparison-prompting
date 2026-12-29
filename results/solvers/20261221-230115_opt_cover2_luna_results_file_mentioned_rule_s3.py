import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []

    masks = []
    costs = []
    sizes = []
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
        costs.append(max(0, s['cost']))
        sizes.append(mask.bit_count())

    full = (1 << n) - 1
    representatives = {}
    for i, mask in enumerate(masks):
        if mask and (mask not in representatives or costs[i] < costs[representatives[mask]]):
            representatives[mask] = i
    candidates = list(representatives.values())

    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)
    start = time.monotonic()
    limit = max(0.05, float(time_limit))
    greedy_deadline = start + max(0.05, limit * 0.70)
    hard_deadline = start + max(0.05, limit - 0.25)

    def greedy(alpha, scales, selected=None, uncovered=None):
        if selected is None:
            selected = []
            uncovered = full
        else:
            selected = list(selected)
        selected_flag = bytearray(m)
        for i in selected:
            selected_flag[i] = 1
        while uncovered:
            best = -1
            best_score = float('inf')
            for i in candidates:
                if selected_flag[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    score = scales[i] * costs[i] / (gain ** alpha)
                    if score < best_score:
                        best_score = score
                        best = i
            if best < 0:
                return None
            selected.append(best)
            selected_flag[best] = 1
            uncovered &= ~masks[best]
        return selected

    def cost_of(chosen):
        return sum(costs[i] for i in chosen)

    def prune(chosen):
        chosen = list(chosen)
        counts = [0] * n
        for i in chosen:
            for x in sets[i]['items']:
                if 0 <= x < n:
                    counts[x] += 1
        chosen.sort(key=lambda i: costs[i], reverse=True)
        kept = []
        for i in chosen:
            if all(counts[x] > 1 for x in sets[i]['items'] if 0 <= x < n):
                for x in sets[i]['items']:
                    if 0 <= x < n:
                        counts[x] -= 1
            else:
                kept.append(i)
        return kept

    best = greedy(1.2, [1.0] * m)
    if best is None:
        return list(range(m))
    best = prune(best)
    best_cost = cost_of(best)

    seed_pool = sorted(candidates, key=lambda i: costs[i] / (max(1, sizes[i]) ** 1.2))
    seed_pool = seed_pool[:max(20, len(seed_pool) // 5)]
    trial = 0
    while time.monotonic() < greedy_deadline:
        trial += 1
        alpha = rng.uniform(1.02, 1.52)
        noise = rng.uniform(0.01, 0.11)
        scales = [math.exp(rng.uniform(-noise, noise)) for _ in range(m)]
        seed = rng.choice(seed_pool) if trial % 5 == 0 else -1
        if seed >= 0:
            sol = greedy(alpha, scales, [seed], full & ~masks[seed])
        else:
            sol = greedy(alpha, scales)
        if sol is not None:
            sol = prune(sol)
            c = cost_of(sol)
            if c < best_cost:
                best, best_cost = sol, c

    if time.monotonic() < hard_deadline:
        counts = [0] * n
        for i in best:
            for x in sets[i]['items']:
                if 0 <= x < n:
                    counts[x] += 1
        once = 0
        for x, c in enumerate(counts):
            if c == 1:
                once |= 1 << x
        selected_flag = bytearray(m)
        for i in best:
            selected_flag[i] = 1
        best_change = None
        best_saving = 0
        for removed in sorted(best, key=lambda i: costs[i], reverse=True):
            if time.monotonic() >= hard_deadline:
                break
            rem = masks[removed] & once
            if not rem:
                best_change = (removed, [])
                best_saving = costs[removed] + 1
                continue
            patch = []
            patch_flag = bytearray(m)
            patch_cost = 0
            while rem:
                bi = -1
                best_ratio = float('inf')
                for i in candidates:
                    if selected_flag[i] or patch_flag[i]:
                        continue
                    gain = (masks[i] & rem).bit_count()
                    if gain:
                        ratio = costs[i] / gain
                        if ratio < best_ratio:
                            best_ratio, bi = ratio, i
                if bi < 0:
                    break
                patch.append(bi)
                patch_flag[bi] = 1
                patch_cost += costs[bi]
                if patch_cost >= costs[removed]:
                    break
                rem &= ~masks[bi]
            if not rem and patch_cost < costs[removed]:
                saving = costs[removed] - patch_cost
                if saving > best_saving:
                    best_saving = saving
                    best_change = (removed, patch)
        if best_change is not None:
            removed, patch = best_change
            best = [i for i in best if i != removed] + patch
            best = prune(best)
            best_cost = cost_of(best)

    current = list(best)
    current_cost = cost_of(current)
    while time.monotonic() < hard_deadline:
        k = rng.randint(2, max(2, min(18, len(current) // 5 + 2)))
        remove = set(rng.sample(current, min(k, len(current))))
        retained = [i for i in current if i not in remove]
        covered = 0
        for i in retained:
            covered |= masks[i]
        uncovered = full & ~covered
        if not uncovered:
            trial_sol = prune(retained)
        else:
            noise = rng.uniform(0.0, 0.08)
            scales = [math.exp(rng.uniform(-noise, noise)) for _ in range(m)]
            trial_sol = greedy(rng.uniform(1.05, 1.4), scales, retained, uncovered)
            if trial_sol is None:
                continue
            trial_sol = prune(trial_sol)
        c = cost_of(trial_sol)
        if c < best_cost:
            best, best_cost = trial_sol, c
            current, current_cost = list(best), best_cost
        elif c <= current_cost * 1.02 and rng.random() < 0.08:
            current, current_cost = trial_sol, c
        if time.monotonic() >= hard_deadline:
            break

    return best
