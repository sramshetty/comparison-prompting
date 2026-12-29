import random
import time
import math


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    universe = instance['universe']
    full = (1 << universe) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    by_item = [[] for _ in range(universe)]
    for i, s in enumerate(sets):
        b = 0
        for x in s['items']:
            b |= 1 << x
            by_item[x].append(i)
        masks.append(b)
    for row in by_item:
        row.sort(key=lambda i: costs[i])
    freq = [len(row) for row in by_item]

    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit), 4.0) - 0.22)
    rng = random.Random(714257 + universe + n)

    def greedy(rem, jitter=0.0):
        picked = []
        while rem:
            best = -1
            best_score = -1.0
            for i, m in enumerate(masks):
                gain = (m & rem).bit_count()
                if gain:
                    score = gain / costs[i]
                    if jitter:
                        score *= rng.uniform(1.0 - jitter, 1.0 + jitter)
                    if score > best_score:
                        best_score = score
                        best = i
            if best < 0:
                break
            picked.append(best)
            rem &= ~masks[best]
        return picked

    def weighted_greedy(rem, alpha, beta=1.0, gamma=1.0, noise=0.0):
        weights = [f ** (-alpha) for f in freq]
        gains = [sum(weights[x] for x in s['items'] if (rem >> x) & 1) for s in sets]
        priority = [rng.uniform(1.0-noise, 1.0+noise) if noise else 1.0 for _ in sets]
        picked = []
        while rem:
            best = -1
            best_score = -1.0
            for i, g in enumerate(gains):
                if g > 1e-14:
                    score = (g ** beta) * priority[i] / (costs[i] ** gamma)
                    if score > best_score:
                        best_score = score
                        best = i
            if best < 0:
                break
            picked.append(best)
            newly = masks[best] & rem
            bits = newly
            while bits:
                low = bits & -bits
                x = low.bit_length() - 1
                w = weights[x]
                for i in by_item[x]:
                    gains[i] -= w
                bits ^= low
            rem &= ~masks[best]
        return picked

    def prune(chosen):
        chosen = list(set(chosen))
        cnt = [0] * universe
        for i in chosen:
            for x in sets[i]['items']:
                cnt[x] += 1
        kept = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in sets[i]['items']):
                kept.remove(i)
                for x in sets[i]['items']:
                    cnt[x] -= 1
        return list(kept)

    def objective(sol):
        return sum(costs[i] for i in sol)

    def improve(sol, stop_time):
        sol = prune(sol)
        while time.monotonic() < stop_time:
            chosen = set(sol)
            cnt = [0] * universe
            cover = 0
            for i in sol:
                cover |= masks[i]
                for x in sets[i]['items']:
                    cnt[x] += 1
            if cover != full:
                return sol
            unique = {}
            for i in sol:
                b = 0
                for x in sets[i]['items']:
                    if cnt[x] == 1:
                        b |= 1 << x
                unique[i] = b
            best_save = 0
            move = None
            for c, mc in enumerate(masks):
                if c in chosen:
                    continue
                eligible = []
                for s in sol:
                    u = unique[s]
                    if not (u & ~mc):
                        eligible.append(s)
                        saving = costs[s] - costs[c]
                        if saving > best_save:
                            best_save = saving
                            move = ((s,), (c,))
                if len(eligible) >= 2:
                    eligible.sort(key=lambda x: costs[x], reverse=True)
                    a, b = eligible[0], eligible[1]
                    saving = costs[a] + costs[b] - costs[c]
                    if saving > best_save:
                        best_save = saving
                        move = ((a, b), (c,))
            if time.monotonic() < stop_time:
                for s in sol:
                    target = unique[s]
                    if not target:
                        continue
                    for c, mc in enumerate(masks):
                        if c in chosen or costs[c] >= costs[s] - best_save or not (mc & target):
                            continue
                        left = target & ~mc
                        if not left:
                            saving = costs[s] - costs[c]
                            if saving > best_save:
                                best_save = saving
                                move = ((s,), (c,))
                            continue
                        rare = -1
                        freq_count = n + 1
                        bits = left
                        while bits:
                            low = bits & -bits
                            x = low.bit_length() - 1
                            f = freq[x]
                            if f < freq_count:
                                rare, freq_count = x, f
                                if f <= 1:
                                    break
                            bits ^= low
                        for d in by_item[rare]:
                            if d == c or d in chosen:
                                continue
                            if costs[c] + costs[d] >= costs[s] - best_save:
                                continue
                            if not (left & ~masks[d]):
                                saving = costs[s] - costs[c] - costs[d]
                                if saving > best_save:
                                    best_save = saving
                                    move = ((s,), (c, d))
                                break
                        if time.monotonic() >= stop_time:
                            break
                    if time.monotonic() >= stop_time:
                        break
            if move is None:
                break
            remsets, add = move
            candidate = prune([i for i in sol if i not in remsets] + list(add))
            cv = 0
            for i in candidate:
                cv |= masks[i]
            if cv != full:
                break
            sol = candidate
        return sol

    best_sol = prune(greedy(full))
    best_cost = objective(best_sol)
    current = best_sol[:]
    current_cost = best_cost

    grasp_end = min(deadline, start + max(0.20, (deadline - start) * 0.30))
    alphas = (0.20, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5, 1.8)
    while time.monotonic() < grasp_end:
        if rng.random() < 0.50:
            trial = weighted_greedy(full, rng.choice(alphas), rng.choice((1.0, 1.0, 1.15, 1.25)), rng.choice((0.9, 1.0)), rng.choice((0.0, 0.04, 0.10, 0.18)))
        else:
            trial = greedy(full, rng.choice((0.05, 0.12, 0.22, 0.34, 0.48, 0.65)))
        trial = prune(trial)
        c = objective(trial)
        if c < best_cost:
            best_sol, best_cost = trial, c
            current, current_cost = trial[:], c

    polish_deadline = min(deadline, time.monotonic() + (deadline - time.monotonic()) * 0.16)
    best_sol = improve(best_sol, polish_deadline)
    best_cost = objective(best_sol)
    current, current_cost = best_sol[:], best_cost

    it = 0
    while time.monotonic() < deadline:
        it += 1
        if it % 9 == 1 or rng.random() < 0.10:
            base = best_sol
        else:
            base = current
        k = rng.choices((1, 2, 3, 4, 6, 8, 12), (18, 24, 20, 15, 12, 7, 4))[0]
        k = min(k, max(1, len(base) // 3))
        if rng.random() < 0.35:
            top = sorted(base, key=lambda i: costs[i], reverse=True)[:2 * k]
            removed = rng.sample(top, min(k, len(top)))
        else:
            removed = rng.sample(base, k)
        removed_set = set(removed)
        remain = [i for i in base if i not in removed_set]
        covered = 0
        for i in remain:
            covered |= masks[i]
        rem = full & ~covered
        if rng.random() < 0.35:
            newsets = weighted_greedy(rem, rng.choice((0.35, 0.7, 1.2, 1.6)), rng.choice((1.0, 1.15)), rng.choice((0.9, 1.0)), 0.08)
        else:
            newsets = greedy(rem, rng.choice((0.0, 0.04, 0.08, 0.14, 0.22)))
        trial = prune(remain + newsets)
        c = objective(trial)
        if c < best_cost:
            polished = improve(trial, min(deadline, time.monotonic() + 0.014))
            pc = objective(polished)
            if pc < c:
                trial, c = polished, pc
            best_sol, best_cost = trial, c
            current, current_cost = trial[:], c
        else:
            temperature = max(0.5, best_cost * 0.002)
            if c <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - c) / temperature)):
                current, current_cost = trial, c

    cover = 0
    for i in best_sol:
        cover |= masks[i]
    if cover != full:
        return prune(greedy(full))
    return list(best_sol)
