import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    if n <= 0:
        return []

    masks = []
    costs = []
    by_item = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])
        bits = mask
        while bits:
            b = bits & -bits
            by_item[b.bit_length() - 1].append(j)
            bits ^= b

    full = (1 << n) - 1
    if any(not by_item[x] for x in range(n)):
        return list(range(m))

    rng = random.Random((n * 1000003 + m * 9176) ^ int(time.time_ns() & 0xffffffff))
    started = time.monotonic()
    budget = max(0.05, float(time_limit) * 0.96)
    deadline = started + budget
    rarity = [1.0 + 0.45 / (len(by_item[x]) ** 0.5) for x in range(n)]

    def make_solution(uncovered, chosen, jitter=0.0, weighted=False, forbidden=None, alpha=1.15):
        restricted = forbidden
        while uncovered:
            best = -1
            best_score = float('inf')
            for j, mask in enumerate(masks):
                if restricted is not None and j in restricted:
                    continue
                gainmask = mask & uncovered
                if not gainmask:
                    continue
                if weighted:
                    gain = 0.0
                    b = gainmask
                    while b:
                        q = b & -b
                        gain += rarity[q.bit_length() - 1]
                        b ^= q
                else:
                    gain = gainmask.bit_count()
                score = costs[j] / (gain ** alpha)
                if jitter:
                    score *= 1.0 + rng.uniform(-jitter, jitter)
                if score < best_score:
                    best_score = score
                    best = j
                    best_gainmask = gainmask
            if best < 0:
                if restricted is not None:
                    restricted = None
                    continue
                return False
            chosen.add(best)
            uncovered &= ~best_gainmask
        return True

    def prune(chosen):
        counts = [0] * n
        for j in chosen:
            bits = masks[j]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        for j in sorted(chosen, key=lambda k: costs[k], reverse=True):
            if all(counts[x] > 1 for x in sets[j]['items'] if 0 <= x < n):
                chosen.remove(j)
                for x in sets[j]['items']:
                    if 0 <= x < n:
                        counts[x] -= 1
        return chosen

    def sol_cost(chosen):
        return sum(costs[j] for j in chosen)

    best_sol = None
    best_cost = float('inf')
    alphas = (1.0, 1.10, 1.15, 1.20, 1.25)
    for r in range(80):
        if time.monotonic() >= started + budget * 0.48:
            break
        chosen = set()
        jitter = (0.01, 0.04, 0.08, 0.14)[r % 4]
        if not make_solution(full, chosen, jitter=jitter, weighted=(r % 5 == 4), alpha=alphas[r % len(alphas)]):
            continue
        prune(chosen)
        c = sol_cost(chosen)
        if c < best_cost:
            best_cost, best_sol = c, chosen.copy()

    if best_sol is None:
        chosen = set()
        make_solution(full, chosen)
        best_sol = prune(chosen)
        best_cost = sol_cost(best_sol)

    while time.monotonic() < started + budget * 0.68:
        counts = [0] * n
        for j in best_sol:
            bits = masks[j]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        pass_best = best_cost
        pass_sol = None
        for old in list(best_sol):
            if time.monotonic() >= started + budget * 0.68:
                break
            need = 0
            bits = masks[old]
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] == 1:
                    need |= b
                bits ^= b
            if not need:
                continue
            replacement = -1
            rep_cost = costs[old]
            for j, mask in enumerate(masks):
                if costs[j] < rep_cost and (mask & need) == need:
                    rep_cost, replacement = costs[j], j
            if replacement >= 0:
                cand = best_sol.copy()
                cand.remove(old)
                cand.add(replacement)
                c = best_cost - costs[old] + costs[replacement]
            else:
                cand = best_sol.copy()
                cand.remove(old)
                if not make_solution(need, cand, jitter=0.0, alpha=1.15):
                    continue
                prune(cand)
                c = sol_cost(cand)
            if c < pass_best:
                pass_best, pass_sol = c, cand
        if pass_sol is None:
            break
        best_sol, best_cost = pass_sol, pass_best

    current = best_sol.copy()
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 40 == 0:
            cand = set()
            if make_solution(full, cand, jitter=rng.choice((0.02, 0.06, 0.12)), weighted=(iteration % 80 == 0), alpha=rng.choice(alphas)):
                prune(cand)
            else:
                continue
        else:
            src = current if iteration % 55 else best_sol
            cand = src.copy()
            ordered = list(cand)
            p = rng.random()
            if p < 0.34:
                k = rng.randint(1, min(2, len(ordered)))
            elif p < 0.77:
                k = rng.randint(3, max(3, min(9, len(ordered) // 3)))
            else:
                k = rng.randint(max(1, len(ordered) // 8), max(2, len(ordered) // 3))

            # Often destroy the least productive sets first (cost per uniquely
            # protected element), but retain uniform perturbations for diversity.
            if rng.random() < 0.65:
                counts = [0] * n
                for j in ordered:
                    bits = masks[j]
                    while bits:
                        b = bits & -bits
                        counts[b.bit_length() - 1] += 1
                        bits ^= b
                candidates = list(ordered)
                weights = []
                for j in candidates:
                    bits = masks[j]
                    unique = 0
                    pinned = False
                    while bits:
                        b = bits & -bits
                        x = b.bit_length() - 1
                        if counts[x] == 1:
                            unique += 1
                        if len(by_item[x]) == 1:
                            pinned = True
                        bits ^= b
                    weights.append(0.0 if pinned else costs[j] / (unique + 0.5))
                gone = []
                for _ in range(min(k, len(candidates))):
                    total = sum(weights)
                    if total <= 0:
                        ix = rng.randrange(len(candidates))
                    else:
                        v = rng.random() * total
                        ix = 0
                        for ix, w in enumerate(weights):
                            v -= w
                            if v <= 0:
                                break
                    gone.append(candidates.pop(ix))
                    weights.pop(ix)
            else:
                gone = rng.sample(ordered, min(k, len(ordered)))

            for j in gone:
                cand.remove(j)
            covered = 0
            for j in cand:
                covered |= masks[j]
            uncovered = full & ~covered
            if not make_solution(uncovered, cand, jitter=rng.choice((0.0, 0.025, 0.06, 0.12)), weighted=(rng.random() < 0.12), forbidden=set(gone), alpha=rng.choice(alphas)):
                continue
            prune(cand)

        c = sol_cost(cand)
        if c < best_cost:
            best_cost, best_sol = c, cand.copy()
        if c <= current_cost:
            current, current_cost = cand.copy(), c
        else:
            progress = (time.monotonic() - started) / budget
            temperature = 24.0 * (1.0 - min(1.0, max(0.0, progress))) + 5.0
            if rng.random() < math.exp((current_cost - c) / temperature):
                current, current_cost = cand.copy(), c

    return sorted(best_sol)
