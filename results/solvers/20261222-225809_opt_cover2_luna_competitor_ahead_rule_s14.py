import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    deadline = time.monotonic() + max(0.15, min(float(time_limit), 4.0) - 0.10)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    incidence = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        mask = 0
        for x in s['items']:
            mask |= 1 << x
            incidence[x].append(j)
        masks.append(mask)

    rng = random.Random(191837)
    best = None
    best_cost = float('inf')

    def build(alpha):
        uncovered = full
        selected = []
        in_sol = [False] * m
        while uncovered:
            best_ratio = float('inf')
            options = []
            for j, mask in enumerate(masks):
                if in_sol[j]:
                    continue
                gain = (mask & uncovered).bit_count()
                if not gain:
                    continue
                ratio = costs[j] / gain
                if ratio < best_ratio:
                    best_ratio, options = ratio, [j]
                elif alpha and ratio <= best_ratio * (1 + alpha):
                    options.append(j)
            if not options:
                return None
            if alpha and len(options) > 1:
                j = min(options, key=lambda q: costs[q] / (masks[q] & uncovered).bit_count()) if rng.random() < 0.25 else rng.choice(options)
            else:
                j = options[0]
            selected.append(j)
            in_sol[j] = True
            uncovered &= ~masks[j]
        return selected

    def compact(selected):
        counts = [0] * n
        chosen = [False] * m
        for j in selected:
            chosen[j] = True
            for x in sets[j]['items']:
                counts[x] += 1
        for j in sorted(selected, key=lambda q: costs[q], reverse=True):
            if all(counts[x] > 1 for x in sets[j]['items']):
                chosen[j] = False
                for x in sets[j]['items']:
                    counts[x] -= 1
        return [j for j in range(m) if chosen[j]], counts, chosen

    def candidates_for(holes, chosen, old=-1):
        # Use only sets touching the uncovered items.
        cand = set()
        bits = holes
        while bits:
            bit = bits & -bits
            cand.update(incidence[bit.bit_length() - 1])
            bits ^= bit
        if old >= 0:
            cand.discard(old)
        return [j for j in cand if not chosen[j]]

    def repair(holes, candidate_ids, bound, random_alpha=0.0):
        left = holes
        replacement = []
        total = 0
        while left:
            top = float('inf')
            options = []
            for j in candidate_ids:
                gain = (masks[j] & left).bit_count()
                if gain:
                    ratio = costs[j] / gain
                    if ratio < top:
                        top, options = ratio, [j]
                    elif random_alpha and ratio <= top * (1 + random_alpha):
                        options.append(j)
            if not options:
                return None
            winner = rng.choice(options) if random_alpha and len(options) > 1 else options[0]
            total += costs[winner]
            if total >= bound:
                return None
            replacement.append(winner)
            left &= ~masks[winner]
        return replacement, total

    def improve(selected, counts, chosen, stop_time, rounds=2):
        for _ in range(rounds):
            if time.monotonic() >= stop_time:
                break
            changed = False
            order = sorted((j for j in range(m) if chosen[j]), key=lambda q: costs[q], reverse=True)
            for old in order:
                if time.monotonic() >= stop_time:
                    return [j for j in range(m) if chosen[j]]
                if not chosen[old]:
                    continue
                holes = 0
                for x in sets[old]['items']:
                    if counts[x] == 1:
                        holes |= 1 << x
                if not holes:
                    chosen[old] = False
                    for x in sets[old]['items']:
                        counts[x] -= 1
                    changed = True
                    continue
                cand = candidates_for(holes, chosen, old)
                ans = repair(holes, cand, costs[old])
                if ans is None:
                    continue
                replacement, _ = ans
                chosen[old] = False
                for x in sets[old]['items']:
                    counts[x] -= 1
                for j in replacement:
                    chosen[j] = True
                    for x in sets[j]['items']:
                        counts[x] += 1
                changed = True
            if not changed:
                break
        return [j for j in range(m) if chosen[j]]

    def perturb(current, remove_count, alpha):
        selected = list(current)
        # Remove sets with probability biased toward larger costs.
        weights = [max(1, costs[j]) for j in selected]
        for _ in range(min(remove_count, len(selected))):
            r = rng.random() * sum(weights)
            acc = 0
            pos = 0
            for pos, w in enumerate(weights):
                acc += w
                if acc >= r:
                    break
            selected.pop(pos)
            weights.pop(pos)
        counts = [0] * n
        chosen = [False] * m
        for j in selected:
            chosen[j] = True
            for x in sets[j]['items']:
                counts[x] += 1
        uncovered = 0
        for x, c in enumerate(counts):
            if c == 0:
                uncovered |= 1 << x
        while uncovered:
            top = float('inf')
            options = []
            for j, mask in enumerate(masks):
                if chosen[j]:
                    continue
                gain = (mask & uncovered).bit_count()
                if not gain:
                    continue
                ratio = costs[j] / gain
                if ratio < top:
                    top, options = ratio, [j]
                elif alpha and ratio <= top * (1 + alpha):
                    options.append(j)
            if not options:
                return list(current)
            j = rng.choice(options) if alpha and len(options) > 1 else options[0]
            chosen[j] = True
            for x in sets[j]['items']:
                counts[x] += 1
            uncovered &= ~masks[j]
        return [j for j in range(m) if chosen[j]]

    def pair_improve(selected, stop_time):
        selected, counts, chosen = compact(selected)
        order = sorted((j for j in range(m) if chosen[j]), key=lambda q: costs[q], reverse=True)
        for _ in range(2):
            one = two = 0
            for x, c in enumerate(counts):
                if c == 1:
                    one |= 1 << x
                elif c == 2:
                    two |= 1 << x
            accepted = False
            for ai, i in enumerate(order):
                if not chosen[i]:
                    continue
                for j in order[ai + 1:]:
                    if time.monotonic() >= stop_time:
                        return [q for q in range(m) if chosen[q]]
                    if not chosen[j]:
                        continue
                    holes = (masks[i] | masks[j]) & one
                    holes |= masks[i] & masks[j] & two
                    if not holes:
                        replacement = []
                    else:
                        cand = candidates_for(holes, chosen)
                        ans = repair(holes, cand, costs[i] + costs[j])
                        if ans is None:
                            continue
                        replacement, _ = ans
                    chosen[i] = chosen[j] = False
                    for x in sets[i]['items']:
                        counts[x] -= 1
                    for x in sets[j]['items']:
                        counts[x] -= 1
                    for q in replacement:
                        chosen[q] = True
                        for x in sets[q]['items']:
                            counts[x] += 1
                    accepted = True
                    break
                if accepted:
                    break
            if not accepted:
                break
            order = sorted((q for q in range(m) if chosen[q]), key=lambda q: costs[q], reverse=True)
        return [q for q in range(m) if chosen[q]]

    alphas = [0.0, 0.025, 0.06, 0.12, 0.20]
    run = 0
    while time.monotonic() < deadline - 1.80:
        alpha = alphas[run] if run < len(alphas) else rng.choice((0.02, 0.05, 0.09, 0.15))
        raw = build(alpha)
        run += 1
        if raw is None:
            continue
        selected, counts, chosen = compact(raw)
        selected = improve(selected, counts, chosen, deadline - 1.65, rounds=2)
        value = sum(costs[j] for j in selected)
        if value < best_cost:
            best_cost = value
            best = selected

    if best is None:
        best = compact(build(0.0) or list(range(m)))[0]
        best_cost = sum(costs[j] for j in best)

    # Large-neighborhood search changes several sets at once.
    current = list(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline - 0.38:
        iteration += 1
        k = rng.randint(3, max(4, min(20, len(current) // 6)))
        cand = perturb(current, k, rng.choice((0.0, 0.02, 0.05, 0.08)))
        cand, counts, chosen = compact(cand)
        value = sum(costs[j] for j in cand)
        if value < best_cost:
            cand = improve(cand, counts, chosen, deadline - 0.33, rounds=1)
            value = sum(costs[j] for j in cand)
            if value < best_cost:
                best, best_cost = cand, value
        temp = 14.0
        if value <= current_cost or rng.random() < math.exp((current_cost - value) / temp):
            current, current_cost = cand, value

    if time.monotonic() < deadline - 0.08:
        best = pair_improve(best, deadline - 0.06)
    return best
