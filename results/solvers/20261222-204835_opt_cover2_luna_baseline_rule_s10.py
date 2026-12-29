import math
import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = len(sets)
    u = instance['universe']
    full = (1 << u) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        m = 0
        for x in s['items']:
            if 0 <= x < u:
                m |= 1 << x
        masks.append(m)

    best_for_mask = {}
    for i, m in enumerate(masks):
        if m and (m not in best_for_mask or costs[i] < costs[best_for_mask[m]]):
            best_for_mask[m] = i
    eligible = list(best_for_mask.values())

    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) - 0.12)
    rng = random.Random(782369 + u + n)
    best_sol = None
    best_cost = float('inf')

    def prune(chosen):
        counts = [0] * u
        for i in chosen:
            m = masks[i]
            while m:
                bit = m & -m
                counts[bit.bit_length() - 1] += 1
                m ^= bit
        out = []
        for i in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if all(counts[x] > 1 for x in sets[i]['items']):
                for x in sets[i]['items']:
                    counts[x] -= 1
            else:
                out.append(i)
        return out

    # Randomized greedy constructions provide a strong initial incumbent.
    attempt = 0
    while time.monotonic() < deadline and (attempt < 2 or best_sol is None):
        attempt += 1
        jitter = 0.0 if attempt == 1 else (0.025 if attempt < 4 else 0.07)
        power = (0.70, 1.0, 0.85, 0.75, 0.9)[(attempt - 1) % 5]
        denominator = [c ** power for c in costs]
        factors = [1.0] * n
        if jitter:
            for i in eligible:
                factors[i] = 1.0 + rng.uniform(-jitter, jitter)
        uncovered = full
        chosen = []
        while uncovered:
            bi = -1
            bscore = -1.0
            for i in eligible:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    score = gain / denominator[i] * factors[i]
                    if score > bscore:
                        bi, bscore = i, score
            if bi < 0:
                return list(range(n))
            chosen.append(bi)
            uncovered &= ~masks[bi]
        chosen = prune(chosen)
        c = sum(costs[i] for i in chosen)
        if c < best_cost:
            best_sol, best_cost = chosen, c
        if attempt >= 100:
            break

    if best_sol is None:
        return list(range(n))

    # Single-set removal and greedy repair, allowing exchanges by one or more sets.
    chosen = list(best_sol)
    while time.monotonic() < deadline:
        chosen_set = set(chosen)
        counts = [0] * u
        for i in chosen:
            m = masks[i]
            while m:
                bit = m & -m
                counts[bit.bit_length() - 1] += 1
                m ^= bit
        replacement = None
        saving_best = 0
        for removed in chosen:
            if time.monotonic() >= deadline:
                break
            holes = 0
            m = masks[removed]
            while m:
                bit = m & -m
                if counts[bit.bit_length() - 1] == 1:
                    holes |= bit
                m ^= bit
            if not holes:
                saving = costs[removed]
                if saving > saving_best:
                    saving_best, replacement = saving, (removed, [])
                continue
            direct = None
            for j in eligible:
                if j not in chosen_set and costs[j] < costs[removed] and (holes & ~masks[j]) == 0:
                    if direct is None or costs[j] < costs[direct]:
                        direct = j
            if direct is not None:
                saving = costs[removed] - costs[direct]
                if saving > saving_best:
                    saving_best, replacement = saving, (removed, [direct])
                continue
            rem = holes
            additions = []
            added_cost = 0
            unavailable = chosen_set.copy()
            unavailable.add(removed)
            while rem and added_cost < costs[removed]:
                bj, bscore = -1, -1.0
                for j in eligible:
                    if j in unavailable or costs[j] + added_cost >= costs[removed]:
                        continue
                    gain = (masks[j] & rem).bit_count()
                    if gain:
                        score = gain / (costs[j] ** 0.7)
                        if score > bscore:
                            bj, bscore = j, score
                if bj < 0:
                    break
                additions.append(bj)
                unavailable.add(bj)
                added_cost += costs[bj]
                rem &= ~masks[bj]
            if not rem and added_cost < costs[removed]:
                saving = costs[removed] - added_cost
                if saving > saving_best:
                    saving_best, replacement = saving, (removed, additions)
        if replacement is None:
            break
        removed, additions = replacement
        chosen.remove(removed)
        chosen.extend(additions)

    chosen = prune(chosen)
    chosen_cost = sum(costs[i] for i in chosen)
    if chosen_cost < best_cost:
        best_sol, best_cost = list(chosen), chosen_cost

    # Sampled 2-set exchanges complement single-set replacements.
    pair_deadline = min(deadline - 0.45, time.monotonic() + 0.85)
    while len(chosen) > 2 and time.monotonic() < pair_deadline:
        counts = [0] * u
        for i in chosen:
            m = masks[i]
            while m:
                bit = m & -m
                counts[bit.bit_length() - 1] += 1
                m ^= bit
        ones = twos = 0
        for x, v in enumerate(counts):
            if v == 1:
                ones |= 1 << x
            elif v == 2:
                twos |= 1 << x
        selected = set(chosen)
        best_pair = None
        best_save = 0
        for q in range(500):
            if time.monotonic() >= pair_deadline:
                break
            a = rng.choice(chosen)
            b = rng.choice(chosen)
            if a == b or costs[a] + costs[b] <= best_save:
                continue
            holes = ((masks[a] | masks[b]) & ones) | ((masks[a] & masks[b]) & twos)
            if not holes:
                save = costs[a] + costs[b]
                if save > best_save:
                    best_save, best_pair = save, (a, b, [])
                continue
            rem = holes
            additions = []
            added_cost = 0
            unavailable = selected.copy()
            unavailable.discard(a)
            unavailable.discard(b)
            while rem and added_cost < costs[a] + costs[b]:
                bj, bscore = -1, -1.0
                for j in eligible:
                    if j in unavailable or costs[j] + added_cost >= costs[a] + costs[b]:
                        continue
                    gain = (masks[j] & rem).bit_count()
                    if gain:
                        score = gain / (costs[j] ** 0.7)
                        if score > bscore:
                            bj, bscore = j, score
                if bj < 0:
                    break
                additions.append(bj)
                unavailable.add(bj)
                added_cost += costs[bj]
                rem &= ~masks[bj]
            if not rem and added_cost < costs[a] + costs[b]:
                save = costs[a] + costs[b] - added_cost
                if save > best_save:
                    best_save, best_pair = save, (a, b, additions)
        if best_pair is None:
            break
        a, b, additions = best_pair
        chosen.remove(a)
        chosen.remove(b)
        chosen.extend(additions)
        chosen = prune(chosen)
        chosen_cost = sum(costs[i] for i in chosen)
        if chosen_cost < best_cost:
            best_sol, best_cost = list(chosen), chosen_cost

    # Iterated ruin-and-recreate search with occasional uphill moves.
    current = list(chosen)
    current_cost = chosen_cost
    while time.monotonic() < deadline - 0.025:
        k = 1 + int(rng.expovariate(1.0 / 7.0))
        if rng.random() < 0.12:
            k += rng.randint(8, 24)
        k = min(k, max(1, len(current) // 3), max(1, len(current) - 1))
        removed = set(rng.sample(current, k))
        retained = [i for i in current if i not in removed]
        covered = 0
        for i in retained:
            covered |= masks[i]
        uncovered = full & ~covered
        power = rng.choice((0.65, 0.7, 0.7, 0.75, 0.85, 1.0))
        denominator = [c ** power for c in costs]
        factors = [1.0] * n
        jitter = 0.12 if rng.random() < 0.75 else 0.27
        for i in eligible:
            factors[i] = 1.0 + rng.uniform(-jitter, jitter)
        chosen_trial = list(retained)
        in_trial = set(retained)
        while uncovered:
            bi, bscore = -1, -1.0
            for i in eligible:
                if i in in_trial:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    score = gain / denominator[i] * factors[i]
                    if score > bscore:
                        bi, bscore = i, score
            if bi < 0:
                break
            chosen_trial.append(bi)
            in_trial.add(bi)
            uncovered &= ~masks[bi]
        if uncovered:
            continue
        chosen_trial = prune(chosen_trial)
        trial_cost = sum(costs[i] for i in chosen_trial)
        if trial_cost < best_cost:
            best_sol, best_cost = list(chosen_trial), trial_cost
        elapsed_frac = min(1.0, (time.monotonic() - start) / max(0.1, deadline - start))
        temp = 45.0 * (1.0 - elapsed_frac) + 7.0
        if trial_cost <= current_cost or rng.random() < math.exp((current_cost - trial_cost) / temp):
            current, current_cost = chosen_trial, trial_cost

    covered = 0
    for i in best_sol:
        covered |= masks[i]
    return best_sol if covered == full else list(range(n))
