import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    item_lists = []
    membership = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        items = list(set(s['items']))
        item_lists.append(items)
        x = 0
        for e in items:
            x |= 1 << e
            membership[e].append(j)
        masks.append(x)
    freq = [len(v) for v in membership]
    mean_freq = sum(freq) / max(1, n)
    quality = [sum(1.0 / costs[j] for j in js) for js in membership]
    mean_quality = sum(quality) / max(1, n)
    full = (1 << n) - 1
    deadline = time.monotonic() + max(0.05, time_limit * 0.99)
    rng = random.Random(2024 + n + m)
    best = None
    bestcost = float('inf')

    def prune(chosen):
        chosen = list(chosen)
        covered = 0
        for i in chosen:
            covered |= masks[i]
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if (covered & ~masks[i]) == full:
                covered &= ~masks[i]
                chosen.remove(i)
        return chosen

    def greedy(alpha, power=1.0, rarity=0.0, gainpower=1.0, quality_mode=0):
        uncovered = full
        chosen = []
        selected = bytearray(m)
        if quality_mode:
            item_weights = [(mean_quality / max(1e-9, v)) ** rarity for v in quality]
        else:
            if rng.randrange(2):
                item_weights = [(mean_quality / max(1e-9, v)) ** rarity for v in quality]
            else:
                item_weights = [(mean_freq / max(1, f)) ** rarity for f in freq]
        gainvals = [sum(item_weights[e] for e in items) for items in item_lists]
        while uncovered:
            bestscore = float('inf')
            candidates = []
            for j in range(m):
                if selected[j]:
                    continue
                gain = gainvals[j]
                if gain <= 1e-10:
                    continue
                score = costs[j] ** power / (gain ** gainpower)
                if score < bestscore:
                    bestscore = score
                    candidates = [(j, score)]
                elif score <= bestscore * (1.0 + alpha):
                    candidates.append((j, score))
            if not candidates:
                return None
            if alpha:
                weights = [1.0 / (s / bestscore) ** 2 for _, s in candidates]
                j = rng.choices([x[0] for x in candidates], weights=weights, k=1)[0]
            else:
                j = candidates[0][0]
            selected[j] = 1
            chosen.append(j)
            newly = masks[j] & uncovered
            while newly:
                bit = newly & -newly
                e = bit.bit_length() - 1
                w = item_weights[e]
                for k in membership[e]:
                    gainvals[k] -= w
                newly -= bit
            uncovered &= ~masks[j]
        return prune(chosen)

    def add_prune(chosen, current_cost):
        # Add one outside set, then greedily remove redundant sets. This catches
        # exchanges in which one new set replaces several old ones.
        selected = bytearray(m)
        for i in chosen:
            selected[i] = 1
        order = sorted(chosen, key=lambda j: costs[j], reverse=True)
        best_sol, best_c = chosen, current_cost
        for j in range(m):
            if selected[j]:
                continue
            cov = full  # chosen already covers the universe; j is added as well
            removed_cost = 0
            removed = set()
            for i in order:
                if (cov & ~masks[i]) == full:
                    cov &= ~masks[i]
                    removed_cost += costs[i]
                    removed.add(i)
            new_cost = current_cost + costs[j] - removed_cost
            if removed and new_cost < best_c:
                best_c = new_cost
                best_sol = [i for i in chosen if i not in removed] + [j]
        return best_sol, best_c

    def repair_drop(chosen, current_cost):
        # Remove one set and greedily repair its private elements.
        counts = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                bit = x & -x
                counts[bit.bit_length() - 1] += 1
                x -= bit
        private = {}
        for i in chosen:
            x = masks[i]
            p = 0
            while x:
                bit = x & -x
                if counts[bit.bit_length() - 1] == 1:
                    p |= bit
                x -= bit
            private[i] = p

        chosen_set = set(chosen)
        best_new = None
        best_delta = 0
        for removed in chosen:
            if time.monotonic() >= deadline:
                break
            uncovered = private[removed]
            if not uncovered:
                trial = [i for i in chosen if i != removed]
                delta = costs[removed]
                if delta > best_delta:
                    best_delta, best_new = delta, trial
                continue
            add = []
            addcost = 0
            banned = chosen_set.copy()
            banned.add(removed)
            ok = True
            while uncovered:
                bscore = float('inf')
                bj = -1
                for j, mask in enumerate(masks):
                    if j in banned:
                        continue
                    gain = (mask & uncovered).bit_count()
                    if gain:
                        score = costs[j] / gain
                        if score < bscore:
                            bscore, bj = score, j
                if bj < 0:
                    ok = False
                    break
                add.append(bj)
                banned.add(bj)
                addcost += costs[bj]
                uncovered &= ~masks[bj]
            delta = costs[removed] - addcost
            if ok and delta > best_delta:
                best_delta = delta
                best_new = [i for i in chosen if i != removed] + add
        if best_new is not None:
            cleaned = prune(best_new)
            return cleaned, sum(costs[i] for i in cleaned)
        return chosen, current_cost

    # First generate a pool of greedy covers with several aggressiveness levels.
    run = 0
    construct_deadline = deadline - min(2.2, time_limit * 0.55)
    while time.monotonic() < construct_deadline:
        if run == 0:
            alpha, power = 0.0, 1.0
        else:
            alpha = (0.025, 0.07, 0.15, 0.30, 0.55)[(run - 1) % 5]
            power = (0.85, 0.95, 1.0, 1.05, 1.15)[(run - 1) % 5]
        rarity = (0.0, 0.35, 0.7, 1.0, 0.5)[run % 5]
        gainpower = (1.0, 1.15, 0.9, 1.3, 1.05)[run % 5]
        quality_mode = (run // 5) % 2
        sol = greedy(alpha, power, rarity, gainpower, quality_mode)
        run += 1
        if sol is None:
            continue
        c = sum(costs[i] for i in sol)
        for _ in range(2):
            improved, cc = add_prune(sol, c)
            if cc >= c:
                break
            sol, c = improved, cc
        if c < bestcost:
            best, bestcost = sol, c

    # A one-set removal/repair neighborhood often finds useful substitutions.
    if best is not None and time.monotonic() < deadline - 0.15:
        improved, cc = repair_drop(best, bestcost)
        if cc < bestcost:
            best, bestcost = improved, cc

    # Large-neighborhood search: shake a good cover by dropping a few sets,
    # repair the resulting holes with randomized greedy, then prune exchanges.
    if best is not None:
        current = best[:]
        current_cost = bestcost
        trial_no = 0
        while time.monotonic() < deadline:
            trial_no += 1
            # Occasionally restart from the incumbent; otherwise use annealing
            # to walk among nearby covers and escape local minima.
            if trial_no % 18 == 0:
                current = best[:]
                current_cost = bestcost
            q = rng.uniform(0.05, 0.30)
            drop_count = max(2, min(len(current) - 1, int(len(current) * q)))
            # Focus destruction on expensive sets responsible for few unique items,
            # while retaining randomness to avoid repeatedly making the same move.
            cover_counts = [0] * n
            for i in current:
                todo = masks[i]
                while todo:
                    bit = todo & -todo
                    cover_counts[bit.bit_length() - 1] += 1
                    todo -= bit
            private_counts = {}
            for i in current:
                todo = masks[i]
                pcount = 0
                while todo:
                    bit = todo & -todo
                    if cover_counts[bit.bit_length() - 1] == 1:
                        pcount += 1
                    todo -= bit
                private_counts[i] = pcount
            pool = current[:]
            weights_drop = [(costs[i] / (1 + private_counts[i])) ** 2.0 for i in pool]
            dropped = set()
            for _ in range(drop_count):
                at = rng.choices(range(len(pool)), weights=weights_drop, k=1)[0]
                dropped.add(pool.pop(at))
                weights_drop.pop(at)
            kept = [i for i in current if i not in dropped]
            cov = 0
            present = bytearray(m)
            for i in kept:
                cov |= masks[i]
                present[i] = 1
            uncovered = full & ~cov
            repaired = kept[:]
            alpha = rng.choice((0.02, 0.06, 0.12, 0.22, 0.4))
            power = rng.choice((0.9, 1.0, 1.1))
            gainpower = rng.choice((0.9, 1.0, 1.15, 1.3))
            rarity = rng.choice((0.0, 0.35, 0.7, 1.0))
            if rng.randrange(2):
                item_weights = [(mean_quality / max(1e-9, v)) ** rarity for v in quality]
            else:
                item_weights = [(mean_freq / max(1, f)) ** rarity for f in freq]
            gainvals = [0.0] * m
            todo = uncovered
            while todo:
                bit = todo & -todo
                e = bit.bit_length() - 1
                w = item_weights[e]
                for k in membership[e]:
                    gainvals[k] += w
                todo -= bit
            failed = False
            while uncovered:
                bestscore = float('inf')
                candidates = []
                for j in range(m):
                    if present[j]:
                        continue
                    gain = gainvals[j]
                    if gain <= 1e-10:
                        continue
                    score = costs[j] ** power / (gain ** gainpower)
                    if score < bestscore:
                        bestscore = score
                        candidates = [(j, score)]
                    elif score <= bestscore * (1.0 + alpha):
                        candidates.append((j, score))
                if not candidates:
                    failed = True
                    break
                if alpha:
                    choice_weights = [1.0 / (s / bestscore) ** 2 for _, s in candidates]
                    j = rng.choices([x[0] for x in candidates], weights=choice_weights, k=1)[0]
                else:
                    j = candidates[0][0]
                present[j] = 1
                repaired.append(j)
                newly = masks[j] & uncovered
                while newly:
                    bit = newly & -newly
                    e = bit.bit_length() - 1
                    w = item_weights[e]
                    for k in membership[e]:
                        gainvals[k] -= w
                    newly -= bit
                uncovered &= ~masks[j]
            if failed:
                continue
            c = sum(costs[i] for i in repaired)
            for _ in range(2):
                if time.monotonic() >= deadline:
                    break
                candidate, cc = add_prune(repaired, c)
                if cc >= c:
                    break
                repaired, c = candidate, cc
            if c < bestcost:
                best, bestcost = repaired, c
            # Simulated annealing acceptance, with a slowly cooling temperature.
            temperature = max(5.0, 42.0 * (0.985 ** trial_no))
            if c <= current_cost or rng.random() < math.exp((current_cost - c) / temperature):
                current, current_cost = repaired, c
    return best if best is not None else list(range(m))
