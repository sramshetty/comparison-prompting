"""Heuristic weighted set cover solver.

The instances are small enough for bitset-based greedy cover, but large enough
that the choice among nearly-equivalent greedy steps matters. We combine
stochastic greedy construction with safe local exchanges and remove-and-repair.
"""

import random
import time


def _greedy(n, masks, items, costs, alpha, noise, weights=None):
    """Construct a cover by repeatedly taking the best marginal-cost set."""
    m = len(masks)
    full = (1 << n) - 1
    covered = 0
    chosen = []
    available = bytearray(b"\x01") * m

    while covered != full:
        best_i = -1
        best_score = -1.0
        for i, mask in enumerate(masks):
            if not available[i]:
                continue
            uncovered = mask & ~covered
            if not uncovered:
                continue
            if weights is None:
                gain = uncovered.bit_count()
            else:
                gain = sum(weights[x] for x in items[i] if not (covered >> x) & 1)
            score = gain / (costs[i] ** alpha)
            if noise:
                score *= random.uniform(1.0 - noise, 1.0 + noise)
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            return None
        available[best_i] = 0
        chosen.append(best_i)
        covered |= masks[best_i]

    for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
        other_cover = 0
        for j in chosen:
            if j != i:
                other_cover |= masks[j]
        if other_cover == full:
            chosen.remove(i)
    return chosen


def _improve(n, items, masks, costs, chosen, deadline, max_kicks=0):
    """Add one set and remove any sets made redundant by the insertion."""
    m = len(masks)
    counts = [0] * n
    for i in chosen:
        for x in items[i]:
            counts[x] += 1

    current_cost = sum(costs[i] for i in chosen)
    best_cost = current_cost
    best_chosen = chosen[:]
    kicks = 0
    visited = {tuple(sorted(chosen))}

    while time.monotonic() < deadline:
        order = sorted(chosen, key=lambda i: costs[i], reverse=True)
        selected = set(chosen)
        private = {
            i: sum(1 << x for x in items[i] if counts[x] == 1)
            for i in chosen
        }
        candidates = [i for i in range(m) if i not in selected]
        random.shuffle(candidates)

        best_move = None
        best_saving = 0
        non_improving = []
        for j in candidates:
            candidate_mask = masks[j]
            direct_saving = 0
            for i in order:
                p = private[i]
                if not p or (p & ~candidate_mask) == 0:
                    direct_saving += costs[i]
            if not direct_saving:
                continue

            test_counts = counts.copy()
            for x in items[j]:
                test_counts[x] += 1
            removed = []
            changed = True
            while changed:
                changed = False
                for i in order:
                    if i in removed:
                        continue
                    if all(test_counts[x] > 1 for x in items[i]):
                        removed.append(i)
                        changed = True
                        for x in items[i]:
                            test_counts[x] -= 1

            if not removed:
                continue
            delta = costs[j] - sum(costs[i] for i in removed)
            if delta < 0:
                saving = -delta
                if saving > best_saving:
                    best_saving = saving
                    best_move = (j, removed)
            elif max_kicks and delta <= 70:
                non_improving.append((delta, j, removed))

        if best_move is not None:
            j, removed = best_move
        elif kicks < max_kicks:
            options = []
            for delta, j, removed in non_improving:
                state = tuple(sorted((selected - set(removed)) | {j}))
                if state not in visited:
                    options.append((delta, j, removed, state))
            if not options:
                break
            _, j, removed, state = random.choice(options)
            kicks += 1
            visited.add(state)
        else:
            break

        for i in removed:
            chosen.remove(i)
            for x in items[i]:
                counts[x] -= 1
        chosen.append(j)
        for x in items[j]:
            counts[x] += 1
        current_cost += costs[j] - sum(costs[i] for i in removed)

        if current_cost < best_cost:
            best_cost = current_cost
            best_chosen = chosen[:]

    return best_chosen, best_cost


def _rebuild(n, items, masks, costs, chosen, deadline):
    """Replace one selected set by a greedy cover of its private elements."""
    m = len(masks)
    counts = [0] * n
    for i in chosen:
        for x in items[i]:
            counts[x] += 1
    current = chosen[:]

    while time.monotonic() < deadline:
        order = sorted(current, key=lambda i: costs[i], reverse=True)
        selected = set(current)
        private = {
            i: sum(1 << x for x in items[i] if counts[x] == 1)
            for i in current
        }
        best_move = None
        best_saving = 0
        stop = False

        for gone in order:
            if time.monotonic() >= deadline:
                stop = True
                break
            required = private[gone]
            if not required:
                continue

            available = bytearray(b"\x01") * m
            for i in selected:
                available[i] = 0
            missing = required
            additions = []
            addition_cost = 0
            while missing:
                best_i = -1
                best_score = -1.0
                for j, mask in enumerate(masks):
                    if not available[j]:
                        continue
                    gain = (mask & missing).bit_count()
                    if gain:
                        score = gain / costs[j]
                        if score > best_score:
                            best_score = score
                            best_i = j
                if best_i < 0:
                    break
                available[best_i] = 0
                additions.append(best_i)
                addition_cost += costs[best_i]
                missing &= ~masks[best_i]
            if missing:
                continue

            combined = 0
            for j in additions:
                combined |= masks[j]
            direct_saving = sum(
                costs[i] for i in order
                if not private[i] or (private[i] & ~combined) == 0
            )
            if addition_cost >= direct_saving:
                continue

            trial = counts.copy()
            for x in items[gone]:
                trial[x] -= 1
            for j in additions:
                for x in items[j]:
                    trial[x] += 1

            active = [i for i in order if i != gone] + additions
            active.sort(key=lambda i: costs[i], reverse=True)
            removed = [gone]
            changed = True
            while changed:
                changed = False
                for i in active:
                    if i in removed:
                        continue
                    if all(trial[x] > 1 for x in items[i]):
                        removed.append(i)
                        changed = True
                        for x in items[i]:
                            trial[x] -= 1

            old_cost = sum(costs[i] for i in removed if i in selected)
            new_cost = sum(costs[i] for i in additions if i not in removed)
            saving = old_cost - new_cost
            if saving > best_saving:
                best_saving = saving
                best_move = (removed, additions, trial)

        if best_move is None:
            break
        removed, additions, counts = best_move
        removed_set = set(removed)
        current = [i for i in current if i not in removed_set]
        current.extend(i for i in additions if i not in removed_set)
        if stop or time.monotonic() >= deadline:
            break

    return current, sum(costs[i] for i in current)


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    costs = [int(s["cost"]) for s in sets]
    # Normalize to actual sets (the schema is set-based, even if an input list
    # happens to repeat an element).
    items = [sorted(set(s["items"])) for s in sets]
    masks = []
    for xs in items:
        mask = 0
        for x in xs:
            mask |= 1 << x
        masks.append(mask)

    budget = max(0.0, min(float(time_limit) * 0.93, float(time_limit) - 0.12))
    final_deadline = time.monotonic() + budget
    reserve = min(0.42, budget * 0.18)
    search_deadline = final_deadline - reserve

    first = _greedy(n, masks, items, costs, 1.0, 0.0)
    if first is None:
        return list(range(m))
    best, best_cost = _improve(
        n, items, masks, costs, first, search_deadline, max_kicks=2
    )

    # Rarity weights give extra value to elements that occur in few sets.
    freq = [0] * n
    for xs in items:
        for x in xs:
            freq[x] += 1
    weights_by_beta = {}
    for beta in (0.5, 1.0, 1.5):
        w = [1.0 / (max(1, f) ** beta) for f in freq]
        scale = n / sum(w) if n else 1.0
        weights_by_beta[beta] = [x * scale for x in w]

    configs = [
        (0.70, 0.00, 0.0, 0), (0.85, 0.10, 0.0, 0),
        (1.00, 0.15, 0.0, 0), (0.70, 0.12, 0.0, 0),
        (0.85, 0.22, 0.0, 0), (0.76, 0.20, 0.0, 0),
        (0.92, 0.12, 0.0, 0), (0.80, 0.32, 0.0, 0),
        (0.85, 0.00, 1.0, 0), (0.85, 0.00, 1.5, 0),
        (0.70, 0.10, 0.5, 0), (1.00, 0.10, 0.0, 6),
    ]
    for alpha, noise, beta, kicks in configs:
        if time.monotonic() >= search_deadline:
            break
        weights = weights_by_beta[beta] if beta else None
        candidate = _greedy(n, masks, items, costs, alpha, noise, weights)
        if candidate is None:
            continue
        candidate, candidate_cost = _improve(
            n, items, masks, costs, candidate, search_deadline, max_kicks=kicks
        )
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost

    best, best_cost = _rebuild(n, items, masks, costs, best, final_deadline)
    best, best_cost = _improve(
        n, items, masks, costs, best, final_deadline, max_kicks=0
    )
    return best
