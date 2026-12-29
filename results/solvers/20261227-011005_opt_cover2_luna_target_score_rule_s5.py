import math
import random
import time


def solve(instance, time_limit):
    """Heuristic weighted set cover with greedy construction and ruin/recreate search."""
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    if universe <= 0:
        return []

    costs = [s["cost"] for s in sets]
    items = [list(set(s["items"])) for s in sets]
    masks = []
    by_item = [[] for _ in range(universe)]
    for j, item_list in enumerate(items):
        m = 0
        for x in item_list:
            m |= 1 << x
            by_item[x].append(j)
        masks.append(m)
    full = (1 << universe) - 1

    seed = (universe * 1000003 + n * 9176 + sum(costs)) % 1000000007
    rng = random.Random(seed)

    def construct(noise):
        remaining = full
        chosen = set()
        while remaining:
            best = -1
            best_score = float("inf")
            for j, mask in enumerate(masks):
                gain = (mask & remaining).bit_count()
                if gain:
                    score = costs[j] / (gain ** 1.2)
                    score *= 1.0 + noise * rng.random()
                    if score < best_score:
                        best, best_score = j, score
            if best < 0:
                return chosen
            chosen.add(best)
            remaining &= ~masks[best]
        return chosen

    def clean(chosen):
        cover_count = [0] * universe
        for j in chosen:
            for x in items[j]:
                cover_count[x] += 1
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if j not in chosen:
                continue
            if all(cover_count[x] > 1 for x in items[j]):
                chosen.remove(j)
                for x in items[j]:
                    cover_count[x] -= 1
        return chosen

    def repair(kept, removed):
        covered = 0
        for j in kept:
            covered |= masks[j]
        missing = full & ~covered
        added = []
        blocked = kept | removed
        while missing:
            best = -1
            best_score = float("inf")
            for j, mask in enumerate(masks):
                if j in blocked:
                    continue
                gain = (mask & missing).bit_count()
                if gain:
                    score = costs[j] / (gain ** 1.2)
                    score *= 1.0 + 0.30 * rng.random()
                    if score < best_score:
                        best, best_score = j, score
            if best < 0:
                return None
            added.append(best)
            blocked.add(best)
            missing &= ~masks[best]
        return kept | set(added)

    def total_cost(chosen):
        return sum(costs[j] for j in chosen)

    def best_small_replacement(missing, excluded, upper_bound):
        """Cheapest one- or two-set cover of a small uncovered bitmask."""
        choice = None
        best_value = upper_bound
        if not missing:
            return None, best_value
        bits = []
        z = missing
        while z:
            bit = z & -z
            x = bit.bit_length() - 1
            available = sum(1 for j in by_item[x] if j not in excluded)
            bits.append((available, x))
            z -= bit
        first_item = min(bits)[1]
        first_options = sorted(
            (j for j in by_item[first_item] if j not in excluded),
            key=lambda j: costs[j],
        )
        for j in first_options:
            if costs[j] >= best_value:
                continue
            remainder = missing & ~masks[j]
            if not remainder:
                choice = (j,)
                best_value = costs[j]
                continue
            rare_count = None
            second_item = -1
            z = remainder
            while z:
                bit = z & -z
                x = bit.bit_length() - 1
                available = sum(1 for q in by_item[x] if q not in excluded and q != j)
                if rare_count is None or available < rare_count:
                    rare_count, second_item = available, x
                z -= bit
            for q in by_item[second_item]:
                value = costs[j] + costs[q]
                if q in excluded or q == j or value >= best_value:
                    continue
                if remainder & ~masks[q] == 0:
                    choice = (j, q)
                    best_value = value
        return choice, best_value

    best = clean(construct(0.04))
    best_cost = total_cost(best)
    current = best.copy()
    current_cost = best_cost

    start = time.monotonic()
    limit = max(0.0, float(time_limit) - 0.18)
    deadline = start + limit
    while time.monotonic() < deadline:
        if rng.random() < 0.15:
            current = clean(construct(0.20))
            current_cost = total_cost(current)
            if current_cost < best_cost:
                best, best_cost = current.copy(), current_cost

        k = rng.choices(
            [1, 2, 3, 4, 5, 7, 10],
            [15, 25, 23, 18, 10, 6, 3],
            k=1,
        )[0]
        pool = list(current)
        k = min(k, max(0, len(pool) - 1))
        removed = set()
        weights = [(costs[j] / max(1, len(items[j]))) ** 0.4 for j in pool]
        for _ in range(k):
            total = sum(weights)
            r = rng.random() * total
            pos = 0
            while pos < len(weights) - 1 and r > weights[pos]:
                r -= weights[pos]
                pos += 1
            removed.add(pool.pop(pos))
            weights.pop(pos)

        trial = repair(current - removed, removed)
        if trial is None:
            continue
        trial = clean(trial)
        trial_cost = total_cost(trial)
        if trial_cost < best_cost:
            best, best_cost = trial.copy(), trial_cost

        elapsed = time.monotonic() - start
        temperature = max(15.0, 25.0 * (1.0 - elapsed / max(limit, 1e-9)))
        if trial_cost <= current_cost or rng.random() < math.exp(
            (current_cost - trial_cost) / temperature
        ):
            current, current_cost = trial, trial_cost
        if current_cost > best_cost * 1.20:
            current, current_cost = best.copy(), best_cost

    # Deterministic one-for-many descent.
    changed = True
    while changed:
        changed = False
        cover_count = [0] * universe
        for j in best:
            for x in items[j]:
                cover_count[x] += 1
        for old in sorted(best, key=lambda q: costs[q], reverse=True):
            if old not in best:
                continue
            missing = 0
            for x in items[old]:
                if cover_count[x] == 1:
                    missing |= 1 << x
            if not missing:
                best.remove(old)
                for x in items[old]:
                    cover_count[x] -= 1
                best_cost -= costs[old]
                changed = True
                break

            uncovered = missing
            blocked = best | {old}
            additions = []
            add_cost = 0
            possible = True
            while missing:
                pick = -1
                pick_score = float("inf")
                for j, mask in enumerate(masks):
                    if j in blocked:
                        continue
                    gain = (mask & missing).bit_count()
                    if gain:
                        score = costs[j] / gain
                        if score < pick_score:
                            pick, pick_score = j, score
                if pick < 0:
                    possible = False
                    break
                additions.append(pick)
                blocked.add(pick)
                add_cost += costs[pick]
                if add_cost >= costs[old]:
                    possible = False
                    break
                missing &= ~masks[pick]
            replacement = additions if possible else None
            replacement_cost = add_cost if possible else costs[old]
            small, small_cost = best_small_replacement(uncovered, best | {old}, replacement_cost)
            if small is not None:
                replacement, replacement_cost = small, small_cost
            if replacement is not None and replacement_cost < costs[old]:
                best.remove(old)
                best.update(replacement)
                best_cost += replacement_cost - costs[old]
                changed = True
                break

    # Two-set exchanges: replace two selected sets by one or two unselected sets.
    pair_deadline = time.monotonic() + min(0.65, max(0.0, float(time_limit) * 0.16))
    while time.monotonic() < pair_deadline:
        cover_count = [0] * universe
        for j in best:
            for x in items[j]:
                cover_count[x] += 1
        private = {}
        count_two_mask = 0
        for x, amount in enumerate(cover_count):
            if amount == 2:
                count_two_mask |= 1 << x
        for j in best:
            pm = 0
            for x in items[j]:
                if cover_count[x] == 1:
                    pm |= 1 << x
            private[j] = pm
        ranked = sorted(
            best,
            key=lambda j: costs[j] / (private[j].bit_count() + 1.0),
            reverse=True,
        )[:36]
        improved = False
        for ai, a in enumerate(ranked):
            for b in ranked[ai + 1 :]:
                drop_cost = costs[a] + costs[b]
                missing = private[a] | private[b] | (masks[a] & masks[b] & count_two_mask)
                if not missing:
                    continue

                replacement = None
                for j, mask in enumerate(masks):
                    if j not in best and costs[j] < drop_cost and missing & ~mask == 0:
                        replacement = (j,)
                        replacement_cost = costs[j]
                        break

                if replacement is None:
                    bits = []
                    z = missing
                    while z:
                        bit = z & -z
                        x = bit.bit_length() - 1
                        available = sum(1 for j in by_item[x] if j not in best)
                        bits.append((available, x))
                        z -= bit
                    first_item = min(bits)[1]
                    first_options = sorted(
                        (j for j in by_item[first_item] if j not in best),
                        key=lambda j: costs[j],
                    )
                    for j in first_options:
                        remainder = missing & ~masks[j]
                        if not remainder or costs[j] >= drop_cost:
                            continue
                        residual_bits = []
                        z = remainder
                        while z:
                            bit = z & -z
                            x = bit.bit_length() - 1
                            available = sum(1 for q in by_item[x] if q not in best and q != j)
                            residual_bits.append((available, x))
                            z -= bit
                        second_item = min(residual_bits)[1]
                        for q in by_item[second_item]:
                            if q in best or q == j or costs[j] + costs[q] >= drop_cost:
                                continue
                            if remainder & ~masks[q] == 0:
                                replacement = (j, q)
                                replacement_cost = costs[j] + costs[q]
                                break
                        if replacement is not None:
                            break

                if replacement is not None:
                    best.remove(a)
                    best.remove(b)
                    best.update(replacement)
                    best_cost += replacement_cost - (costs[a] + costs[b])
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    best = clean(best)
    return sorted(best)
