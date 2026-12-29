import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    raw = instance["sets"]
    m = len(raw)
    if n <= 0:
        return []

    masks, items, costs = [], [], []
    for s in raw:
        mask = 0
        valid_items = []
        for x in s["items"]:
            if 0 <= x < n:
                mask |= 1 << x
                valid_items.append(x)
        masks.append(mask)
        items.append(valid_items)
        costs.append(s["cost"])

    full = (1 << n) - 1
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return list(range(m))

    # Collapse duplicate sets to their cheapest equivalent.
    best_for_mask = {}
    for i, mask in enumerate(masks):
        if mask:
            old = best_for_mask.get(mask)
            if old is None or costs[i] < costs[old]:
                best_for_mask[mask] = i
    candidates = list(best_for_mask.values())
    cmasks = [masks[i] for i in candidates]
    ccosts = [costs[i] for i in candidates]
    cn = len(candidates)

    # Static inverse-frequency urgency for diversified greedy starts.
    freq = [0] * n
    for mask in cmasks:
        bits = mask
        while bits:
            low = bits & -bits
            freq[low.bit_length() - 1] += 1
            bits ^= low
    avg_freq = sum(freq) / max(1, n)
    rarity_modes = []
    for power in (0.5, 0.9):
        groups = {}
        for x, f in enumerate(freq):
            w = max(2, min(10, int(round(4.0 * (avg_freq / max(1, f)) ** power))))
            groups[w] = groups.get(w, 0) | (1 << x)
        rarity_modes.append(tuple((w, mask) for w, mask in groups.items()))

    # The evaluator allows one second of grace beyond time_limit. Use part of
    # that slack to generate more candidate covers while keeping a safety margin.
    deadline = time.monotonic() + max(0.05, float(time_limit) + 0.45)
    search_deadline = deadline - min(0.25, max(0.15, float(time_limit) * 0.05))
    rng = random.Random((n << 20) ^ m ^ sum(costs[:min(m, 31)]))

    def greedy(alpha, groups=None):
        covered = 0
        chosen = []
        chosen_flag = bytearray(cn)
        while covered != full:
            best_score = float("inf")
            best_j = -1
            scored = [] if alpha > 0 else None
            missing = full ^ covered
            for j, mask in enumerate(cmasks):
                if chosen_flag[j]:
                    continue
                if groups is None:
                    gain = (mask & missing).bit_count()
                else:
                    gain = 0
                    for weight, groupmask in groups:
                        gain += weight * (mask & missing & groupmask).bit_count()
                if gain:
                    score = ccosts[j] / gain
                    if score < best_score:
                        best_score, best_j = score, j
                    if scored is not None:
                        scored.append((score, j))
            if best_j < 0:
                return None
            if scored is not None:
                cutoff = best_score * (1.0 + alpha)
                eligible = [j for score, j in scored if score <= cutoff]
                if eligible:
                    best_j = rng.choice(eligible)
            chosen.append(candidates[best_j])
            chosen_flag[best_j] = 1
            covered |= cmasks[best_j]
        return chosen

    def greedy_noisy(alpha, groups=None):
        covered = 0
        chosen = []
        chosen_flag = bytearray(cn)
        while covered != full:
            best_score = float("inf")
            best_j = -1
            missing = full ^ covered
            for j, mask in enumerate(cmasks):
                if chosen_flag[j]:
                    continue
                if groups is None:
                    gain = (mask & missing).bit_count()
                else:
                    gain = 0
                    for weight, groupmask in groups:
                        gain += weight * (mask & missing & groupmask).bit_count()
                if gain:
                    score = (ccosts[j] / gain) * (1.0 + alpha * rng.random())
                    if score < best_score:
                        best_score, best_j = score, j
            if best_j < 0:
                return None
            chosen.append(candidates[best_j])
            chosen_flag[best_j] = 1
            covered |= cmasks[best_j]
        return chosen

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        live = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i in live and all(counts[x] > 1 for x in items[i]):
                live.remove(i)
                for x in items[i]:
                    counts[x] -= 1
        return list(live)

    def improve_single(chosen, rounds=2, stop_at=None):
        chosen = prune(chosen)
        stop_at = stop_at or search_deadline
        for _ in range(rounds):
            if time.monotonic() >= stop_at:
                break
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            best_saving, best_move = 0, None
            for old in chosen:
                if time.monotonic() >= stop_at:
                    break
                missing = 0
                for x in items[old]:
                    if counts[x] == 1:
                        missing |= 1 << x
                if not missing:
                    continue

                # Exact direct replacement can beat greedy multi-set repair.
                direct_j, direct_cost = -1, costs[old]
                for j, mask in enumerate(cmasks):
                    if candidates[j] != old and ccosts[j] < direct_cost and (mask & missing) == missing:
                        direct_j, direct_cost = candidates[j], ccosts[j]
                if direct_j >= 0:
                    saving = costs[old] - direct_cost
                    if saving > best_saving:
                        best_saving, best_move = saving, (old, [direct_j])

                remain, add, add_cost = missing, [], 0
                while remain:
                    best_ratio, bj = float("inf"), -1
                    for j, mask in enumerate(cmasks):
                        if candidates[j] == old:
                            continue
                        gain = (mask & remain).bit_count()
                        if gain:
                            ratio = ccosts[j] / gain
                            if ratio < best_ratio:
                                best_ratio, bj = ratio, j
                    if bj < 0:
                        add_cost = costs[old]
                        break
                    add_cost += ccosts[bj]
                    if add_cost >= costs[old]:
                        break
                    add.append(candidates[bj])
                    remain &= ~cmasks[bj]
                if remain == 0 and add_cost < costs[old]:
                    saving = costs[old] - add_cost
                    if saving > best_saving:
                        best_saving, best_move = saving, (old, add)
            if best_move is None:
                break
            old, add = best_move
            chosen = [i for i in chosen if i != old] + add
            chosen = prune(chosen)
        return chosen, sum(costs[i] for i in chosen)

    def add_prune_search(chosen, rounds=4):
        # Try adding one set and discarding old sets made redundant by it.
        chosen = prune(chosen)
        for _ in range(rounds):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for i in chosen:
                for x in items[i]:
                    counts[x] += 1
            ordered = sorted(chosen, key=lambda i: costs[i], reverse=True)
            in_solution = set(chosen)
            best_saving, best_idx, best_removed = 0, -1, None
            for idx in candidates:
                if time.monotonic() >= deadline:
                    break
                if idx in in_solution:
                    continue
                trial = counts.copy()
                for x in items[idx]:
                    trial[x] += 1
                removed, removed_cost = [], 0
                for old in ordered:
                    if all(trial[x] > 1 for x in items[old]):
                        removed.append(old)
                        removed_cost += costs[old]
                        for x in items[old]:
                            trial[x] -= 1
                saving = removed_cost - costs[idx]
                if saving > best_saving:
                    best_saving, best_idx, best_removed = saving, idx, removed
            if best_idx < 0:
                break
            remset = set(best_removed)
            chosen = [i for i in chosen if i not in remset]
            chosen.append(best_idx)
            chosen = prune(chosen)
        return chosen, sum(costs[i] for i in chosen)

    best = None
    best_cost = float("inf")
    iteration = 0
    while time.monotonic() < search_deadline:
        if iteration == 0:
            alpha, groups, use_rcl = 0.0, None, False
        elif iteration % 5 == 4:
            alpha = 0.08
            groups = rarity_modes[(iteration // 5) % 2]
            use_rcl = True
        else:
            alpha = (0.04, 0.08, 0.14, 0.22, 0.32, 0.45)[(iteration - 1) % 6]
            groups = None
            use_rcl = (iteration % 2 == 0)
        picked = greedy(alpha, groups) if use_rcl else greedy_noisy(alpha, groups)
        iteration += 1
        if picked is None:
            continue
        picked = prune(picked)
        value = sum(costs[i] for i in picked)
        if value < best_cost:
            refined, rv = improve_single(picked, rounds=3)
            if rv < value:
                picked, value = refined, rv
            if value < best_cost:
                best, best_cost = picked, value
        if search_deadline - time.monotonic() < 0.20:
            break

    if best is None:
        return list(range(m))
    best, best_cost = add_prune_search(best)
    best, best_cost = improve_single(best, rounds=2, stop_at=deadline)
    return best
