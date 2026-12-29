import math
import random
import time
from functools import lru_cache


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    costs = [s['cost'] for s in raw]
    item_lists = []
    masks = []
    incidence = [[] for _ in range(n)]
    for i, s in enumerate(raw):
        items = sorted(set(x for x in s['items'] if 0 <= x < n))
        item_lists.append(items)
        mask = 0
        for x in items:
            mask |= 1 << x
            incidence[x].append(i)
        masks.append(mask)
    full = (1 << n) - 1
    usable = [i for i in range(m) if masks[i]]
    if not usable:
        return []
    freq = [len(incidence[x]) for x in range(n)]
    avgfreq = sum(freq) / max(1, n)
    rng = random.Random((n << 20) ^ m ^ sum(costs))
    start = time.monotonic()
    deadline = start + max(0.05, time_limit * 0.92)

    def greedy(noise=None, power=1.0, rarity=0.0):
        candidates = usable
        if rarity:
            weights = [(avgfreq / max(1, d)) ** rarity for d in freq]
            gains = [sum(weights[x] for x in item_lists[i]) for i in range(m)]
            uncovered = full
            chosen = set()
            while uncovered:
                best, best_ratio = -1, float('inf')
                for i in candidates:
                    g = gains[i]
                    if g > 1e-8:
                        c = costs[i] * (noise[i] if noise is not None else 1.0)
                        r = c / (g ** power)
                        if r < best_ratio:
                            best, best_ratio = i, r
                if best < 0:
                    break
                chosen.add(best)
                newly = masks[best] & uncovered
                uncovered &= ~masks[best]
                while newly:
                    bit = newly & -newly
                    x = bit.bit_length() - 1
                    newly ^= bit
                    wx = weights[x]
                    for j in incidence[x]:
                        gains[j] -= wx
            return chosen
        uncovered = full
        chosen = set()
        while uncovered:
            best, best_ratio = -1, float('inf')
            for i in candidates:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    c = costs[i] * (noise[i] if noise is not None else 1.0)
                    r = c / (gain ** power)
                    if r < best_ratio:
                        best_ratio, best = r, i
            if best < 0:
                break
            chosen.add(best)
            uncovered &= ~masks[best]
        return chosen

    def total_cost(sel):
        return sum(costs[i] for i in sel)

    def coverage_counts(sel):
        counts = [0] * n
        for i in sel:
            for x in item_lists[i]:
                counts[x] += 1
        return counts

    def polish(sel):
        sel = set(sel)
        cover = 0
        for i in sel:
            cover |= masks[i]
        total = total_cost(sel)
        # Try replacing one selected set at a time by a cheaper combination
        # that covers all of its items. This conservative move preserves cover.
        for _ in range(2):
            changed = False
            for old in sorted(tuple(sel), key=lambda i: costs[i], reverse=True):
                if old not in sel:
                    continue
                other_cover = cover & ~masks[old]
                lost = masks[old] & ~other_cover
                if not lost:
                    sel.remove(old)
                    cover = other_cover
                    total -= costs[old]
                    changed = True
                    continue
                residual = lost
                repl = []
                repl_cost = 0
                while residual and repl_cost < costs[old]:
                    bi, br = -1, float('inf')
                    for j in usable:
                        if j == old or j in sel:
                            continue
                        gain = (masks[j] & residual).bit_count()
                        if gain:
                            r = costs[j] / gain
                            if r < br:
                                br, bi = r, j
                    if bi < 0:
                        break
                    repl.append(bi)
                    repl_cost += costs[bi]
                    residual &= ~masks[bi]
                if not residual and repl_cost < costs[old]:
                    sel.remove(old)
                    sel.update(repl)
                    cover = other_cover
                    for j in repl:
                        cover |= masks[j]
                    total += repl_cost - costs[old]
                    changed = True
            if not changed:
                break
        return sel, total

    def direct_replacements(sel):
        """Replace sets by a cheaper alternative that covers their private items."""
        sel = set(sel)
        while True:
            counts = coverage_counts(sel)
            private = []
            redundant = []
            for i in sel:
                pm = 0
                for x in item_lists[i]:
                    if counts[x] == 1:
                        pm |= 1 << x
                if not pm:
                    redundant.append(i)
                else:
                    private.append((i, pm))
            if redundant:
                # Several individually redundant sets can jointly be the only
                # cover of an element, so delete only one before recalculating.
                sel.remove(redundant[0])
                continue

            best_j, best_group, best_save = -1, None, 0
            for j in usable:
                if j in sel:
                    continue
                mj = masks[j]
                eligible = [(i, pm) for i, pm in private if pm & ~mj == 0]
                if not eligible:
                    continue
                left = counts[:]
                group = []
                removed_cost = 0
                # Try costly sets first, retaining any non-j-covered element's
                # last remaining cover.
                for i, _ in sorted(eligible, key=lambda z: costs[z[0]], reverse=True):
                    if all((mj >> x) & 1 or left[x] > 1 for x in item_lists[i]):
                        group.append(i)
                        removed_cost += costs[i]
                        for x in item_lists[i]:
                            left[x] -= 1
                saving = removed_cost - costs[j]
                if saving > best_save:
                    best_j, best_group, best_save = j, group, saving
            if best_j < 0:
                break
            for i in best_group:
                sel.remove(i)
            sel.add(best_j)
        return sel, total_cost(sel)

    def exact_one_replacements(sel, max_private=11, max_rounds=5):
        """Exact small repair: replace a selected set by the cheapest cover of
        its privately covered elements (up to max_private elements)."""
        sel = set(sel)
        for _ in range(max_rounds):
            counts = coverage_counts(sel)
            best_old = -1
            best_repl = None
            best_save = 0
            for old in sorted(sel, key=lambda i: costs[i], reverse=True):
                lost_items = [x for x in item_lists[old] if counts[x] == 1]
                k = len(lost_items)
                if k == 0:
                    best_old, best_repl, best_save = old, [], costs[old]
                    break
                if k > max_private:
                    continue
                target = (1 << k) - 1
                bit_of = {x: (1 << q) for q, x in enumerate(lost_items)}
                best_for_mask = {}
                # Only inspect sets incident to at least one target element.
                cand = set()
                for x in lost_items:
                    cand.update(incidence[x])
                for j in cand:
                    if j in sel or j == old:
                        continue
                    sm = 0
                    for x in item_lists[j]:
                        b = bit_of.get(x, 0)
                        sm |= b
                    if sm:
                        prev = best_for_mask.get(sm)
                        if prev is None or costs[j] < costs[prev]:
                            best_for_mask[sm] = j
                if not best_for_mask:
                    continue
                patterns = list(best_for_mask)
                by_bit = [[] for _ in range(k)]
                for pat in patterns:
                    for q in range(k):
                        if pat & (1 << q):
                            by_bit[q].append(pat)
                if any(not a for a in by_bit):
                    continue
                @lru_cache(None)
                def dp(mask):
                    if mask == target:
                        return 0, ()
                    # Branch on the uncovered element with the fewest choices.
                    pick = -1
                    few = None
                    for q in range(k):
                        if not (mask >> q) & 1:
                            opts = by_bit[q]
                            if few is None or len(opts) < few:
                                pick, few = q, len(opts)
                    best_val = costs[old]
                    best_path = None
                    for pat in by_bit[pick]:
                        j = best_for_mask[pat]
                        val, path = dp(mask | pat)
                        val += costs[j]
                        if val < best_val:
                            best_val = val
                            best_path = path + (j,)
                    return best_val, best_path
                val, path = dp(0)
                if path is not None and costs[old] - val > best_save:
                    best_old, best_repl, best_save = old, path, costs[old] - val
            if best_old < 0:
                break
            sel.remove(best_old)
            sel.update(best_repl)
        return sel, total_cost(sel)


    def exact_repair(target_mask, forbidden, max_items=15):
        """Minimum-cost set cover for a small residual universe."""
        if not target_mask:
            return []
        target_items = []
        tmp = target_mask
        while tmp:
            bit = tmp & -tmp
            target_items.append(bit.bit_length() - 1)
            tmp ^= bit
        k = len(target_items)
        if k > max_items:
            return None
        full_local = (1 << k) - 1
        bit_of = {x: (1 << q) for q, x in enumerate(target_items)}
        candidates = set()
        for x in target_items:
            candidates.update(incidence[x])
        best_for_mask = {}
        for j in candidates:
            if j in forbidden:
                continue
            sm = 0
            for x in item_lists[j]:
                sm |= bit_of.get(x, 0)
            if sm:
                oldj = best_for_mask.get(sm)
                if oldj is None or costs[j] < costs[oldj]:
                    best_for_mask[sm] = j
        if not best_for_mask:
            return None
        by_bit = [[] for _ in range(k)]
        for pat in best_for_mask:
            for q in range(k):
                if pat & (1 << q):
                    by_bit[q].append(pat)
        if any(not opts for opts in by_bit):
            return None

        @lru_cache(None)
        def dp(covered):
            if covered == full_local:
                return 0, ()
            pick = -1
            few = None
            for q in range(k):
                if not (covered >> q) & 1:
                    cnt = len(by_bit[q])
                    if few is None or cnt < few:
                        pick, few = q, cnt
            best_cost = float('inf')
            best_path = None
            for pat in by_bit[pick]:
                value, path = dp(covered | pat)
                value += costs[best_for_mask[pat]]
                if value < best_cost:
                    best_cost, best_path = value, path + (best_for_mask[pat],)
            return best_cost, best_path

        value, path = dp(0)
        return list(path) if path is not None else None

    best_sel = None
    best_cost = float('inf')
    attempt = 0
    seed_deadline = start + max(0.2, time_limit * 0.26)
    while attempt == 0 or (time.monotonic() < seed_deadline and attempt < 24):
        if attempt == 0:
            noise, power, rarity = None, 1.0, 0.0
        else:
            strength = (0.08, 0.2, 0.45, 0.8)[(attempt - 1) % 4]
            noise = [math.exp((rng.random() * 2 - 1) * strength) for _ in range(m)]
            power = (1.0, 1.1, 1.25, 1.45)[(attempt - 1) % 4]
            rarity = (0.0, 0.35, 0.7, 0.0)[(attempt - 1) % 4]
        s = greedy(noise, power, rarity)
        v = total_cost(s)
        if v < best_cost:
            best_sel, best_cost = s, v
        attempt += 1

    if best_sel is None:
        return []
    best_sel, best_cost = polish(best_sel)
    best_sel, best_cost = direct_replacements(best_sel)
    best_sel, best_cost = exact_one_replacements(best_sel)
    best_sel, best_cost = direct_replacements(best_sel)
    current = set(best_sel)
    current_cost = best_cost
    counts = coverage_counts(current)

    while time.monotonic() < deadline:
        q = rng.random()
        if q < 0.10:
            k = 1
        elif q < 0.72:
            k = rng.randint(2, 4)
        elif q < 0.94:
            k = rng.randint(5, 8)
        else:
            k = rng.randint(9, 13)
        if len(current) <= k:
            continue

        order = list(current)
        rng.shuffle(order)
        if rng.random() < 0.55:
            order.sort(key=lambda i: costs[i] * (0.65 + rng.random() * 0.7), reverse=True)
        removed = order[:k]
        trial = set(current)
        lost = 0
        for i in removed:
            trial.remove(i)
            for x in item_lists[i]:
                counts[x] -= 1
                if counts[x] == 0:
                    lost |= 1 << x

        added = exact_repair(lost, trial, 15) if lost.bit_count() <= 15 else None
        if added is None:
            added = []
            residual = lost
            while residual:
                bi, br = -1, float('inf')
                for j in usable:
                    if j in trial:
                        continue
                    gain = (masks[j] & residual).bit_count()
                    if gain:
                        r = costs[j] * (0.94 + 0.12 * rng.random()) / gain
                        if r < br:
                            br, bi = r, j
                if bi < 0:
                    break
                added.append(bi)
                residual &= ~masks[bi]
            if residual:
                added = None
        failed = added is None
        added_cost = sum(costs[i] for i in added) if not failed else 0
        if not failed:
            trial.update(added)

        if failed:
            for i in removed:
                for x in item_lists[i]:
                    counts[x] += 1
            continue

        delta = added_cost - sum(costs[i] for i in removed)
        frac = min(1.0, (time.monotonic() - start) / max(0.01, deadline - start))
        temp = 28.0 * (0.08 ** frac)
        accept = delta <= 0 or rng.random() < math.exp(-delta / max(0.05, temp))
        if accept:
            current = trial
            current_cost += delta
            for i in added:
                for x in item_lists[i]:
                    counts[x] += 1
            if current_cost < best_cost:
                best_sel, best_cost = exact_one_replacements(current)
                best_sel, best_cost = direct_replacements(best_sel)
                best_sel, best_cost = polish(best_sel)
                current = set(best_sel)
                current_cost = best_cost
                counts = coverage_counts(current)
        else:
            for i in removed:
                for x in item_lists[i]:
                    counts[x] += 1

    final_mask = 0
    for i in best_sel:
        final_mask |= masks[i]
    if final_mask != full:
        # Defensive fallback; the greedy routine always returns a valid cover
        # for feasible inputs.
        best_sel = greedy()
    return sorted(best_sel)
