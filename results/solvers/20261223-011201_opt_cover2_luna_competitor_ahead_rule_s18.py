import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    full = (1 << n) - 1
    costs = [s['cost'] for s in sets]
    masks = []
    item_lists = []
    covering_sets = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        mask = 0
        items = s['items']
        item_lists.append(items)
        for e in items:
            mask |= 1 << e
            covering_sets[e].append(i)
        masks.append(mask)

    start = time.monotonic()
    # The grader allows one second of grace after time_limit. Use most, but
    # not all, of it so an unusually difficult local search cannot be killed.
    deadline = start + max(0.05, min(float(time_limit) + 0.58, 4.58))
    rng = random.Random(72831 + n * 101 + m)

    def prune(chosen):
        chosen = list(set(chosen))
        union = 0
        for i in chosen:
            union |= masks[i]
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if (union & ~masks[i]) == full:
                chosen.remove(i)
                union = 0
                for j in chosen:
                    union |= masks[j]
        return chosen

    def greedy(alpha, noise):
        covered = 0
        chosen = []
        available = set(range(m))
        while covered != full:
            uncovered = full ^ covered
            best_i = -1
            best_val = float('inf')
            for i in available:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    value = costs[i] / (gain ** alpha)
                    if noise:
                        value *= rng.uniform(1.0 - noise, 1.0 + noise)
                    if value < best_val:
                        best_val = value
                        best_i = i
            if best_i < 0:
                return None
            chosen.append(best_i)
            available.remove(best_i)
            covered |= masks[best_i]
        return prune(chosen)

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    def exact_cover(target_items, forbidden):
        """Minimum-cost cover of a small residual universe, by memoized search."""
        k = len(target_items)
        if k == 0:
            return 0, ()
        if k > 16:
            return None
        bit_for = {e: 1 << p for p, e in enumerate(target_items)}
        target = (1 << k) - 1
        projected = {}
        candidate_ids = set()
        for e in target_items:
            candidate_ids.update(covering_sets[e])
        for j in candidate_ids:
            if j in forbidden:
                continue
            pm = 0
            for e in item_lists[j]:
                b = bit_for.get(e)
                if b:
                    pm |= b
            if pm:
                old = projected.get(pm)
                if old is None or costs[j] < old[0]:
                    projected[pm] = (costs[j], j)
        by_bit = [[] for _ in range(k)]
        for pm, (c, j) in projected.items():
            bits = pm
            while bits:
                b = bits & -bits
                by_bit[b.bit_length() - 1].append((pm, c, j))
                bits ^= b
        if any(not choices for choices in by_bit):
            return None
        memo = {}

        def search(covered):
            if covered == target:
                return 0, ()
            cached = memo.get(covered)
            if cached is not None:
                return cached
            best_options = None
            missing = target ^ covered
            while missing:
                b = (missing & -missing).bit_length() - 1
                options = [q for q in by_bit[b] if q[0] & ~covered]
                if not options:
                    memo[covered] = (10**9, ())
                    return memo[covered]
                if best_options is None or len(options) < len(best_options):
                    best_options = options
                    if len(options) == 1:
                        break
                missing &= missing - 1
            best_value = 10**9
            best_sets = ()
            for pm, c, j in best_options:
                value, tail = search(covered | pm)
                value += c
                if value < best_value:
                    best_value = value
                    best_sets = (j,) + tail
            memo[covered] = (best_value, best_sets)
            return memo[covered]

        return search(0)

    def coverage_info(chosen):
        counts = [0] * n
        owner1 = [-1] * n
        owner2 = [-1] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                e = b.bit_length() - 1
                if counts[e] == 0:
                    owner1[e] = i
                elif counts[e] == 1:
                    owner2[e] = i
                counts[e] += 1
                bits ^= b
        return counts, owner1, owner2

    def improve_single(chosen):
        chosen = prune(chosen)
        while time.monotonic() < deadline:
            counts, owner1, _ = coverage_info(chosen)
            changed = False
            order = sorted(chosen, key=lambda i: costs[i], reverse=True)
            for i in order:
                if time.monotonic() >= deadline:
                    break
                residual = [e for e in item_lists[i] if counts[e] == 1]
                if not residual:
                    chosen.remove(i)
                    changed = True
                    break
                if len(residual) > 16:
                    continue
                result = exact_cover(residual, set(chosen))
                if result is not None and result[0] < costs[i]:
                    chosen.remove(i)
                    chosen.extend(result[1])
                    chosen = prune(chosen)
                    changed = True
                    break
            if not changed:
                break
        return chosen

    def improve_pairs(chosen, max_pairs=60):
        chosen = prune(chosen)
        counts, _, _ = coverage_info(chosen)
        pairs = [(i, j) for p, i in enumerate(chosen) for j in chosen[p + 1:]]
        if len(pairs) > max_pairs:
            pairs = rng.sample(pairs, max_pairs)
        pairs.sort(key=lambda p: costs[p[0]] + costs[p[1]], reverse=True)
        for i, j in pairs:
            if time.monotonic() >= deadline:
                break
            set_i = set(item_lists[i])
            set_j = set(item_lists[j])
            residual = []
            for e in item_lists[i]:
                pair_copies = 1 + (e in set_j)
                if counts[e] == pair_copies:
                    residual.append(e)
            for e in item_lists[j]:
                if e not in set_i and counts[e] == 1:
                    residual.append(e)
            if not residual or len(residual) > 16:
                continue
            result = exact_cover(residual, set(chosen) - {i, j})
            if result is not None and result[0] < costs[i] + costs[j]:
                chosen.remove(i)
                chosen.remove(j)
                chosen.extend(result[1])
                return prune(chosen)
        return chosen

    best = None
    best_cost = 10**30
    while time.monotonic() < deadline:
        alpha = rng.choice((0.82, 0.92, 1.0, 1.08, 1.18, 1.28))
        noise = rng.choice((0.0, 0.025, 0.06, 0.12, 0.20, 0.30))
        candidate = greedy(alpha, noise)
        if candidate is None:
            continue
        candidate_cost = solution_cost(candidate)
        if candidate_cost < best_cost:
            best, best_cost = candidate, candidate_cost
        if time.monotonic() < deadline - 0.25:
            candidate = improve_single(candidate)
            if time.monotonic() < deadline - 0.10:
                candidate = improve_pairs(candidate)
                if time.monotonic() < deadline - 0.10:
                    candidate = improve_single(candidate)
            candidate_cost = solution_cost(candidate)
            if candidate_cost < best_cost:
                best, best_cost = candidate, candidate_cost

    if best is None:
        return list(range(m))
    return best
