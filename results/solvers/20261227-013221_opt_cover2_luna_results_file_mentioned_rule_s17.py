import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n <= 0:
        return []

    masks, costs, nonempty = [], [], []
    freq = [0] * n
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])
        if mask:
            nonempty.append(len(masks) - 1)
            for b in _bits(mask):
                freq[b] += 1

    avg_size = sum(masks[i].bit_count() for i in nonempty) / max(1, len(nonempty))
    if avg_size > 25:
        exponents = (1.00, 1.04, 1.08, 1.12, 1.17, 1.23, 1.30)
    else:
        exponents = (1.02, 1.10, 1.18, 1.25, 1.33, 1.42, 1.52)

    # Frequency-weighted gains give scarce universe elements extra attention.
    def make_bins(alpha):
        weights = [(max(freq) / max(1, f)) ** alpha for f in freq]
        order = sorted(range(n), key=weights.__getitem__)
        bins = []
        k = 5
        for t in range(k):
            ids = order[t * n // k:(t + 1) * n // k]
            bm = 0
            for b in ids:
                bm |= 1 << b
            bins.append((bm, sum(weights[b] for b in ids) / max(1, len(ids))))
        return bins

    weighted_bins = [make_bins(0.45), make_bins(0.80), make_bins(1.10)]
    rng = random.Random(88172645463325252 + n * 17 + m)
    deadline = time.monotonic() + max(0.05, min(float(time_limit), 4.0) - 0.20)
    refine_at = deadline - min(1.30, max(0.55, float(time_limit) * 0.32))

    def gain_of(i, uncovered, bins):
        if bins is None:
            return (masks[i] & uncovered).bit_count()
        value = 0.0
        mi = masks[i] & uncovered
        for bm, weight in bins:
            value += weight * (mi & bm).bit_count()
        return value

    def greedy(noise, exponent, bins=None):
        uncovered = (1 << n) - 1
        selected = []
        selected_flag = bytearray(m)
        factors = [rng.uniform(1.0 - noise, 1.0 + noise) for _ in range(m)] if noise else None
        while uncovered:
            best = -1
            best_score = float('inf')
            for i in nonempty:
                if selected_flag[i]:
                    continue
                gain = gain_of(i, uncovered, bins)
                if gain:
                    score = costs[i] * (factors[i] if factors else 1.0) / (gain ** exponent)
                    if score < best_score:
                        best, best_score = i, score
            if best < 0:
                return None
            selected.append(best)
            selected_flag[best] = 1
            uncovered &= ~masks[best]
        return selected

    def prune(selected):
        selected = set(selected)
        while True:
            counts = [0] * n
            for i in selected:
                for b in _bits(masks[i]):
                    counts[b] += 1
            removable = [i for i in selected if all(counts[b] > 1 for b in _bits(masks[i]))]
            if not removable:
                return selected
            removable.sort(key=lambda i: costs[i], reverse=True)
            for i in removable:
                if i in selected and all(counts[b] > 1 for b in _bits(masks[i])):
                    selected.remove(i)
                    for b in _bits(masks[i]):
                        counts[b] -= 1

    def compact(sel):
        selected = prune(sel)
        for _ in range(2):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for i in selected:
                for b in _bits(masks[i]):
                    counts[b] += 1
            changed = False
            for old in sorted(selected, key=lambda i: costs[i], reverse=True):
                if time.monotonic() >= deadline:
                    break
                if old not in selected:
                    continue
                need = 0
                for b in _bits(masks[old]):
                    if counts[b] == 1:
                        need |= 1 << b
                if not need:
                    selected.remove(old)
                    for b in _bits(masks[old]):
                        counts[b] -= 1
                    changed = True
                    continue
                remain = need
                bundle = []
                bundle_cost = 0
                while remain and bundle_cost < costs[old]:
                    best = -1
                    best_ratio = float('inf')
                    for j in nonempty:
                        if j in selected or j in bundle:
                            continue
                        gain = (masks[j] & remain).bit_count()
                        if gain:
                            ratio = costs[j] / gain
                            if ratio < best_ratio:
                                best, best_ratio = j, ratio
                    if best < 0:
                        break
                    bundle.append(best)
                    bundle_cost += costs[best]
                    remain &= ~masks[best]
                if not remain and bundle_cost < costs[old]:
                    selected.remove(old)
                    for b in _bits(masks[old]):
                        counts[b] -= 1
                    for j in bundle:
                        selected.add(j)
                        for b in _bits(masks[j]):
                            counts[b] += 1
                    changed = True
            if not changed:
                break
        return selected

    def add_drop(selected):
        """Insert one set, then delete all sets rendered redundant."""
        selected = set(selected)
        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            counts = [0] * n
            for i in selected:
                for b in _bits(masks[i]):
                    counts[b] += 1
            current = sum(costs[i] for i in selected)
            private = {}
            for i in selected:
                p = 0
                for b in _bits(masks[i]):
                    if counts[b] == 1:
                        p |= 1 << b
                private[i] = p
            order = sorted(selected, key=lambda i: costs[i], reverse=True)
            best_j, best_removed, best_cost = -1, None, current
            for j in nonempty:
                if j in selected:
                    continue
                mj = masks[j]
                possible = [i for i in order if private[i] and (private[i] & ~mj) == 0]
                if not possible or sum(costs[i] for i in possible) <= costs[j]:
                    continue
                cc = counts.copy()
                for b in _bits(mj):
                    cc[b] += 1
                total = current + costs[j]
                removed = []
                for i in possible:
                    if all(cc[b] > 1 for b in _bits(masks[i])):
                        removed.append(i)
                        total -= costs[i]
                        for b in _bits(masks[i]):
                            cc[b] -= 1
                if total < best_cost:
                    best_j, best_removed, best_cost = j, removed, total
                if time.monotonic() >= deadline:
                    break
            if best_j < 0:
                break
            selected.add(best_j)
            for i in best_removed:
                selected.discard(i)
        return selected

    def repair(base, exponent, noise, bins=None):
        selected = set(base)
        covered = 0
        for i in selected:
            covered |= masks[i]
        uncovered = ((1 << n) - 1) & ~covered
        factors = [rng.uniform(1.0 - noise, 1.0 + noise) for _ in range(m)] if noise else None
        while uncovered:
            best = -1
            best_score = float('inf')
            for i in nonempty:
                if i in selected:
                    continue
                gain = gain_of(i, uncovered, bins)
                if gain:
                    score = costs[i] * (factors[i] if factors else 1.0) / (gain ** exponent)
                    if score < best_score:
                        best, best_score = i, score
            if best < 0:
                return None
            selected.add(best)
            uncovered &= ~masks[best]
        return prune(selected)

    best_solution = None
    best_cost = float('inf')
    run = 0
    while time.monotonic() < refine_at:
        bins = None
        if run == 0:
            noise, exponent = 0.0, exponents[min(2, len(exponents) - 1)]
        else:
            exponent = rng.choice(exponents)
            noise = rng.choice((0.003, 0.008, 0.015, 0.03, 0.05, 0.08))
            if run % 5 == 2:
                bins = rng.choice(weighted_bins)
        raw = greedy(noise, exponent, bins)
        run += 1
        if raw is None:
            break
        sol = compact(raw)
        total = sum(costs[i] for i in sol)
        if total < best_cost:
            sol = add_drop(sol)
            total = sum(costs[i] for i in sol)
            if total < best_cost:
                best_solution, best_cost = sol, total

    if best_solution is not None:
        current = set(best_solution)
        current_cost = best_cost
        temperature = max(8.0, best_cost * 0.0025)
        while time.monotonic() < deadline:
            ordered = sorted(current, key=lambda i: costs[i], reverse=True)
            if not ordered:
                break
            anchor = rng.choice(ordered[:max(1, min(20, len(ordered)))])
            count = rng.choice((1, 2, 2, 3, 3, 4, 5, 7))
            removed = {anchor}
            if count > 1:
                pool = [i for i in current if i != anchor]
                pool.sort(key=lambda i: (masks[i] & masks[anchor]).bit_count(), reverse=True)
                take = min(count - 1, len(pool))
                if rng.random() < 0.7:
                    removed.update(pool[:take])
                else:
                    removed.update(rng.sample(pool, take))
            candidate = repair(current - removed, rng.choice(exponents), rng.choice((0.0, 0.02, 0.05)))
            if candidate is None:
                continue
            c = sum(costs[i] for i in candidate)
            if c < best_cost:
                candidate = compact(candidate)
                candidate = add_drop(candidate)
                c = sum(costs[i] for i in candidate)
                if c < best_cost:
                    best_solution, best_cost = candidate, c
            if c <= current_cost or rng.random() < math.exp(min(0.0, (current_cost - c) / temperature)):
                current, current_cost = candidate, c
            temperature *= 0.995

    if best_solution is not None:
        return sorted(best_solution)
    return list(range(m))


def _bits(mask):
    while mask:
        lb = mask & -mask
        yield lb.bit_length() - 1
        mask ^= lb
