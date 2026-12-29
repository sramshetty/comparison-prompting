import random
import time


def solve(instance, time_limit):
    sets = instance['sets']
    n = instance['universe']
    m = len(sets)
    costs = [int(s['cost']) for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    freq = [0] * n
    min_cost = [10**18] * n
    min_density = [float('inf')] * n
    for i, its in enumerate(items):
        mask = 0
        density = costs[i] / max(1, len(its))
        for e in its:
            mask |= 1 << e
            freq[e] += 1
            if costs[i] < min_cost[e]:
                min_cost[e] = costs[i]
            if density < min_density[e]:
                min_density[e] = density
        masks.append(mask)
    full = (1 << n) - 1
    avg_min = sum(min_cost) / max(1, n)
    avg_density = sum(min_density) / max(1, n)
    max_freq = max(freq) if freq else 1
    rar = [max_freq / max(1, f) for f in freq]
    cheapness = [c / avg_min for c in min_cost]
    relative_density = [d / avg_density for d in min_density]
    combined = [rar[e] * cheapness[e] for e in range(n)]
    density_mix = [rar[e] * (relative_density[e] ** 2) for e in range(n)]
    density_mild = [(rar[e] * relative_density[e]) ** 0.5 for e in range(n)]

    start = time.monotonic()
    deadline = start + max(0.05, min(float(time_limit) - 0.30, 3.55))

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            for e in items[i]:
                counts[e] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[e] > 1 for e in items[i]):
                chosen.remove(i)
                for e in items[i]:
                    counts[e] -= 1
        return chosen

    def greedy(p, q, alpha, rng=None, jitter=0.0, custom_weights=None):
        if custom_weights is not None:
            weights = custom_weights
        elif p == 0 and q == 0:
            weights = None
        else:
            weights = [rar[e] ** p * cheapness[e] ** q for e in range(n)]
        chosen = set()
        covered = 0
        while covered != full:
            uncovered = full ^ covered
            best = -1
            best_value = float('inf')
            for i, mask in enumerate(masks):
                if i in chosen:
                    continue
                if weights is None:
                    gain = (mask & uncovered).bit_count()
                else:
                    gain = 0.0
                    for e in items[i]:
                        if (uncovered >> e) & 1:
                            gain += weights[e]
                if gain <= 0:
                    continue
                value = costs[i] / (gain ** alpha)
                if jitter:
                    value *= 1.0 + rng.uniform(-jitter, jitter)
                if value < best_value:
                    best_value = value
                    best = i
            if best < 0:
                return None
            chosen.add(best)
            covered |= masks[best]
        return prune(chosen)

    def improve(chosen, stop_at):
        changed = True
        while changed and time.monotonic() < stop_at:
            changed = False
            counts = [0] * n
            for i in chosen:
                for e in items[i]:
                    counts[e] += 1
            for old in sorted(chosen, key=lambda j: costs[j], reverse=True):
                private = 0
                for e in items[old]:
                    if counts[e] == 1:
                        private |= 1 << e
                if not private:
                    chosen.remove(old)
                    changed = True
                    break
                replacement = None
                for weights, alpha in ((None, 1.0), (combined, 1.0),
                                       (rar, 1.0), (None, 1.25)):
                    missing = private
                    additions = []
                    add_cost = 0
                    while missing:
                        best = -1
                        best_value = float('inf')
                        for j, mask in enumerate(masks):
                            if j in chosen:
                                continue
                            overlap = mask & missing
                            if not overlap:
                                continue
                            if weights is None:
                                gain = overlap.bit_count()
                            else:
                                gain = 0.0
                                for e in items[j]:
                                    if (missing >> e) & 1:
                                        gain += weights[e]
                            value = costs[j] / (gain ** alpha)
                            if value < best_value:
                                best_value = value
                                best = j
                        if best < 0:
                            break
                        add_cost += costs[best]
                        if add_cost >= costs[old]:
                            break
                        additions.append(best)
                        missing &= ~masks[best]
                    if not missing and add_cost < costs[old]:
                        replacement = additions
                        break
                    if time.monotonic() >= stop_at:
                        break
                if replacement is not None:
                    chosen.remove(old)
                    chosen.update(replacement)
                    changed = True
                    break
                if time.monotonic() >= stop_at:
                    break
        return chosen

    configs = [
        (1.0, 1.0, 1.10), (1.0, 0.5, 1.10),
        (1.0, 0.0, 1.10), (0.5, 1.0, 1.20),
        (0.5, 0.5, 1.20), (1.0, 1.0, 1.00),
        (1.0, 0.0, 1.20), (1.5, 0.0, 1.20),
        (1.0, 0.5, 1.20), (0.5, 1.0, 1.00),
        (1.0, 1.0, 1.25), (0.0, 1.0, 1.00),
        (1.5, 0.5, 1.15), (0.0, 0.0, 1.15),
        (1.0, 1.5, 1.10), (0.5, 0.5, 1.10),
    ]
    rng = random.Random(731927)
    candidates = []
    seen = set()

    def keep(sol):
        if sol is not None:
            key = frozenset(sol)
            if key not in seen:
                seen.add(key)
                candidates.append((sum(costs[i] for i in sol), sol))

    for idx, (p, q, alpha) in enumerate(configs):
        if time.monotonic() >= deadline - 1.05:
            break
        keep(greedy(p, q, alpha))
        if idx == 4 and time.monotonic() < deadline - 1.25:
            keep(greedy(0, 0, 1.20, custom_weights=density_mix))
            keep(greedy(0, 0, 1.20, custom_weights=density_mild))

    random_configs = ((1.0, 1.0, 1.10), (1.0, 0.5, 1.15),
                      (1.0, 0.0, 1.10), (0.5, 1.0, 1.20),
                      (1.0, 1.0, 1.25), (0.0, 0.0, 1.15))
    k = 0
    while time.monotonic() < deadline - 1.05 and k < 20:
        p, q, alpha = random_configs[k % len(random_configs)]
        keep(greedy(p, q, alpha, rng, 0.075 + 0.035 * (k % 3)))
        k += 1

    if not candidates:
        return list(range(m))

    candidates.sort(key=lambda z: z[0])
    best_cost, best = candidates[0]
    for _, candidate in candidates[:3]:
        if time.monotonic() >= deadline - 0.03:
            break
        refined = improve(candidate.copy(), min(deadline - 0.01,
                                                time.monotonic() + 0.55))
        value = sum(costs[i] for i in refined)
        if value < best_cost:
            best_cost, best = value, refined.copy()

    return sorted(best)
