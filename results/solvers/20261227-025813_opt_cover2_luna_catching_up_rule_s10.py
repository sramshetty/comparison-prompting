import math
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    costs = [s["cost"] for s in sets]
    items = [s["items"] for s in sets]
    masks = [sum(1 << x for x in its) for its in items]
    full = (1 << n) - 1

    freq = [0] * n
    for its in items:
        for x in its:
            freq[x] += 1
    raw = [(max(1, f) ** -0.65) for f in freq]
    avg = sum(raw) / max(1, n)
    raw = [v / avg for v in raw]
    levels = (0.68, 0.88, 1.12, 1.48)
    bucket_masks = [0] * len(levels)
    for x, w in enumerate(raw):
        b = min(range(len(levels)), key=lambda j: abs(levels[j] - w))
        bucket_masks[b] |= 1 << x

    seed = (n * 1000003 + m * 9176 + sum(costs) * 131) ^ 0x5F3759DF
    rng = random.Random(seed)
    start = time.perf_counter()
    deadline = start + max(0.05, min(float(time_limit) - 0.16, 3.82))

    def prune(chosen):
        cnt = [0] * n
        for i in chosen:
            for x in items[i]:
                cnt[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                for x in items[i]:
                    cnt[x] -= 1
                chosen.remove(i)
        return chosen

    def construct(power=1.12, noise=0.0, weighted=True):
        uncovered = full
        selected = bytearray(m)
        chosen = []
        while uncovered:
            best = -1
            best_score = float("inf")
            for i, mask in enumerate(masks):
                if selected[i]:
                    continue
                part = mask & uncovered
                if not part:
                    continue
                if weighted:
                    gain = sum(levels[b] * (part & bucket_masks[b]).bit_count()
                               for b in range(len(levels)))
                else:
                    gain = part.bit_count()
                score = costs[i] / (gain ** power)
                if noise:
                    score *= rng.uniform(1.0 - noise, 1.0 + noise)
                if score < best_score:
                    best, best_score = i, score
            if best < 0:
                return []
            selected[best] = 1
            chosen.append(best)
            uncovered &= ~masks[best]
        return prune(chosen)

    def exchange_descent(chosen, max_rounds=8):
        """Try one-new-set / many-old-sets exchanges preserving coverage."""
        selected = set(chosen)
        for _ in range(max_rounds):
            cnt = [0] * n
            for i in selected:
                for x in items[i]:
                    cnt[x] += 1
            private = []
            for i in selected:
                mask = 0
                for x in items[i]:
                    if cnt[x] == 1:
                        mask |= 1 << x
                private.append((mask, i))
            private.sort(key=lambda z: costs[z[1]], reverse=True)

            best_gain = 0
            best_j = -1
            best_remove = None
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                eligible = [i for private_mask, i in private
                            if private_mask & ~mask == 0]
                if not eligible:
                    continue
                saving = sum(costs[i] for i in eligible) - costs[j]
                if saving <= best_gain:
                    continue

                # Removing several eligible sets at once is not always safe:
                # they can overlap on elements not covered by the new set.
                # Simulate removals in descending cost order to preserve cover.
                cover = cnt[:]
                for x in items[j]:
                    cover[x] += 1
                removed = []
                for i in eligible:
                    if all(cover[x] > 1 for x in items[i]):
                        removed.append(i)
                        for x in items[i]:
                            cover[x] -= 1
                gain = sum(costs[i] for i in removed) - costs[j]
                if gain > best_gain:
                    best_gain, best_j, best_remove = gain, j, removed
            if best_j < 0:
                break
            selected.difference_update(best_remove)
            selected.add(best_j)
        return list(selected)

    starts = [
        construct(1.10, 0.015, False),
        construct(1.12, 0.015, True),
        construct(1.18, 0.035, True),
        construct(1.08, 0.025, False),
    ]
    best = min(starts, key=lambda a: sum(costs[i] for i in a))
    best_cost = sum(costs[i] for i in best)
    current = best[:]
    current_cost = best_cost
    iteration = 0

    while time.perf_counter() < deadline:
        iteration += 1
        if iteration % 75 == 0:
            candidate = construct(rng.uniform(1.04, 1.22), rng.uniform(0.0, 0.055),
                                  rng.random() < 0.65)
            value = sum(costs[i] for i in candidate)
            if value < best_cost:
                best, best_cost = candidate[:], value
            if value < current_cost or rng.random() < 0.12:
                current, current_cost = candidate, value
            continue

        if iteration % 45 == 0:
            candidate = exchange_descent(current)
            value = sum(costs[i] for i in candidate)
            if value < best_cost:
                best, best_cost = candidate[:], value
            if value < current_cost:
                current, current_cost = candidate, value
            continue

        k = rng.choices((1, 2, 3, 4), (61, 26, 10, 3))[0]
        if k >= len(current):
            continue
        selected = set(current)
        counts0 = [0] * n
        for i in current:
            for x in items[i]:
                counts0[x] += 1
        rank = []
        for i in current:
            unique = 0
            for x in items[i]:
                if counts0[x] == 1:
                    unique += 1
            rank.append((costs[i] / max(1, unique), i))
        rank.sort(reverse=True)
        pool = [i for _, i in rank[:max(k, len(current) // 3)]]
        removed = rng.sample(pool, k)
        removed_set = set(removed)

        remaining_counts = counts0[:]
        for i in removed:
            for x in items[i]:
                remaining_counts[x] -= 1
        uncovered = 0
        for i in removed:
            for x in items[i]:
                if remaining_counts[x] == 0:
                    uncovered |= 1 << x

        chosen = selected - removed_set
        use_weights = rng.random() < 0.72
        repair_power = rng.uniform(1.04, 1.18)
        repair_noise = rng.uniform(0.0, 0.035)
        while uncovered:
            best_i = -1
            best_score = float("inf")
            for i, mask in enumerate(masks):
                if i in chosen:
                    continue
                part = mask & uncovered
                if not part:
                    continue
                if use_weights:
                    gain = sum(levels[b] * (part & bucket_masks[b]).bit_count()
                               for b in range(len(levels)))
                else:
                    gain = part.bit_count()
                score = costs[i] / (gain ** repair_power)
                if repair_noise:
                    score *= rng.uniform(1.0 - repair_noise, 1.0 + repair_noise)
                if score < best_score:
                    best_i, best_score = i, score
            if best_i < 0:
                break
            chosen.add(best_i)
            uncovered &= ~masks[best_i]
        if uncovered:
            continue

        candidate = prune(list(chosen))
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate[:], value

        elapsed = time.perf_counter() - start
        temperature = max(0.45, 4.5 * (1.0 - elapsed / max(0.01, deadline - start)))
        if value <= current_cost or rng.random() < math.exp((current_cost - value) / temperature):
            current, current_cost = candidate, value

    refined = exchange_descent(best, max_rounds=6)
    if sum(costs[i] for i in refined) < best_cost:
        best = refined
    return best
