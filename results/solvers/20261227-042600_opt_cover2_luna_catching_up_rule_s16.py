import random
import time
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    full = (1 << n) - 1
    masks = []
    costs = []
    for s in sets:
        mask = 0
        for x in s['items']:
            mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])

    duration = max(0.05, min(float(time_limit) + 0.20, 4.20))
    start = time.monotonic()
    deadline = start + duration
    initial_deadline = start + duration * 0.35
    rng = random.Random()

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits -= bit
        order = sorted(chosen, key=lambda i: costs[i], reverse=True)
        alive = set(chosen)
        for i in order:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                if counts[bit.bit_length() - 1] <= 1:
                    break
                bits -= bit
            else:
                alive.remove(i)
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] -= 1
                    bits -= bit
        return list(alive)

    def improve(chosen):
        # Replace groups whose removal remains covered after adding one set.
        for _ in range(4):
            counts = [0] * n
            for i in chosen:
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] += 1
                    bits -= bit
            private = []
            for i in chosen:
                req = 0
                bits = masks[i]
                while bits:
                    bit = bits & -bits
                    if counts[bit.bit_length() - 1] == 1:
                        req |= bit
                    bits -= bit
                private.append(req)
            selected = set(chosen)
            best_saving = 0
            best_j = -1
            best_removed = None
            for j, mask in enumerate(masks):
                if j in selected:
                    continue
                removed = []
                removed_cost = 0
                retained_cover = 0
                for p, i in zip(private, chosen):
                    if (p & ~mask) == 0:
                        removed.append(i)
                        removed_cost += costs[i]
                    else:
                        retained_cover |= masks[i]
                saving = removed_cost - costs[j]
                if saving > best_saving and (retained_cover | mask) == full:
                    best_saving = saving
                    best_j = j
                    best_removed = removed
            if best_j < 0:
                break
            gone = set(best_removed)
            chosen = [i for i in chosen if i not in gone]
            chosen.append(best_j)
            chosen = prune(chosen)
        return chosen

    def build(seed, noise):
        chosen = list(seed)
        used = set(chosen)
        covered = 0
        for i in chosen:
            covered |= masks[i]
        while covered != full:
            best_i = -1
            best_score = float('inf')
            missing = full ^ covered
            for i, mask in enumerate(masks):
                if i in used:
                    continue
                gain = (mask & missing).bit_count()
                if gain:
                    score = (costs[i] / gain) * (1.0 + noise * rng.random())
                    if score < best_score:
                        best_score = score
                        best_i = i
            if best_i < 0:
                break
            used.add(best_i)
            chosen.append(best_i)
            covered |= masks[best_i]
        if covered != full:
            return None
        return improve(prune(chosen))

    def total(sol):
        return sum(costs[i] for i in sol)

    def ruin(base):
        k = len(base)
        if k < 2:
            return base
        r = rng.random()
        if r < 0.35:
            count = 1
        elif r < 0.72:
            count = rng.randint(2, max(2, k // 6))
        else:
            count = rng.randint(max(2, k // 6), max(2, k * 2 // 5))
        count = min(count, k - 1)
        counts = [0] * n
        for i in base:
            bits = masks[i]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits -= bit
        keys = []
        for i in base:
            private = 0
            bits = masks[i]
            while bits:
                bit = bits & -bits
                if counts[bit.bit_length() - 1] == 1:
                    private += 1
                bits -= bit
            weight = costs[i] / (private + 2.0)
            key = -math.log(max(1e-12, rng.random())) / weight
            keys.append((key, i))
        gone = {i for _, i in sorted(keys)[:count]}
        return [i for i in base if i not in gone]

    best = None
    best_cost = float('inf')
    current = None
    current_cost = float('inf')

    while time.monotonic() < initial_deadline:
        candidate = build([], rng.uniform(0.0, 0.15))
        if candidate is None:
            continue
        value = total(candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        if current is None or value < current_cost:
            current, current_cost = candidate, value

    if best is None:
        best = build([], 0.0)
        return best or []
    if current is None:
        current, current_cost = best, best_cost

    while time.monotonic() < deadline:
        base = best if rng.random() < 0.72 else current
        seed = ruin(base)
        candidate = build(seed, rng.uniform(0.0, 0.15))
        if candidate is None:
            continue
        value = total(candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        if value <= current_cost:
            current, current_cost = candidate, value
        elif rng.random() < 0.05 and value < current_cost * 1.02:
            current, current_cost = candidate, value

    return best
