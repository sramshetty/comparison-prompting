import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    source = instance['sets']
    if n == 0:
        return []
    m = len(source)
    masks = []
    costs = []
    degree = [0] * n
    for s in source:
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
        z = b
        while z:
            bit = z & -z
            degree[bit.bit_length()-1] += 1
            z -= bit
    valid = [i for i, b in enumerate(masks) if b]
    full = (1 << n) - 1
    rng = random.Random(721 + n * 11 + m)
    start = time.monotonic()
    deadline = start + max(0.04, float(time_limit) - 0.12)

    order = sorted(range(n), key=lambda x: degree[x])
    bucket_masks = [0, 0, 0, 0]
    bucket_degree = [0, 0, 0, 0]
    bucket_size = [0, 0, 0, 0]
    for rank, x in enumerate(order):
        k = min(3, 4 * rank // max(1, n))
        bucket_masks[k] |= 1 << x
        bucket_degree[k] += degree[x]
        bucket_size[k] += 1
    mean_degree = sum(degree) / max(1, n)

    def prune(chosen):
        chosen = set(chosen)
        freq = [0] * n
        for i in chosen:
            b = masks[i]
            while b:
                bit = b & -b
                freq[bit.bit_length()-1] += 1
                b -= bit
        for i in sorted(chosen, key=lambda i: costs[i], reverse=True):
            b = masks[i]
            while b and freq[(b & -b).bit_length()-1] > 1:
                b &= b - 1
            if not b:
                chosen.remove(i)
                b = masks[i]
                while b:
                    bit = b & -b
                    freq[bit.bit_length()-1] -= 1
                    b -= bit
        return list(chosen)

    def greedy(power, cost_power, rarity, noise, factors=None):
        uncovered = full
        chosen = []
        used = bytearray(m)
        denom = [c ** cost_power * (factors[i] if factors is not None else 1.0)
                 for i, c in enumerate(costs)]
        gain_power = [float(g) ** power for g in range(n + 1)] if not rarity else None
        if rarity:
            weights = [(mean_degree / (bucket_degree[k] / bucket_size[k])) ** rarity
                       if bucket_size[k] else 1.0 for k in range(4)]
        while uncovered:
            best = -1
            best_score = -1.0
            if rarity:
                for i in valid:
                    if used[i]:
                        continue
                    b = masks[i] & uncovered
                    if not b:
                        continue
                    gain = sum(weights[k] * (b & bucket_masks[k]).bit_count() for k in range(4))
                    score = gain / denom[i]
                    if noise:
                        score *= rng.uniform(1.0-noise, 1.0+noise)
                    if score > best_score:
                        best_score, best = score, i
            else:
                for i in valid:
                    if used[i]:
                        continue
                    gain = (masks[i] & uncovered).bit_count()
                    if not gain:
                        continue
                    score = gain_power[gain] / denom[i]
                    if noise:
                        score *= rng.uniform(1.0-noise, 1.0+noise)
                    if score > best_score:
                        best_score, best = score, i
            if best < 0:
                return None
            chosen.append(best)
            used[best] = 1
            uncovered &= ~masks[best]
        return chosen

    def improve_one(chosen, cutoff):
        chosen = set(prune(chosen))
        while time.monotonic() < cutoff:
            freq = [0] * n
            for i in chosen:
                b = masks[i]
                while b:
                    bit = b & -b
                    freq[bit.bit_length()-1] += 1
                    b -= bit
            changed = False
            for old in sorted(chosen, key=lambda i: costs[i], reverse=True):
                if time.monotonic() >= cutoff:
                    break
                need = 0
                b = masks[old]
                while b:
                    bit = b & -b
                    if freq[bit.bit_length()-1] == 1:
                        need |= bit
                    b -= bit
                if not need:
                    chosen.remove(old)
                    b = masks[old]
                    while b:
                        bit = b & -b
                        freq[bit.bit_length()-1] -= 1
                        b -= bit
                    changed = True
                    continue

                rem = need
                adds = []
                addcost = 0
                while rem:
                    bi, bs = -1, -1.0
                    for j in valid:
                        if j == old or j in chosen or j in adds:
                            continue
                        g = (masks[j] & rem).bit_count()
                        if g and g / costs[j] > bs:
                            bi, bs = j, g / costs[j]
                    if bi < 0:
                        break
                    adds.append(bi)
                    addcost += costs[bi]
                    rem &= ~masks[bi]
                    if addcost >= costs[old]:
                        break
                if not rem and addcost < costs[old]:
                    chosen.remove(old)
                    chosen.update(adds)
                    b = masks[old]
                    while b:
                        bit = b & -b
                        freq[bit.bit_length()-1] -= 1
                        b -= bit
                    for j in adds:
                        b = masks[j]
                        while b:
                            bit = b & -b
                            freq[bit.bit_length()-1] += 1
                            b -= bit
                    changed = True
            if not changed:
                break
        return list(chosen)

    def solution_cost(sol):
        return sum(costs[i] for i in sol)

    best = None
    best_cost = float('inf')
    configs = [
        (1.0, .90, 0.0, .00), (1.0, .80, 0.0, .00), (1.0, 1.00, 0.0, .00),
        (.90, .90, 0.0, .06), (1.10, .90, 0.0, .06),
        (1.0, .85, .30, .00), (1.0, .90, .65, .00), (1.0, .85, 1.0, .00),
    ]
    run = 0
    while run < 300 and (run < len(configs) or time.monotonic() < deadline - 0.18):
        if run < len(configs):
            power, cp, rarity, noise = configs[run]
            factors = None
        else:
            if rng.random() < .18:
                power, cp = 1.0, rng.choice((.82, .90, 1.0))
                rarity = rng.choice((.20, .40, .70, 1.0))
                noise = rng.choice((0.0, .03, .07))
                factors = None
            else:
                power = rng.choice((.90, 1.0, 1.10, 1.20))
                cp = rng.choice((.78, .84, .90, .96, 1.02, 1.08))
                rarity = 0.0
                noise = rng.choice((.04, .08, .14, .22, .30))
                amp = rng.choice((0.0, .008, .015, .025))
                factors = ([rng.uniform(1-amp, 1+amp) for _ in range(m)] if amp else None)
        run += 1
        sol = greedy(power, cp, rarity, noise, factors)
        if sol is None:
            continue
        sol = prune(sol)
        c = solution_cost(sol)
        if c < best_cost:
            best, best_cost = sol, c

    if best is None:
        best = greedy(1.0, 1.0, 0.0, 0.0) or []
    best = improve_one(best, min(deadline, time.monotonic() + .10))
    return sorted(best)
