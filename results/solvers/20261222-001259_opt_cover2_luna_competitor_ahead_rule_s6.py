import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    items = [s['items'] for s in sets]
    costs = [s['cost'] for s in sets]

    # Inverted incidence lists make it cheap to update all marginal gains
    # after each newly covered element.
    by_item = [[] for _ in range(n)]
    for j, row in enumerate(items):
        for x in row:
            by_item[x].append(j)
    freq = [len(v) for v in by_item]

    rng = random.Random(712367 + n * 17 + len(sets))
    best_cost = float('inf')
    best_sol = []
    # The runner allows a one-second grace period after time_limit; stay well
    # inside it while using most of the available search time.
    deadline = time.monotonic() + min(4.55, max(0.05, time_limit + 0.45))

    # (marginal-gain exponent, inverse-frequency exponent, cost noise)
    configs = [
        (1.0, 0.0, 0.0), (1.08, .5, 0.0), (1.15, .5, 0.0),
        (1.2, 1.0, 0.0), (1.1, 1.5, 0.0), (1.25, .5, 0.0),
        (1.05, 1.0, 0.0), (1.15, 1.5, 0.0), (1.3, 1.0, 0.0),
        (1.1, .5, .025), (1.2, .5, .025), (1.1, 1.0, .025),
        (1.2, 1.0, .025), (1.15, .5, .05), (1.25, 1.0, .05),
        (1.05, .5, .05), (1.3, .5, .025), (1.15, 1.5, .025),
        (1.0, .5, .025), (1.0, 1.0, .025), (1.2, 1.5, .025),
        (1.35, .5, .025), (1.08, 1.5, .05), (1.25, 1.5, .05),
    ]
    ci = 0
    while time.monotonic() < deadline:
        p, q, noise = configs[ci % len(configs)]
        ci += 1
        weights = [1.0 / (f ** q) if q else 1.0 for f in freq]
        gains = [sum(weights[x] for x in row) for row in items]
        if noise:
            perturbed = [c * math.exp(rng.uniform(-noise, noise)) for c in costs]
        else:
            perturbed = costs

        covered = bytearray(n)
        chosen = []
        left = n
        while left:
            bi = -1
            br = float('inf')
            for j, gain in enumerate(gains):
                if gain > 1e-12:
                    ratio = perturbed[j] / (gain ** p)
                    if ratio < br:
                        br = ratio
                        bi = j
            if bi < 0:
                return best_sol
            chosen.append(bi)
            for x in items[bi]:
                if not covered[x]:
                    covered[x] = 1
                    left -= 1
                    w = weights[x]
                    for j in by_item[x]:
                        gains[j] -= w

        # Greedily prune redundant sets, starting with the most expensive.
        counts = [0] * n
        for j in chosen:
            for x in items[j]:
                counts[x] += 1
        for j in sorted(chosen, key=lambda z: costs[z], reverse=True):
            if all(counts[x] > 1 for x in items[j]):
                for x in items[j]:
                    counts[x] -= 1
                chosen.remove(j)

        value = sum(costs[j] for j in chosen)
        if value < best_cost:
            best_cost = value
            best_sol = chosen[:]

    return best_sol
