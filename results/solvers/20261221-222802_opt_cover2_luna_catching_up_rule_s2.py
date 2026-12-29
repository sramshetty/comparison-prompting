import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n <= 0:
        return []
    full = (1 << n) - 1
    masks = []
    costs = []
    for s in sets:
        b = 0
        for x in s['items']:
            if 0 <= x < n:
                b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])

    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) * 0.87)
    rng = random.Random(18973 + n * 31 + m)

    def greedy(alpha, noise):
        missing = full
        chosen = []
        powers = [0.0] * (n + 1)
        for g in range(1, n + 1):
            powers[g] = g ** alpha
        while missing:
            bi, best = -1, float('inf')
            for i, b in enumerate(masks):
                g = (b & missing).bit_count()
                if g:
                    key = costs[i] / powers[g]
                    if noise:
                        key *= rng.uniform(1.0 - noise, 1.0 + noise)
                    if key < best:
                        best, bi = key, i
            if bi < 0:
                return chosen
            chosen.append(bi)
            missing &= ~masks[bi]
        return chosen

    def compact(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * n
        for i in chosen:
            b = masks[i]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b ^= bit
        chosen.sort(key=lambda i: costs[i], reverse=True)
        out = []
        for i in chosen:
            b = masks[i]
            removable = True
            while b:
                bit = b & -b
                if counts[bit.bit_length() - 1] == 1:
                    removable = False
                    break
                b ^= bit
            if removable:
                b = masks[i]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] -= 1
                    b ^= bit
            else:
                out.append(i)
        return out

    best = None
    best_cost = float('inf')
    trial = 0
    # Try several powers: slightly superlinear gain often corrects greedy's
    # tendency to collect many small overlapping sets.
    alphas = (1.0, 1.10, 1.20, 1.30, 1.15, 1.25, 1.40)
    while trial < 100 and (trial < 2 or time.monotonic() < start + 0.80 * (deadline - start)):
        alpha = alphas[trial % len(alphas)]
        noise = (0.0, 0.06, 0.12, 0.20)[(trial // len(alphas)) % 4]
        sol = compact(greedy(alpha, noise))
        c = sum(costs[i] for i in sol)
        if c < best_cost:
            best, best_cost = sol, c
        trial += 1

    if best is None:
        best = compact(greedy(1.0, 0.0))
        best_cost = sum(costs[i] for i in best)

    # Simulated destroy-and-repair search. Small groups of sets are removed,
    # and the holes are covered again. Occasional uphill moves escape greedy
    # local minima; the best feasible solution is retained throughout.
    current = list(best)
    selected = [False] * m
    counts = [0] * n

    def rebuild_count():
        nonlocal counts, selected
        selected = [False] * m
        counts = [0] * n
        for i in current:
            selected[i] = True
            b = masks[i]
            while b:
                bit = b & -b
                counts[bit.bit_length() - 1] += 1
                b ^= bit

    rebuild_count()
    curcost = best_cost
    attempts = 0
    temp = 12.0
    while time.monotonic() < deadline - 0.012:
        if not current:
            break
        if attempts and attempts % 250 == 0:
            # Cool and periodically reheat to continue exploring.
            temp = 3.0 + 22.0 * (0.5 + 0.5 * math.sin(attempts * 0.013))
        r = rng.random()
        k = 1 if r < 0.40 else (2 if r < 0.78 else 3)
        k = min(k, len(current))
        pool = list(current)
        removed = []
        for _ in range(k):
            if rng.random() < 0.65:
                total = sum(costs[i] for i in pool)
                r = rng.random() * total
                old = pool[-1]
                for i in pool:
                    r -= costs[i]
                    if r <= 0:
                        old = i
                        break
            else:
                old = rng.choice(pool)
            pool.remove(old)
            removed.append(old)
        remcost = sum(costs[i] for i in removed)

        exposed = 0
        for i in removed:
            b = masks[i]
            while b:
                bit = b & -b
                x = bit.bit_length() - 1
                counts[x] -= 1
                if counts[x] == 0:
                    exposed |= bit
                b ^= bit

        missing = exposed
        additions = []
        addcost = 0
        # Fill all holes (subject to a modest cutoff so hopeless proposals do
        # not spend much time repairing an expensive destroyed group).
        while missing and addcost <= remcost + 45:
            bi, bestkey = -1, float('inf')
            for j, b in enumerate(masks):
                if selected[j] or j in removed:
                    continue
                g = (b & missing).bit_count()
                if g:
                    key = costs[j] / (g ** 1.08)
                    if key < bestkey:
                        bi, bestkey = j, key
            if bi < 0:
                break
            additions.append(bi)
            addcost += costs[bi]
            missing &= ~masks[bi]

        delta = addcost - remcost
        # Reject incomplete / highly costly repairs. Otherwise anneal among
        # the nearby feasible solutions.
        accept = (not missing and addcost <= remcost + 45 and
                  (delta <= 0 or rng.random() < math.exp(-delta / temp)))
        if accept:
            removed_set = set(removed)
            current = [i for i in current if i not in removed_set]
            current.extend(additions)
            current = compact(current)
            rebuild_count()
            curcost = sum(costs[i] for i in current)
            if curcost < best_cost:
                best, best_cost = list(current), curcost
        else:
            for i in removed:
                b = masks[i]
                while b:
                    bit = b & -b
                    counts[bit.bit_length() - 1] += 1
                    b ^= bit
        attempts += 1

    return best
