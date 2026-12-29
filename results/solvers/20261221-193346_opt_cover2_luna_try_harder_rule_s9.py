import math
import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    full = (1 << n) - 1
    costs = [s['cost'] for s in raw]

    # Encode sets as Python integers for fast unions and marginal gains.
    best_for_mask = {}
    for i, s in enumerate(raw):
        mask = 0
        for x in s['items']:
            mask |= 1 << x
        if mask:
            old = best_for_mask.get(mask)
            if old is None or costs[i] < costs[old]:
                best_for_mask[mask] = i
    ids = list(best_for_mask.values())
    masks, cst = [], []
    for i in ids:
        mask = 0
        for x in raw[i]['items']:
            mask |= 1 << x
        masks.append(mask)
        cst.append(costs[i])
    q = len(ids)

    start = time.monotonic()
    deadline = start + max(.05, float(time_limit) * .94)
    rng = random.Random(4)

    def greedy(seed=(), alpha=1.0, randomize=False, rcl=1, forbidden=()):
        chosen = set(seed)
        covered = 0
        for i in chosen:
            mask = 0
            for x in raw[i]['items']:
                mask |= 1 << x
            covered |= mask
        while covered != full:
            uncovered = full ^ covered
            top = []
            for j, idx in enumerate(ids):
                if idx in chosen or idx in forbidden:
                    continue
                gain = (masks[j] & uncovered).bit_count()
                if gain == 0:
                    continue
                score = cst[j] / (gain ** alpha)
                pos = len(top)
                for z, (_, old_score) in enumerate(top):
                    if score < old_score:
                        pos = z
                        break
                top.insert(pos, (j, score))
                if len(top) > rcl:
                    top.pop()
            if not top:
                return None
            pick = top[0][0]
            if randomize and len(top) > 1:
                near = [j for j, score in top if score <= top[0][1] * 1.10]
                if near:
                    pick = near[0] if rng.random() < .45 else rng.choice(near)
            chosen.add(ids[pick])
            covered |= masks[pick]
        return chosen

    def prune(chosen):
        counts = [0] * n
        for i in chosen:
            for x in raw[i]['items']:
                counts[x] += 1
        for i in sorted(chosen, key=lambda z: costs[z], reverse=True):
            items = raw[i]['items']
            if all(counts[x] > 1 for x in items):
                chosen.remove(i)
                for x in items:
                    counts[x] -= 1
        return chosen

    def total_cost(chosen):
        return sum(costs[i] for i in chosen)

    best = None
    best_cost = float('inf')
    init_deadline = start + max(.03, float(time_limit) * .75)
    for run in range(100000):
        if time.monotonic() >= init_deadline:
            break
        if run == 0:
            alpha, rcl = 1.0, 1
        else:
            alpha = rng.choice((0.72, 0.82, 0.9, 0.96, 1.04, 1.12, 1.25))
            rcl = rng.choice((2, 3, 5, 8))
        cand = greedy(alpha=alpha, randomize=(run != 0), rcl=rcl)
        if cand is None:
            continue
        cand = prune(cand)
        c = total_cost(cand)
        if c < best_cost:
            best, best_cost = cand, c

    if best is None:
        return list(range(m))

    current = set(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        base = current if (iteration % 5 and rng.random() < .55) else best
        work = set(base)
        if len(work) < 2:
            break
        if iteration % 9 == 0:
            k = min(len(work), rng.randint(4, 9))
        else:
            k = min(len(work), 1 if rng.random() < .35 else rng.randint(2, 4))
        victims = rng.sample(tuple(work), k)
        for i in victims:
            work.remove(i)
        alpha = rng.choice((0.78, 0.9, 1.0, 1.12, 1.25))
        if k == 1:
            cand = greedy(work, alpha=alpha, randomize=True, rcl=5, forbidden=victims)
            if cand is None:
                cand = greedy(work, alpha=alpha, randomize=True, rcl=5)
        else:
            cand = greedy(work, alpha=alpha, randomize=True, rcl=5)
        if cand is None:
            continue
        cand = prune(cand)
        c = total_cost(cand)
        if c < best_cost:
            best, best_cost = cand, c
        delta = c - current_cost
        temp = max(1.5, best_cost * .009 * (.25 + .75 * (1 - (iteration % 160) / 160)))
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            current, current_cost = cand, c
        if iteration % 35 == 0:
            current, current_cost = set(best), best_cost
    return sorted(best)
