import time
import random


def solve(instance, time_limit):
    start = time.monotonic()
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    masks = []
    costs = [s['cost'] for s in sets]
    for s in sets:
        x = 0
        for a in s['items']:
            x |= 1 << a
        masks.append(x)
    full = (1 << n) - 1
    deadline = start + max(0.05, time_limit - 0.30)
    rng = random.Random(821)

    def clean(chosen):
        cov = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                b = x & -x
                cov[b.bit_length()-1] += 1
                x -= b
        chosen = sorted(chosen, key=lambda i: costs[i], reverse=True)
        ans = []
        for i in chosen:
            x = masks[i]
            removable = True
            while x:
                b = x & -x
                if cov[b.bit_length()-1] == 1:
                    removable = False
                    break
                x -= b
            if removable:
                x = masks[i]
                while x:
                    b = x & -x
                    cov[b.bit_length()-1] -= 1
                    x -= b
            else:
                ans.append(i)
        return ans

    def greedy(alpha, power=1.0):
        uncovered = full
        chosen = []
        remain = list(range(m))
        while uncovered:
            best_ratio = float('inf')
            for i in remain:
                gain = (masks[i] & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / (gain ** power)
                    if ratio < best_ratio:
                        best_ratio = ratio
            if best_ratio == float('inf'):
                return list(range(m))
            if alpha == 0:
                pick = -1
                for i in remain:
                    gain = (masks[i] & uncovered).bit_count()
                    if gain and costs[i] / (gain ** power) == best_ratio:
                        pick = i
                        break
            else:
                threshold = best_ratio * (1.0 + alpha)
                pick = -1
                count = 0
                for i in remain:
                    gain = (masks[i] & uncovered).bit_count()
                    if gain and costs[i] / (gain ** power) <= threshold:
                        count += 1
                        if rng.randrange(count) == 0:
                            pick = i
            chosen.append(pick)
            remain.remove(pick)
            uncovered &= ~masks[pick]
        return clean(chosen)

    construct_deadline = start + max(0.25, (deadline - start) * 0.70)
    best = greedy(0.0)
    bestcost = sum(costs[i] for i in best)
    while time.monotonic() < construct_deadline:
        alpha = rng.choice((0.0, 0.01, 0.03, 0.06, 0.10, 0.15, 0.22, 0.35))
        power = rng.choice((0.8, 0.9, 1.0, 1.0, 1.0, 1.1, 1.25))
        cur = greedy(alpha, power)
        c = sum(costs[i] for i in cur)
        if c < bestcost:
            best, bestcost = cur, c

    def coverage(chosen):
        cnt = [0] * n
        for i in chosen:
            x = masks[i]
            while x:
                b = x & -x
                cnt[b.bit_length()-1] += 1
                x -= b
        return cnt

    def repair(base, req, excluded, noise=0.0):
        baseset = set(base)
        avail = [i for i in range(m) if i not in baseset and i not in excluded]
        added = []
        while req:
            score = float('inf')
            cand = []
            for i in avail:
                g = (masks[i] & req).bit_count()
                if g:
                    r = costs[i] / g
                    if noise:
                        r *= 1.0 + rng.random() * noise
                    if r < score:
                        score, cand = r, [i]
                    elif r == score:
                        cand.append(i)
            if not cand:
                return None
            j = cand[rng.randrange(len(cand))]
            added.append(j)
            avail.remove(j)
            req &= ~masks[j]
        return base + added

    while time.monotonic() < deadline:
        cnt = coverage(best)
        unique = {}
        for i in best:
            x = masks[i]
            u = 0
            while x:
                b = x & -x
                if cnt[b.bit_length()-1] == 1:
                    u |= b
                x -= b
            unique[i] = u

        improved = False
        order = best[:]
        rng.shuffle(order)
        for i in order:
            if time.monotonic() >= deadline:
                break
            req = unique[i]
            if not req:
                continue
            base = [j for j in best if j != i]
            candidate = repair(base, req, {i})
            if candidate is not None:
                candidate = clean(candidate)
                c = sum(costs[j] for j in candidate)
                if c < bestcost:
                    best, bestcost = candidate, c
                    improved = True
                    break
        if improved:
            continue

        expensive = sorted(best, key=lambda i: costs[i], reverse=True)
        pool = expensive[:max(12, int(len(expensive) * 0.65))]
        for _ in range(80):
            if time.monotonic() >= deadline:
                break
            k = rng.choice((2, 2, 2, 3, 3, 4))
            rem = rng.sample(pool, min(k, len(pool)))
            remset = set(rem)
            base = [j for j in best if j not in remset]
            covered = 0
            for j in base:
                covered |= masks[j]
            candidate = repair(base, full & ~covered, remset, noise=0.06)
            if candidate is not None:
                candidate = clean(candidate)
                c = sum(costs[j] for j in candidate)
                if c < bestcost:
                    best, bestcost = candidate, c
                    improved = True
                    break
        if not improved:
            rem = rng.sample(pool, min(rng.choice((5, 6, 8)), len(pool)))
            remset = set(rem)
            base = [j for j in best if j not in remset]
            covered = 0
            for j in base:
                covered |= masks[j]
            candidate = repair(base, full & ~covered, remset, noise=0.18)
            if candidate is not None:
                candidate = clean(candidate)
                c = sum(costs[j] for j in candidate)
                if c < bestcost:
                    best, bestcost = candidate, c
    return best
