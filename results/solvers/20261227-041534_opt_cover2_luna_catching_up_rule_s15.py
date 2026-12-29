import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    if n == 0:
        return []
    masks, costs = [], []
    for s in raw:
        b = 0
        for x in s['items']:
            b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
    full = (1 << n) - 1
    by_item = [[] for _ in range(n)]
    for j, b in enumerate(masks):
        q = b
        while q:
            bit = q & -q
            by_item[bit.bit_length() - 1].append(j)
            q ^= bit
    avgfreq = sum(map(len, by_item)) / n
    rarity = {a: [(avgfreq / max(1, len(by_item[i]))) ** a for i in range(n)]
              for a in (0.2, 0.5, 0.8)}
    deadline = time.monotonic() + max(0.05, float(time_limit) * 0.97)
    rng = random.Random(72139 + n + m)

    def iscovered(sol):
        cov = 0
        for j in sol:
            cov |= masks[j]
        return cov == full

    def bits(mask):
        while mask:
            bit = mask & -mask
            yield bit.bit_length()-1
            mask ^= bit

    def greedy(perturb=0.0, alpha=0.0):
        unc = full
        chosen = []
        picked = bytearray(m)
        w = rarity.get(alpha)
        while unc:
            best, bestv = -1, float('inf')
            for j, b in enumerate(masks):
                if picked[j]:
                    continue
                q = b & unc
                if not q:
                    continue
                if w is None:
                    gain = q.bit_count()
                else:
                    gain = 0.0
                    while q:
                        bit = q & -q
                        gain += w[bit.bit_length()-1]
                        q ^= bit
                v = costs[j] / gain
                if perturb:
                    v *= 1.0 + rng.uniform(-perturb, perturb)
                if v < bestv:
                    best, bestv = j, v
            if best < 0:
                return None
            picked[best] = 1
            chosen.append(best)
            unc &= ~masks[best]
        return chosen

    def strip(sol):
        sel = set(sol)
        while True:
            count = [0] * n
            for j in sel:
                q = masks[j]
                while q:
                    bit = q & -q
                    count[bit.bit_length()-1] += 1
                    q ^= bit
            rem = None
            for j in sorted(sel, key=lambda z: costs[z], reverse=True):
                if all(count[idx] > 1 for idx in bits(masks[j])):
                    rem = j
                    break
            if rem is None:
                return list(sel)
            sel.remove(rem)

    def repair(current, removed, noise):
        keep = set(current) - set(removed)
        counts = [0] * n
        for j in keep:
            q = masks[j]
            while q:
                bit = q & -q
                counts[bit.bit_length()-1] += 1
                q ^= bit
        unc = 0
        for j in removed:
            q = masks[j]
            while q:
                bit = q & -q
                if counts[bit.bit_length()-1] == 0:
                    unc |= bit
                q ^= bit
        if not unc:
            return strip(keep)
        cand = set()
        q = unc
        while q:
            bit = q & -q
            cand.update(by_item[bit.bit_length()-1])
            q ^= bit
        added = set()
        while unc:
            bj, bv = -1, float('inf')
            for j in cand:
                if j in keep or j in added:
                    continue
                q = masks[j] & unc
                if not q:
                    continue
                gain = q.bit_count()
                v = costs[j] / gain
                if noise:
                    v *= 1.0 + rng.uniform(-noise, noise)
                if v < bv:
                    bj, bv = j, v
            if bj < 0:
                return None
            added.add(bj)
            unc &= ~masks[bj]
        result = strip(keep | added)
        return result if iscovered(result) else None

    def add_prune(sol):
        selected = set(sol)
        counts = [0] * n
        for j in selected:
            q = masks[j]
            while q:
                bit = q & -q
                counts[bit.bit_length()-1] += 1
                q ^= bit
        exclusive = []
        for j in selected:
            b = 0
            q = masks[j]
            while q:
                bit = q & -q
                if counts[bit.bit_length()-1] == 1:
                    b |= bit
                q ^= bit
            if b:
                exclusive.append(b)
        bestsave = 0
        bestsol = None
        ordered = sorted(selected, key=lambda j: costs[j], reverse=True)
        for cand in range(m):
            if cand in selected:
                continue
            mc = masks[cand]
            if not any((ex & ~mc) == 0 for ex in exclusive):
                continue
            cnt = counts.copy()
            q = mc
            while q:
                bit = q & -q
                cnt[bit.bit_length()-1] += 1
                q ^= bit
            removed_cost = 0
            removed = []
            for old in ordered:
                q = masks[old]
                if all(cnt[idx] > 1 for idx in bits(q)):
                    removed.append(old)
                    removed_cost += costs[old]
                    while q:
                        bit = q & -q
                        cnt[bit.bit_length()-1] -= 1
                        q ^= bit
            save = removed_cost - costs[cand]
            if save > bestsave:
                bestsave = save
                bestsol = (selected - set(removed)) | {cand}
        return list(bestsol) if bestsol is not None else sol

    best = greedy(0.0)
    if best is None:
        return list(range(m))
    best = strip(best)
    bestcost = sum(costs[j] for j in best)
    current, curcost = best, bestcost

    starts_end = time.monotonic() + min(0.72, max(0.12, (deadline-time.monotonic())*0.19))
    params = ((0.025, 0), (0.06, 0), (0.11, 0), (0.18, 0), (0.26, 0),
              (0.08, 0.2), (0.08, 0.5), (0.1, 0.8))
    r = 0
    while time.monotonic() < starts_end:
        p, alpha = params[r % len(params)]
        sol = greedy(p, alpha)
        if sol is not None:
            sol = strip(sol)
            c = sum(costs[j] for j in sol)
            if c < bestcost:
                best, bestcost = sol, c
                current, curcost = sol, c
        r += 1

    improved = add_prune(best)
    c = sum(costs[j] for j in improved)
    if c < bestcost:
        best, bestcost = improved, c
        current, curcost = best, bestcost

    sizes = (1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25)
    it = 0
    temp = 32.0
    while time.monotonic() < deadline - 0.015:
        current = list(current)
        if rng.random() < 0.62:
            k = min(len(current), rng.choice(sizes[:10]))
        else:
            k = min(len(current), rng.choice(sizes[7:]))
        if not k:
            break
        branch = rng.random()
        if branch < 0.40:
            removed = rng.sample(current, k)
        elif branch < 0.70:
            pool = sorted(current, key=lambda j: costs[j], reverse=True)[:max(k, min(len(current), 3*k+5))]
            removed = rng.sample(pool, min(k, len(pool)))
        else:
            cnt = [0] * n
            for j in current:
                q = masks[j]
                while q:
                    bit = q & -q
                    cnt[bit.bit_length()-1] += 1
                    q ^= bit
            ranked = sorted(current, key=lambda j: sum(cnt[i] == 1 for i in bits(masks[j])) / costs[j])
            pool = ranked[:max(k, min(len(current), 3*k+5))]
            removed = rng.sample(pool, min(k, len(pool)))
        cand = repair(current, removed, (0.025, 0.08, 0.16, 0.26)[it % 4])
        if cand is not None:
            c = sum(costs[j] for j in cand)
            if c < bestcost:
                best, bestcost = cand, c
            delta = c - curcost
            if delta < 0 or (delta <= temp * 3 and rng.random() < math.exp(-delta / temp)):
                current, curcost = cand, c
        if it % 38 == 37:
            current, curcost = best, bestcost
            temp = max(5.0, temp * 0.72)
        if it % 32 == 31 and time.monotonic() < deadline - 0.1:
            improved = add_prune(best)
            c = sum(costs[j] for j in improved)
            if c < bestcost:
                best, bestcost = improved, c
                current, curcost = best, bestcost
        it += 1
    return best
