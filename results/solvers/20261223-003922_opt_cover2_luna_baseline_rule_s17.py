import random
import time


def solve(instance, time_limit):
    n_univ = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    full = (1 << n_univ) - 1
    costs = [s["cost"] for s in sets]
    masks = []
    for s in sets:
        m = 0
        for x in s["items"]:
            if 0 <= x < n_univ:
                m |= 1 << x
        masks.append(m)

    keep = [i for i, m in enumerate(masks) if m]
    cm = [costs[i] for i in keep]
    mm = [masks[i] for i in keep]
    itemlists = [sets[i]["items"] for i in keep]
    k = len(keep)
    sizes = [m.bit_count() for m in mm]
    order = sorted(range(k), key=lambda j: cm[j] / sizes[j])
    lower = [cm[j] / sizes[j] for j in range(k)]

    rng = random.Random((n_univ * 1000003 + n * 9176 + 0) & 0xffffffff)
    start = time.monotonic()
    budget = max(0.05, min(float(time_limit), 4.0)) * 0.82
    deadline = start + budget
    construction_deadline = start + budget * 0.61

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        cnt = [0] * n_univ
        for j in chosen:
            bits = mm[j]
            while bits:
                b = bits & -bits
                cnt[b.bit_length() - 1] += 1
                bits -= b
        chosen_set = set(chosen)
        order_chosen = sorted(chosen, key=lambda j: cm[j], reverse=True)
        for _ in range(3):
            changed = False
            for j in order_chosen:
                if j not in chosen_set:
                    continue
                bits = mm[j]
                can = True
                while bits:
                    b = bits & -bits
                    if cnt[b.bit_length() - 1] <= 1:
                        can = False
                        break
                    bits -= b
                if can:
                    chosen_set.remove(j)
                    bits = mm[j]
                    while bits:
                        b = bits & -bits
                        cnt[b.bit_length() - 1] -= 1
                        bits -= b
                    changed = True
            if not changed:
                break
        return list(chosen_set)

    def construct(alpha):
        uncovered = full
        chosen = []
        while uncovered:
            best = float("inf")
            scored = []
            for j in range(k):
                m = mm[j] & uncovered
                if m:
                    gain = m.bit_count()
                    r = cm[j] / gain
                    if r < best:
                        best = r
                    scored.append((j, r))
            if not scored:
                return None
            if alpha <= 0:
                pick = min(scored, key=lambda x: x[1])[0]
            else:
                cutoff = best * (1.0 + alpha)
                pool = [j for j, r in scored if r <= cutoff]
                pick = rng.choice(pool)
            chosen.append(pick)
            uncovered &= ~mm[pick]
        return prune(chosen)

    def total(sol):
        return sum(cm[j] for j in sol)

    best_sol = None
    best_cost = float("inf")
    trial = 0
    while time.monotonic() < construction_deadline:
        alpha = 0.0 if trial == 0 else rng.uniform(0.01, 0.20)
        sol = construct(alpha)
        if sol is not None:
            c = total(sol)
            if c < best_cost:
                best_cost, best_sol = c, sol
        trial += 1

    if best_sol is None:
        return list(range(n))

    current = best_sol
    while time.monotonic() < deadline:
        cnt = [0] * n_univ
        for j in current:
            bits = mm[j]
            while bits:
                b = bits & -bits
                cnt[b.bit_length() - 1] += 1
                bits -= b
        private = {}
        for j in current:
            bits = mm[j]
            p = 0
            while bits:
                b = bits & -bits
                if cnt[b.bit_length() - 1] == 1:
                    p |= b
                bits -= b
            private[j] = p

        improved = False
        for old in sorted(current, key=lambda j: cm[j], reverse=True):
            if time.monotonic() >= deadline:
                break
            remaining = private[old]
            if not remaining:
                continue
            replacement = []
            blocked = set(current)
            blocked.remove(old)
            while remaining:
                best_j = -1
                best_r = float("inf")
                for j in order:
                    if j in blocked:
                        continue
                    if lower[j] > best_r:
                        break
                    gain = (mm[j] & remaining).bit_count()
                    if gain:
                        r = cm[j] / gain
                        if r < best_r:
                            best_r, best_j = r, j
                if best_j < 0:
                    break
                replacement.append(best_j)
                blocked.add(best_j)
                remaining &= ~mm[best_j]
            if not remaining and sum(cm[j] for j in replacement) < cm[old]:
                candidate = prune([j for j in current if j != old] + replacement)
                if total(candidate) < total(current):
                    current = candidate
                    improved = True
                    break
        if not improved:
            break

    # Final direct add/remove exchanges.
    while time.monotonic() < deadline:
        selected = set(current)
        cnt = [0] * n_univ
        for j in current:
            bits = mm[j]
            while bits:
                b = bits & -bits
                cnt[b.bit_length() - 1] += 1
                bits -= b
        priv = {}
        for j in current:
            bits = mm[j]
            p = 0
            while bits:
                b = bits & -bits
                if cnt[b.bit_length() - 1] == 1:
                    p |= b
                bits -= b
            priv[j] = p
        best_exchange = None
        best_delta = 0
        for j in range(k):
            if j in selected:
                continue
            removals = [i for i in current if (priv[i] & ~mm[j]) == 0]
            if not removals:
                continue
            saving = sum(cm[i] for i in removals) - cm[j]
            if saving > best_delta:
                best_delta = saving
                best_exchange = (j, set(removals))
        if best_exchange is None:
            break
        j, removals = best_exchange
        current = prune([i for i in current if i not in removals] + [j])

    covered = 0
    for j in current:
        covered |= mm[j]
    if covered != full:
        current = best_sol
    return [keep[j] for j in current]
