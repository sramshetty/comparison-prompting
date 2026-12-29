import time
import random
from functools import lru_cache


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    costs = [int(s['cost']) for s in raw]
    elems, masks = [], []
    for s in raw:
        a = sorted(set(x for x in s['items'] if 0 <= x < n))
        elems.append(a)
        b = 0
        for x in a:
            b |= 1 << x
        masks.append(b)

    start = time.monotonic()
    budget = max(0.05, float(time_limit))
    greedy_deadline = start + max(0.05, min(budget * 0.74, budget - 1.0))
    deadline = start + max(0.05, budget - 0.15)
    best, best_cost = None, float('inf')
    alphas = (1.0, 1.15, 1.25, 0.95, 1.05, 1.3, 0.85, 1.2)

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * n
        for j in chosen:
            for x in elems[j]:
                counts[x] += 1
        for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
            if all(counts[x] > 1 for x in elems[j]):
                for x in elems[j]:
                    counts[x] -= 1
                chosen.remove(j)
        return chosen

    def cover_cost(chosen):
        return sum(costs[j] for j in chosen)

    def greedy(covered, allowed, alpha, rng=None, jitter=0.015, weights=None):
        picked = []
        while covered.bit_count() < n:
            best_j, best_key = -1, float('inf')
            for j in allowed:
                gain = (masks[j] & ~covered).bit_count()
                if gain:
                    key = (weights[j] if weights is not None else costs[j]) / (gain ** alpha)
                    if rng is not None:
                        key *= rng.uniform(1.0 - jitter, 1.0 + jitter)
                    if key < best_key:
                        best_key, best_j = key, j
            if best_j < 0:
                return None
            picked.append(best_j)
            covered |= masks[best_j]
            allowed.remove(best_j)
        return picked

    run = 0
    while time.monotonic() < greedy_deadline and run < 500:
        alpha = alphas[run % len(alphas)]
        rng = random.Random(9173 + run * 7919)
        allowed = list(range(m))
        if run:
            rng.shuffle(allowed)
        jitter = 0.015
        weights = None
        if run and run % 2 == 0:
            weights = [c * rng.uniform(0.92, 1.08) for c in costs]
        result = greedy(0, allowed, alpha, rng if run else None, jitter, weights)
        if result is not None:
            result = prune(result)
            c = cover_cost(result)
            if c < best_cost:
                best, best_cost = result, c
        run += 1

    if best is None:
        result = greedy(0, list(range(m)), 1.0)
        if result is None:
            return []
        best = prune(result)
        best_cost = cover_cost(best)

    def repair(missing, forbidden, limit):
        items = [x for x in range(n) if (missing >> x) & 1]
        k = len(items)
        if k == 0:
            return []
        if k <= 15:
            pos = {x: i for i, x in enumerate(items)}
            patterns = {}
            for j in range(m):
                if j in forbidden or costs[j] >= limit:
                    continue
                pat = 0
                for x in elems[j]:
                    i = pos.get(x)
                    if i is not None:
                        pat |= 1 << i
                if pat and (pat not in patterns or costs[j] < patterns[pat][0]):
                    patterns[pat] = (costs[j], j)
            opts = [[] for _ in range(k)]
            for pat, (c, j) in patterns.items():
                bitset = pat
                while bitset:
                    bit = bitset & -bitset
                    opts[bit.bit_length() - 1].append((pat, c, j))
                    bitset ^= bit
            if any(not x for x in opts):
                return None

            @lru_cache(None)
            def dp(state):
                if not state:
                    return (0, ())
                rembits, choices = state, None
                while rembits:
                    bit = rembits & -rembits
                    ix = bit.bit_length() - 1
                    if choices is None or len(opts[ix]) < len(choices):
                        choices = opts[ix]
                        if len(choices) == 1:
                            break
                    rembits ^= bit
                answer_cost, answer_path = limit, None
                for pat, c, j in choices:
                    newstate = state & ~pat
                    if newstate == state:
                        continue
                    sub = dp(newstate)
                    if sub is not None and c + sub[0] < answer_cost:
                        answer_cost, answer_path = c + sub[0], (j,) + sub[1]
                return (answer_cost, answer_path) if answer_path is not None else None

            got = dp((1 << k) - 1)
            return list(got[1]) if got is not None else None

        left = [j for j in range(m) if j not in forbidden and costs[j] < limit]
        add = []
        while missing:
            bj, bk = -1, float('inf')
            for j in left:
                gain = (masks[j] & missing).bit_count()
                if gain:
                    key = costs[j] / gain
                    if key < bk:
                        bk, bj = key, j
            if bj < 0:
                return None
            add.append(bj)
            missing &= ~masks[bj]
            left.remove(bj)
            if len(add) > 10:
                return None
        return add

    # Delete one chosen set and optimally repair its newly uncovered boundary.
    rounds = 0
    while time.monotonic() < deadline and rounds < 3:
        rounds += 1
        changed = False
        chosen_set = set(best)
        counts = [0] * n
        for j in best:
            for x in elems[j]:
                counts[x] += 1
        for rem in sorted(best, key=lambda q: costs[q], reverse=True):
            if time.monotonic() >= deadline:
                break
            missing = 0
            for x in elems[rem]:
                if counts[x] == 1:
                    missing |= 1 << x
            if not missing:
                continue
            add = repair(missing, chosen_set, best_cost)
            if add is None:
                continue
            trial = prune([j for j in best if j != rem] + add)
            tc = cover_cost(trial)
            if tc < best_cost:
                best, best_cost = trial, tc
                changed = True
                break
        if not changed:
            break

    # Add-one / delete-many neighborhood.
    for _ in range(3):
        if time.monotonic() >= deadline:
            break
        counts = [0] * n
        for j in best:
            for x in elems[j]:
                counts[x] += 1
        selected = set(best)
        order = sorted((j for j in range(m) if j not in selected), key=lambda j: costs[j])
        current_sorted = sorted(best, key=lambda q: costs[q], reverse=True)
        best_trial, best_trial_cost = None, best_cost
        for j in order:
            if time.monotonic() >= deadline:
                break
            cnt = counts.copy()
            for x in elems[j]:
                cnt[x] += 1
            total = best_cost + costs[j]
            trial = []
            process = sorted(current_sorted + [j], key=lambda q: costs[q], reverse=True)
            for q in process:
                if all(cnt[x] > 1 for x in elems[q]):
                    total -= costs[q]
                    for x in elems[q]:
                        cnt[x] -= 1
                else:
                    trial.append(q)
            if total < best_trial_cost:
                best_trial_cost, best_trial = total, trial
        if best_trial is None:
            break
        best = prune(best_trial)
        best_cost = cover_cost(best)

    # Two-set deletion and exact boundary repair.
    if time.monotonic() < deadline:
        counts = [0] * n
        for j in best:
            for x in elems[j]:
                counts[x] += 1
        selected = sorted(best, key=lambda q: costs[q], reverse=True)[:24]
        pairs = sorted(((costs[a] + costs[b], a, b)
                        for i, a in enumerate(selected) for b in selected[i + 1:]), reverse=True)
        for removed_cost, a, b in pairs:
            if time.monotonic() >= deadline:
                break
            bitems = set(elems[b])
            missing = 0
            for x in elems[a]:
                if counts[x] <= (2 if x in bitems else 1):
                    missing |= 1 << x
            for x in elems[b]:
                if counts[x] <= 2:
                    missing |= 1 << x
            if not missing:
                continue
            forbidden = set(best)
            forbidden.discard(a)
            forbidden.discard(b)
            add = repair(missing, forbidden, best_cost)
            if add is None:
                continue
            trial = prune([j for j in best if j != a and j != b] + add)
            tc = cover_cost(trial)
            if tc < best_cost:
                best, best_cost = trial, tc
                break

    return best
