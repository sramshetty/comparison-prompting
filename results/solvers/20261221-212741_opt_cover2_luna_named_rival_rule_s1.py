import random
import time
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for it in items:
        x = 0
        for v in it:
            x |= 1 << v
        masks.append(x)
    full = (1 << n) - 1
    start = time.perf_counter()
    deadline = start + max(0.05, float(time_limit) - 0.12)
    rng = random.Random(1234567 + n * 31 + m)

    def cover_cost(sol):
        return sum(costs[i] for i in sol)

    def greedy(noise=0.0, alpha=1.0, base=None):
        rcl_size = 1 if not noise else min(6, 1 + int(noise * 12))
        if base is None:
            selected = bytearray(m)
            uncovered = full
            sol = []
        else:
            sol = list(base)
            selected = bytearray(m)
            covered = 0
            for i in sol:
                selected[i] = 1
                covered |= masks[i]
            uncovered = full & ~covered
        invcost = [1.0 / c for c in costs]
        while uncovered:
            top = []
            for i, mask in enumerate(masks):
                if selected[i]:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    score = (gain ** alpha) * invcost[i]
                    if len(top) < rcl_size or score > top[-1][0]:
                        pos = 0
                        while pos < len(top) and top[pos][0] >= score:
                            pos += 1
                        top.insert(pos, (score, i))
                        if len(top) > rcl_size:
                            top.pop()
            if not top:
                return None
            if rcl_size == 1:
                best = top[0][1]
            else:
                # Bias strongly toward high-ratio candidates while retaining
                # some randomness among near-ties.
                k = rng.choices(range(len(top)), weights=[0.62 ** j for j in range(len(top))])[0]
                best = top[k][1]
            selected[best] = 1
            sol.append(best)
            uncovered &= ~masks[best]
        return sol

    def prune(sol):
        sol = list(sol)
        for i in sorted(sol, key=lambda z: costs[z], reverse=True):
            union = 0
            for j in sol:
                if j != i:
                    union |= masks[j]
            if union == full:
                sol.remove(i)
        return sol

    def exchange(sol, max_rounds=1):
        sol = prune(sol)
        total = cover_cost(sol)
        selected = bytearray(m)
        for i in sol:
            selected[i] = 1
        for _ in range(max_rounds):
            if time.perf_counter() >= deadline:
                break
            counts = [0] * n
            for i in sol:
                for x in items[i]:
                    counts[x] += 1
            order = sorted(sol, key=lambda z: costs[z], reverse=True)
            unique_masks = {}
            union_unique = 0
            for i in sol:
                um = 0
                for x in items[i]:
                    if counts[x] == 1:
                        um |= 1 << x
                unique_masks[i] = um
                union_unique |= um
            best_add = -1
            best_remove = []
            best_delta = 0
            for j in range(m):
                if selected[j] or costs[j] >= total or not (masks[j] & union_unique):
                    continue
                # A set that can be removed must have all its currently unique
                # elements in the added set; this cheap bit test filters most
                # candidate/cover pairs before doing count updates.
                possible = [i for i in order if not (unique_masks[i] & ~masks[j])]
                if not possible:
                    continue
                cnt = counts.copy()
                for x in items[j]:
                    cnt[x] += 1
                removed = []
                saved = 0
                for i in possible:
                    if all(cnt[x] > 1 for x in items[i]):
                        removed.append(i)
                        saved += costs[i]
                        for x in items[i]:
                            cnt[x] -= 1
                delta = saved - costs[j]
                if delta > best_delta:
                    best_delta, best_add, best_remove = delta, j, removed
                if j % 512 == 511 and time.perf_counter() >= deadline:
                    break
            if best_add < 0:
                break
            for i in best_remove:
                selected[i] = 0
            selected[best_add] = 1
            sol = [i for i in sol if selected[i]]
            sol.append(best_add)
            total -= best_delta
        return sol

    best = None
    best_value = float('inf')
    alphas = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    # Randomized full constructions seed the later neighborhood search.
    for trial in range(35):
        if time.perf_counter() >= deadline:
            break
        alpha = alphas[trial % len(alphas)]
        noise = 0.0 if trial == 0 else rng.uniform(0.04, 0.48)
        candidate = greedy(noise, alpha)
        if candidate is not None:
            value = cover_cost(candidate)
            if value < best_value:
                best, best_value = candidate, value

    if best is None:
        return list(range(m))
    best = exchange(prune(best), 3)
    best_value = cover_cost(best)
    state, state_value = list(best), best_value
    iteration = 0
    while time.perf_counter() < deadline:
        iteration += 1
        if iteration % 100 == 0:
            state, state_value = list(best), best_value
        if iteration % 4 == 0:
            size = rng.randint(8, 22)
        else:
            size = rng.randint(2, 12)
        size = min(size, max(1, len(state) - 1))
        pool = list(state)
        kicked = set()
        state_counts = [0] * n
        for i in state:
            for x in items[i]:
                state_counts[x] += 1
        unique_count = {i: sum(1 for x in items[i] if state_counts[x] == 1) for i in state}
        for _ in range(size):
            weights = [max(1.0, costs[i] / ((1 + unique_count[i]) ** 1.0)) ** 0.65 for i in pool]
            total_w = sum(weights)
            r = rng.random() * total_w
            acc = 0.0
            pos = len(pool) - 1
            for p, w in enumerate(weights):
                acc += w
                if acc >= r:
                    pos = p
                    break
            kicked.add(pool.pop(pos))
        remaining = [i for i in state if i not in kicked]
        candidate = greedy(rng.uniform(0.04, 0.32), rng.uniform(1.05, 1.48), remaining)
        if candidate is None:
            continue
        candidate = prune(candidate)
        value = cover_cost(candidate)
        # Periodically apply exchanges to near-incumbents, not only strict
        # improvements; the local move can turn a slightly worse construction
        # into a useful one.
        if value <= best_value * 1.015 and iteration % 8 == 0 and time.perf_counter() < deadline:
            candidate = exchange(candidate, 1)
            value = cover_cost(candidate)
        if value < best_value:
            best, best_value = candidate, value
            state, state_value = list(candidate), value
        else:
            delta = value - state_value
            temp = max(20.0, 0.022 * best_value)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                state, state_value = candidate, value

    return prune(best)
