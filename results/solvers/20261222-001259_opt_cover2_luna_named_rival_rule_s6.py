import random
import time
import heapq
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []
    masks, items, costs = [], [], []
    for s in sets:
        it = s['items']
        mask = 0
        for x in it:
            mask |= 1 << x
        masks.append(mask)
        items.append(it)
        costs.append(s['cost'])
    full = (1 << n) - 1
    by_cost = sorted(range(m), key=lambda i: costs[i])

    def prune(chosen):
        selected = bytearray(m)
        for i in chosen:
            selected[i] = 1
        cnt = [0] * n
        for i in chosen:
            for x in items[i]:
                cnt[x] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(cnt[x] > 1 for x in items[i]):
                for x in items[i]:
                    cnt[x] -= 1
                selected[i] = 0
        return [i for i in chosen if selected[i]]

    def exchange_improve(chosen, deadline):
        chosen = list(chosen)
        for _ in range(10):
            if time.monotonic() >= deadline:
                break
            cnt = [0] * n
            for i in chosen:
                for x in items[i]:
                    cnt[x] += 1
            one = [0] * m
            for i in chosen:
                mask = 0
                for x in items[i]:
                    if cnt[x] == 1:
                        mask |= 1 << x
                one[i] = mask
            two = 0
            for x, c in enumerate(cnt):
                if c == 2:
                    two |= 1 << x
            best_gain = 0
            best_move = None
            for a in chosen:
                miss = one[a]
                if not miss:
                    continue
                limit = costs[a]
                for r in by_cost:
                    if costs[r] >= limit:
                        break
                    if r != a and (masks[r] & miss) == miss:
                        gain = limit - costs[r]
                        if gain > best_gain:
                            best_gain = gain
                            best_move = (a, -1, r)
                        break
            L = len(chosen)
            for p in range(L):
                a = chosen[p]
                ma = masks[a]
                for q in range(p + 1, L):
                    b = chosen[q]
                    limit = costs[a] + costs[b]
                    if limit <= best_gain:
                        continue
                    miss = one[a] | one[b] | (ma & masks[b] & two)
                    for r in by_cost:
                        if costs[r] >= limit:
                            break
                        if r != a and r != b and (masks[r] & miss) == miss:
                            gain = limit - costs[r]
                            if gain > best_gain:
                                best_gain = gain
                                best_move = (a, b, r)
                            break
                if time.monotonic() >= deadline:
                    break
            if best_move is None:
                break
            a, b, r = best_move
            rem = {a}
            if b >= 0:
                rem.add(b)
            chosen = [i for i in chosen if i not in rem]
            chosen.append(r)
            chosen = prune(chosen)
        return chosen

    def fill(uncovered, chosen_flag, alpha, ecost, rng):
        chosen = []
        heap = []
        for i, mask in enumerate(masks):
            if chosen_flag[i]:
                continue
            gain = (mask & uncovered).bit_count()
            if gain:
                heap.append((ecost[i] / gain, rng.random(), i, gain))
        heapq.heapify(heap)
        while uncovered:
            first = None
            while heap:
                score, tie, i, oldgain = heapq.heappop(heap)
                if chosen_flag[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                if gain != oldgain:
                    heapq.heappush(heap, (ecost[i] / gain, tie, i, gain))
                    continue
                first = (score, tie, i, gain)
                break
            if first is None:
                return None
            bscore = first[0]
            cand = [first]
            if alpha:
                threshold = bscore * (1.0 + alpha)
                while heap and heap[0][0] <= threshold:
                    score, tie, i, oldgain = heapq.heappop(heap)
                    if chosen_flag[i]:
                        continue
                    gain = (masks[i] & uncovered).bit_count()
                    if not gain:
                        continue
                    if gain != oldgain:
                        heapq.heappush(heap, (ecost[i] / gain, tie, i, gain))
                        continue
                    cand.append((score, tie, i, gain))
            if len(cand) == 1:
                idx = cand[0][2]
            else:
                weights = [(bscore / max(bscore, v[0])) ** 2.5 for v in cand]
                idx = rng.choices([v[2] for v in cand], weights=weights, k=1)[0]
            for _, tie, i, gain in cand:
                if i != idx:
                    heapq.heappush(heap, (ecost[i] / gain, tie, i, gain))
            chosen.append(idx)
            chosen_flag[idx] = 1
            uncovered &= ~masks[idx]
        return chosen

    start = time.monotonic()
    initial_deadline = start + max(0.05, time_limit * 0.25)
    final_deadline = start + max(0.05, time_limit * 0.96)
    ils_deadline = start + max(0.05, time_limit * 0.89)
    rng = random.Random(834723 + n * 31 + m)
    best = None
    best_cost = float('inf')
    trial = 0
    alphas = (0.0, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5)
    sigmas = (0.0, 0.0, 0.02, 0.05, 0.08, 0.12)
    while trial < 30000 and (trial < 8 or time.monotonic() < initial_deadline):
        trial += 1
        alpha = alphas[trial % len(alphas)]
        sigma = sigmas[trial % len(sigmas)]
        ecost = [c * rng.uniform(1 - sigma, 1 + sigma) for c in costs] if sigma else costs
        chosen_flag = bytearray(m)
        chosen = fill(full, chosen_flag, alpha, ecost, rng)
        if chosen is None:
            return list(range(m))
        chosen = prune(chosen)
        c = sum(costs[i] for i in chosen)
        if c < best_cost:
            best, best_cost = chosen, c

    if best is None:
        return list(range(m))
    best = exchange_improve(best, min(ils_deadline, time.monotonic() + 0.16))
    best_cost = sum(costs[i] for i in best)
    current = list(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < ils_deadline:
        iteration += 1
        if iteration % 18 == 0:
            current = list(best)
            current_cost = best_cost
        k = rng.randint(2, 12) if rng.random() < 0.6 else rng.randint(12, 30)
        if k >= len(current):
            k = max(1, len(current) // 5)
        # Prefer destroying expensive sets with little exclusive coverage.
        counts = [0] * n
        for i in current:
            for x in items[i]:
                counts[x] += 1
        badness = {}
        for i in current:
            unique_n = sum(1 for x in items[i] if counts[x] == 1)
            badness[i] = (costs[i] / (unique_n + 1)) ** 0.7
        keys = [(-math.log(max(1e-12, rng.random())) / max(1e-9, badness[i]), i) for i in current]
        removed = {i for _, i in sorted(keys)[:k]}
        keep = [i for i in current if i not in removed]
        flag = bytearray(m)
        covered = 0
        for i in keep:
            flag[i] = 1
            covered |= masks[i]
        missing = full & ~covered
        alpha = rng.choice((0.0, 0.04, 0.08, 0.15, 0.25, 0.4))
        added = fill(missing, flag, alpha, costs, rng)
        if added is None:
            continue
        candidate = prune(keep + added)
        ccost = sum(costs[i] for i in candidate)
        if ccost < best_cost:
            best, best_cost = candidate, ccost
        if ccost <= current_cost or ccost <= best_cost + 500:
            current, current_cost = candidate, ccost
        if iteration % 50 == 0:
            current, current_cost = list(best), best_cost

    if time.monotonic() < final_deadline:
        best = exchange_improve(best, final_deadline)
    return best
