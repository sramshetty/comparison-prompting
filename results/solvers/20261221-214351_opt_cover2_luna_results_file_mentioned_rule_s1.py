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
    masks, costs, item_lists = [], [], []
    for s in sets:
        mask = 0
        items = []
        for e in s['items']:
            if 0 <= e < n and not (mask >> e) & 1:
                mask |= 1 << e
                items.append(e)
        masks.append(mask)
        costs.append(float(s['cost']))
        item_lists.append(items)

    rng = random.Random((n * 1000003 + m * 9176 + sum(int(c) for c in costs)) & 0xffffffff)
    deadline = time.monotonic() + max(0.05, float(time_limit) - 0.25)
    greedy_deadline = deadline - min(0.70, max(0.25, float(time_limit) * 0.175))
    best = None
    best_cost = float('inf')

    def improve(chosen):
        chosen = set(chosen)
        counts = [0] * n
        for j in chosen:
            for e in item_lists[j]:
                counts[e] += 1
        for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
            if j not in chosen:
                continue
            if all(counts[e] > 1 for e in item_lists[j]):
                chosen.remove(j)
                for e in item_lists[j]:
                    counts[e] -= 1

        for _ in range(2):
            changed = False
            for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
                if j not in chosen:
                    continue
                need = 0
                for e in item_lists[j]:
                    if counts[e] == 1:
                        need |= 1 << e
                if not need:
                    chosen.remove(j)
                    for e in item_lists[j]:
                        counts[e] -= 1
                    changed = True
                    continue
                repl = -1
                replcost = costs[j]
                for k in range(m):
                    if k not in chosen and costs[k] < replcost and (masks[k] & need) == need:
                        repl, replcost = k, costs[k]
                if repl >= 0:
                    chosen.remove(j)
                    chosen.add(repl)
                    for e in item_lists[j]:
                        counts[e] -= 1
                    for e in item_lists[repl]:
                        counts[e] += 1
                    changed = True
            if not changed:
                break
        return chosen

    trial = 0
    while True:
        if trial and time.monotonic() >= greedy_deadline:
            break
        if trial == 0:
            noise, power = 0.0, 1.0
        else:
            noise = (0.02, 0.05, 0.10, 0.17, 0.25)[trial % 5]
            power = (0.90, 0.96, 1.0, 1.05, 1.12, 1.20)[(trial // 2) % 6]
        perturbed = [c * math.exp(rng.uniform(-noise, noise)) for c in costs] if noise else costs
        uncovered = full
        chosen = []
        selected = bytearray(m)
        while uncovered:
            best_j = -1
            best_score = float('inf')
            for j, mask in enumerate(masks):
                if selected[j]:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    score = perturbed[j] / (gain ** power)
                    if score < best_score:
                        best_score, best_j = score, j
            if best_j < 0:
                return list(range(m))
            selected[best_j] = 1
            chosen.append(best_j)
            uncovered &= ~masks[best_j]

        chosen = improve(chosen)
        total = sum(costs[j] for j in chosen)
        if total < best_cost:
            best_cost = total
            best = list(chosen)
        trial += 1

    if best is None:
        return list(range(m))

    # Delete-and-recover: remove a set and greedily replace its uniquely covered
    # items with a bundle of other sets.
    chosen = set(best)
    for _pass in range(12):
        if time.monotonic() >= deadline:
            break
        counts = [0] * n
        for j in chosen:
            for e in item_lists[j]:
                counts[e] += 1
        changed = False
        order = sorted(chosen, key=lambda x: costs[x], reverse=True)
        for old in order:
            if time.monotonic() >= deadline:
                break
            missing = 0
            for e in item_lists[old]:
                if counts[e] == 1:
                    missing |= 1 << e
            if not missing:
                chosen.remove(old)
                changed = True
                break
            repl = []
            remaining = missing
            while remaining:
                bj, bs = -1, float('inf')
                for k, mask in enumerate(masks):
                    if k in chosen or k == old:
                        continue
                    gain = (mask & remaining).bit_count()
                    if gain:
                        score = costs[k] / gain
                        if score < bs:
                            bs, bj = score, k
                if bj < 0:
                    repl = []
                    break
                repl.append(bj)
                remaining &= ~masks[bj]
            if not repl:
                continue
            test = set(chosen)
            test.remove(old)
            test.update(repl)
            test_counts = [0] * n
            for j in test:
                for e in item_lists[j]:
                    test_counts[e] += 1
            for j in sorted(test, key=lambda x: costs[x], reverse=True):
                if j in test and all(test_counts[e] > 1 for e in item_lists[j]):
                    test.remove(j)
                    for e in item_lists[j]:
                        test_counts[e] -= 1
            if sum(costs[j] for j in test) + 1e-9 < sum(costs[j] for j in chosen):
                chosen = test
                changed = True
                break
        if not changed:
            break

    # Two-set delete-and-recover moves; prioritize pairs with few required items.
    if time.monotonic() < deadline:
        counts = [0] * n
        for j in chosen:
            for e in item_lists[j]:
                counts[e] += 1
        once = twice = 0
        for e, c in enumerate(counts):
            if c == 1:
                once |= 1 << e
            elif c == 2:
                twice |= 1 << e
        ordered = sorted(chosen, key=lambda x: costs[x], reverse=True)
        pairs = []
        for ai, a in enumerate(ordered):
            for b in ordered[ai + 1:]:
                both = masks[a] & masks[b]
                missing = ((masks[a] ^ masks[b]) & once) | (both & twice)
                if missing:
                    pairs.append(((costs[a] + costs[b]) / missing.bit_count(), a, b, missing))
        pairs.sort(reverse=True)
        current_cost = sum(costs[j] for j in chosen)
        best_pair = None
        for rank, a, b, missing in pairs[:40]:
            if time.monotonic() >= deadline:
                break
            remaining = missing
            repl = []
            while remaining:
                bj, bs = -1, float('inf')
                for k, mask in enumerate(masks):
                    if k in chosen:
                        continue
                    gain = (mask & remaining).bit_count()
                    if gain:
                        score = costs[k] / gain
                        if score < bs:
                            bs, bj = score, k
                if bj < 0:
                    repl = []
                    break
                repl.append(bj)
                remaining &= ~masks[bj]
            if not repl:
                continue
            test = set(chosen)
            test.discard(a)
            test.discard(b)
            test.update(repl)
            test_counts = [0] * n
            for j in test:
                for e in item_lists[j]:
                    test_counts[e] += 1
            for j in sorted(test, key=lambda x: costs[x], reverse=True):
                if j in test and all(test_counts[e] > 1 for e in item_lists[j]):
                    test.remove(j)
                    for e in item_lists[j]:
                        test_counts[e] -= 1
            new_cost = sum(costs[j] for j in test)
            if new_cost + 1e-9 < current_cost:
                improvement = current_cost - new_cost
                if best_pair is None or improvement > best_pair[0]:
                    best_pair = (improvement, test)
        if best_pair is not None:
            chosen = best_pair[1]

    # Add one set and remove any sets it makes redundant.
    counts = [0] * n
    for j in chosen:
        for e in item_lists[j]:
            counts[e] += 1
    for _ in range(8):
        if time.monotonic() >= deadline:
            break
        unique_need = []
        for j in chosen:
            need = 0
            for e in item_lists[j]:
                if counts[e] == 1:
                    need |= 1 << e
            unique_need.append((j, need))
        order = sorted(chosen, key=lambda x: costs[x], reverse=True)
        potential = []
        for k, mask in enumerate(masks):
            if k in chosen:
                continue
            saving = sum(costs[j] for j, need in unique_need if need and (mask & need) == need)
            if saving > costs[k]:
                potential.append((saving - costs[k], k))
        potential.sort(reverse=True)
        accepted = None
        for delta, k in potential[:100]:
            if time.monotonic() >= deadline:
                break
            trial_counts = counts[:]
            for e in item_lists[k]:
                trial_counts[e] += 1
            removed = []
            for j in order:
                if all(trial_counts[e] > 1 for e in item_lists[j]):
                    removed.append(j)
                    for e in item_lists[j]:
                        trial_counts[e] -= 1
            savings = sum(costs[j] for j in removed)
            if savings > costs[k] and removed:
                gain = savings - costs[k]
                if accepted is None or gain > accepted[0]:
                    accepted = (gain, k, removed, trial_counts)
        if accepted is None:
            break
        _, k, removed, counts = accepted
        chosen.add(k)
        for j in removed:
            chosen.discard(j)

    result = list(chosen)
    cover = 0
    for j in result:
        cover |= masks[j]
    if cover != full:
        return best
    return result
