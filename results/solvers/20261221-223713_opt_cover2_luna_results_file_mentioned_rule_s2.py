import random
import time
import math
import heapq


def solve(instance, time_limit):
    started = time.monotonic()
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        mask = 0
        for x in s['items']:
            if 0 <= x < n:
                mask |= 1 << x
        masks.append(mask)
    full = (1 << n) - 1
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def trim(chosen):
        counts = [0] * n
        for i in chosen:
            bits = masks[i]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        chosen = list(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            bits = masks[i]
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] <= 1:
                    break
                bits ^= b
            if bits == 0:
                chosen.remove(i)
                bits = masks[i]
                while bits:
                    b = bits & -bits
                    counts[b.bit_length() - 1] -= 1
                    bits ^= b
        return chosen

    def greedy(chosen=(), noise=0.0, power=1.0, lookahead=False):
        chosen = list(chosen)
        flags = bytearray(m)
        covered = 0
        for i in chosen:
            flags[i] = 1
            covered |= masks[i]
        pert = [c * rng.uniform(1.0 - noise, 1.0 + noise) for c in costs] if noise else costs
        while covered != full:
            missing = full ^ covered
            best_i = -1
            best_score = -1.0
            if lookahead:
                pool = []
                for i, mask in enumerate(masks):
                    if flags[i]:
                        continue
                    gain = (mask & missing).bit_count()
                    if gain:
                        score = (gain ** power) / pert[i]
                        item = (score, i, gain)
                        if len(pool) < 14:
                            heapq.heappush(pool, item)
                        elif score > pool[0][0]:
                            heapq.heapreplace(pool, item)
                if not pool:
                    return None
                for _, i, gi in pool:
                    for _, j, _ in pool:
                        if i == j:
                            continue
                        gj = (masks[j] & missing & ~masks[i]).bit_count()
                        score = (gi + gj) / (pert[i] + pert[j])
                        if score > best_score:
                            best_i, best_score = i, score
                if best_i < 0:
                    best_i = max(pool)[1]
            else:
                for i, mask in enumerate(masks):
                    if flags[i]:
                        continue
                    gain = (mask & missing).bit_count()
                    if gain:
                        score = (gain ** power) / pert[i]
                        if score > best_score:
                            best_i, best_score = i, score
            if best_i < 0:
                return None
            flags[best_i] = 1
            chosen.append(best_i)
            covered |= masks[best_i]
        return trim(chosen)

    def exchange_search(chosen, deadline):
        chosen = trim(chosen)
        while time.monotonic() < deadline:
            cset = set(chosen)
            counts = [0] * n
            for i in chosen:
                bits = masks[i]
                while bits:
                    b = bits & -bits
                    counts[b.bit_length() - 1] += 1
                    bits ^= b
            best_saving, move = 0, None
            for i in chosen:
                holes = 0
                bits = masks[i]
                while bits:
                    b = bits & -bits
                    if counts[b.bit_length() - 1] == 1:
                        holes |= b
                    bits ^= b
                if not holes:
                    if costs[i] > best_saving:
                        best_saving, move = costs[i], (i, ())
                    continue
                options = []
                for j, mask in enumerate(masks):
                    if j == i or j in cset:
                        continue
                    ov = (mask & holes).bit_count()
                    if ov and costs[j] < costs[i]:
                        if (mask & holes) == holes:
                            saving = costs[i] - costs[j]
                            if saving > best_saving:
                                best_saving, move = saving, (i, (j,))
                        options.append((ov / costs[j], j, mask))
                if len(options) > 1:
                    options.sort(reverse=True)
                    for a in range(min(16, len(options))):
                        _, j, ma = options[a]
                        for b in range(a + 1, min(16, len(options))):
                            _, k, mb = options[b]
                            saving = costs[i] - costs[j] - costs[k]
                            if saving > best_saving and ((ma | mb) & holes) == holes:
                                best_saving, move = saving, (i, (j, k))
            if move is None:
                break
            i, repl = move
            chosen.remove(i)
            chosen.extend(repl)
            chosen = trim(chosen)
        return chosen

    deadline = started + max(0.05, min(float(time_limit) + 0.55, 4.55))
    best = greedy()
    if best is None:
        return []
    best_cost = sum(costs[i] for i in best)
    current, current_cost = best, best_cost

    trial = 0
    while time.monotonic() < deadline - 2.0:
        trial += 1
        choices = ((0.08, 1.0), (0.20, 1.0), (0.30, 0.94), (0.14, 1.07))
        noise, power = choices[(trial - 1) % len(choices)]
        candidate = greedy(noise=noise, power=power, lookahead=(trial % 3 != 0))
        if candidate:
            value = sum(costs[i] for i in candidate)
            if value < best_cost:
                best, best_cost = candidate, value
                current, current_cost = candidate, value
        if trial % 4 == 0 and time.monotonic() < deadline - 1.2:
            improved = exchange_search(candidate, min(deadline - 1.15, time.monotonic() + 0.05))
            value = sum(costs[i] for i in improved)
            if value < best_cost:
                best, best_cost = improved, value
                current, current_cost = improved, value

    temp = 22.0
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        if iteration % 6 == 0:
            current = list(best)
            current_cost = best_cost
        q = min(rng.choice((1, 2, 3, 4, 6, 8, 12, 16, 22, 30, 40)), max(1, len(current) - 1))
        counts = [0] * n
        for i in current:
            bits = masks[i]
            while bits:
                b = bits & -bits
                counts[b.bit_length() - 1] += 1
                bits ^= b
        ranked = []
        for i in current:
            bits = masks[i]
            unique = 0
            while bits:
                b = bits & -bits
                if counts[b.bit_length() - 1] == 1:
                    unique += 1
                bits ^= b
            ranked.append((costs[i] / (unique + 1.0) * rng.uniform(0.88, 1.12), i))
        ranked.sort(reverse=True)
        shortlist = [i for _, i in ranked[:max(8, min(len(ranked), 3 * q))]]
        removed = set(rng.sample(shortlist, min(q, len(shortlist))))
        partial = [i for i in current if i not in removed]
        candidate = greedy(partial, noise=rng.choice((0.0, 0.08, 0.17, 0.28)), power=rng.choice((0.94, 1.0, 1.06)), lookahead=(iteration % 4 == 0))
        if candidate is None:
            continue
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate, value
            current, current_cost = candidate, value
            if iteration % 5 == 0 and time.monotonic() < deadline - 0.03:
                candidate2 = exchange_search(best, min(deadline - 0.02, time.monotonic() + 0.03))
                v2 = sum(costs[i] for i in candidate2)
                if v2 < best_cost:
                    best, best_cost = candidate2, v2
                    current, current_cost = candidate2, v2
        else:
            delta = value - current_cost
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                current, current_cost = candidate, value
        if iteration % 40 == 0:
            temp = max(4.0, temp * 0.88)
    return best
