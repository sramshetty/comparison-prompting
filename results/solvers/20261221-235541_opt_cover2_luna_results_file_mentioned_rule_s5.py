import time
import random
import math


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    costs = [s['cost'] for s in sets]
    masks = []
    for s in sets:
        x = 0
        for e in s['items']:
            x |= 1 << e
        masks.append(x)
    full = (1 << n) - 1
    deadline = time.monotonic() + max(0.05, time_limit - 0.10)
    construct_deadline = deadline - max(2.25, time_limit * 0.60)
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def clean(chosen):
        counts = [0] * n
        for i in chosen:
            for e in sets[i]['items']:
                counts[e] += 1
        kept = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if i in kept and all(counts[e] > 1 for e in sets[i]['items']):
                kept.remove(i)
                for e in sets[i]['items']:
                    counts[e] -= 1
        return list(kept)

    def price(chosen):
        return sum(costs[i] for i in chosen)

    best = None
    best_cost = float('inf')
    runs = 0
    while time.monotonic() < construct_deadline and runs < 200:
        runs += 1
        uncovered = full
        chosen = []
        in_chosen = [False] * m
        alpha = (0.01, 0.025, 0.045, 0.07, 0.10, 0.14, 0.19, 0.24)[runs % 8]
        while uncovered:
            best_ratio = -1.0
            vals = []
            for i, mask in enumerate(masks):
                if in_chosen[i]:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    ratio = gain / costs[i]
                    if ratio > best_ratio:
                        best_ratio = ratio
                    vals.append((i, ratio))
            if not vals:
                return list(range(m))
            threshold = best_ratio * (1.0 - alpha)
            candidates = [i for i, r in vals if r >= threshold]
            pick = rng.choice(candidates)
            chosen.append(pick)
            in_chosen[pick] = True
            uncovered &= ~masks[pick]
        chosen = clean(chosen)
        c = price(chosen)
        if c < best_cost:
            best_cost, best = c, chosen

    if best is None:
        return list(range(m))

    # Large-neighborhood search: kick out a handful of sets, then greedily
    # repair. Simulated annealing permits moves through slightly worse covers.
    current = list(best)
    current_cost = best_cost
    lns_deadline = deadline - 0.70
    it = 0
    while time.monotonic() < lns_deadline:
        it += 1
        old = list(current)
        cnt = [0] * n
        for i in old:
            for e in sets[i]['items']:
                cnt[e] += 1
        k = rng.randint(3, min(35, max(3, len(old) // 3)))
        kicked = set(rng.sample(old, k))
        remain = [i for i in old if i not in kicked]
        for i in kicked:
            for e in sets[i]['items']:
                cnt[e] -= 1
        target = 0
        for e, c in enumerate(cnt):
            if c == 0:
                target |= 1 << e
        used = set(remain)
        alpha = (0.01, 0.04, 0.08, 0.14, 0.22)[it % 5]
        failed = False
        while target:
            top = -1.0
            vals = []
            for j, mask in enumerate(masks):
                if j in used:
                    continue
                gain = (mask & target).bit_count()
                if gain:
                    r = gain / costs[j]
                    if r > top:
                        top = r
                    vals.append((j, r))
            if not vals:
                failed = True
                break
            choices = [j for j, r in vals if r >= top * (1.0 - alpha)]
            j = rng.choice(choices)
            used.add(j)
            remain.append(j)
            target &= ~masks[j]
        if failed:
            continue
        candidate = clean(remain)
        cc = price(candidate)
        if cc < best_cost:
            best, best_cost = candidate, cc
        if cc <= current_cost:
            current, current_cost = candidate, cc
        else:
            temp = 25.0 + 3.2 * k
            if rng.random() < math.exp((current_cost - cc) / temp):
                current, current_cost = candidate, cc
        if it % 30 == 0:
            current, current_cost = list(best), best_cost

    # Replace a set by a covering collection. Exact DP on small uncovered
    # element groups, and two greedy repair variants on larger groups. Evaluate
    # the fully cleaned result, since repair sets may make other sets redundant.
    while time.monotonic() < deadline:
        chosen = set(best)
        counts = [0] * n
        for i in chosen:
            for e in sets[i]['items']:
                counts[e] += 1
        best_saving = 0
        best_candidate = None
        for old in list(chosen):
            if time.monotonic() >= deadline:
                break
            titems = [e for e in sets[old]['items'] if counts[e] == 1]
            if not titems:
                continue
            target = sum(1 << e for e in titems)
            repairs = []
            if len(titems) <= 10:
                pos = {e: q for q, e in enumerate(titems)}
                cands = []
                for j, mask in enumerate(masks):
                    if j in chosen:
                        continue
                    cm = 0
                    x = mask & target
                    while x:
                        bit = x & -x
                        e = bit.bit_length() - 1
                        cm |= 1 << pos[e]
                        x -= bit
                    if cm:
                        cands.append((j, cm))
                size = 1 << len(titems)
                inf = 10**9
                dp = [inf] * size
                paths = [0] * size
                dp[0] = 0
                for q, (j, cm) in enumerate(cands):
                    cj = costs[j]
                    pathbit = 1 << q
                    for state in range(size):
                        val = dp[state] + cj
                        nxt = state | cm
                        if val < dp[nxt]:
                            dp[nxt] = val
                            paths[nxt] = paths[state] | pathbit
                if dp[-1] < inf:
                    repairs.append([cands[q][0] for q in range(len(cands)) if (paths[-1] >> q) & 1])
            for exponent in (1.0, 0.85):
                rem = target
                added = []
                while rem:
                    pick = -1
                    pick_score = -1.0
                    for j, mask in enumerate(masks):
                        if j in chosen or j in added:
                            continue
                        gain = (mask & rem).bit_count()
                        if gain:
                            score = gain / (costs[j] ** exponent)
                            if score > pick_score:
                                pick_score = score
                                pick = j
                    if pick < 0:
                        added = []
                        break
                    added.append(pick)
                    rem &= ~masks[pick]
                if added:
                    repairs.append(added)
            for added in repairs:
                proposal = clean((chosen - {old}) | set(added))
                saving = best_cost - price(proposal)
                if saving > best_saving:
                    best_saving = saving
                    best_candidate = proposal
        if best_candidate is None:
            break
        best = best_candidate
        best_cost = price(best)

    # Replace pairs with one set whenever it covers their combined unique loss.
    order = sorted(range(m), key=lambda i: costs[i])
    while time.monotonic() < deadline:
        chosen = set(best)
        counts = [0] * n
        for i in chosen:
            for e in sets[i]['items']:
                counts[e] += 1
        once = 0
        twice = 0
        for e, c in enumerate(counts):
            if c == 1:
                once |= 1 << e
            elif c == 2:
                twice |= 1 << e
        members = list(chosen)
        best_saving = 0
        best_move = None
        for a_pos in range(len(members)):
            if time.monotonic() > deadline:
                break
            a = members[a_pos]
            ma = masks[a]
            for b in members[a_pos + 1:]:
                pair_cost = costs[a] + costs[b]
                target = ((ma | masks[b]) & once) | ((ma & masks[b]) & twice)
                if not target:
                    continue
                for j in order:
                    if costs[j] >= pair_cost:
                        break
                    if j not in chosen and (masks[j] & target) == target:
                        saving = pair_cost - costs[j]
                        if saving > best_saving:
                            best_saving = saving
                            best_move = (a, b, j)
                        break
        if best_move is None:
            break
        a, b, j = best_move
        best.remove(a)
        best.remove(b)
        best.append(j)
        best = clean(best)

    return best
