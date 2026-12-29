import random
import time


def solve(instance, time_limit):
    universe = instance['universe']
    sets = instance['sets']
    n = len(sets)
    if universe == 0:
        return []
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    inv = [[] for _ in range(universe)]
    for j, its in enumerate(items):
        m = 0
        for x in its:
            m |= 1 << x
            inv[x].append(j)
        masks.append(m)
    full = (1 << universe) - 1
    start = time.monotonic()
    deadline = start + max(0.0, time_limit - 0.28)
    rng = random.Random(314159)
    best = None
    best_cost = float('inf')

    def prune(chosen):
        chosen = list(dict.fromkeys(chosen))
        counts = [0] * universe
        for j in chosen:
            for x in items[j]:
                counts[x] += 1
        changed = True
        while changed:
            changed = False
            for j in sorted(chosen, key=lambda q: costs[q], reverse=True):
                if all(counts[x] > 1 for x in items[j]):
                    for x in items[j]:
                        counts[x] -= 1
                    chosen.remove(j)
                    changed = True
        return chosen

    def exact_tail(missing, used, alpha):
        base_missing = missing
        temp_used = used.copy()
        base = []
        while missing:
            win, win_score = -1, float('inf')
            for j, m in enumerate(masks):
                if temp_used[j]:
                    continue
                gain = (m & missing).bit_count()
                if gain:
                    score = costs[j] / (gain ** alpha)
                    if score < win_score:
                        win, win_score = j, score
            if win < 0:
                return None
            base.append(win)
            temp_used[win] = 1
            missing &= ~masks[win]
        best_add_cost = sum(costs[j] for j in base)
        best_add = base[:]
        opts = [[] for _ in range(universe)]
        for j, m in enumerate(masks):
            if used[j]:
                continue
            m &= base_missing
            if m:
                for x in items[j]:
                    if base_missing >> x & 1:
                        opts[x].append(j)
        selected = bytearray(n)
        memo = {}
        nodes = 0
        limit_nodes = 1000

        def dfs(rem, sofar, path):
            nonlocal best_add_cost, best_add, nodes
            nodes += 1
            if nodes > limit_nodes or time.monotonic() >= deadline:
                return
            if not rem:
                if sofar < best_add_cost:
                    best_add_cost, best_add = sofar, path[:]
                return
            if sofar >= best_add_cost:
                return
            old = memo.get(rem)
            if old is not None and old <= sofar:
                return
            memo[rem] = sofar
            bit = rem
            lower = 0
            choices = None
            fewest = 10**9
            while bit:
                lsb = bit & -bit
                x = lsb.bit_length() - 1
                cx = []
                minc = 10**9
                for j in opts[x]:
                    if selected[j] or not (masks[j] & rem):
                        continue
                    cx.append(j)
                    if costs[j] < minc:
                        minc = costs[j]
                if not cx:
                    return
                lower = max(lower, minc)
                if len(cx) < fewest:
                    fewest, choices = len(cx), cx
                bit ^= lsb
            if sofar + lower >= best_add_cost:
                return
            choices.sort(key=lambda j: costs[j] / max(1, (masks[j] & rem).bit_count()))
            for j in choices:
                nc = sofar + costs[j]
                if nc >= best_add_cost:
                    continue
                selected[j] = 1
                path.append(j)
                dfs(rem & ~masks[j], nc, path)
                path.pop()
                selected[j] = 0
                if nodes > limit_nodes or time.monotonic() >= deadline:
                    break

        dfs(base_missing, 0, [])
        return best_add

    def greedy(missing, blocked, eps=0.0, jitter=0.0, alpha=1.0, tail=False):
        chosen = []
        used = blocked.copy()
        exact_done = False
        while missing:
            if tail and not exact_done and missing.bit_count() <= 12 and time.monotonic() < deadline - 0.05:
                add = exact_tail(missing, used, alpha)
                if add is not None:
                    chosen.extend(add)
                    for j in add:
                        used[j] = 1
                        missing &= ~masks[j]
                    exact_done = True
                    if not missing:
                        break
            bscore = float('inf')
            scored = []
            for j, m in enumerate(masks):
                if used[j]:
                    continue
                gain = (m & missing).bit_count()
                if not gain:
                    continue
                score = costs[j] / (gain ** alpha)
                if jitter:
                    score *= 1.0 + rng.uniform(-jitter, jitter)
                if score < bscore:
                    bscore = score
                scored.append((score, j))
            if not scored:
                return None
            if eps:
                cutoff = bscore * (1.0 + eps)
                cand = [j for score, j in scored if score <= cutoff]
                j = rng.choice(cand)
            else:
                j = min(scored)[1]
            used[j] = 1
            chosen.append(j)
            missing &= ~masks[j]
        return chosen

    def construct(eps, jitter, alpha, tail=False):
        added = greedy(full, bytearray(n), eps, jitter, alpha, tail)
        return prune(added) if added is not None else None

    def polish(sol):
        sol = prune(sol)
        while time.monotonic() < deadline:
            selected = bytearray(n)
            for j in sol:
                selected[j] = 1
            counts = [0] * universe
            for j in sol:
                for x in items[j]:
                    counts[x] += 1
            best_move = None
            best_save = 0
            for a in sol:
                if time.monotonic() >= deadline:
                    break
                essential = 0
                rare_x = -1
                rare_ct = 10**9
                for x in items[a]:
                    if counts[x] == 1:
                        essential |= 1 << x
                        q = len(inv[x])
                        if q < rare_ct:
                            rare_ct, rare_x = q, x
                if not essential:
                    continue
                for c in inv[rare_x]:
                    if not selected[c] and costs[c] < costs[a] and (masks[c] & essential) == essential:
                        save = costs[a] - costs[c]
                        if save > best_save:
                            best_save, best_move = save, (a, (c,))
                for b in inv[rare_x]:
                    if selected[b] or costs[b] >= costs[a]:
                        continue
                    rem = essential & ~masks[b]
                    if not rem:
                        continue
                    bit = rem
                    rare_y, rare_ct2 = -1, 10**9
                    while bit:
                        lsb = bit & -bit
                        y = lsb.bit_length() - 1
                        q = len(inv[y])
                        if q < rare_ct2:
                            rare_ct2, rare_y = q, y
                        bit ^= lsb
                    ceiling = costs[a] - costs[b]
                    for c in inv[rare_y]:
                        if c != b and not selected[c] and costs[c] < ceiling and (masks[c] & rem) == rem:
                            save = ceiling - costs[c]
                            if save > best_save:
                                best_save, best_move = save, (a, (b, c))
            for ix, a in enumerate(sol):
                if time.monotonic() >= deadline:
                    break
                for b in sol[ix + 1:]:
                    union = masks[a] | masks[b]
                    essential = 0
                    bit = union
                    while bit:
                        lsb = bit & -bit
                        x = lsb.bit_length() - 1
                        local = int(bool(masks[a] & lsb)) + int(bool(masks[b] & lsb))
                        if counts[x] == local:
                            essential |= lsb
                        bit ^= lsb
                    if not essential:
                        continue
                    bit = essential
                    rare_x, rare_ct = -1, 10**9
                    while bit:
                        lsb = bit & -bit
                        x = lsb.bit_length() - 1
                        q = len(inv[x])
                        if q < rare_ct:
                            rare_ct, rare_x = q, x
                        bit ^= lsb
                    ceiling = costs[a] + costs[b]
                    for c in inv[rare_x]:
                        if not selected[c] and costs[c] < ceiling and (masks[c] & essential) == essential:
                            save = ceiling - costs[c]
                            if save > best_save:
                                best_save, best_move = save, ((a, b), (c,))
            if best_move is None:
                break
            remove, add = best_move
            if isinstance(remove, int):
                remove = (remove,)
            chosen = set(sol)
            chosen.difference_update(remove)
            chosen.update(add)
            sol = prune(list(chosen))
        return sol

    construction_deadline = min(deadline - 0.75, start + max(0.45, time_limit * 0.40))
    run = 0
    while time.monotonic() < construction_deadline:
        if run == 0:
            eps, jit, alpha = 0.0, 0.0, 1.0
        else:
            eps = (0.015, 0.04, 0.08, 0.14, 0.23, 0.35)[run % 6]
            jit = (0.0, 0.025, 0.06, 0.10)[(run // 2) % 4]
            alpha = (1.0, 1.08, 1.16, 1.24, 0.94)[run % 5]
        sol = construct(eps, jit, alpha, tail=(run == 0))
        if sol is not None:
            c = sum(costs[j] for j in sol)
            if c < best_cost:
                best, best_cost = sol, c
        run += 1
    if best is None:
        best = construct(0.0, 0.0, 1.0, tail=True)
    best = polish(best)
    best_cost = sum(costs[j] for j in best)

    while time.monotonic() < deadline:
        best_neighbor = None
        best_neighbor_cost = best_cost
        for rem in sorted(best, key=lambda j: costs[j], reverse=True):
            if time.monotonic() >= deadline:
                break
            kept = [j for j in best if j != rem]
            cov = 0
            blocked = bytearray(n)
            for j in kept:
                cov |= masks[j]
                blocked[j] = 1
            missing = full & ~cov
            if not missing:
                continue
            added = greedy(missing, blocked, rng.choice((0.0, 0.03, 0.09)), rng.choice((0.0, 0.025, 0.06)), rng.choice((1.0, 1.08, 1.16)), tail=False)
            if added is None:
                continue
            cand = prune(kept + added)
            c = sum(costs[j] for j in cand)
            if c < best_neighbor_cost:
                best_neighbor_cost, best_neighbor = c, cand
        if best_neighbor is not None:
            best = polish(best_neighbor)
            best_cost = sum(costs[j] for j in best)
            continue

        counts = [0] * universe
        for j in best:
            for x in items[j]:
                counts[x] += 1
        pairs = []
        for ix, a in enumerate(best):
            for b in best[ix + 1:]:
                union = masks[a] | masks[b]
                essential = 0
                bit = union
                while bit:
                    lsb = bit & -bit
                    x = lsb.bit_length() - 1
                    local = int(bool(masks[a] & lsb)) + int(bool(masks[b] & lsb))
                    if counts[x] == local:
                        essential |= lsb
                    bit ^= lsb
                if essential:
                    sz = essential.bit_count()
                    priority = (costs[a] + costs[b]) / ((sz + 4) ** 0.7)
                    pairs.append((priority, a, b, essential))
        pairs.sort(reverse=True)
        pair_best = None
        pair_best_cost = best_cost
        for _, a, b, essential in pairs[:60]:
            if time.monotonic() >= deadline:
                break
            kept = [j for j in best if j != a and j != b]
            blocked = bytearray(n)
            for j in kept:
                blocked[j] = 1
            added = greedy(essential, blocked, rng.choice((0.0, 0.04, 0.10)), rng.choice((0.0, 0.03, 0.07)), rng.choice((1.0, 1.08, 1.16)), tail=False)
            if added is None:
                continue
            cand = prune(kept + added)
            c = sum(costs[j] for j in cand)
            if c < pair_best_cost:
                pair_best_cost, pair_best = c, cand
        if pair_best is not None:
            best = polish(pair_best)
            best_cost = sum(costs[j] for j in best)
            continue

        # A few coordinated triple deletions can escape plateaus as well.
        counts = [0] * universe
        for j in best:
            for x in items[j]:
                counts[x] += 1
        pool = sorted(best, key=lambda j: costs[j], reverse=True)[:28]
        triples = []
        for i in range(len(pool)):
            a = pool[i]
            for j in range(i + 1, len(pool)):
                b = pool[j]
                for c in pool[j + 1:]:
                    union = masks[a] | masks[b] | masks[c]
                    essential = 0
                    bit = union
                    while bit:
                        lsb = bit & -bit
                        x = lsb.bit_length() - 1
                        local = int(bool(masks[a] & lsb)) + int(bool(masks[b] & lsb)) + int(bool(masks[c] & lsb))
                        if counts[x] == local:
                            essential |= lsb
                        bit ^= lsb
                    if essential:
                        sz = essential.bit_count()
                        priority = (costs[a] + costs[b] + costs[c]) / ((sz + 7) ** 0.7)
                        triples.append((priority, a, b, c, essential))
        triples.sort(reverse=True)
        triple_best = None
        triple_best_cost = best_cost
        for _, a, b, c, essential in triples[:25]:
            if time.monotonic() >= deadline:
                break
            removed = {a, b, c}
            kept = [j for j in best if j not in removed]
            blocked = bytearray(n)
            for j in kept:
                blocked[j] = 1
            added = greedy(essential, blocked, rng.choice((0.0, 0.04, 0.10)), rng.choice((0.0, 0.03, 0.07)), rng.choice((1.0, 1.08, 1.16)), tail=False)
            if added is None:
                continue
            cand = prune(kept + added)
            ccost = sum(costs[j] for j in cand)
            if ccost < triple_best_cost:
                triple_best_cost, triple_best = ccost, cand
        if triple_best is not None:
            best = polish(triple_best)
            best_cost = sum(costs[j] for j in best)
            continue

        improved = False
        for _ in range(1000000):
            if time.monotonic() >= deadline:
                break
            k = rng.choice((2, 2, 3, 3, 4, 5, 6))
            if len(best) <= k:
                continue
            removed = set(rng.sample(best, k))
            kept = [j for j in best if j not in removed]
            blocked = bytearray(n)
            cov = 0
            for j in kept:
                blocked[j] = 1
                cov |= masks[j]
            missing = full & ~cov
            added = greedy(missing, blocked, rng.choice((0.0, 0.03, 0.08, 0.16)), rng.choice((0.0, 0.03, 0.07)), rng.choice((1.0, 1.08, 1.16)), tail=False)
            if added is None:
                continue
            cand = prune(kept + added)
            c = sum(costs[j] for j in cand)
            if c < best_cost:
                best = polish(cand)
                best_cost = sum(costs[j] for j in best)
                improved = True
                break
        if not improved:
            break
    return best
