import random
import time


def solve(instance, time_limit):
    """Randomized greedy set cover with local replacement improvements."""
    n_univ = instance['universe']
    sets = instance['sets']
    n = len(sets)
    if n_univ == 0:
        return []

    costs = [s['cost'] for s in sets]
    items = [list(set(s['items'])) for s in sets]
    masks = []
    full = (1 << n_univ) - 1
    by_item = [[] for _ in range(n_univ)]
    for i, row in enumerate(items):
        mask = 0
        for x in row:
            mask |= 1 << x
            by_item[x].append(i)
        masks.append(mask)

    def solution_cost(chosen):
        return sum(costs[i] for i in chosen)

    def remove_redundant(chosen):
        chosen = chosen[:]
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            others = 0
            for j in chosen:
                if j != i:
                    others |= masks[j]
            if masks[i] & ~others == 0:
                chosen.remove(i)
        return chosen

    def greedy(alpha, noise, top_limit):
        covered = 0
        chosen = []
        available = set(range(n))
        while covered != full:
            ranked = []
            for i in available:
                gain = (masks[i] & ~covered).bit_count()
                if gain:
                    score = costs[i] / (gain ** alpha)
                    if noise:
                        score *= random.uniform(1.0 - noise, 1.0 + noise)
                    ranked.append((score, i))
            if not ranked:
                return list(range(n))
            ranked.sort()
            k = min(len(ranked), random.choice(top_limit))
            i = ranked[random.randrange(k)][1]
            chosen.append(i)
            available.remove(i)
            covered |= masks[i]
        return remove_redundant(chosen)

    def counts_and_private(chosen):
        counts = [0] * n_univ
        for i in chosen:
            for x in items[i]:
                counts[x] += 1
        private = {}
        for i in chosen:
            p = 0
            for x in items[i]:
                if counts[x] == 1:
                    p |= 1 << x
            private[i] = p
        return counts, private

    def safe_removed(eligible, additions, counts):
        removed_count = {}
        removed = []
        saving = -sum(costs[a] for a in additions)
        for i in eligible:
            safe = True
            for x in items[i]:
                add_count = 0
                for a in additions:
                    if masks[a] >> x & 1:
                        add_count += 1
                if counts[x] - removed_count.get(x, 0) + add_count < 2:
                    safe = False
                    break
            if safe:
                removed.append(i)
                saving += costs[i]
                for x in items[i]:
                    removed_count[x] = removed_count.get(x, 0) + 1
        return saving, removed

    def improve(chosen, deadline):
        chosen = chosen[:]
        for _ in range(30):
            if time.monotonic() >= deadline:
                break
            counts, private = counts_and_private(chosen)
            chosen_set = set(chosen)
            removal_order = sorted(chosen, key=lambda i: costs[i], reverse=True)
            best_gain = 0
            best_move = None
            for j in range(n):
                if j in chosen_set:
                    continue
                mj = masks[j]
                eligible = [i for i in removal_order if private[i] & ~mj == 0]
                if not eligible:
                    continue
                saving, removed = safe_removed(eligible, (j,), counts)
                if saving > best_gain:
                    best_gain = saving
                    best_move = (j, removed)
            if best_move is None:
                break
            j, removed = best_move
            gone = set(removed)
            chosen = [i for i in chosen if i not in gone]
            chosen.append(j)
        return remove_redundant(chosen)

    def improve_pairs(chosen, deadline):
        chosen = chosen[:]
        while time.monotonic() < deadline:
            counts, private = counts_and_private(chosen)
            chosen_set = set(chosen)
            removal_order = sorted(chosen, key=lambda i: costs[i], reverse=True)
            best_gain = 0
            best_move = None
            seen = set()
            stop = False
            for p in private.values():
                if not p:
                    continue
                firsts = set()
                bits = p
                while bits:
                    b = bits & -bits
                    firsts.update(by_item[b.bit_length() - 1])
                    bits -= b
                for a in firsts:
                    if a in chosen_set:
                        continue
                    am = masks[a]
                    if (am & p) == 0 or (am & p) == p:
                        continue
                    missing = p & ~am
                    bits = missing
                    pivot = -1
                    pivot_len = n + 1
                    while bits:
                        b = bits & -bits
                        x = b.bit_length() - 1
                        l = len(by_item[x])
                        if l < pivot_len:
                            pivot, pivot_len = x, l
                        bits -= b
                    if pivot < 0:
                        continue
                    for bidx in by_item[pivot]:
                        if bidx == a or bidx in chosen_set:
                            continue
                        pair = (a, bidx) if a < bidx else (bidx, a)
                        if pair in seen:
                            continue
                        seen.add(pair)
                        union = am | masks[bidx]
                        if p & ~union:
                            continue
                        eligible = [j for j in removal_order if private[j] & ~union == 0]
                        if not eligible:
                            continue
                        saving, removed = safe_removed(eligible, pair, counts)
                        if saving > best_gain:
                            best_gain = saving
                            best_move = (a, bidx, removed)
                    if len(seen) % 4096 == 0 and time.monotonic() >= deadline:
                        stop = True
                        break
                if stop:
                    break
            if best_move is None:
                break
            a, bidx, removed = best_move
            gone = set(removed)
            chosen = [i for i in chosen if i not in gone]
            chosen.extend((a, bidx))
            chosen = remove_redundant(chosen)
        return chosen

    # Destroy a random part of a good cover, then greedily reconstruct it.
    def large_neighborhood(chosen, deadline):
        best = chosen[:]
        best_cost = solution_cost(best)
        current = best[:]
        current_cost = best_cost
        while time.monotonic() < deadline:
            fraction = random.choice((0.08, 0.12, 0.16, 0.22, 0.30))
            k = max(1, int(len(current) * fraction))
            removed = set(random.sample(current, min(k, len(current))))
            candidate = [i for i in current if i not in removed]
            covered = 0
            for i in candidate:
                covered |= masks[i]
            available = set(range(n)) - set(candidate)
            alpha = random.choice((0.95, 1.05, 1.15, 1.25, 1.35, 1.45))
            while covered != full:
                ranked = []
                for i in available:
                    gain = (masks[i] & ~covered).bit_count()
                    if gain:
                        score = costs[i] / (gain ** alpha) * random.uniform(0.94, 1.06)
                        ranked.append((score, i))
                if not ranked:
                    break
                ranked.sort()
                i = ranked[random.randrange(min(len(ranked), random.choice((1, 2, 3, 5))))][1]
                candidate.append(i)
                available.remove(i)
                covered |= masks[i]
            if covered != full:
                continue
            candidate = remove_redundant(candidate)
            c = solution_cost(candidate)
            if c < best_cost:
                best, best_cost = candidate, c
            if c < current_cost or random.random() < 0.06:
                current, current_cost = candidate, c
        return best

    started = time.monotonic()
    try:
        budget = max(0.15, min(float(time_limit), 4.0) - 0.22)
    except Exception:
        budget = 3.7
    deadline = started + budget
    best = None
    best_cost = float('inf')
    trial = 0
    # Reserve time for the large-neighborhood and pair-exchange searches.
    restart_deadline = deadline - min(0.78, budget * 0.24)
    while trial == 0 or time.monotonic() < restart_deadline:
        trial += 1
        alpha = random.choice((1.02, 1.08, 1.14, 1.20, 1.26, 1.32, 1.38, 1.44))
        noise = random.choice((0.0, 0.02, 0.04, 0.07, 0.10))
        top = random.choice(((1,), (1, 2), (1, 2, 3), (1, 2, 3, 5), (1, 2, 3, 5, 8)))
        candidate = greedy(alpha, noise, top)
        candidate = improve(candidate, min(restart_deadline, time.monotonic() + 0.16))
        c = solution_cost(candidate)
        if c < best_cost:
            best_cost = c
            best = candidate

    if best is None:
        best = greedy(1.2, 0.0, (1,))
    large_deadline = deadline - min(0.35, budget * 0.11)
    best = large_neighborhood(best, large_deadline)
    best = improve_pairs(best, deadline)
    covered = 0
    for i in best:
        covered |= masks[i]
    if covered != full:
        return list(range(n))
    return best
