import random
import time


def solve(instance, time_limit):
    n = instance['universe']
    sets = instance['sets']
    m = len(sets)
    if n == 0:
        return []

    masks = []
    costs = []
    for s in sets:
        b = 0
        for x in s['items']:
            b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
    full = (1 << n) - 1
    start = time.monotonic()
    deadline = start + max(0.05, float(time_limit) * 0.96)
    rng = random.Random(76321 + n * 17 + m)
    best = None
    best_cost = float('inf')

    def cleanup(chosen):
        count = [0] * n
        for i in chosen:
            b = masks[i]
            while b:
                bit = b & -b
                count[bit.bit_length() - 1] += 1
                b ^= bit
        chosen = set(chosen)
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            q = masks[i]
            while q:
                bit = q & -q
                if count[bit.bit_length() - 1] <= 1:
                    break
                q ^= bit
            else:
                chosen.remove(i)
                q = masks[i]
                while q:
                    bit = q & -q
                    count[bit.bit_length() - 1] -= 1
                    q ^= bit
        return chosen, count

    def improve(chosen):
        chosen, count = cleanup(chosen)
        for _ in range(8):
            private_all = 0
            for e, c in enumerate(count):
                if c == 1:
                    private_all |= 1 << e
            priv = [(i, masks[i] & private_all) for i in chosen]
            priv = [(i, b) for i, b in priv if b]
            if not priv:
                break
            best_j = -1
            best_saving = 0
            best_remove = None
            for j, mb in enumerate(masks):
                if j in chosen:
                    continue
                removed_cost = 0
                remove = []
                for i, pb in priv:
                    if pb & ~mb == 0:
                        removed_cost += costs[i]
                        remove.append(i)
                saving = removed_cost - costs[j]
                if saving <= best_saving:
                    continue
                if len(remove) == 1:
                    need = masks[remove[0]] & private_all
                else:
                    rem_count = [0] * n
                    for i in remove:
                        q = masks[i]
                        while q:
                            bit = q & -q
                            rem_count[bit.bit_length() - 1] += 1
                            q ^= bit
                    need = 0
                    for e, rc in enumerate(rem_count):
                        if rc and rc == count[e]:
                            need |= 1 << e
                if need & ~mb:
                    continue
                best_saving = saving
                best_j = j
                best_remove = remove
            if best_j < 0:
                break
            for i in best_remove:
                chosen.remove(i)
            chosen.add(best_j)
            chosen, count = cleanup(chosen)

        order = sorted(chosen, key=lambda j: costs[j], reverse=True)
        for old in order[:45]:
            if old not in chosen:
                continue
            q = masks[old]
            target = 0
            while q:
                bit = q & -q
                if count[bit.bit_length() - 1] == 1:
                    target |= bit
                q ^= bit
            if not target:
                chosen.remove(old)
                q = masks[old]
                while q:
                    bit = q & -q
                    count[bit.bit_length() - 1] -= 1
                    q ^= bit
                continue
            uncovered = target
            patch = []
            patch_cost = 0
            while uncovered:
                bi = -1
                br = float('inf')
                for j, mb in enumerate(masks):
                    if j == old or j in chosen:
                        continue
                    gain = (mb & uncovered).bit_count()
                    if gain:
                        r = costs[j] / gain
                        if r < br:
                            br, bi = r, j
                if bi < 0:
                    break
                patch.append(bi)
                patch_cost += costs[bi]
                uncovered &= ~masks[bi]
            if not uncovered and patch_cost < costs[old]:
                chosen.remove(old)
                chosen.update(patch)
                chosen, count = cleanup(chosen)
        return chosen

    def record(chosen, do_improve=True):
        nonlocal best, best_cost
        chosen, _ = cleanup(chosen)
        if do_improve:
            chosen = improve(chosen)
        val = sum(costs[i] for i in chosen)
        if val < best_cost:
            best_cost = val
            best = set(chosen)
        return chosen, val

    greedy_deadline = start + (deadline - start) * 0.18
    run = 0
    while time.monotonic() < greedy_deadline:
        slack = 0.0 if run == 0 else (0.05, 0.10, 0.17, 0.26, 0.38)[(run - 1) % 5]
        uncovered = full
        chosen = set()
        while uncovered:
            best_ratio = float('inf')
            candidates = []
            for i, b in enumerate(masks):
                gain = (b & uncovered).bit_count()
                if gain:
                    ratio = costs[i] / gain
                    if ratio < best_ratio:
                        best_ratio = ratio
                        candidates = [(i, ratio)]
                    elif ratio <= best_ratio * (1.0 + slack):
                        candidates.append((i, ratio))
            if not candidates:
                return list(range(m))
            if slack:
                eligible = [p for p in candidates if p[1] <= best_ratio * (1.0 + slack)]
                i = rng.choice(eligible)[0]
            else:
                i = candidates[0][0]
            chosen.add(i)
            uncovered &= ~masks[i]
        record(chosen)
        run += 1

    if best is None:
        return list(range(m))
    current = set(best)
    current_cost = best_cost
    step = 0
    while time.monotonic() < deadline:
        step += 1
        chosen_list = list(current)
        if len(chosen_list) < 2:
            break
        r = rng.random()
        if r < 0.40:
            k = 2 + rng.randrange(5)
        elif r < 0.75:
            k = 7 + rng.randrange(7)
        else:
            k = 14 + rng.randrange(13)
        k = min(k, len(chosen_list) - 1)
        if rng.random() < 0.72:
            counts = [0] * n
            for i in current:
                q = masks[i]
                while q:
                    bit = q & -q
                    counts[bit.bit_length() - 1] += 1
                    q ^= bit
            rank = []
            for i in chosen_list:
                q = masks[i]
                private = 0
                while q:
                    bit = q & -q
                    if counts[bit.bit_length() - 1] == 1:
                        private += 1
                    q ^= bit
                rank.append((costs[i] / max(1, private), i))
            rank.sort(reverse=True)
            pool = [i for _, i in rank[:max(k, min(len(rank), (3 * k) // 2))]]
            removed = set(rng.sample(pool, k))
        else:
            removed = set(rng.sample(chosen_list, k))
        remain = current - removed
        covered = 0
        for i in remain:
            covered |= masks[i]
        uncovered = full & ~covered
        trial = set(remain)
        while uncovered:
            bi = -1
            br = float('inf')
            for j, mb in enumerate(masks):
                if j in remain:
                    continue
                gain = (mb & uncovered).bit_count()
                if gain:
                    rj = costs[j] / gain
                    if rj < br:
                        br, bi = rj, j
            if bi < 0:
                break
            trial.add(bi)
            uncovered &= ~masks[bi]
        if uncovered:
            continue
        trial, value = record(trial, do_improve=(step % 8 == 0))
        if value < current_cost or (value <= current_cost * 1.04 and
                rng.random() < 0.18 * max(0.0, 1.0 - step / 450.0)):
            current = set(trial)
            current_cost = value
        if step % 35 == 0 and best_cost < current_cost:
            current, current_cost = set(best), best_cost

    return list(best)
