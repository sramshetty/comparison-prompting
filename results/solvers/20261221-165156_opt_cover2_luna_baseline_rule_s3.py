import time
import random


def solve(instance, time_limit):
    n = instance['universe']
    data = instance['sets']
    m = len(data)
    full = (1 << n) - 1
    masks = []
    costs = []
    for s in data:
        mask = 0
        for x in s['items']:
            mask |= 1 << x
        masks.append(mask)
        costs.append(s['cost'])

    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.12)
    rng = random.Random(919381 + n + m)
    best = None
    best_cost = float('inf')

    def greedy(noise=0.0):
        covered = 0
        chosen = []
        active = [True] * m
        while covered != full:
            rem = full & ~covered
            best_idx = -1
            best_ratio = float('inf')
            for j, mask in enumerate(masks):
                if not active[j]:
                    continue
                gain = (mask & rem).bit_count()
                if not gain:
                    active[j] = False
                    continue
                ratio = costs[j] / gain
                if noise:
                    ratio *= rng.uniform(1.0 - noise, 1.0 + noise)
                if ratio < best_ratio:
                    best_ratio, best_idx = ratio, j
            if best_idx < 0:
                return chosen, covered
            chosen.append(best_idx)
            active[best_idx] = False
            covered |= masks[best_idx]
        return chosen, covered

    def improve(chosen):
        chosen = set(chosen)
        changed = True
        while changed and time.monotonic() < deadline:
            changed = False
            order = list(chosen)
            rng.shuffle(order)
            for idx in order:
                if idx not in chosen:
                    continue
                base = 0
                for j in chosen:
                    if j != idx:
                        base |= masks[j]
                missing = masks[idx] & ~base
                if not missing:
                    chosen.remove(idx)
                    changed = True
                    continue
                residual = missing
                additions = []
                add_cost = 0
                used = set(chosen)
                while residual:
                    bi = -1
                    br = float('inf')
                    for j, mask in enumerate(masks):
                        if j in used:
                            continue
                        gain = (mask & residual).bit_count()
                        if not gain:
                            continue
                        ratio = costs[j] / gain
                        if ratio < br:
                            br, bi = ratio, j
                    if bi < 0:
                        break
                    additions.append(bi)
                    used.add(bi)
                    add_cost += costs[bi]
                    residual &= ~masks[bi]
                    if add_cost >= costs[idx]:
                        break
                if not residual and add_cost < costs[idx]:
                    chosen.remove(idx)
                    chosen.update(additions)
                    changed = True
        return list(chosen)

    run_no = 0
    while time.monotonic() < deadline:
        noise = (0.0, 0.03, 0.08, 0.15, 0.25)[run_no % 5]
        cand, cov = greedy(noise)
        if cov == full:
            cand = improve(cand)
            c = sum(costs[i] for i in set(cand))
            if c < best_cost:
                best, best_cost = cand, c
        run_no += 1
    if best is not None:
        return best
    return greedy(0.0)[0]
