import time
import random
import heapq


def solve(instance, time_limit):
    n = instance['universe']
    raw = instance['sets']
    m = len(raw)
    full = (1 << n) - 1
    masks, costs, elems = [], [], []
    for s in raw:
        es = s['items']
        b = 0
        for x in es:
            b |= 1 << x
        masks.append(b)
        costs.append(s['cost'])
        elems.append(es)

    start = time.monotonic()
    deadline = start + max(0.05, time_limit - 0.08)
    # Collect many greedy starts, then use the remaining time for exchanges.
    search_deadline = start + max(0.05, (time_limit - 0.08) * 0.90)
    rng = random.Random(42 + n * 19 + m)
    best = None
    best_cost = float('inf')

    def greedy(alpha, perturb):
        weights = [c * (1.0 + rng.uniform(-perturb, perturb)) for c in costs]
        uncovered = full
        selected = bytearray(m)
        chosen = []
        # Lazy weighted greedy: each stale ratio is a lower bound because gain
        # can only decrease as the uncovered universe shrinks.
        heap = [(weights[i] / (len(elems[i]) ** alpha), i) for i in range(m)]
        heapq.heapify(heap)
        while uncovered:
            while heap:
                _, i = heapq.heappop(heap)
                if selected[i]:
                    continue
                gain = (masks[i] & uncovered).bit_count()
                if not gain:
                    continue
                value = weights[i] / (gain ** alpha)
                if heap and value > heap[0][0] + 1e-12:
                    heapq.heappush(heap, (value, i))
                    continue
                chosen.append(i)
                selected[i] = 1
                uncovered &= ~masks[i]
                break
            else:
                return None
        return chosen

    def optimize(chosen, end):
        # Remove redundant sets, keeping inexpensive ones preferentially.
        counts = [0] * n
        for i in chosen:
            for x in elems[i]:
                counts[x] += 1
        kept = []
        for i in sorted(chosen, key=lambda j: costs[j]):
            if all(counts[x] > 1 for x in elems[i]):
                for x in elems[i]:
                    counts[x] -= 1
            else:
                kept.append(i)
        chosen = kept
        selected = bytearray(m)
        for i in chosen:
            selected[i] = 1
        total = sum(costs[i] for i in chosen)

        # Try deleting a small group and greedily repairing its uncovered items.
        def repair(drops):
            dropped = set(drops)
            drop_cost = 0
            drop_count = {}
            for d in drops:
                drop_cost += costs[d]
                for x in elems[d]:
                    drop_count[x] = drop_count.get(x, 0) + 1
            target = 0
            for x, k in drop_count.items():
                if counts[x] <= k:
                    target |= 1 << x
            if not target:
                return None

            remaining = target
            additions = []
            add_cost = 0
            while remaining:
                best_i = -1
                best_ratio = float('inf')
                for j, mask in enumerate(masks):
                    if selected[j] or j in dropped:
                        continue
                    gain = (mask & remaining).bit_count()
                    if gain:
                        ratio = costs[j] / gain
                        if ratio < best_ratio:
                            best_ratio, best_i = ratio, j
                if best_i < 0:
                    return None
                additions.append(best_i)
                add_cost += costs[best_i]
                remaining &= ~masks[best_i]
                if add_cost >= drop_cost:
                    return None

            if add_cost < drop_cost:
                for d in drops:
                    selected[d] = 0
                    for x in elems[d]:
                        counts[x] -= 1
                for j in additions:
                    selected[j] = 1
                    for x in elems[j]:
                        counts[x] += 1
                for d in drops:
                    chosen.remove(d)
                chosen.extend(additions)
                return add_cost - drop_cost
            return None

        # Exhaust one-for-many improvements before trying random pairs/triples.
        changed = True
        while changed and time.monotonic() < end:
            changed = False
            for d in sorted(chosen, key=lambda j: costs[j], reverse=True):
                if time.monotonic() >= end:
                    break
                delta = repair((d,))
                if delta is not None:
                    total += delta
                    changed = True

        while time.monotonic() < end:
            k = 2 if rng.random() < 0.82 else 3
            if len(chosen) < k:
                break
            drops = tuple(rng.sample(chosen, k))
            delta = repair(drops)
            if delta is not None:
                total += delta
        return chosen, total

    options = [
        (0.85, 0.02), (0.90, 0.04), (0.95, 0.03), (1.00, 0.02),
        (1.05, 0.03), (1.10, 0.04), (1.15, 0.02), (1.00, 0.08),
    ]
    iteration = 0
    while time.monotonic() < search_deadline:
        alpha, perturb = options[iteration % len(options)]
        iteration += 1
        chosen = greedy(alpha, perturb)
        if chosen is None:
            continue
        # Pruning is always done; the passed time instant disables extra search here.
        chosen, value = optimize(chosen, time.monotonic())
        if value < best_cost:
            best = chosen[:]
            best_cost = value

    if best is not None and time.monotonic() < deadline:
        best, _ = optimize(best, deadline)
    return best if best is not None else list(range(m))
