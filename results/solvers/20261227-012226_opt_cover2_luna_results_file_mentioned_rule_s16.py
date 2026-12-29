"""Heuristic weighted set cover solver.

The instances are sparse, so the main construction uses an incremental greedy
heap: when an element is covered we decrement the remaining gain of only sets
containing that element. Several greedy variants and large-neighborhood
reoptimizations are tried within the supplied time budget.
"""

import heapq
import random
import time


def solve(instance, time_limit):
    n = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    if n == 0:
        return []

    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    incidence = [[] for _ in range(n)]
    for i, elems in enumerate(items):
        for x in elems:
            incidence[x].append(i)
    freq = [len(v) for v in incidence]
    avg_freq = sum(freq) / float(n)

    start = time.monotonic()
    budget = max(0.08, min(float(time_limit) * 0.96, float(time_limit) - 0.12))
    deadline = start + budget
    rng = random.Random((n * 1000003 + m * 9176 + sum(costs)) & 0xffffffff)

    def prune(solution):
        counts = [0] * n
        for i in solution:
            for x in items[i]:
                counts[x] += 1
        removed = bytearray(m)
        for i in sorted(solution, key=lambda j: costs[j], reverse=True):
            if all(counts[x] > 1 for x in items[i]):
                removed[i] = 1
                for x in items[i]:
                    counts[x] -= 1
        return [i for i in solution if not removed[i]]

    def total_cost(solution):
        return sum(costs[i] for i in solution)

    def construct(kept, alpha, rarity, noise):
        weights = [(max(1, f) / avg_freq) ** (-rarity) for f in freq]
        factors = [1.0 + rng.uniform(-noise, noise) for _ in range(m)]
        gains = [0.0] * m
        versions = [0] * m
        seen_at = [0] * m
        stamp = 0
        chosen = bytearray(m)
        covered = bytearray(n)
        for i in kept:
            chosen[i] = 1
            for x in items[i]:
                covered[x] = 1
        remaining = n - sum(covered)

        for i, elems in enumerate(items):
            if not chosen[i]:
                gain = 0.0
                for x in elems:
                    if not covered[x]:
                        gain += weights[x]
                gains[i] = gain
        heap = [
            (costs[i] * factors[i] / (gains[i] ** alpha), i, 0)
            for i in range(m) if gains[i] > 1e-12
        ]
        heapq.heapify(heap)
        solution = list(kept)

        while remaining:
            while True:
                _, i, version = heapq.heappop(heap)
                if version == versions[i] and gains[i] > 1e-12 and not chosen[i]:
                    break
            chosen[i] = 1
            solution.append(i)
            newly_covered = [x for x in items[i] if not covered[x]]
            for x in newly_covered:
                covered[x] = 1
            remaining -= len(newly_covered)

            stamp += 1
            changed = []
            for x in newly_covered:
                wx = weights[x]
                for j in incidence[x]:
                    gains[j] -= wx
                    if seen_at[j] != stamp:
                        seen_at[j] = stamp
                        changed.append(j)
            for j in changed:
                versions[j] += 1
                if gains[j] > 1e-12 and not chosen[j]:
                    heapq.heappush(
                        heap,
                        (costs[j] * factors[j] / (gains[j] ** alpha),
                         j, versions[j]),
                    )
        return prune(solution)

    archive = []
    archive_keys = set()
    best = None
    best_cost = float("inf")
    init_end = start + min(0.65, budget * 0.22)
    trial = 0
    while trial < 100 and (trial < 8 or time.monotonic() < init_end):
        trial += 1
        candidate = construct(
            [], rng.uniform(1.0, 1.48), rng.uniform(0.2, 1.55),
            rng.uniform(0.015, 0.19),
        )
        value = total_cost(candidate)
        if value < best_cost:
            best, best_cost = candidate, value
        key = frozenset(candidate)
        if key not in archive_keys:
            archive_keys.add(key)
            archive.append((value, candidate, key))
            archive.sort(key=lambda z: z[0])
            if len(archive) > 12:
                archive.pop()
                archive_keys = {entry[2] for entry in archive}

    if best is None:
        return construct([], 1.2, 0.8, 0.0)

    while time.monotonic() < deadline - 0.025:
        if archive and rng.random() < 0.18:
            base = archive[rng.randrange(min(len(archive), 12))][1]
        else:
            base = best
        if len(base) <= 1:
            break

        q = min(rng.choice((1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30)), len(base) - 1)
        mode = rng.randrange(4)
        if mode == 0:
            gone = set(rng.sample(base, q))
        else:
            cover_count = [0] * n
            for i in base:
                for x in items[i]:
                    cover_count[x] += 1
            private = {i: sum(cover_count[x] == 1 for x in items[i]) for i in base}
            if mode == 1:
                rank = sorted(base, key=lambda i: costs[i], reverse=True)
            elif mode == 2:
                rank = sorted(
                    base,
                    key=lambda i: costs[i] / (1.0 + private[i]),
                    reverse=True,
                )
            else:
                rank = sorted(base, key=lambda i: private[i])
            gone = set(rank[:q])

        kept = [i for i in base if i not in gone]
        candidate = construct(
            kept, rng.uniform(1.0, 1.48), rng.uniform(0.2, 1.55),
            rng.uniform(0.015, 0.19),
        )
        value = total_cost(candidate)
        if value < best_cost:
            best, best_cost = candidate, value

        if value <= best_cost + max(80, best_cost * 0.025):
            key = frozenset(candidate)
            if key not in archive_keys:
                archive_keys.add(key)
                archive.append((value, candidate, key))
                archive.sort(key=lambda z: z[0])
                if len(archive) > 12:
                    archive.pop()
                    archive_keys = {entry[2] for entry in archive}

    return best
