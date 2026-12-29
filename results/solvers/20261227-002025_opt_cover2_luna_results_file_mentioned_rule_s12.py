"""Heuristic weighted set cover solver.

The construction phase uses randomized, rarity-weighted greedy covers.  A
large-neighborhood search then repeatedly removes part of a cover and greedily
repairs the newly exposed elements.
"""

import heapq
import math
import random
import time


def _prepare(instance):
    sets = instance["sets"]
    universe = instance["universe"]
    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    occurrences = [[] for _ in range(universe)]
    for j, members in enumerate(items):
        for e in members:
            occurrences[e].append(j)

    degrees = [len(v) for v in occurrences]
    avg_degree = (sum(degrees) / universe) if universe else 1.0
    # Rarer elements receive a little extra importance during construction.
    weight_options = []
    for beta in (0.5, 0.75):
        weight_options.append([
            (avg_degree / max(d, 1)) ** beta for d in degrees
        ])
    return items, costs, occurrences, weight_options


def _greedy(items, costs, occurrences, weights, alpha, noise, rng,
            allowed=None, required=None):
    """Greedily cover required elements, with lazy ratio updates in a heap."""
    n = len(items)
    universe = len(occurrences)
    if required is None:
        active = [True] * universe
    else:
        active = required[:]

    gains = [0.0] * n
    for j, members in enumerate(items):
        if allowed is not None and not allowed[j]:
            continue
        gains[j] = sum(weights[e] for e in members if active[e])

    # A fixed perturbation gives diverse but consistent scores. Gains only
    # decrease, so old heap keys are lower bounds and can be refreshed lazily.
    factors = [1.0 + noise * (2.0 * rng.random() - 1.0) for _ in range(n)]
    heap = []
    for j, gain in enumerate(gains):
        if gain > 1e-10:
            heap.append((costs[j] / (gain ** alpha) * factors[j], j))
    heapq.heapify(heap)

    chosen = set()
    left = sum(active)
    while left:
        while heap:
            old_score, j = heapq.heappop(heap)
            gain = gains[j]
            if gain <= 1e-10:
                continue
            score = costs[j] / (gain ** alpha) * factors[j]
            if score > old_score * (1.0 + 1e-12):
                heapq.heappush(heap, (score, j))
                continue
            break
        else:
            return None

        chosen.add(j)
        for e in items[j]:
            if active[e]:
                active[e] = False
                left -= 1
                for other in occurrences[e]:
                    gains[other] -= weights[e]
    return chosen


def _remove_redundant(chosen, items, costs, universe):
    chosen = set(chosen)
    counts = [0] * universe
    for j in chosen:
        for e in items[j]:
            counts[e] += 1

    # Expensive sets are the best ones to discard when several are redundant.
    for j in sorted(chosen, key=lambda i: costs[i], reverse=True):
        if j in chosen and all(counts[e] > 1 for e in items[j]):
            chosen.remove(j)
            for e in items[j]:
                counts[e] -= 1
    return chosen


def solve(instance, time_limit):
    items, costs, occurrences, weight_options = _prepare(instance)
    universe = instance["universe"]
    n = len(items)
    if not n:
        return []

    # Keep a margin for returning the answer before the external timeout.
    budget = max(0.1, min(3.9, float(time_limit) - 0.1))
    deadline = time.monotonic() + budget
    rng = random.Random(0)

    best = None
    best_cost = float("inf")
    # A small diverse population provides good starting points without
    # spending most of the budget on independent constructions.
    for _ in range(20):
        weights = rng.choice(weight_options)
        alpha = rng.uniform(1.05, 1.25)
        candidate = _greedy(items, costs, occurrences, weights, alpha,
                            0.02, rng)
        if candidate is None:
            continue
        candidate = _remove_redundant(candidate, items, costs, universe)
        value = sum(costs[j] for j in candidate)
        if value < best_cost:
            best, best_cost = candidate, value

    if best is None:
        # This should only be reached for an infeasible input.
        return list(range(n))

    current = set(best)
    current_cost = best_cost
    iteration = 0
    while time.monotonic() < deadline:
        iteration += 1
        old = list(current)
        if len(old) <= 1:
            break
        low = max(2, len(old) // 15)
        high = max(3, len(old) // 2)
        count = min(rng.randint(low, high), len(old) - 1)
        removed = set(rng.sample(old, count))
        kept = current - removed

        required = [True] * universe
        for j in kept:
            for e in items[j]:
                required[e] = False
        allowed = [j not in kept for j in range(n)]
        weights = rng.choice(weight_options)
        repair = _greedy(items, costs, occurrences, weights,
                         rng.uniform(1.05, 1.25), rng.uniform(0.005, 0.05),
                         rng, allowed, required)
        if repair is None:
            continue

        candidate = _remove_redundant(kept | repair, items, costs, universe)
        value = sum(costs[j] for j in candidate)
        if value < best_cost:
            best, best_cost = set(candidate), value

        # Simulated annealing permits occasional uphill moves to explore other
        # combinations, with periodic returns to the best cover found so far.
        temperature = 5.0 + 40.0 * (1.0 - (iteration % 200) / 200.0)
        if value <= current_cost or rng.random() < math.exp(
                (current_cost - value) / temperature):
            current, current_cost = candidate, value
        if iteration % 200 == 0 and current_cost > best_cost + 100:
            current, current_cost = set(best), best_cost

    return list(best)
