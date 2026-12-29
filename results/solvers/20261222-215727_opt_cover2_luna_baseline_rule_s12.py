import math
import random
import time


def solve(instance, time_limit):
    """Heuristic weighted set cover using randomized greedy and ruin/recreate."""
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    costs = [s["cost"] for s in sets]
    item_lists = [s["items"] for s in sets]

    masks = []
    for items in item_lists:
        mask = 0
        for x in items:
            mask |= 1 << x
        masks.append(mask)
    full = (1 << universe) - 1

    # A stable, instance-dependent seed makes the solver reproducible without
    # causing all similarly-sized inputs to follow the same search trajectory.
    seed = (universe * 1000003 + n * 9176 + sum(costs) * 37) & 0xffffffff
    rng = random.Random(seed)
    started = time.monotonic()
    # Leave a little headroom for interpreter/runner overhead.
    budget = max(0.05, float(time_limit) - 0.18)
    deadline = started + budget

    def prune(chosen):
        # Delete redundant sets, preferring to retain cheap ones when several
        # are simultaneously redundant.
        chosen = list(set(chosen))
        counts = [0] * universe
        for i in chosen:
            for x in item_lists[i]:
                counts[x] += 1
        chosen.sort(key=lambda i: costs[i], reverse=True)
        out = []
        for i in chosen:
            if all(counts[x] > 1 for x in item_lists[i]):
                for x in item_lists[i]:
                    counts[x] -= 1
            else:
                out.append(i)
        return out

    def greedy(uncovered, p, noise):
        # Fixed per-set perturbations diversify the sequence while avoiding
        # noisy, erratic choices late in the construction.
        if noise:
            multipliers = [math.exp(rng.gauss(0.0, noise)) for _ in range(n)]
        else:
            multipliers = None
        result = []
        while uncovered:
            best_i = -1
            best_value = float("inf")
            for i, mask in enumerate(masks):
                gain = (mask & uncovered).bit_count()
                if gain:
                    value = costs[i] * (multipliers[i] if multipliers else 1.0) / (gain ** p)
                    if value < best_value:
                        best_value = value
                        best_i = i
            if best_i < 0:
                break
            result.append(best_i)
            uncovered &= ~masks[best_i]
        return result

    best = None
    best_cost = float("inf")
    # Several distinct greedy starts give the large-neighborhood search a
    # strong incumbent.
    start_params = [
        (1.0, 0.0), (1.1, 0.06), (1.2, 0.0), (1.3, 0.08),
        (1.4, 0.0), (1.15, 0.16), (1.35, 0.12), (1.05, 0.22),
        (1.5, 0.08), (0.95, 0.12), (1.25, 0.2), (1.45, 0.16),
    ]
    for p, noise in start_params:
        if time.monotonic() >= deadline - 0.25:
            break
        candidate = prune(greedy(full, p, noise))
        value = sum(costs[i] for i in candidate)
        if value < best_cost:
            best, best_cost = candidate, value

    if best is None:
        best = prune(greedy(full, 1.15, 0.0))
        best_cost = sum(costs[i] for i in best)

    current = best[:]
    current_cost = best_cost
    iteration = 0
    q_values = (0.025, 0.04, 0.06, 0.09, 0.13, 0.19, 0.27, 0.38, 0.52)
    q_weights = (1, 2, 3, 4, 4, 3, 2, 1, 1)

    while time.monotonic() < deadline:
        iteration += 1
        # Most neighborhoods are centered on the best known solution.  A
        # smaller fraction use an annealed current solution to explore farther.
        if iteration % 5 == 0 and current_cost < best_cost + 180:
            source = current
        else:
            source = best
        chosen = source[:]
        if not chosen:
            break
        fraction = rng.choices(q_values, weights=q_weights, k=1)[0]
        k = max(1, min(len(chosen), int(round(len(chosen) * fraction))))

        mode = rng.randrange(4)
        if mode == 0:
            weights = [1.0] * len(chosen)
        else:
            cover_counts = [0] * universe
            for i in chosen:
                for x in item_lists[i]:
                    cover_counts[x] += 1
            unique = [sum(1 for x in item_lists[i] if cover_counts[x] == 1) for i in chosen]
            if mode == 1:
                weights = [float(costs[i]) for i in chosen]
            elif mode == 2:
                weights = [costs[i] / (u + 1.0) for i, u in zip(chosen, unique)]
            else:
                weights = [(costs[i] / (u + 1.0)) ** 2 for i, u in zip(chosen, unique)]

        # Weighted sampling without replacement (exponential races).
        keys = []
        for pos, w in enumerate(weights):
            u = max(1e-15, rng.random())
            keys.append((-math.log(u) / max(1e-12, w), pos))
        keys.sort()
        removed_positions = {pos for _, pos in keys[:k]}
        remain = [i for pos, i in enumerate(chosen) if pos not in removed_positions]

        covered = 0
        for i in remain:
            covered |= masks[i]
        uncovered = full & ~covered
        p = rng.choice((0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4))
        noise = rng.choice((0.0, 0.04, 0.08, 0.14))
        candidate = prune(remain + greedy(uncovered, p, noise))
        value = sum(costs[i] for i in candidate)

        if value < best_cost:
            best, best_cost = candidate, value
            current, current_cost = candidate[:], value
        else:
            # Occasional annealing allows a sequence of repairs to leave a
            # local basin; the best valid cover is always retained separately.
            elapsed = time.monotonic() - started
            temp = max(3.0, 55.0 * (1.0 - elapsed / budget))
            if value < current_cost or rng.random() < math.exp(min(0.0, (current_cost - value) / temp)):
                current, current_cost = candidate, value
            if iteration % 17 == 0 and rng.random() < 0.35:
                current, current_cost = best[:], best_cost

    return best
