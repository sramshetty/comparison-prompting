import math
import random
import time


def solve(instance, time_limit):
    """Randomized greedy construction with ruin-and-recreate improvement."""
    started = time.perf_counter()
    try:
        budget = min(3.8, max(0.05, float(time_limit) - 0.25))
    except Exception:
        budget = 3.65
    deadline = started + budget

    universe = instance["universe"]
    sets = instance["sets"]
    m = len(sets)
    costs = [s["cost"] for s in sets]
    full = (1 << universe) - 1

    # Bit masks make repeated marginal-coverage calculations inexpensive.
    items = []
    masks = []
    for s in sets:
        its = tuple(set(s["items"]))
        items.append(its)
        mask = 0
        for e in its:
            if 0 <= e < universe:
                mask |= 1 << e
        masks.append(mask)

    def clean(chosen):
        """Delete redundant sets, trying the expensive ones first."""
        counts = [0] * universe
        for i in chosen:
            for e in items[i]:
                counts[e] += 1
        for i in sorted(chosen, key=lambda j: costs[j], reverse=True):
            if all(counts[e] > 1 for e in items[i]):
                for e in items[i]:
                    counts[e] -= 1
                chosen.remove(i)
        return chosen

    def complete(chosen, rng, offset=8.0, noise=0.08):
        """Greedily complete a partial cover, then remove redundancies."""
        uncovered = full
        available = [True] * m
        for i in chosen:
            uncovered &= ~masks[i]
            available[i] = False

        while uncovered:
            best_i = -1
            best_score = float("inf")
            for i, mask in enumerate(masks):
                if not available[i]:
                    continue
                gain = (mask & uncovered).bit_count()
                if gain:
                    score = (costs[i] + offset) / gain
                    if noise:
                        score *= rng.uniform(1.0 - noise, 1.0 + noise)
                    if score < best_score:
                        best_score = score
                        best_i = i
            if best_i < 0:
                return None
            chosen.append(best_i)
            available[best_i] = False
            uncovered &= ~masks[best_i]
        return clean(chosen)

    # Use a reproducible but instance-dependent search stream.
    seed_value = (universe * 1000003 + m * 9176 + sum(costs) * 37) & 0xffffffff
    rng_build = random.Random(seed_value)

    starts = []
    offsets = (4.0, 8.0, 12.0, 6.0, 10.0, 14.0)
    for trial in range(12):
        if starts and time.perf_counter() >= deadline - 0.04:
            break
        offset = offsets[trial % len(offsets)]
        noise = (0.08, 0.10, 0.12)[trial % 3]
        candidate = complete([], rng_build, offset, noise)
        if candidate is not None:
            starts.append((sum(costs[i] for i in candidate), candidate))

    if not starts:
        # The usual inputs are feasible; retain a safe fallback regardless.
        return list(range(m))

    starts.sort(key=lambda p: p[0])
    best_cost, best_chosen = starts[0][0], starts[0][1][:]
    search_deadline = deadline - min(0.18, budget * 0.08)

    # Two independent ruin-and-recreate walks reduce dependence on a single
    # greedy construction while still allowing a few hundred repair attempts.
    for chain in range(2):
        if time.perf_counter() >= search_deadline:
            break
        start_idx = min(chain * 3, len(starts) - 1)
        current = starts[start_idx][1][:]
        current_cost = sum(costs[i] for i in current)
        rng = random.Random(seed_value + 7919 * (chain + 1))

        now = time.perf_counter()
        remaining = search_deadline - now
        chain_end = now + remaining / (2 - chain)
        phase_start = now
        phase_length = max(0.001, chain_end - phase_start)

        while time.perf_counter() < chain_end:
            # Destroy a random subset, biased toward sets with a poor cost per
            # currently-private element, and greedily repair the resulting gap.
            k = max(1, int(len(current) * rng.uniform(0.04, 0.22)))
            coverage_count = [0] * universe
            for i in current:
                for e in items[i]:
                    coverage_count[e] += 1
            pool = list(current)
            weights = [
                (costs[i] / max(1, sum(coverage_count[e] == 1 for e in items[i]))) ** 2
                for i in pool
            ]
            removed = set()
            for _ in range(min(k, len(pool))):
                total_weight = sum(weights)
                if total_weight <= 0:
                    q = rng.randrange(len(pool))
                else:
                    target = rng.random() * total_weight
                    running = 0.0
                    q = len(pool) - 1
                    for q0, weight in enumerate(weights):
                        running += weight
                        if running >= target:
                            q = q0
                            break
                removed.add(pool.pop(q))
                weights.pop(q)

            partial = [i for i in current if i not in removed]
            candidate = complete(
                partial, rng, rng.choice((4.0, 8.0, 12.0)),
                rng.choice((0.02, 0.08, 0.15)))
            if candidate is None:
                continue

            candidate_cost = sum(costs[i] for i in candidate)
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_chosen = candidate[:]

            progress = (time.perf_counter() - phase_start) / phase_length
            temperature = max(2.0, 0.03 * best_cost * (1.0 - progress))
            if (candidate_cost < current_cost or
                    rng.random() < math.exp(min(0.0, (current_cost - candidate_cost) / temperature))):
                current = candidate
                current_cost = candidate_cost

    # A final one-for-many exchange pass: add one unused set, then discard any
    # selected sets made redundant by that addition.
    exchange_end = deadline
    for _ in range(3):
        if time.perf_counter() >= exchange_end:
            break
        selected = set(best_chosen)
        counts = [0] * universe
        for i in best_chosen:
            for e in items[i]:
                counts[e] += 1
        ordered_selected = sorted(best_chosen, key=lambda j: costs[j], reverse=True)
        candidates = [j for j in range(m) if j not in selected]
        candidates.sort(key=lambda j: costs[j] / max(1, len(items[j])))
        improved = False
        for j in candidates:
            if time.perf_counter() >= exchange_end:
                break
            trial_counts = counts[:]
            for e in items[j]:
                trial_counts[e] += 1
            to_remove = []
            saved = 0
            for i in ordered_selected:
                if all(trial_counts[e] > 1 for e in items[i]):
                    to_remove.append(i)
                    saved += costs[i]
                    for e in items[i]:
                        trial_counts[e] -= 1
            if saved > costs[j]:
                removed_set = set(to_remove)
                best_chosen = [i for i in best_chosen if i not in removed_set]
                best_chosen.append(j)
                best_chosen = clean(best_chosen)
                best_cost = sum(costs[i] for i in best_chosen)
                improved = True
                break
        if not improved:
            break

    # Be defensive about malformed/infeasible inputs and keep the returned
    # answer valid whenever the union of all sets covers the universe.
    covered = 0
    for i in best_chosen:
        covered |= masks[i]
    if covered != full:
        return list(range(m))
    return best_chosen
