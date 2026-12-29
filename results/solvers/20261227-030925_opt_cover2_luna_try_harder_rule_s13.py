import math
import random
import time


def solve(instance, time_limit):
    """Randomized greedy set cover with destroy-and-repair improvement."""
    universe = instance["universe"]
    sets = instance["sets"]
    n = len(sets)
    if universe <= 0:
        return []

    masks = []
    costs = []
    for s in sets:
        m = 0
        for x in s["items"]:
            if 0 <= x < universe:
                m |= 1 << x
        masks.append(m)
        costs.append(s["cost"])
    full = (1 << universe) - 1

    # Fixed, instance-dependent randomness makes runs reproducible while still
    # producing varied solutions for different instances.
    rng = random.Random((universe * 1000003 + n * 9176 + sum(costs)) & 0xffffffff)

    def greedy_repair(base, alpha):
        selected = set(base)
        covered = 0
        for i in selected:
            covered |= masks[i]
        while covered != full:
            missing = full & ~covered
            best_ratio = 0.0
            options = []
            for i, m in enumerate(masks):
                if i in selected:
                    continue
                gain = (m & missing).bit_count()
                if gain:
                    ratio = gain / costs[i]
                    if ratio > best_ratio:
                        best_ratio = ratio
                    options.append((ratio, i))
            if not options:
                return None
            if alpha >= 0.999999:
                chosen = max(options)[1]
            else:
                threshold = best_ratio * alpha
                candidates = [i for ratio, i in options if ratio >= threshold]
                chosen = rng.choice(candidates)
            selected.add(chosen)
            covered |= masks[chosen]

        # Remove redundant sets, favoring removal of expensive ones.
        counts = [0] * universe
        for i in selected:
            z = masks[i]
            while z:
                bit = z & -z
                counts[bit.bit_length() - 1] += 1
                z -= bit
        for i in sorted(selected, key=lambda j: costs[j], reverse=True):
            z = masks[i]
            redundant = True
            while z:
                bit = z & -z
                if counts[bit.bit_length() - 1] <= 1:
                    redundant = False
                    break
                z -= bit
            if redundant:
                selected.remove(i)
                z = masks[i]
                while z:
                    bit = z & -z
                    counts[bit.bit_length() - 1] -= 1
                    z -= bit
        return list(selected)

    current = greedy_repair([], 0.90)
    current_cost = sum(costs[i] for i in current)
    best = current[:]
    best_cost = current_cost

    # Destroy a fraction of the incumbent and greedily cover the resulting
    # holes. Simulated-annealing acceptance allows escape from greedy minima.
    budget = max(0.0, min(float(time_limit) - 0.35, 3.60))
    started = time.monotonic()
    iteration = 0
    while time.monotonic() - started < budget:
        iteration += 1
        elapsed = time.monotonic() - started
        progress = elapsed / budget if budget else 1.0

        fraction = rng.choice((0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35))
        k = max(1, int(fraction * len(current)))
        if rng.random() < 0.55:
            removed = set(rng.sample(current, min(k, len(current))))
        else:
            # Prefer to shake sets with a poor ratio of uniquely covered items
            # to cost, while retaining randomness in the neighborhood.
            counts = [0] * universe
            for i in current:
                z = masks[i]
                while z:
                    bit = z & -z
                    counts[bit.bit_length() - 1] += 1
                    z -= bit
            weakness = []
            for i in current:
                z = masks[i]
                unique = 0
                while z:
                    bit = z & -z
                    if counts[bit.bit_length() - 1] == 1:
                        unique += 1
                    z -= bit
                weakness.append((costs[i] / (unique + 1.0), i))
            pool_size = min(len(current), 3 * k)
            pool = [i for _, i in sorted(weakness, reverse=True)[:pool_size]]
            removed = set(rng.sample(pool, min(k, len(pool))))

        base = [i for i in current if i not in removed]
        alpha = rng.choice((0.78, 0.86, 0.91, 0.96, 1.0))
        proposal = greedy_repair(base, alpha)
        if proposal is None:
            continue
        proposal_cost = sum(costs[i] for i in proposal)
        if proposal_cost < best_cost:
            best = proposal
            best_cost = proposal_cost

        # Slowly reduce the temperature; periodic restarts from the best
        # solution prevent the search from remaining in a poor basin.
        temperature = 28.0 * (1.0 - progress) + 3.0
        if proposal_cost <= current_cost or rng.random() < math.exp((current_cost - proposal_cost) / temperature):
            current = proposal
            current_cost = proposal_cost
        if iteration % 100 == 0 and rng.random() < 0.35:
            current = best[:]
            current_cost = best_cost

    return best
