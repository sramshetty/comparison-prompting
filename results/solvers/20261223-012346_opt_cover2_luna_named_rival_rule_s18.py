import math
import random
import time


def solve(instance, time_limit):
    sets = instance["sets"]
    n = instance["universe"]
    m = len(sets)
    if n == 0:
        return []

    items = [s["items"] for s in sets]
    costs = [s["cost"] for s in sets]
    masks = []
    for row in items:
        mask = 0
        for i in row:
            mask |= 1 << i
        masks.append(mask)
    full = (1 << n) - 1
    max_size = max((len(row) for row in items), default=1)
    gain_power = [0.0] + [float(k) ** 1.12 for k in range(1, max_size + 1)]

    try:
        limit = max(0.1, float(time_limit))
    except Exception:
        limit = 4.0
    start_time = time.monotonic()
    deadline = start_time + min(3.65, max(0.1, limit - 0.25))
    restart_deadline = start_time + (deadline - start_time) * 0.68

    seed = 872341 + n * 97 + m * 13 + sum(costs)
    rng = random.Random(seed)

    def cover_counts(chosen):
        counts = [0] * n
        for j in chosen:
            for i in items[j]:
                counts[i] += 1
        return counts

    def remove_redundant(chosen, counts):
        chosen = set(chosen)
        for j in sorted(chosen, key=lambda x: costs[x], reverse=True):
            if all(counts[i] > 1 for i in items[j]):
                chosen.remove(j)
                for i in items[j]:
                    counts[i] -= 1
        return chosen, counts

    def greedy_start(beta):
        uncovered = full
        chosen = []
        while uncovered:
            best_score = -1.0
            best_j = -1
            for j in range(m):
                gain = (masks[j] & uncovered).bit_count()
                if gain:
                    score = gain_power[gain] / costs[j]
                    score *= rng.uniform(0.975, 1.025)
                    if beta != 1.12:
                        score *= gain ** (beta - 1.12)
                    if score > best_score:
                        best_score = score
                        best_j = j
            if best_j < 0:
                return None
            chosen.append(best_j)
            uncovered &= ~masks[best_j]
        return chosen

    def add_exchange_descent(chosen):
        chosen, counts = remove_redundant(chosen, cover_counts(chosen))
        for _ in range(100):
            if time.monotonic() > deadline:
                break
            unique = {}
            unique_union = 0
            for j in chosen:
                um = 0
                for i in items[j]:
                    if counts[i] == 1:
                        um |= 1 << i
                unique[j] = um
                unique_union |= um

            order = sorted(chosen, key=lambda j: costs[j], reverse=True)
            best_delta = 0
            best_add = -1
            best_remove = None
            for q in range(m):
                if q in chosen:
                    continue
                qm = masks[q]
                eligible = [j for j in order if (unique[j] & ~qm) == 0]
                if not eligible:
                    continue

                critical = unique_union & ~qm
                decrements = {}
                delta = costs[q]
                removed = []
                for j in eligible:
                    if masks[j] & critical:
                        continue
                    delta -= costs[j]
                    removed.append(j)
                    for i in items[j]:
                        if (qm >> i) & 1:
                            continue
                        old_count = counts[i] - decrements.get(i, 0)
                        if old_count == 2:
                            critical |= 1 << i
                        decrements[i] = decrements.get(i, 0) + 1
                if delta < best_delta:
                    best_delta = delta
                    best_add = q
                    best_remove = removed

            if best_add < 0:
                break
            chosen.difference_update(best_remove)
            chosen.add(best_add)
            for j in best_remove:
                for i in items[j]:
                    counts[i] -= 1
            for i in items[best_add]:
                counts[i] += 1
            chosen, counts = remove_redundant(chosen, counts)
        return chosen

    def solution_cost(chosen):
        return sum(costs[j] for j in chosen)

    best_solution = None
    best_cost = float("inf")
    start_no = 0
    betas = (1.08, 1.14, 1.20, 1.11, 1.17, 1.05, 1.23, 1.12)

    while time.monotonic() < restart_deadline or best_solution is None:
        beta = betas[start_no % len(betas)] + rng.uniform(-0.025, 0.025)
        initial = greedy_start(beta)
        start_no += 1
        if initial is None:
            return []
        candidate = add_exchange_descent(initial)
        candidate_cost = solution_cost(candidate)
        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_solution = candidate
        if time.monotonic() >= restart_deadline:
            break

    current_solution = set(best_solution)
    current_cost = best_cost
    while time.monotonic() < deadline:
        counts = cover_counts(current_solution)
        chosen_list = list(current_solution)
        if len(chosen_list) < 2:
            break
        k = rng.choice((2, 3, 4, 5, 6, 8, 10, 12, 15, 18))
        if rng.random() < 0.7:
            ranked = []
            for j in chosen_list:
                unique_count = sum(counts[i] == 1 for i in items[j])
                ranked.append((unique_count / (costs[j] + 1), j))
            ranked.sort()
            pool = [j for _, j in ranked[:min(len(ranked), 4 * k)]]
            removed = set(rng.sample(pool, min(k, len(pool))))
        else:
            removed = set(rng.sample(chosen_list, min(k, len(chosen_list))))

        residual = counts.copy()
        for j in removed:
            for i in items[j]:
                residual[i] -= 1
        missing = 0
        for i, count in enumerate(residual):
            if count == 0:
                missing |= 1 << i

        retained = current_solution - removed
        additions = []
        while missing:
            best_j = -1
            best_score = -1.0
            for j in range(m):
                if j in retained:
                    continue
                gain = (masks[j] & missing).bit_count()
                if gain:
                    score = gain_power[gain] / costs[j]
                    score *= rng.uniform(0.975, 1.025)
                    if score > best_score:
                        best_score = score
                        best_j = j
            if best_j < 0:
                break
            additions.append(best_j)
            missing &= ~masks[best_j]

        if missing:
            continue
        candidate = add_exchange_descent(retained | set(additions))
        candidate_cost = solution_cost(candidate)
        if candidate_cost < best_cost:
            best_solution = candidate
            best_cost = candidate_cost

        progress = (time.monotonic() - restart_deadline) / max(0.001, deadline - restart_deadline)
        temperature = 45.0 * (1.0 - progress) + 8.0
        if candidate_cost <= current_cost or rng.random() < math.exp((current_cost - candidate_cost) / temperature):
            current_solution = candidate
            current_cost = candidate_cost

    return sorted(best_solution) if best_solution is not None else []
