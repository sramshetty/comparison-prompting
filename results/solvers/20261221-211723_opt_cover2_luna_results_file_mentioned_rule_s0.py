import math
import random
import time


def solve(instance, time_limit):
    n_univ = instance['universe']
    sets = instance['sets']
    n = len(sets)
    costs = [s['cost'] for s in sets]
    items = [s['items'] for s in sets]
    masks = []
    for its in items:
        m = 0
        for x in its: m |= 1 << x
        masks.append(m)
    full = (1 << n_univ) - 1
    start = time.perf_counter()
    deadline = start + max(0.05, time_limit - 0.14)
    rng = random.Random(193847)

    def make_greedy(noise=0.0):
        uncovered = full
        chosen = []
        active = [True] * n
        while uncovered:
            winner, winner_score = -1, -1.0
            for i, m in enumerate(masks):
                if active[i]:
                    gain = (m & uncovered).bit_count()
                    if gain:
                        score = gain / costs[i]
                        if noise: score *= rng.uniform(1.0-noise, 1.0+noise)
                        if score > winner_score: winner, winner_score = i, score
            if winner < 0: break
            chosen.append(winner)
            active[winner] = False
            uncovered &= ~masks[winner]
        return chosen

    def normalize(chosen):
        chosen = list(dict.fromkeys(chosen))
        chosen.sort(key=lambda i: costs[i], reverse=True)
        cnt = [0] * n_univ
        for i in chosen:
            for x in items[i]: cnt[x] += 1
        keep = []
        for i in chosen:
            if all(cnt[x] >= 2 for x in items[i]):
                for x in items[i]: cnt[x] -= 1
            else: keep.append(i)
        return keep

    def value(sel): return sum(costs[i] for i in sel)

    def improve_one(sel, rounds=2):
        sel = normalize(sel)
        selected = set(sel)
        cnt = [0] * n_univ
        for i in sel:
            for x in items[i]: cnt[x] += 1
        for _ in range(rounds):
            changed = False
            for target in sorted(sel, key=lambda i: costs[i], reverse=True):
                if target not in selected: continue
                missing = 0
                for x in items[target]:
                    if cnt[x] == 1: missing |= 1 << x
                if not missing:
                    selected.remove(target); sel.remove(target)
                    for x in items[target]: cnt[x] -= 1
                    changed = True
                    continue
                rem, repl, blocked = missing, [], selected
                while rem:
                    win, win_score = -1, -1.0
                    for j, m in enumerate(masks):
                        if j == target or j in blocked: continue
                        gain = (m & rem).bit_count()
                        if gain:
                            sc = gain / costs[j]
                            if sc > win_score: win, win_score = j, sc
                    if win < 0: break
                    repl.append(win); blocked.add(win); rem &= ~masks[win]
                for j in repl: blocked.remove(j)
                if not rem and sum(costs[j] for j in repl) < costs[target]:
                    selected.remove(target); sel.remove(target)
                    for x in items[target]: cnt[x] -= 1
                    for j in repl:
                        selected.add(j); sel.append(j)
                        for x in items[j]: cnt[x] += 1
                    changed = True
            if not changed: break
            sel = normalize(sel); selected = set(sel)
            cnt = [0] * n_univ
            for i in sel:
                for x in items[i]: cnt[x] += 1
        return sel

    def add_prune(sel, max_steps=30):
        sel = normalize(sel)
        selected = set(sel)
        cnt = [0] * n_univ
        for i in sel:
            for x in items[i]: cnt[x] += 1
        order = sorted(sel, key=lambda i: costs[i], reverse=True)
        for _ in range(max_steps):
            best_j, best_removed, best_gain = -1, None, 0
            for j in range(n):
                if j in selected: continue
                trial_cnt = cnt.copy()
                for x in items[j]: trial_cnt[x] += 1
                rem, removed_cost = [], 0
                for i in order:
                    if all(trial_cnt[x] >= 2 for x in items[i]):
                        rem.append(i); removed_cost += costs[i]
                        for x in items[i]: trial_cnt[x] -= 1
                gain = removed_cost - costs[j]
                if gain > best_gain: best_j, best_removed, best_gain = j, rem, gain
            if best_j < 0: break
            remset = set(best_removed)
            for i in best_removed:
                selected.remove(i)
                for x in items[i]: cnt[x] -= 1
            selected.add(best_j)
            for x in items[best_j]: cnt[x] += 1
            sel = [i for i in sel if i not in remset]
            sel.append(best_j)
            order = sorted(selected, key=lambda i: costs[i], reverse=True)
        return sel

    def exchange_walk(sel, steps=2, temp=12.0):
        sel = normalize(sel)
        selected = set(sel)
        cnt = [0] * n_univ
        for i in sel:
            for x in items[i]: cnt[x] += 1
        order = sorted(sel, key=lambda i: costs[i], reverse=True)
        for _ in range(steps):
            best, best_delta = None, 10**9
            for j in range(n):
                if j in selected: continue
                trial_cnt = cnt.copy()
                for x in items[j]: trial_cnt[x] += 1
                rem, removed_cost = [], 0
                for i in order:
                    if all(trial_cnt[x] >= 2 for x in items[i]):
                        rem.append(i); removed_cost += costs[i]
                        for x in items[i]: trial_cnt[x] -= 1
                if rem:
                    delta = costs[j] - removed_cost
                    if delta < best_delta: best_delta, best = delta, (j, rem)
            if best is None or (best_delta > 0 and (best_delta > temp*2.5 or rng.random() > math.exp(-best_delta/temp))): break
            j, rem = best
            remset = set(rem)
            sel = [i for i in sel if i not in remset]
            sel.append(j)
            selected.difference_update(remset); selected.add(j)
            for i in rem:
                for x in items[i]: cnt[x] -= 1
            for x in items[j]: cnt[x] += 1
            order = sorted(selected, key=lambda i: costs[i], reverse=True)
        return sel

    def rebuild_state(sel):
        flag = [False] * n
        cc = [0] * n_univ
        for i in sel:
            flag[i] = True
            for x in items[i]: cc[x] += 1
        return flag, cc

    best, best_cost = None, float('inf')
    run_no = 0
    construct_until = start + max(0.55, (deadline-start)*0.38)
    while best is None or (time.perf_counter() < construct_until and run_no < 12):
        noise = 0.0 if run_no == 0 else 0.04 + 0.32*rng.random()
        cand = improve_one(make_greedy(noise), 2)
        cand = add_prune(cand)
        c = value(cand)
        if c < best_cost: best, best_cost = cand, c
        run_no += 1

    current = list(best)
    current_cost = best_cost
    chosen_flag, counts = rebuild_state(current)
    move_no = 0
    while time.perf_counter() < deadline:
        move_no += 1
        r = rng.random()
        if r < .5: k = 1
        elif r < .76: k = 2
        elif r < .91: k = 3
        elif r < .97: k = 5
        else: k = 8
        if len(current) <= 1: break
        removed = rng.sample(current, min(k, len(current)))
        remset = set(removed)
        survivors = [i for i in current if i not in remset]
        blocked = [False] * n
        for i in survivors: blocked[i] = True
        trial_cnt = counts.copy()
        for i in removed:
            for x in items[i]: trial_cnt[x] -= 1
        rem = 0
        for x, c in enumerate(trial_cnt):
            if c == 0: rem |= 1 << x
        added = []
        while rem:
            win, win_score = -1, -1.0
            for j, m in enumerate(masks):
                if blocked[j]: continue
                gain = (m & rem).bit_count()
                if gain:
                    score = gain/costs[j] * rng.uniform(.91, 1.09)
                    if score > win_score: win, win_score = j, score
            if win < 0: break
            added.append(win); blocked[win] = True
            rem &= ~masks[win]
        if rem: continue
        trial = survivors + added
        trial_cost = current_cost - sum(costs[i] for i in removed) + sum(costs[i] for i in added)
        if trial_cost <= current_cost or move_no % 15 == 0:
            trial = normalize(trial)
            trial_cost = value(trial)
        if trial_cost < best_cost: best, best_cost = list(trial), trial_cost
        elapsed = time.perf_counter() - start
        frac = min(1., elapsed/max(.01, deadline-start))
        phase = (move_no % 650)/650.
        temp = (17*(1-frac)+4)*(1-phase)+2
        delta = trial_cost-current_cost
        if delta <= 0 or rng.random() < math.exp(-delta/temp):
            current = trial; current_cost = trial_cost
            chosen_flag, counts = rebuild_state(current)
            if move_no % 25 == 0:
                current = add_prune(current, 4)
                current_cost = value(current)
                current = exchange_walk(current, 2, max(4., temp*.7))
                current_cost = value(current)
                chosen_flag, counts = rebuild_state(current)
                if current_cost < best_cost: best, best_cost = list(current), current_cost

    return best
