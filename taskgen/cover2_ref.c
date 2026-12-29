/* Reference search for weighted set cover: local search with weighted elements.
 *
 *   cover2_ref SEED STEPS   stdin: universe n_sets, then "cost size items..." per set
 *                           stdout: ids of the chosen sets
 *
 * Each step drops a set or two, then adds sets until everything is covered or the cost reaches
 * the best so far. Elements left uncovered gain weight, so later choices favor them. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int n_items, n_sets;
static int *cost, *size, **items;  /* per set */
static int *n_owners, **owners;    /* per element: the sets that contain it */

static long *weight;               /* per element */
static int *covered;               /* per element: how many chosen sets contain it */
static int *open_, *open_pos, n_open;       /* uncovered elements, and each one's position */
static int *chosen, *chosen_pos, n_chosen;  /* chosen sets, and each one's position */
static int *in;                    /* per set: chosen? */
static int *can_add;               /* per set: did a neighbor change since it was dropped? */
static long *gain;                 /* per set: weight covered by adding it, or lost by dropping it */
static long *stamp;                /* per set: step it last changed */
static long total;

static uint64_t rng_state;

static uint32_t rnd(uint32_t n) {  /* xorshift64* */
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)(((rng_state * 2685821657736338717ULL) >> 32) % n);
}

static void *alloc(size_t n, size_t width) {
    void *p = calloc(n ? n : 1, width);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(2); }
    return p;
}

static int read_int(void) {
    int x;
    if (scanf("%d", &x) != 1) { fprintf(stderr, "bad input\n"); exit(2); }
    return x;
}

static void read_instance(void) {
    n_items = read_int(); n_sets = read_int();
    cost = alloc(n_sets, sizeof *cost); size = alloc(n_sets, sizeof *size); items = alloc(n_sets, sizeof *items);
    n_owners = alloc(n_items, sizeof *n_owners); owners = alloc(n_items, sizeof *owners);
    for (int i = 0; i < n_sets; i++) {
        cost[i] = read_int(); size[i] = read_int();
        items[i] = alloc(size[i], sizeof **items);
        for (int j = 0; j < size[i]; j++) { items[i][j] = read_int(); n_owners[items[i][j]]++; }
    }
    for (int x = 0; x < n_items; x++) { owners[x] = alloc(n_owners[x], sizeof **owners); n_owners[x] = 0; }
    for (int i = 0; i < n_sets; i++)
        for (int j = 0; j < size[i]; j++) { int x = items[i][j]; owners[x][n_owners[x]++] = i; }
}

static void init_search(void) {
    weight = alloc(n_items, sizeof *weight); covered = alloc(n_items, sizeof *covered);
    open_ = alloc(n_items, sizeof *open_); open_pos = alloc(n_items, sizeof *open_pos);
    chosen = alloc(n_sets, sizeof *chosen); chosen_pos = alloc(n_sets, sizeof *chosen_pos);
    in = alloc(n_sets, sizeof *in); can_add = alloc(n_sets, sizeof *can_add);
    gain = alloc(n_sets, sizeof *gain); stamp = alloc(n_sets, sizeof *stamp);
    for (int x = 0; x < n_items; x++) { weight[x] = 1; open_pos[x] = n_open; open_[n_open++] = x; }
    for (int i = 0; i < n_sets; i++) { gain[i] = size[i]; can_add[i] = 1; }
}

/* Add `delta` to the gain of every set holding x, except `skip`. */
static void shift_gains(int x, int skip, long delta) {
    for (int q = 0; q < n_owners[x]; q++) if (owners[x][q] != skip) gain[owners[x][q]] += delta;
}

/* The chosen set holding x, other than `skip`. */
static int coverer(int x, int skip) {
    for (int q = 0; q < n_owners[x]; q++) if (owners[x][q] != skip && in[owners[x][q]]) return owners[x][q];
    return -1;
}

static void free_neighbors(int x) {
    for (int q = 0; q < n_owners[x]; q++) can_add[owners[x][q]] = 1;
}

static void add(int i) {
    for (int j = 0; j < size[i]; j++) {
        int x = items[i][j];
        if (covered[x] == 0) {
            shift_gains(x, i, -weight[x]);
            int last = open_[--n_open];
            open_[open_pos[x]] = last; open_pos[last] = open_pos[x];
        } else if (covered[x] == 1) {
            gain[coverer(x, i)] -= weight[x];
        }
        covered[x]++;
        free_neighbors(x);
    }
    in[i] = 1;
    chosen_pos[i] = n_chosen; chosen[n_chosen++] = i;
    total += cost[i];
}

static void drop(int i) {
    for (int j = 0; j < size[i]; j++) {
        int x = items[i][j];
        covered[x]--;
        if (covered[x] == 0) {
            shift_gains(x, i, weight[x]);
            open_pos[x] = n_open; open_[n_open++] = x;
        } else if (covered[x] == 1) {
            gain[coverer(x, i)] += weight[x];
        }
        free_neighbors(x);
    }
    in[i] = can_add[i] = 0;
    int last = chosen[--n_chosen];
    chosen[chosen_pos[i]] = last; chosen_pos[last] = chosen_pos[i];
    total -= cost[i];
}

/* Sign of gain/cost of a minus that of b. */
static int compare(int a, int b) {
    double x = (double)gain[a] * cost[b], y = (double)gain[b] * cost[a];
    return (x > y) - (x < y);
}

/* Drop the chosen set with the least gain per cost; the longest unchanged wins ties. */
static void drop_worst(int skip, long step) {
    int worst = -1;
    for (int k = 0; k < n_chosen; k++) {
        int i = chosen[k];
        if (i == skip) continue;
        int c = worst < 0 ? -1 : compare(i, worst);
        if (c < 0 || (c == 0 && stamp[i] < stamp[worst])) worst = i;
    }
    if (worst >= 0) { drop(worst); stamp[worst] = step; }
}

/* The best set to add that covers x, or -1. */
static int best_for(int x) {
    int best = -1;
    for (int q = 0; q < n_owners[x]; q++) {
        int i = owners[x][q];
        if (!can_add[i]) continue;
        int c = best < 0 ? 1 : compare(i, best);
        if (c > 0 || (c == 0 && stamp[i] < stamp[best])) best = i;
    }
    return best;
}

static void greedy(void) {
    while (n_open) {
        int best = -1;
        for (int i = 0; i < n_sets; i++)
            if (!in[i] && gain[i] > 0 && (best < 0 || compare(i, best) > 0)) best = i;
        add(best);
    }
}

static void search(long steps) {
    int *best = alloc(n_sets, sizeof *best), n_best = 0, tabu = -1;
    long best_total = -1;
    greedy();
    for (long step = 1; step <= steps; step++) {
        while (!n_open) {
            for (int k = 0; k < n_chosen; k++) if (gain[chosen[k]] == 0) { drop(chosen[k]); k = -1; }
            if (best_total < 0 || total < best_total) {
                best_total = total; n_best = n_chosen;
                memcpy(best, chosen, n_chosen * sizeof *best);
            }
            drop_worst(-1, step);
        }
        drop_worst(tabu, step);
        while (n_open) {
            int i = best_for(open_[rnd(n_open)]);
            if (i < 0 || total + cost[i] >= best_total) break;
            add(i); stamp[i] = step; tabu = i;
            for (int k = 0; k < n_open; k++) { weight[open_[k]]++; shift_gains(open_[k], -1, 1); }
        }
    }
    for (int k = 0; k < n_best; k++) printf("%d ", best[k]);
    printf("\n");
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: cover2_ref SEED STEPS\n"); return 2; }
    rng_state = 88172645463325252ULL ^ (strtoull(argv[1], 0, 10) * 0x9E3779B97F4A7C15ULL);
    if (!rng_state) rng_state = 1;
    for (int i = 0; i < 20; i++) rnd(2);
    read_instance();
    init_search();
    search(atol(argv[2]));
    return 0;
}
