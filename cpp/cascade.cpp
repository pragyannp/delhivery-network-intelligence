// cascade.cpp   How far does a delay travel? CPM's forward pass on the trucks that really ran.
//
// Every truck leg is an activity with a time of leaving and a time of arriving. Two things tie them together:
//   the truck    its next leg can't start before it has arrived and been turned round (`handling` minutes)
//   the parcel   it changes trucks, and takes the first one on its road that leaves after it has been handled
//
// The slack between being ready and leaving is CPM's float. A delay D passes a truck as max(0, D - float).
// A parcel either makes its connection (nothing is lost) or misses it and waits for the next truck.
//
// Legs are sorted by corridor and then by time of leaving, so "the next truck" is the next row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {

struct Network {
    int64_t hubs, corridors, legs;
    const int32_t *first;      // corridors + 1: the rows of each corridor
    const double *leave, *arrive;
    const int32_t *next;       // the row of the same truck's next leg, or -1
    const double *stop;        // minutes the truck stands at the hub before that next leg
    const double *gap;         // corridors: average minutes between two trucks
    const int32_t *from;       // corridors: hub of origin
};

// A tree of usual ways from one hub: `order` lists the hubs from near to far, `by` the corridor that leads there.
struct Tree {
    const int32_t *order, *by;
    int64_t size;
};

struct Work {
    std::vector<double> late;            // per leg, minutes
    std::vector<int32_t> touched, plan;  // plan: the leg each hub's parcels are meant to arrive with
    std::vector<double> ready, ready_late, planned, delayed;
    std::vector<int32_t> actual;
};

void hold(const Network &n, const Tree &tree, int64_t hub, double start, double held, double window, double handling,
          double horizon, Work &w) {
    // 1. the trucks: everything that leaves the hub in the window is held, and drags its later legs along
    for (int32_t c = 0; c < n.corridors; ++c) {
        if (n.from[c] != hub) continue;
        const double *a = n.leave + n.first[c], *b = n.leave + n.first[c + 1];
        for (const double *p = std::lower_bound(a, b, start); p != b && *p < start + window; ++p) {
            int32_t leg = int32_t(p - n.leave);
            double delay = held;
            while (leg >= 0 && delay > 0) {
                if (w.late[leg] == 0) w.touched.push_back(leg);
                w.late[leg] = std::max(w.late[leg], delay);
                delay = std::max(0.0, delay - std::max(0.0, n.stop[leg] - handling));
                leg = n.next[leg];
            }
        }
    }
    // 2. the parcels: from hub to hub along their usual way, once as planned and once as it happens
    std::fill(w.plan.begin(), w.plan.end(), -1);
    std::fill(w.actual.begin(), w.actual.end(), -1);
    for (int64_t k = 0; k < tree.size; ++k) {
        const int32_t to = tree.order[k], c = tree.by[to];
        if (c < 0) continue;
        const int32_t at = n.from[c];
        double ready = start, ready_late = start;
        int32_t leg = -1;
        if (at != hub) {
            const int32_t came = w.plan[at];
            if (came < 0) continue;
            ready = w.planned[at] + handling;
            ready_late = w.delayed[at] + handling;
            const int32_t on = n.next[came];  // does the truck they came with go on to the next hub itself?
            if (on >= n.first[c] && on < n.first[c + 1] && w.actual[at] == came) {
                w.plan[to] = w.actual[to] = on;
                w.planned[to] = n.arrive[on];
                w.delayed[to] = n.arrive[on] + w.late[on];
                if (w.planned[to] > start + horizon) w.plan[to] = -1;
                continue;
            }
            if (on >= n.first[c] && on < n.first[c + 1]) leg = on;
        }
        if (leg < 0) leg = int32_t(std::lower_bound(n.leave + n.first[c], n.leave + n.first[c + 1], ready) - n.leave);
        if (leg == n.first[c + 1] || n.arrive[leg] > start + horizon) continue;
        w.plan[to] = leg;
        w.planned[to] = n.arrive[leg];
        int32_t got = leg;
        while (got < n.first[c + 1] && n.leave[got] + w.late[got] < ready_late) ++got;
        w.actual[to] = got < n.first[c + 1] ? got : -1;
        // after the last truck in the file we wait for as long as this corridor usually makes one wait
        w.delayed[to] = got < n.first[c + 1] ? n.arrive[got] + w.late[got]
                                             : std::max(ready_late, n.leave[n.first[c + 1] - 1]) + n.gap[c] +
                                                   (n.arrive[leg] - n.leave[leg]);
        if (w.delayed[to] < w.planned[to]) w.delayed[to] = w.planned[to];  // an early truck is no delay
    }
}

Work workspace(const Network &n) {
    Work w;
    w.late.assign(n.legs, 0.0);
    w.plan.assign(n.hubs, -1);
    w.actual.assign(n.hubs, -1);
    w.planned.assign(n.hubs, 0.0);
    w.delayed.assign(n.hubs, 0.0);
    return w;
}

void clear(Work &w) {
    for (int32_t leg : w.touched) w.late[leg] = 0;
    w.touched.clear();
}

}  // namespace

// One event, in full. out_leg and out_got: the truck each hub's parcels should and do arrive with (-1: none).
API int cascade_one(int64_t hubs, int64_t corridors, const int32_t *first, const int32_t *from, const double *gap,
                    const double *leave, const double *arrive, const int32_t *next, const double *stop,
                    const int32_t *order, const int32_t *by, int64_t size, int64_t hub, double start, double held,
                    double window, double handling, double horizon, int32_t *out_leg, int32_t *out_got,
                    double *out_planned, double *out_delayed, double *out_late) {
    if (hub < 0 || hub >= hubs || held < 0 || window < 0 || handling < 0) return 1;
    const Network n{hubs, corridors, first[corridors], first, leave, arrive, next, stop, gap, from};
    Work w = workspace(n);
    hold(n, {order, by, size}, hub, start, held, window, handling, horizon, w);
    std::copy(w.plan.begin(), w.plan.end(), out_leg);
    std::copy(w.actual.begin(), w.actual.end(), out_got);
    std::copy(w.planned.begin(), w.planned.end(), out_planned);
    std::copy(w.delayed.begin(), w.delayed.end(), out_delayed);
    std::copy(w.late.begin(), w.late.end(), out_late);
    return 0;
}

// Many events, summed up. out: per event (hubs reached, hubs late, connections missed, hours lost over all hubs,
// trucks held, legs late).
API int cascade_many(int64_t hubs, int64_t corridors, const int32_t *first, const int32_t *from, const double *gap,
                     const double *leave, const double *arrive, const int32_t *next, const double *stop,
                     const int32_t *order, const int32_t *by, const int64_t *size, const int32_t *tree_of,
                     int64_t events, const double *start, const double *held, double window, double handling,
                     double horizon, double *out) {
    const Network n{hubs, corridors, first[corridors], first, leave, arrive, next, stop, gap, from};
    Work w = workspace(n);
    for (int64_t e = 0; e < events; ++e) {
        const int64_t t = tree_of[e];
        const int32_t hub = order[t * hubs];
        hold(n, {order + t * hubs, by + t * hubs, size[t]}, hub, start[e], held[e], window, handling, horizon, w);
        double *o = out + 6 * e;
        std::fill(o, o + 6, 0.0);
        for (int64_t k = 1; k < size[t]; ++k) {
            const int32_t to = order[t * hubs + k];
            if (w.plan[to] < 0) continue;
            const double lost = w.delayed[to] - w.planned[to];
            o[0] += 1;
            o[1] += lost >= 1;
            o[2] += w.actual[to] != w.plan[to];
            o[3] += lost / 60;
        }
        for (int32_t leg : w.touched) o[4] += w.late[leg] == held[e];
        o[5] = double(w.touched.size());
        clear(w);
    }
    return 0;
}
