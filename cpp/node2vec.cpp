// node2vec (Grover & Leskovec, 2016) in two halves.
//
//   1. random_walks   second-order biased walks over the hubs
//   2. skip_gram      word2vec on those walks: hubs that keep the same company get similar vectors
//
// Everything is single-threaded on purpose: one run gives the same answer every time. The training
// script gets its speed by doing many runs side by side.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// xoshiro256+ : a small, fast random number generator (Blackman & Vigna, 2018)
struct Random {
    std::uint64_t s[4];
    explicit Random(std::uint64_t seed) {
        for (auto& x : s) {  // splitmix64 spreads a small seed over the whole state
            std::uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            x = z ^ (z >> 31);
        }
    }
    std::uint64_t next() {
        const std::uint64_t out = s[0] + s[3], t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return out;
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    std::int64_t below(std::int64_t n) { return static_cast<std::int64_t>(uniform() * static_cast<double>(n)); }
};

// Position of the first running total above u * (the last total): a draw with probability ~ weight.
std::int64_t draw(const double* totals, std::int64_t n, double u) {
    const double wanted = u * totals[n - 1];
    return std::min<std::int64_t>(std::upper_bound(totals, totals + n, wanted) - totals, n - 1);
}

// s(x) = 1 / (1 + e^-x), looked up instead of computed: training asks for it hundreds of millions of times.
struct Sigmoid {
    static constexpr int cells = 4096;
    static constexpr float edge = 8.0f;
    float value[cells + 1];
    Sigmoid() { for (int i = 0; i <= cells; ++i) value[i] = 1.0f / (1.0f + std::exp(edge - 2 * edge * i / cells)); }
    float operator()(float x) const {
        return value[static_cast<int>((std::min(edge, std::max(-edge, x)) + edge) * (cells / (2 * edge)))];
    }
};

}  // namespace

extern "C" {

// The graph comes as compressed rows: the neighbours of hub v are neighbours[start[v] .. start[v+1]-1],
// sorted, with positive weights. `out` gets one row of `length` hubs per walk, padded with -1.
//
// Standing at v, having come from t, the chance to step to x is  weight(v,x) * alpha(t,x), with
//     alpha = 1/p  if x = t               (turn back)
//             1    if x is linked to t    (stay around)
//             1/q  otherwise              (go further out)
int random_walks(std::int64_t hubs, const std::int64_t* start, const std::int32_t* neighbours, const double* weight,
                 double p, double q, std::int64_t walks_per_hub, std::int64_t length, std::uint64_t seed,
                 std::int32_t* out) {
    if (hubs <= 0 || p <= 0 || q <= 0 || length < 2) return 1;
    std::vector<double> totals(static_cast<std::size_t>(start[hubs]));
    for (std::int64_t v = 0; v < hubs; ++v) {
        double sum = 0;
        for (std::int64_t e = start[v]; e < start[v + 1]; ++e) totals[e] = (sum += weight[e]);
    }
    const auto linked = [&](std::int32_t a, std::int32_t b) {
        return std::binary_search(neighbours + start[a], neighbours + start[a + 1], b);
    };
    Random random(seed);
    std::vector<std::int32_t> order(static_cast<std::size_t>(hubs));
    for (std::int64_t v = 0; v < hubs; ++v) order[v] = static_cast<std::int32_t>(v);
    const double back = 1 / p, away = 1 / q, highest = std::max({back, 1.0, away});

    std::fill(out, out + hubs * walks_per_hub * length, -1);
    for (std::int64_t round = 0; round < walks_per_hub; ++round) {
        for (std::int64_t i = hubs - 1; i > 0; --i) std::swap(order[i], order[random.below(i + 1)]);
        for (std::int64_t i = 0; i < hubs; ++i, out += length) {
            std::int32_t here = order[i], before = -1;
            out[0] = here;
            for (std::int64_t step = 1; step < length; ++step) {
                const std::int64_t first = start[here], n = start[here + 1] - first;
                if (n == 0) break;
                std::int32_t next;
                while (true) {  // propose by weight, accept with probability alpha / highest (rejection sampling)
                    next = neighbours[first + draw(totals.data() + first, n, random.uniform())];
                    if (before < 0) break;
                    const double alpha = next == before ? back : (linked(before, next) ? 1.0 : away);
                    if (random.uniform() * highest < alpha) break;
                }
                before = here;
                out[step] = here = next;
            }
        }
    }
    return 0;
}

// Skip-gram with negative sampling (Mikolov et al., 2013). For a hub u and a hub c seen within `window`
// steps of it, plus k hubs n drawn at random, raise
//     ln s(v_c . z_u) + sum over n of ln s(-v_n . z_u)          s(x) = 1 / (1 + e^-x)
// A walk often comes back to the hub it stands on; `returns` = 0 leaves those pairs out.
// `z` (hubs x size) receives the vectors, `loss` the average of minus this sum in every epoch.
int skip_gram(const std::int32_t* walks, std::int64_t count, std::int64_t length, std::int64_t hubs, std::int64_t size,
              std::int64_t window, std::int64_t negatives, std::int64_t epochs, std::int64_t returns, double rate, std::uint64_t seed,
              float* z, double* loss) {
    if (count <= 0 || size <= 0 || window <= 0 || epochs <= 0) return 1;
    Random random(seed);
    std::vector<float> context(static_cast<std::size_t>(hubs * size), 0.0f), step(static_cast<std::size_t>(size));
    for (std::int64_t i = 0; i < hubs * size; ++i) z[i] = static_cast<float>((random.uniform() - 0.5) / size);

    std::vector<double> often(static_cast<std::size_t>(hubs), 0.0);  // how often a hub is drawn as a negative
    for (std::int64_t i = 0; i < count * length; ++i) if (walks[i] >= 0) often[walks[i]] += 1;
    double sum = 0;
    for (auto& x : often) x = (sum += std::pow(x, 0.75));
    std::vector<std::int32_t> table(1 << 18);
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = static_cast<std::int32_t>(draw(often.data(), hubs, (i + 0.5) / table.size()));

    const double everything = static_cast<double>(epochs) * static_cast<double>(count);
    const Sigmoid sigmoid;
    float* __restrict change = step.data();
    std::int64_t done = 0;
    for (std::int64_t epoch = 0; epoch < epochs; ++epoch) {
        double total = 0;
        std::int64_t pairs = 0;
        for (std::int64_t i = 0; i < count; ++i, ++done) {
            const std::int32_t* walk = walks + i * length;
            const float lr = static_cast<float>(rate * std::max(1e-4, 1.0 - done / everything));
            for (std::int64_t at = 0; at < length && walk[at] >= 0; ++at) {
                const std::int64_t reach = 1 + random.below(window);  // near company counts more than far company
                float* __restrict zu = z + static_cast<std::int64_t>(walk[at]) * size;
                for (std::int64_t near = std::max<std::int64_t>(0, at - reach); near <= at + reach && near < length; ++near) {
                    if (walk[near] < 0) break;
                    if (near == at || (!returns && walk[near] == walk[at])) continue;
                    std::fill(change, change + size, 0.0f);
                    const bool watched = (pairs & 15) == 0;  // the loss is only a gauge: every 16th pair is enough
                    for (std::int64_t k = 0; k <= negatives; ++k) {
                        const std::int32_t other = k == 0 ? walk[near] : table[random.next() >> 46];
                        if (k > 0 && other == walk[near]) continue;
                        float* __restrict v = context.data() + static_cast<std::int64_t>(other) * size;
                        float dot = 0;
                        for (std::int64_t d = 0; d < size; ++d) dot += zu[d] * v[d];
                        const float chance = sigmoid(dot), pull = lr * ((k == 0 ? 1.0f : 0.0f) - chance);
                        if (watched) total -= std::log(k == 0 ? chance : 1.0f - chance);
                        for (std::int64_t d = 0; d < size; ++d) change[d] += pull * v[d];
                        for (std::int64_t d = 0; d < size; ++d) v[d] += pull * zu[d];
                    }
                    for (std::int64_t d = 0; d < size; ++d) zu[d] += change[d];
                    ++pairs;
                }
            }
        }
        loss[epoch] = pairs ? total / static_cast<double>((pairs + 15) / 16) : 0.0;
    }
    return 0;
}

}  // extern "C"
