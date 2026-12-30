#pragma once
#include <HalideBuffer.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <mutex>
#include <numbers>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp::detail::interp {

enum class Mode { Table, Farrow, Polynomial, Grid, Decimate, Upsample };
inline constexpr int kMinTaps = 2;
inline constexpr int kMaxTaps = 16384;
inline constexpr int kMaxFactor = 4096;
inline constexpr int kMaxTableValues = 4'000'000;
inline constexpr int kSubPhases = 16;
inline constexpr int kFarrowOrder = 5;
inline constexpr int kPolyTerms = kFarrowOrder + 1;
inline constexpr int kCacheEntries = 8;
inline constexpr int kFirChains = 4;
// Round the packed input width to a multiple of the largest upsampling vector.
inline constexpr int kUpsampleVectorBytes = 64;

using std::numbers::pi;

inline constexpr int kMaxBesselTerms = 400;
inline constexpr double kBesselRelativeTolerance = 1e-17;

inline double bessel_i0(double x) {
    const double y = x * x / 4.0;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k < kMaxBesselTerms; ++k) {
        term *= y / (k * k);
        sum += term;
        if (term <= sum * kBesselRelativeTolerance) {
            break;
        }
    }
    return sum;
}

inline std::vector<double> kaiser_window(int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double denom = bessel_i0(beta);
    std::vector<double> w(taps);
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[t] = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

inline double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(pi * u) / (pi * u);
}

// Build a (taps x phases) polyphase Kaiser-sinc table for rational rate num/den (phases = num).
// Row 0 is a unit impulse at the filter center; rows 1..phases-1 normalize DC gain to 1.
template<typename T> Halide::Runtime::Buffer<T> build_polyphase_table(int taps, int phases) {
    Halide::Runtime::Buffer<T> table(taps, phases);
    const auto window = kaiser_window(taps);
    const int left = (taps - 1) / 2;
    std::vector<double> row(taps);
    for (int t = 0; t < taps; ++t)
        table(t, 0) = T(t == left);
    for (int r = 1; r < phases; ++r) {
        const double phase = static_cast<double>(r) / phases;
        double sum = 0;
        for (int t = 0; t < taps; ++t) {
            row[t] = window[t] * sinc(t - left - phase);
            sum += row[t];
        }
        const double scale = 1.0 / sum;
        for (int t = 0; t < taps; ++t)
            table(t, r) = static_cast<T>(row[t] * scale);
    }
    table.set_host_dirty(true);
    return table;
}

// The Kaiser argument follows the fractional sample position for integer rate conversion.
// The common I0(beta) denominator cancels in the DC normalization.
inline double continuous_weight(double u, int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double r = u / ((taps + 1) / 2);
    return bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) * sinc(u);
}

template<typename T> Halide::Runtime::Buffer<T> build_upsample_table(int taps, int factor) {
    Halide::Runtime::Buffer<T> table(taps, factor);
    const int left = (taps - 1) / 2;
    for (int t = 0; t < taps; ++t) table(t, 0) = T(t == left);
    std::vector<double> row(taps);
    for (int r = 1; r < factor; ++r) {
        double sum = 0;
        for (int t = 0; t < taps; ++t) {
            row[t] = continuous_weight(t - left - double(r) / factor, taps);
            sum += row[t];
        }
        for (int t = 0; t < taps; ++t) table(t, r) = static_cast<T>(row[t] / sum);
    }
    table.set_host_dirty();
    return table;
}

// Store only the center and positive offsets of the symmetric FIR.
template<typename T> Halide::Runtime::Buffer<T> build_decimator(int taps, int factor) {
    const int half = taps * factor / 2 - (taps % 2 == 0);
    // Complete four 8-lane chains for float. Keep the original double reduction.
    constexpr int group = kFirChains * 8;
    const int padded = std::is_same_v<T, float> ? (half + group - 1) / group * group : half;
    Halide::Runtime::Buffer<T> h(padded + 1);
    std::vector<double> row(half + 1);
    double sum = 0;
    for (int k = 0; k <= half; ++k) {
        row[k] = continuous_weight(double(k) / factor, taps);
        sum += k == 0 ? row[k] : 2 * row[k];
    }
    for (int k = 0; k <= half; ++k) h(k) = static_cast<T>(row[k] / sum);
    for (int k = half + 1; k <= padded; ++k) h(k) = T(0);
    h.set_host_dirty();
    return h;
}

enum class Filter { Sinc, Upsample, Decimate };

template<typename T> Halide::Runtime::Buffer<T> cached_filter(Filter filter, int taps, int factor) {
    using Key = std::tuple<Filter, int, int>;
    static std::mutex mutex;
    static std::list<std::pair<Key, Halide::Runtime::Buffer<T>>> lru;
    std::lock_guard lock(mutex);
    const Key key{filter, taps, factor};
    const auto it =
        std::find_if(lru.begin(), lru.end(), [&](const auto &entry) { return entry.first == key; });
    if (it != lru.end()) {
        lru.splice(lru.begin(), lru, it);
    } else {
        const auto build = [&] {
            if (filter == Filter::Decimate) return build_decimator<T>(taps, factor);
            if (filter == Filter::Upsample) return build_upsample_table<T>(taps, factor);
            return build_polyphase_table<T>(taps, factor);
        };
        lru.emplace_front(key, build());
        if (lru.size() > kCacheEntries) lru.pop_back();
    }
    return lru.front().second;
}

// Host design and cache for the piecewise Chebyshev-Lobatto Farrow filter.
// Fit each windowed tap on 16 equal subintervals of the fractional phase.
// The pipeline normalizes the polynomial of the six filtered moments.

struct LobattoTransform {
    std::array<double, kPolyTerms> nodes{};
    // invV[j][m] maps node values f(nodes[m]) -> monomial coefficient z^j.
    std::array<std::array<double, kPolyTerms>, kPolyTerms> invV{};
};

inline LobattoTransform lobatto_transform() {
    LobattoTransform tr;
    std::array<std::array<double, 2 * kPolyTerms>, kPolyTerms> aug{};
    for (int m = 0; m < kPolyTerms; ++m) {
        tr.nodes[m] = -std::cos(pi * m / kFarrowOrder);
        aug[m][0] = 1.0;
        for (int j = 1; j < kPolyTerms; ++j) {
            aug[m][j] = aug[m][j - 1] * tr.nodes[m];
        }
        aug[m][kPolyTerms + m] = 1.0;
    }
    for (int col = 0; col < kPolyTerms; ++col) {
        int pivot = col;
        for (int r = col + 1; r < kPolyTerms; ++r) {
            if (std::abs(aug[r][col]) > std::abs(aug[pivot][col])) {
                pivot = r;
            }
        }
        std::swap(aug[col], aug[pivot]);
        const double d = aug[col][col];
        for (int c = col; c < 2 * kPolyTerms; ++c) {
            aug[col][c] /= d;
        }
        for (int r = 0; r < kPolyTerms; ++r) {
            if (r == col) continue;
            const double f = aug[r][col];
            for (int c = col; c < 2 * kPolyTerms; ++c) {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    for (int j = 0; j < kPolyTerms; ++j) {
        std::copy_n(aug[j].begin() + kPolyTerms, kPolyTerms, tr.invV[j].begin());
    }
    return tr;
}

template<typename T> struct FarrowWeights {
    Halide::Runtime::Buffer<T> coef;
    Halide::Runtime::Buffer<T> normalization;
};

template<typename T> FarrowWeights<T> build_farrow_weights(int taps) {
    const int left = (taps - 1) / 2;
    const auto w = kaiser_window(taps);
    static const auto tr = lobatto_transform();

    Halide::Runtime::Buffer<T> coef(taps, kPolyTerms, kSubPhases);
    Halide::Runtime::Buffer<T> normalization(kPolyTerms, kSubPhases);

    for (int p = 0; p < kSubPhases; ++p) {
        std::array<double, kPolyTerms> phases{}, sums{};
        for (int m = 0; m < kPolyTerms; ++m) {
            phases[m] = (p + 0.5 * (tr.nodes[m] + 1.0)) / kSubPhases;
        }
        for (int t = 0; t < taps; ++t) {
            std::array<double, kPolyTerms> values;
            for (int m = 0; m < kPolyTerms; ++m) {
                values[m] = w[t] * sinc(t - left - phases[m]);
            }
            for (int j = 0; j < kPolyTerms; ++j) {
                const auto &row = tr.invV[j];
                const double c = std::inner_product(row.begin(), row.end(), values.begin(), 0.0);
                coef(t, j, p) = static_cast<T>(c);
                sums[j] += c;
            }
        }
        for (int j = 0; j < kPolyTerms; ++j) {
            normalization(j, p) = static_cast<T>(sums[j]);
        }
    }
    coef.set_host_dirty(true);
    normalization.set_host_dirty(true);
    return {std::move(coef), std::move(normalization)};
}

template<typename T> FarrowWeights<T> cached_farrow_weights(int taps) {
    static std::mutex mutex;
    static std::list<std::pair<int, FarrowWeights<T>>> lru;
    std::lock_guard lock(mutex);
    const auto it =
        std::find_if(lru.begin(), lru.end(), [taps](const auto &entry) { return entry.first == taps; });
    if (it != lru.end()) {
        lru.splice(lru.begin(), lru, it);
    } else {
        lru.emplace_front(taps, build_farrow_weights<T>(taps));
        if (lru.size() > kCacheEntries) lru.pop_back();
    }
    return lru.front().second;
}

}  // namespace vdsp::detail::interp
