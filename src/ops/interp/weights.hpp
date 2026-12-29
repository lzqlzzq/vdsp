#pragma once
#include <HalideBuffer.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <mutex>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

namespace vdsp::detail::interp {

enum class Mode { Table, Farrow };
inline constexpr int kMaxTaps = 16384;
inline constexpr int kSubPhases = 16;
inline constexpr int kFarrowOrder = 5;
inline constexpr int kPolyTerms = kFarrowOrder + 1;

constexpr int kMinTaps = 2;
using std::numbers::pi;

inline double bessel_i0(double x) {
    const double y = x * x / 4.0;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k < 400; ++k) {
        term *= y / (k * k);
        sum += term;
        if (term <= sum * 1e-17) {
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

constexpr int kMaxFactor = 4096;
constexpr int kMaxTableValues = 4'000'000;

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

template<typename T> Halide::Runtime::Buffer<T> cached_polyphase_table(int taps, int phases) {
    using Key = std::pair<int, int>;
    static std::mutex mutex;
    static std::list<std::pair<Key, Halide::Runtime::Buffer<T>>> lru;
    std::lock_guard lock(mutex);
    const Key key{taps, phases};
    const auto it =
        std::find_if(lru.begin(), lru.end(), [&](const auto &entry) { return entry.first == key; });
    if (it != lru.end()) {
        lru.splice(lru.begin(), lru, it);
    } else {
        lru.emplace_front(key, build_polyphase_table<T>(taps, phases));
        if (lru.size() > 8) lru.pop_back();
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
        if (lru.size() > 8) lru.pop_back();
    }
    return lru.front().second;
}

}  // namespace vdsp::detail::interp
