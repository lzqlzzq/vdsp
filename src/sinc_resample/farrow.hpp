#pragma once

// Host design and cache for the piecewise Chebyshev-Lobatto Farrow filter.
// Fit each windowed tap on 16 equal subintervals of the fractional phase.
// The pipeline normalizes the polynomial of the six filtered moments.

#include "window.hpp"
#include <HalideBuffer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <mutex>
#include <numeric>
#include <utility>

namespace vdsp::detail::sinc_resample {

constexpr int kSubPhases = 16;
constexpr int kFarrowOrder = 5;
constexpr int kPolyTerms = kFarrowOrder + 1;

struct LobattoTransform {
    std::array<double, kPolyTerms> nodes{};
    // invV[j][m] maps node values f(nodes[m]) -> monomial coefficient z^j.
    std::array<std::array<double, kPolyTerms>, kPolyTerms> invV{};
};

inline LobattoTransform lobattoTransform() {
    LobattoTransform tr;
    // Invert the Vandermonde matrix once using partial pivoting.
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

template<typename T> struct FarrowBuffers {
    // coef(t, j, p) with dim0 = t contiguous for SIMD tap loads.
    Halide::Runtime::Buffer<T> coef;
    // den(j, p) = sum_t coef(t, j, p).
    Halide::Runtime::Buffer<T> den;
};

template<typename T> FarrowBuffers<T> buildFarrowBuffers(int taps) {
    const int left = (taps - 1) / 2;
    const auto w = kaiserWindow(taps);
    static const auto tr = lobattoTransform();

    Halide::Runtime::Buffer<T> coef(taps, kPolyTerms, kSubPhases);
    Halide::Runtime::Buffer<T> den(kPolyTerms, kSubPhases);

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
            den(j, p) = static_cast<T>(sums[j]);
        }
    }
    coef.set_host_dirty();
    den.set_host_dirty();
    return {std::move(coef), std::move(den)};
}

// Bounded LRU cache returning per-call descriptors sharing immutable host
// storage so GPU uploads remain call-local and never leak device state.
template<typename T> FarrowBuffers<T> cachedFarrowBuffers(int taps) {
    static std::mutex mutex;
    static std::list<std::pair<int, FarrowBuffers<T>>> lru;
    std::lock_guard lock(mutex);
    const auto it =
        std::find_if(lru.begin(), lru.end(), [taps](const auto &entry) { return entry.first == taps; });
    if (it != lru.end()) {
        lru.splice(lru.begin(), lru, it);
    } else {
        lru.emplace_front(taps, buildFarrowBuffers<T>(taps));
        if (lru.size() > 8) lru.pop_back();
    }
    return lru.front().second;
}

}  // namespace vdsp::detail::sinc_resample
