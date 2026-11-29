#pragma once

// Host-side exact polyphase table for the constant-rate fast path.
//
// row q (0 <= q < phases) holds the normalized Kaiser-windowed sinc at
// dev = q/phases, with taps = 2*halfWidth+1.  Phase 0 is an exact delta.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vdsp::detail::sinc_fixed_rate {

constexpr int kMaxPhaseCount = 4096;
constexpr std::size_t kMaxTableValues = 4000000;

inline double besselI0(double x) {
    const double y = x * x / 4.0;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k < 400; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term <= sum * 1e-17) {
            break;
        }
    }
    return sum;
}

inline std::vector<double> kaiserWindow(int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double denom = besselI0(beta);
    std::vector<double> w(static_cast<std::size_t>(taps));
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[static_cast<std::size_t>(t)] =
            besselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

inline double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(3.14159265358979323846 * u) /
                                 (3.14159265358979323846 * u);
}

inline std::vector<double> buildTable(int taps, int phases) {
    const int half = taps / 2;
    const auto w = kaiserWindow(taps);
    std::vector<double> table(static_cast<std::size_t>(phases) * taps, 0.0);
    for (int q = 0; q < phases; ++q) {
        double *row = table.data() + static_cast<std::size_t>(q) * taps;
        if (q == 0) {
            // Exact delta for integer positions.
            row[half] = 1.0;
            continue;
        }
        const double dev = static_cast<double>(q) / phases;
        double sum = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double u = static_cast<double>(t - half) - dev;
            row[t] = w[static_cast<std::size_t>(t)] * sinc(u);
            sum += row[t];
        }
        const double inv = 1.0 / sum;
        for (int t = 0; t < taps; ++t) {
            row[t] *= inv;
        }
    }
    return table;
}

}  // namespace vdsp::detail::sinc_fixed_rate
