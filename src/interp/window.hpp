#pragma once
#include "vdsp/halide/interp_params.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace vdsp::detail::interp {

using halide::interp::Mode;

constexpr int kMinTaps = 2;
using halide::interp::kMaxTaps;
using std::numbers::pi;

inline double besselI0(double x) {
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

inline std::vector<double> kaiserWindow(int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double denom = besselI0(beta);
    std::vector<double> w(taps);
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[t] = besselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

inline double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(pi * u) / (pi * u);
}

}  // namespace vdsp::detail::interp
