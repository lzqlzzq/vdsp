#pragma once

#include <vdsp/iir.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <span>
#include <vector>

namespace reference {
using Samples = std::vector<double>;
using vdsp::iir::Padding;

// Apply the bilinear transform to the left-half-plane prototype pole pairs.
// Put the entire gain in the first row, as in common SOS design tools.
inline Samples lowpass(int order, double cutoff, bool chebyshev) {
    Samples rows;
    const double warp = std::tan(std::numbers::pi * cutoff / 2);
    const double mu = std::asinh(1 / std::sqrt(std::pow(10.0, 0.1) - 1)) / order;
    double gain = chebyshev ? std::pow(10.0, -0.05) : 1.0;
    for (int k = 0; k < order / 2; ++k) {
        const double angle = std::numbers::pi * (k + 0.5) / order;
        std::complex<double> pole{-std::cos(angle), std::sin(angle)};
        if (chebyshev) pole = {pole.real() * std::sinh(mu), pole.imag() * std::cosh(mu)};
        const auto z = (1.0 + warp * pole) / (1.0 - warp * pole);
        rows.insert(rows.end(), {1, 2, 1, 1, -2 * z.real(), std::norm(z)});
        gain *= std::norm(1.0 - z) / 4;
    }
    for (int i = 0; i < 3; ++i) rows[i] *= gain;
    return rows;
}

// Direct form I, with two inputs and two outputs per section. For each
// steady-state pass, initialize the histories with a constant prehistory.
inline void serial(Samples &data, std::span<const double> sos, bool steady) {
    double initial = steady ? data.front() : 0;
    for (; !sos.empty(); sos = sos.subspan(6)) {
        double x1 = initial, x2 = initial;
        if (steady) initial *= (sos[0] + sos[1] + sos[2]) / (sos[3] + sos[4] + sos[5]);
        double y1 = initial, y2 = initial;
        for (auto &v : data) {
            const double x = v;
            v = (sos[0] * x + sos[1] * x1 + sos[2] * x2 - sos[4] * y1 - sos[5] * y2) / sos[3];
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = v;
        }
    }
}

inline Samples zero_phase(const Samples &x, std::span<const double> sos, Padding mode,
                          std::size_t pad) {
    Samples v;
    auto extend = [&](double endpoint, std::size_t i) {
        if (mode == Padding::Constant) return endpoint;
        return mode == Padding::Odd ? 2 * endpoint - x[i] : x[i];
    };
    for (std::size_t i = pad; i; --i) v.push_back(extend(x.front(), i));
    v.insert(v.end(), x.begin(), x.end());
    for (std::size_t i = 1; i <= pad; ++i) v.push_back(extend(x.back(), x.size() - 1 - i));
    for (int pass = 0; pass < 2; ++pass) {
        serial(v, sos, true);
        std::reverse(v.begin(), v.end());
    }
    return {v.begin() + pad, v.end() - pad};
}
}  // namespace reference
