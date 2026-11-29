#pragma once

// Direct-form Farrow design for vdsp::sinc_resample_variable_rate (internal).
//
// Instead of tabulating the kernel over the fractional delay, each tap is a
// degree-kFarrowOrder polynomial in u = 2*dev:
//
//   h(t, dev) = sum_j c_j(t) u^j,   u = 2 dev in [-1, 1]
//
// The coefficients are a per-tap least-squares fit of the same normalized
// Kaiser-windowed sinc kernel used by the phase-table design, over a dev grid.
// The runtime divides the accumulated sum by P(u) = sum_j S_j u^j with
// S_j = sum_t c_j(t), which restores exact unity DC for every dev.
//
// The coefficients depend only on taps, so the design is cached by the host
// (see sinc_variable_rate.cpp); they are (kFarrowOrder+1) * taps values, e.g. 16 KB for
// taps=511 and order 7.

#include <algorithm>
#include <cmath>
#include <vector>

namespace vdsp::detail::sinc_variable_rate {

constexpr int kFarrowOrder = 9;

inline double farrowBesselI0(double x) {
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

inline std::vector<double> farrowWindow(int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double denom = farrowBesselI0(beta);
    std::vector<double> w(static_cast<size_t>(taps));
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[static_cast<size_t>(t)] =
            farrowBesselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

struct FarrowDesign {
    // c[j * taps + t], j = 0..kFarrowOrder.
    std::vector<double> c;
    // S[j] = sum_t c[j * taps + t].
    std::vector<double> s;
    int taps = 0;
};

inline std::vector<double> farrowSolve(std::vector<std::vector<double>> a,
                                       std::vector<double> b) {
    const int n = static_cast<int>(b.size());
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) {
            if (std::abs(a[r][col]) > std::abs(a[piv][col])) {
                piv = r;
            }
        }
        std::swap(a[col], a[piv]);
        std::swap(b[col], b[piv]);
        const double d = a[col][col];
        for (int c = col; c < n; ++c) {
            a[col][c] /= d;
        }
        b[col] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const double f = a[r][col];
            if (f == 0.0) {
                continue;
            }
            for (int c = col; c < n; ++c) {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    return b;
}

inline FarrowDesign designFarrow(int taps, int order = kFarrowOrder) {
    const int kOrder = order;
    constexpr int kFit = 257;
    const int half = (taps - 1) / 2;
    const auto w = farrowWindow(taps);
    std::vector<double> mu(static_cast<size_t>(kFit));
    for (int i = 0; i < kFit; ++i) {
        mu[static_cast<size_t>(i)] = -0.5 + static_cast<double>(i) / (kFit - 1);
    }
    // Normalized target kernels at the fit points.
    std::vector<std::vector<double>> target(static_cast<size_t>(kFit),
                                            std::vector<double>(static_cast<size_t>(taps)));
    for (int i = 0; i < kFit; ++i) {
        double sum = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double k = static_cast<double>(t - half);
            const double u = k - mu[static_cast<size_t>(i)];
            const double h = w[static_cast<size_t>(t)] *
                             (u == 0.0 ? 1.0 : std::sin(3.14159265358979323846 * u) /
                                                   (3.14159265358979323846 * u));
            target[static_cast<size_t>(i)][static_cast<size_t>(t)] = h;
            sum += h;
        }
        const double inv = 1.0 / sum;
        for (auto &h : target[static_cast<size_t>(i)]) {
            h *= inv;
        }
    }
    const int np = kOrder + 1;
    // Powers of u at the fit points, up to the order needed by both the normal
    // equations (2*order) and the right-hand sides (order).
    std::vector<std::vector<double>> upow(static_cast<size_t>(kFit),
                                          std::vector<double>(static_cast<size_t>(2 * kOrder + 1)));
    for (int i = 0; i < kFit; ++i) {
        const double u = 2.0 * mu[static_cast<size_t>(i)];
        upow[static_cast<size_t>(i)][0] = 1.0;
        for (int j = 1; j <= 2 * kOrder; ++j) {
            upow[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                upow[static_cast<size_t>(i)][static_cast<size_t>(j - 1)] * u;
        }
    }
    std::vector<std::vector<double>> a(static_cast<size_t>(np),
                                       std::vector<double>(static_cast<size_t>(np), 0.0));
    for (int j = 0; j < np; ++j) {
        for (int l = 0; l < np; ++l) {
            double s = 0.0;
            for (int i = 0; i < kFit; ++i) {
                s += upow[static_cast<size_t>(i)][static_cast<size_t>(j + l)];
            }
            a[static_cast<size_t>(j)][static_cast<size_t>(l)] = s;
        }
    }
    FarrowDesign d;
    d.taps = taps;
    d.c.assign(static_cast<size_t>(np) * taps, 0.0);
    d.s.assign(static_cast<size_t>(np), 0.0);
    for (int t = 0; t < taps; ++t) {
        std::vector<double> b(static_cast<size_t>(np), 0.0);
        for (int j = 0; j < np; ++j) {
            double s = 0.0;
            for (int i = 0; i < kFit; ++i) {
                s += upow[static_cast<size_t>(i)][static_cast<size_t>(j)] *
                     target[static_cast<size_t>(i)][static_cast<size_t>(t)];
            }
            b[static_cast<size_t>(j)] = s;
        }
        const auto x = farrowSolve(a, b);
        for (int j = 0; j < np; ++j) {
            d.c[static_cast<size_t>(j) * taps + t] = x[static_cast<size_t>(j)];
            d.s[static_cast<size_t>(j)] += x[static_cast<size_t>(j)];
        }
    }
    return d;
}

}  // namespace vdsp::detail::sinc_variable_rate
