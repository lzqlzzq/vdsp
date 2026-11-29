// Farrow study: response error of the production direct-form Farrow design
// (src/sinc_variable_rate/farrow.hpp) against the exact normalized Kaiser-windowed sinc and
// against the 1025-row phase-table interpolation, over taps and polynomial
// order.
//
// Build/run with the release preset:
//   ./build/osx-arm64-release/experiments/sinc_variable_rate/sinc_variable_rate_farrow

#include "sinc_variable_rate/farrow.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <complex>
#include <cstdio>
#include <vector>

namespace {

using vdsp::detail::sinc_variable_rate::designFarrow;
using vdsp::detail::sinc_variable_rate::farrowWindow;
using vdsp::detail::sinc_variable_rate::kFarrowOrder;

constexpr double kPi = 3.14159265358979323846;

double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(kPi * u) / (kPi * u);
}

// Normalized kernel at fractional delay dev; one entry per tap.
void kernel(const std::vector<double> &w, int half, double dev,
            std::vector<double> &out) {
    const int taps = static_cast<int>(w.size());
    out.resize(static_cast<size_t>(taps));
    double sum = 0.0;
    for (int t = 0; t < taps; ++t) {
        const double h =
            w[static_cast<size_t>(t)] * sinc(static_cast<double>(t - half) - dev);
        out[static_cast<size_t>(t)] = h;
        sum += h;
    }
    const double inv = 1.0 / sum;
    for (auto &h : out) {
        h *= inv;
    }
}

struct Result {
    double fit_max, fit_rms, total_max, total_rms;
};

double db(double x) {
    return 20.0 * std::log10(x + 1e-300);
}

Result measure(const std::vector<std::vector<double>> &kernels,
               const std::vector<std::vector<double>> &exact,
               const std::vector<double> &devs,
               const std::vector<std::complex<double>> &E, int nf, int taps) {
    const size_t n = devs.size();
    double fit_max = 0.0, fit_sq = 0.0, total_max = 0.0, total_sq = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        for (int q = 0; q < nf; ++q) {
            std::complex<double> h(0.0, 0.0), e(0.0, 0.0);
            for (int t = 0; t < taps; ++t) {
                h += kernels[i][static_cast<size_t>(t)] *
                     E[static_cast<size_t>(q) * taps + t];
                e += exact[i][static_cast<size_t>(t)] *
                     E[static_cast<size_t>(q) * taps + t];
            }
            const double f = 0.45 * q / (nf - 1);
            const std::complex<double> ideal =
                std::exp(std::complex<double>(0.0, 2.0 * kPi * f * devs[i]));
            fit_max = std::max(fit_max, std::abs(h - e));
            fit_sq += std::norm(h - e);
            total_max = std::max(total_max, std::abs(h - ideal));
            total_sq += std::norm(h - ideal);
            ++count;
        }
    }
    return {db(fit_max), db(std::sqrt(fit_sq / count)), db(total_max),
            db(std::sqrt(total_sq / count))};
}

void study(int taps, const std::vector<int> &orders, int ndev = 129, int nf = 128) {
    const int half = (taps - 1) / 2;
    const auto w = farrowWindow(taps);
    // Full dev range, offset so it does not land exactly on the phase table
    // rows (which would make the table look exact).
    std::vector<double> devs(static_cast<size_t>(ndev));
    for (int i = 0; i < ndev; ++i) {
        devs[static_cast<size_t>(i)] = -0.5 + (i + 0.37) / ndev;
    }
    std::vector<std::vector<double>> exact(static_cast<size_t>(ndev));
    for (int i = 0; i < ndev; ++i) {
        kernel(w, half, devs[static_cast<size_t>(i)], exact[static_cast<size_t>(i)]);
    }
    std::vector<std::complex<double>> E(static_cast<size_t>(nf) * taps);
    for (int q = 0; q < nf; ++q) {
        const double f = 0.45 * q / (nf - 1);
        for (int t = 0; t < taps; ++t) {
            E[static_cast<size_t>(q) * taps + t] =
                std::exp(std::complex<double>(0.0, 2.0 * kPi * f * (t - half)));
        }
    }

    const Result window = measure(exact, exact, devs, E, nf, taps);
    std::printf("taps=%4d  window (exact vs ideal): total %6.1f / %6.1f dB\n", taps,
                window.total_max, window.total_rms);

    for (int order : orders) {
        const auto d = designFarrow(taps, order);
        const int np = order + 1;
        std::vector<std::vector<double>> approx(static_cast<size_t>(ndev));
        for (int i = 0; i < ndev; ++i) {
            const double u = 2.0 * devs[static_cast<size_t>(i)];
            double den = 0.0, up = 1.0;
            for (int j = 0; j < np; ++j) {
                den += d.s[static_cast<size_t>(j)] * up;
                up *= u;
            }
            approx[static_cast<size_t>(i)].resize(static_cast<size_t>(taps));
            for (int t = 0; t < taps; ++t) {
                double p = 0.0, uu = 1.0;
                for (int j = 0; j < np; ++j) {
                    p += d.c[static_cast<size_t>(j) * taps + t] * uu;
                    uu *= u;
                }
                approx[static_cast<size_t>(i)][static_cast<size_t>(t)] = p / den;
            }
        }
        const Result r = measure(approx, exact, devs, E, nf, taps);
        std::printf("  P=%2d%s: fit %6.1f / %6.1f dB   total %6.1f / %6.1f dB   "
                    "coeffs %d taps\n",
                    order, order == kFarrowOrder ? " *" : "", r.fit_max, r.fit_rms,
                    r.total_max, r.total_rms, np * taps);
    }

    // 1025-row phase table with linear interpolation (the previous design).
    {
        const int rows = 1025;
        std::vector<std::vector<double>> rowk(static_cast<size_t>(rows));
        for (int p = 0; p < rows; ++p) {
            const double d = -0.5 + static_cast<double>(p) / (rows - 1);
            kernel(w, half, d, rowk[static_cast<size_t>(p)]);
        }
        std::vector<std::vector<double>> tab(static_cast<size_t>(ndev));
        for (int i = 0; i < ndev; ++i) {
            const double pos = (devs[static_cast<size_t>(i)] + 0.5) * (rows - 1);
            const int i0 = std::min(rows - 2, std::max(0, static_cast<int>(std::floor(pos))));
            const double a = pos - i0;
            tab[static_cast<size_t>(i)].resize(static_cast<size_t>(taps));
            for (int t = 0; t < taps; ++t) {
                tab[static_cast<size_t>(i)][static_cast<size_t>(t)] =
                    (1.0 - a) * rowk[static_cast<size_t>(i0)][static_cast<size_t>(t)] +
                    a * rowk[static_cast<size_t>(i0 + 1)][static_cast<size_t>(t)];
            }
        }
        const Result r = measure(tab, exact, devs, E, nf, taps);
        std::printf("  table (1025 rows, lerp): fit %6.1f / %6.1f dB   total %6.1f / %6.1f dB\n\n",
                    r.fit_max, r.fit_rms, r.total_max, r.total_rms);
    }
}

}  // namespace

int main() {
    for (int taps : {63, 255, 511}) {
        study(taps, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    }
    // Cold coefficient-design cost (the host caches it by taps).
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto d = designFarrow(511, kFarrowOrder);
        const auto t1 = std::chrono::steady_clock::now();
        std::printf("cold design: taps=511 order=%d  %.2f ms  (%zu coeffs)\n",
                    kFarrowOrder,
                    std::chrono::duration<double>(t1 - t0).count() * 1e3, d.c.size());
    }
    return 0;
}
