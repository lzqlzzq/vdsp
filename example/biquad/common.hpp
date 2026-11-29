#pragma once

// Small helpers shared by the examples (signal generation, error, timing).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace example {

constexpr double kSf = 48000.0;
constexpr double kQ = 0.70710678118654752440;

inline std::vector<float> makeSignalF(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<float> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = static_cast<float>(dist(rng));
    }
    return x;
}

inline std::vector<double> makeSignalD(const std::vector<float> &x) {
    return std::vector<double>(x.begin(), x.end());
}

// Log sweep cutoff automation curve.
inline std::vector<float> makeCutoffF(int n, double f0, double f1) {
    std::vector<float> cutoff(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(std::max(1, n - 1));
        cutoff[static_cast<size_t>(i)] =
            static_cast<float>(f0 * std::pow(f1 / f0, t));
    }
    return cutoff;
}

inline std::vector<double> makeCutoffD(const std::vector<float> &cutoff) {
    return std::vector<double>(cutoff.begin(), cutoff.end());
}

inline Halide::Runtime::Buffer<float> toBuffer(const std::vector<float> &v) {
    Halide::Runtime::Buffer<float> b(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = v[i];
    }
    return b;
}

inline Halide::Runtime::Buffer<double> toBuffer(const std::vector<double> &v) {
    Halide::Runtime::Buffer<double> b(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = v[i];
    }
    return b;
}

template<typename T>
std::vector<double> toVectorD(const Halide::Runtime::Buffer<T> &b) {
    std::vector<double> v(static_cast<size_t>(b.dim(0).extent()));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<double>(b(static_cast<int>(i)));
    }
    return v;
}

inline double relRmsDb(const std::vector<double> &got, const std::vector<double> &ref) {
    double err = 0.0, sig = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double e = got[i] - ref[i];
        err += e * e;
        sig += ref[i] * ref[i];
    }
    return sig > 0.0 ? 10.0 * std::log10(err / sig + 1e-300) : 0.0;
}

inline double timeBestMs(int reps, const std::function<void()> &fn) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

}  // namespace example
