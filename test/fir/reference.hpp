#pragma once
#include <vdsp/fir.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace reference {
using Real = long double;
using namespace vdsp::fir;
using vdsp::Buffer;
constexpr Real pi = std::numbers::pi_v<Real>;
inline Real i0(Real x) {
    Real sum = 1, term = 1;
    for (int j = 1; j < 64; ++j) {
        term *= x * x / (4 * j * j);
        sum += term;
        if (term < 1e-21L * sum)
            break;
    }
    return sum;
}
template <class T>
std::vector<Real> filter(const Buffer<T> &x, const Buffer<T> &low, const Buffer<T> &high, int response,
                         int taps, int chunk, Window window, Boundary boundary,
                         std::vector<size_t> starts, Real sf = 48000) {
    std::vector<Real> out(x.size()), w(taps), h(taps);
    Real beta = std::clamp(.15L * taps - .5L, 3.L, 14.5L);
    for (int j = 0; j < taps; ++j) {
        Real a = 2 * pi * j / (taps - 1), z = 2.L * j / (taps - 1) - 1;
        switch (window) {
        case Window::Kaiser:
            w[j] = i0(beta * std::sqrt(1 - z * z)) / i0(beta);
            break;
        case Window::Hann:
            w[j] = (1 - std::cos(a)) / 2;
            break;
        case Window::Hamming:
            w[j] = .54L - .46L * std::cos(a);
            break;
        case Window::Blackman:
            w[j] = .42L - .5L * std::cos(a) + .08L * std::cos(2 * a);
            break;
        }
    }
    starts.push_back(x.size());
    for (size_t b = 1; b < starts.size(); ++b) {
        int start = static_cast<int>(starts[b - 1]), limit = static_cast<int>(starts[b]),
            length = limit - start;
        for (int first = start; first < limit;) {
            int last = std::min(limit, (first / chunk + 1) * chunk);
            auto frequency = [&](const auto &cut) {
                Real sum = 0;
                for (int i = first; i < last; ++i)
                    sum += std::log(std::max<Real>(cut(static_cast<std::size_t>(i)), 1e-30L));
                return std::exp(sum / (last - first)) / sf;
            };
            Real lo = 2 * std::clamp(frequency(low), 1e-9L, response >= 2 ? .499999L : .4999995L);
            Real hi = response >= 2
                          ? 2 * std::clamp(frequency(high), std::max(lo * .5000005L, 2e-9L), .4999995L)
                          : 0;
            Real gain = 0;
            for (int j = 0; j < taps; ++j) {
                Real d = j - (taps - 1) * .5L;
                auto lp = [&](Real f) { return d == 0 ? f : std::sin(pi * f * d) / (pi * d); };
                Real value = response >= 2 ? lp(hi) - lp(lo) : lp(lo);
                h[j] = w[j] * (response % 2 ? (d == 0) - value : value);
                gain += h[j] * std::cos(pi * d *
                                        (response == 1   ? 1
                                         : response == 2 ? (hi + lo) / 2
                                                         : 0));
            }
            for (int i = first; i < last; ++i) {
                for (int j = 0; j < taps; ++j) {
                    int n = i - start + (boundary == Boundary::Causal ? 0 : (taps - 1) / 2) - j;
                    if (n < 0 || n >= length) {
                        if (boundary == Boundary::Causal || boundary == Boundary::ZeroPad)
                            continue;
                        if (boundary == Boundary::ClampPad)
                            n = std::clamp(n, 0, length - 1);
                        if (boundary == Boundary::CircularPad)
                            n = (n % length + length) % length;
                        if (boundary == Boundary::ReflectPad) {
                            int p = std::max(1, 2 * (length - 1));
                            n = std::abs(n) % p;
                            n = std::min(n, p - n);
                        }
                    }
                    out[static_cast<std::size_t>(i)] +=
                        h[j] * x(static_cast<std::size_t>(start + n)) / gain;
                }
            }
            first = last;
        }
    }
    return out;
}
} // namespace reference
