#pragma once
#include "vdsp/fir.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <list>
#include <memory>
#include <mutex>
#include <numbers>
#include <utility>

namespace vdsp::fir {
namespace {
using std::numbers::pi;
using Frequencies = std::pair<double, double>;
enum class Response { Low, High, Pass, Stop };

// Use the binary64 range reduction and split log(2) from biquad.
inline double fastLog(double x, int offset = 0) {
    auto bits = std::bit_cast<uint64_t>(std::max(x, 1e-30)) + uint64_t{0x95f619980c433};
    double e = int(bits >> 52) - 1023 + offset;
    double m = std::bit_cast<double>((bits & uint64_t{0xfffffffffffff}) + uint64_t{0x3fe6a09e667f3bcd});
    double u = (m - 1) / (m + 1), w = u * u, w2 = w * w, w4 = w2 * w2, w8 = w4 * w4;
    double even = (1 + w2 * (1. / 5)) + w4 * (1. / 9 + w2 * (1. / 13)) + w8 * (1. / 17);
    double odd = (1. / 3 + w2 * (1. / 7)) + w4 * (1. / 11 + w2 * (1. / 15)) + w8 * (1. / 19);
    return (e * 0x1.62e42fefa0000p-1 + e * 0x1.cf79abc9e3b3ap-40) + 2 * u * (even + w * odd);
}
template <Sample T>
double mean(const T *data, int n) {
    double sum = 0;
    int i = 0;
    for (; n - i >= 64; i += 64) {
        double products[4] = {1, 1, 1, 1};
        int exponent = 0;
        bool same = true;
        for (int j = 0; j < 64; ++j) {
            auto raw = std::bit_cast<uint64_t>(std::max(double(data[i + j]), 1e-30));
            products[j % 4] *=
                std::bit_cast<double>((raw & uint64_t{0xfffffffffffff}) | uint64_t{0x3ff0000000000000});
            exponent += int(raw >> 52) - 1023;
            same &= data[i + j] == data[i];
        }
        if (same) {
            double value = fastLog(data[i]);
            for (int j = 0; j < 64; ++j)
                sum += value;
        } else
            sum += fastLog(products[0] * products[1] * products[2] * products[3], exponent);
    }
    for (; i < n; ++i)
        sum += fastLog(data[i]);
    return std::exp(sum / n);
}
inline double besselI0(double x) {
    double sum = 1, term = 1;
    for (int i = 1; i < 100; ++i) {
        term *= x * x / (4 * i * i);
        sum += term;
        if (term < sum * 1e-17)
            break;
    }
    return sum;
}
using Weights = std::vector<double>;
inline std::shared_ptr<const Weights> weights(int taps, Window window) {
    struct Entry {
        int taps;
        Window window;
        std::shared_ptr<const Weights> data;
    };
    static std::mutex mutex;
    static std::list<Entry> cache;
    std::lock_guard guard(mutex);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->taps == taps && it->window == window) {
            cache.splice(cache.begin(), cache, it);
            return it->data;
        }
    }
    auto result = std::make_shared<Weights>((taps + 1) / 2);
    double beta = std::clamp(.15 * taps - .5, 3., 14.5), denom = besselI0(beta);
    for (int i = 0; i < (taps + 1) / 2; ++i) {
        double r = 2. * i / (taps - 1), a = pi * r;
        double &v = (*result)[i];
        switch (window) {
        case Window::Kaiser:
            v = besselI0(beta * std::sqrt(r * (2 - r))) / denom;
            break;
        case Window::Hann:
            v = .5 - .5 * std::cos(a);
            break;
        case Window::Hamming:
            v = .54 - .46 * std::cos(a);
            break;
        case Window::Blackman:
            v = .42 - .5 * std::cos(a) + .08 * std::cos(2 * a);
            break;
        }
    }
    cache.push_front({taps, window, result});
    if (cache.size() > 8)
        cache.pop_back();
    return result;
}

struct Rotation {
    double c, s;
};
inline Rotation rotate(double phase) {
    static const auto lut = [] {
        std::array<Rotation, 1024> table;
        for (int j = 0; j < 1024; ++j) {
            // Reduce to the nearest half turn before conversion to radians.
            double angle = pi * ((j % 512) + .5) / 512, sign = j < 512 ? 1. : -1.;
            table[j] = {sign * std::cos(angle), sign * std::sin(angle)};
        }
        return table;
    }();
    double scaled = phase * 512;
    int bin = int(std::floor(scaled));
    double t = (scaled - (bin + .5)) * (pi / 512), z = t * t;
    double a = (1 - .5 * z) + z * z * (1. / 24 - z * (1. / 720));
    double b = t * ((1 - z * (1. / 6)) + z * z * (1. / 120 - z * (1. / 5040)));
    auto [c, s] = lut[unsigned(bin) & 1023];
    double x = c * a - s * b, y = s * a + c * b, f = 1.5 - .5 * (x * x + y * y);
    return {x * f, y * f};
}
template <Sample T>
void synthesize(Response response, int taps, Frequencies freq, const Weights &window, Weights &scratch,
                T *dest) {
    auto [lo, hi] = freq;
    bool band = hi > 0, invert = response == Response::High || response == Response::Stop;
    double width = band ? (hi - lo) * .5 : lo, mid = (lo + hi) * .5;
    double gain = 0;
    for (int m = 0; m < (taps + 1) / 2; ++m) {
        double u = m - .5 * (taps - 1);
        double carrier = band ? rotate(mid * u).c : 1.;
        double phase = width * u;
        double sinc =
            std::abs(phase) < 1e-5 ? 1 - (pi * pi / 6) * phase * phase : rotate(phase).s / (pi * phase);
        double ideal = (band ? 2 : 1) * width * sinc * carrier;
        double value = window[m] * (invert ? double(u == 0) - ideal : ideal);
        scratch[m] = value;
        double ref = response == Response::Pass                           ? carrier
                     : response == Response::High && ((taps / 2 - m) & 1) ? -1.
                                                                          : 1.;
        gain += (u == 0 ? 1 : 2) * value * ref;
    }
    for (int m = 0; m < (taps + 1) / 2; ++m)
        dest[m] = T(scratch[m] / gain);
}
} // namespace
} // namespace vdsp::fir
