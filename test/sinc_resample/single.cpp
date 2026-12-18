// Compare both kernels with direct double-precision Kaiser-sinc evaluation.
#include "vdsp/sinc_resample.hpp"
#include "sinc_resample/polyphase.hpp"

#include <HalideBuffer.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

using std::numbers::pi;

double besselI0(double x) {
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

std::vector<double> kaiserWindow(int taps) {
    const double beta = std::clamp(0.15 * taps - 0.5, 3.0, 14.5);
    const double denom = besselI0(beta);
    std::vector<double> w(taps);
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[t] = besselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(pi * u) / (pi * u);
}

double readPadded(const std::vector<double> &x, int rel, vdsp::SincPadding pad) {
    const int n = static_cast<int>(x.size());
    if (rel >= 0 && rel < n) {
        return x[rel];
    }
    switch (pad) {
    case vdsp::ZeroPad:
        return 0.0;
    case vdsp::ClampPad:
        return x[std::clamp(rel, 0, n - 1)];
    case vdsp::ReflectPad: {
        if (n <= 1) return x[0];
        const long long p = 2LL * (n - 1);
        const long long m = ((static_cast<long long>(rel) % p) + p) % p;
        const long long idx = m < n ? m : (p - m);
        return x[idx];
    }
    case vdsp::CircularPad: {
        const long long nl = n;
        const long long idx = ((static_cast<long long>(rel) % nl) + nl) % nl;
        return x[idx];
    }
    }
    return 0.0;
}

double directSample(const std::vector<double> &x, const std::vector<double> &window, int i, double phase,
                    vdsp::SincPadding pad) {
    if (phase == 0.0) return x[i];
    const int taps = static_cast<int>(window.size());
    const int left = (taps - 1) / 2;
    double wSum = 0.0, acc = 0.0;
    for (int t = 0; t < taps; ++t) {
        const double wt = window[t] * sinc(t - left - phase);
        wSum += wt;
        acc += wt * readPadded(x, i - left + t, pad);
    }
    return acc / wSum;
}

template<typename T>
std::vector<double> reference(const std::vector<double> &x, const std::vector<T> &ratiosT, int taps,
                              vdsp::SincPadding pad) {
    const int n = static_cast<int>(x.size());
    std::vector<double> phi(n + 1, 0.0);
    double sum = 0.0, comp = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = ratiosT[i];
        const double t = sum + r;
        comp += sum >= r ? (sum - t) + r : (r - t) + sum;
        sum = t;
        phi[i + 1] = std::max(phi[i], sum + comp);
    }
    const int outCount = static_cast<int>(std::ceil(phi.back()));
    const auto window = kaiserWindow(taps);

    std::vector<double> y(outCount);
    int i = 0;
    for (int o = 0; o < outCount; ++o) {
        const double target = o;
        while (i + 1 < n && phi[i + 1] <= target) {
            ++i;
        }
        const double phase = (target - phi[i]) / ratiosT[i];
        const double phaseQuant = static_cast<T>(std::clamp(phase, 0.0, std::nextafter(1.0, 0.0)));

        y[o] = directSample(x, window, i, phaseQuant, pad);
    }
    return y;
}

std::vector<double> makeSignal(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> x(n);
    for (auto &v : x) {
        v = 0.05 * dist(rng);
    }
    for (std::size_t i = 0; i < n; ++i) {
        x[i] += 0.4 * std::sin(2.0 * pi * 0.031 * i) + 0.25 * std::cos(2.0 * pi * 0.077 * i);
    }
    return x;
}

template<typename T> std::vector<T> makeRatios(std::size_t n, int mode) {
    std::vector<T> r(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double frac = static_cast<double>(i) / n;
        double val = 1.0;
        if (mode == 0) {
            val = 1.0 + 0.45 * std::sin(2.0 * pi * 3.0 * frac);
        } else if (mode == 1) {
            val = (i < n / 2) ? 0.45 : 2.15;
        } else {
            val = 44100.0 / 48000.0;
        }
        r[i] = static_cast<T>(val);
    }
    return r;
}

template<typename T, typename U> Halide::Runtime::Buffer<T> bufferOf(const std::vector<U> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = static_cast<T>(v[i]);
    }
    b.set_host_dirty();
    return b;
}

template<typename T> std::vector<double> toDouble(const Halide::Runtime::Buffer<T> &b) {
    std::vector<double> v(static_cast<std::size_t>(b.dim(0).extent()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<double>(b(static_cast<int>(i)));
    }
    return v;
}

double relativeRms(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

void expectInvalid(const char *what, const auto &fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    } catch (...) {
        check(false, what);
        return;
    }
    check(false, what);
}

struct FixedRate {
    double ratio;
    int p = 0, q = 0;
};

// Locate intervals directly using an integer product or the sign of the
// binary64 residual. This reference uses neither a reciprocal nor a table.
std::vector<double> fixedReference(const std::vector<double> &x, FixedRate rate, int taps,
                                   vdsp::SincPadding pad) {
    const auto window = kaiserWindow(taps);
    const auto residual = [&](int o, int i) {
        return rate.p ? double(int64_t(o) * rate.q - int64_t(i) * rate.p)
                      : std::fma(-double(i), rate.ratio, double(o));
    };
    std::vector<double> y;
    int i = 0;
    const int n = static_cast<int>(x.size());
    for (int o = 0; residual(o, n) < 0; ++o) {
        while (i + 1 < n && residual(o, i + 1) >= 0) ++i;
        const double phase = residual(o, i) / (rate.p ? rate.p : rate.ratio);
        y.push_back(directSample(x, window, i, phase, pad));
    }
    return y;
}

void testTableDivider() {
    using namespace vdsp::detail::sinc_resample;
    constexpr uint32_t limit = std::numeric_limits<int32_t>::max();
    std::mt19937 rng(147);
    for (uint32_t p = 1; p <= kMaxFactor; ++p) {
        const auto [magic, shift] = tableDivider(p);
        const auto verify = [&](uint32_t x) {
            const uint32_t high = (uint64_t(x) * magic) >> 32;
            const uint32_t quotient = p == 1 ? x : (high >> shift);
            check(quotient == x / p, "table divider matches unsigned division");
        };
        for (uint32_t x : {0u, 1u, p - 1, p, p + 1, limit - limit % p, limit - 1, limit})
            verify(x);
        for (int i = 0; i < 1024; ++i) {
            const uint32_t x = rng() & limit;
            const uint32_t multiple = x - x % p;
            verify(x);
            verify(multiple);
            if (multiple) verify(multiple - 1);
            if (multiple < limit) verify(multiple + 1);
        }
    }
    std::printf("Table division checked all %d divisors with boundary and random inputs\n", kMaxFactor);
}

void testFixedPlanning() {
    using vdsp::sinc_resample_input_length;
    using vdsp::sinc_resample_output_length;
    constexpr std::size_t limit = std::numeric_limits<int32_t>::max();
    check(sinc_resample_output_length(44100, 48000.0 / 44100) == 48000 &&
              sinc_resample_output_length(48000, 44100.0 / 48000) == 44100,
          "standard audio pairs recover exact lengths");
    check(sinc_resample_output_length(1, std::numeric_limits<double>::denorm_min()) == 1 &&
              sinc_resample_input_length(1, std::numeric_limits<double>::denorm_min()) == 1,
          "subnormal ratio produces one output");
    check(sinc_resample_output_length(limit, 1) == limit &&
              sinc_resample_input_length(limit, 1) == limit,
          "INT32_MAX is inclusive");
    for (int q : {1, 3, 147, 160, 4095, 4096}) {
        for (int p = 1; p <= 4096; p += 7) {
            const double r = double(p) / q;
            check(sinc_resample_output_length(q, r) == std::size_t(p), "bounded fraction is recovered");
            const double above = std::nextafter(r, std::numeric_limits<double>::infinity());
            check(sinc_resample_output_length(q, above) == std::size_t(p + 1) &&
                      sinc_resample_input_length(p + 1, above) <= std::size_t(q),
                  "one ULP above a fraction is never snapped");
        }
    }
    std::mt19937 rng(38);
    for (int trial = 0; trial < 10000; ++trial) {
        const double rate = std::uniform_real_distribution<double>(0.05, 4)(rng);
        const std::size_t m = 1 + rng() % 100000000;
        const auto n = sinc_resample_input_length(m, rate);
        check(sinc_resample_output_length(n, rate) >= m &&
                  (n == 1 || sinc_resample_output_length(n - 1, rate) < m),
              "fixed clock gives the minimal input prefix");
    }
    for (auto n : {std::size_t(0), limit + 1, std::numeric_limits<std::size_t>::max()}) {
        expectInvalid("invalid input length", [&] { sinc_resample_output_length(n, 1.0); });
        expectInvalid("invalid requested length", [&] { sinc_resample_input_length(n, 1.0); });
    }
    for (double rate : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
        expectInvalid("invalid fixed ratio", [&] { sinc_resample_output_length(2, rate); });
        expectInvalid("invalid fixed inverse", [&] { sinc_resample_input_length(2, rate); });
    }
    for (double rate : {2.0, std::nextafter(1.0, 2.0), std::numeric_limits<double>::max()})
        expectInvalid("output overflow", [&] { sinc_resample_output_length(limit, rate); });
    for (double rate : {0.5, 1e-300})
        expectInvalid("input overflow", [&] { sinc_resample_input_length(limit, rate); });
}

template<typename T> void testFixed(double tolerance) {
    double tableWorst = 0, farrowWorst = 0;
    const auto compare = [&](int n, FixedRate rate, int taps) {
        const auto x = bufferOf<T>(makeSignal(n, 47 + taps));
        const auto planned = vdsp::sinc_resample_output_length(n, rate.ratio);
        for (auto pad : {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
            const auto y = vdsp::sinc_resample(x, rate.ratio, taps, pad);
            const auto ref = fixedReference(toDouble(x), rate, taps, pad);
            check(planned == ref.size() && planned == static_cast<std::size_t>(y.width()),
                  "fixed output length is independent of taps");
            check(y.data() != x.data() && !y.device_dirty(), "fixed output owns host storage");
            const auto err = relativeRms(toDouble(y), ref);
            auto &worst = rate.p && rate.p * taps <= 4000000 ? tableWorst : farrowWorst;
            worst = std::max(worst, err);
            check(err < tolerance, "fixed output matches direct reference");
            if (!(err < tolerance))
                std::printf("  ratio=%.17g n=%d taps=%d pad=%d err=%.3e\n", rate.ratio, n, taps,
                            int(pad), err);
        }
    };
    for (int taps : {2, 3, 16, 24, 31, 40, 48, 63, 64, 255, 256}) {
        compare(600, {147.0 / 160, 147, 160}, taps);
        compare(600, {160.0 / 147, 160, 147}, taps);
        compare(600, {std::sqrt(2.0)}, taps);
        compare(27, {std::nextafter(1.0, 0.0)}, taps);
        compare(27, {std::nextafter(1.0, 2.0)}, taps);
    }
    compare(100000, {std::sqrt(0.5)}, 3);
    // The last numerator exceeds INT32_MAX. Exercise the two-quotient path.
    compare(530000, {4095.0 / 4096, 4095, 4096}, 2);
    compare(31, {1.0 / 3, 1, 3}, 24);
    compare(11, {4097.0 / 4096}, 32);
    compare(1, {3.2, 16, 5}, 16383);
    compare(1, {std::sqrt(5.0)}, 16384);
    for (int taps : {31, 16384}) compare(7, {257.0 / 256, 257, 256}, taps);
    for (int taps : {976, 977}) compare(17, {4096.0 / 4095, 4096, 4095}, taps);
    std::printf("CPU f%zu fixed max relative RMS table %.3e Farrow %.3e (limit %.1e)\n", sizeof(T) * 8,
                tableWorst, farrowWorst, tolerance);
    auto x = bufferOf<T>(makeSignal(513, 88));
    x(0) = -T(0);
    x(256) = -T(0);
    x(512) = std::numeric_limits<T>::quiet_NaN();
    for (int taps : {64, 16384}) {
        const auto y = vdsp::sinc_resample(x, 257.0 / 256, taps);
        for (int i = 0; i < 3; ++i)
            check(std::memcmp(&x(i * 256), &y(i * 257), sizeof(T)) == 0,
                  "phase zero preserves signed zero and NaN bits on both paths");
    }
    const auto y = vdsp::sinc_resample(x, 1.0, 63);
    check(std::memcmp(x.data(), y.data(), sizeof(T) * x.width()) == 0, "fixed identity");
    auto binary = bufferOf<T>(makeSignal(4097, 39));
    binary(4096) = -T(0);
    const auto hit = vdsp::sinc_resample(binary, 4097.0 / 4096, 40);
    check(std::memcmp(&binary(4096), &hit(4097), sizeof(T)) == 0,
          "noncompact binary ratio preserves exact nonzero clock hits");
    x.fill(T(0.37));
    for (auto pad : {vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
        for (auto rate : {0.75, std::sqrt(2.0)}) {
            const auto dc = vdsp::sinc_resample(x, rate, 64, pad);
            for (int i = 0; i < dc.width(); ++i)
                check(std::abs(dc(i) - x(0)) < tolerance, "fixed DC preserved");
        }
    }
    expectInvalid("bad fixed rate", [&] { vdsp::sinc_resample(x, 0.0, 3); });
    expectInvalid("bad fixed tap count", [&] { vdsp::sinc_resample(x, 0.5, 16385); });
    expectInvalid("empty fixed input",
                  [&] { vdsp::sinc_resample(Halide::Runtime::Buffer<T>(0), 1.0, 2); });
    auto strided = x.copy();
    strided.raw_buffer()->dim[0].stride = 2;
    expectInvalid("strided fixed input", [&] { vdsp::sinc_resample(strided, 1.0, 2); });
    x.set_host_dirty(false);
    x.set_device_dirty();
    expectInvalid("stale fixed input", [&] { vdsp::sinc_resample(x, 1.0, 2); });
}

template<typename T> void testAgainstReference(double tolerance) {
    double worst = 0;
    const int tapList[] = {2, 3, 4, 16, 24, 31, 32, 40, 48, 63, 64, 128, 255, 256};
    const vdsp::SincPadding pads[] = {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad,
                                      vdsp::CircularPad};
    for (int taps : tapList) {
        for (int mode = 0; mode < 3; ++mode) {
            const std::size_t n = mode == 1 ? 19 : 600;
            const auto xb = bufferOf<T>(makeSignal(n, static_cast<unsigned>(100 + taps + mode)));
            const auto ratios = makeRatios<T>(n, mode);
            const auto rb = bufferOf<T>(ratios);
            for (auto pad : pads) {
                const auto expected = reference(toDouble(xb), ratios, taps, pad);
                const auto y = vdsp::sinc_resample(xb, rb, taps, pad);
                check(static_cast<std::size_t>(y.width()) == expected.size(),
                      "output length matches reference");
                check(vdsp::sinc_resample_output_length(rb) == expected.size(),
                      "output_length helper matches output extent");
                const double err = relativeRms(toDouble(y), expected);
                worst = std::max(worst, err);
                check(err < tolerance, "variable rate matches direct reference");
                if (!(err < tolerance)) {
                    std::printf("  FAIL detail: taps=%d mode=%d pad=%d err=%.3e tol=%.1e\n", taps, mode,
                                static_cast<int>(pad), err, tolerance);
                }
            }
        }
    }
    // Single-sample edge case L == 1 across all padding modes and large taps.
    for (auto pad : pads) {
        Halide::Runtime::Buffer<T> x1(1), r1(1);
        x1(0) = static_cast<T>(0.75);
        r1(0) = static_cast<T>(3.2);
        const auto y1 = vdsp::sinc_resample(x1, r1, 16384, pad);
        check(y1.width() == 4, "L=1 r=3.2 produces ceil(3.2)=4 samples");
        const auto exp1 = reference<T>({static_cast<double>(x1(0))}, {r1(0)}, 16384, pad);
        const double err = relativeRms(toDouble(y1), exp1);
        worst = std::max(worst, err);
        check(err < tolerance, "L=1 matches reference");
    }
    std::printf("CPU %s max relative RMS %.3e (limit %.1e)\n",
                std::is_same_v<T, float> ? "float" : "double", worst, tolerance);
}

template<typename T> void testMatchesFixedRate(double tolerance) {
    const auto x = bufferOf<T>(makeSignal(800, 501));
    Halide::Runtime::Buffer<T> ratios(x.width());
    for (double rate : {0.625, 1.25, 1.5, 2.0}) {
        ratios.fill(static_cast<T>(rate));
        for (int taps : {2, 31, 64}) {
            const auto variable = vdsp::sinc_resample(x, ratios, taps);
            const auto fixed = vdsp::sinc_resample(x, rate, taps);
            check(relativeRms(toDouble(variable), toDouble(fixed)) < tolerance,
                  "dyadic rates agree across clocks");
        }
    }
}

template<typename T> void testIdentityAndDc(double dcTol) {
    auto sig = makeSignal(129, 77);
    sig[0] = -0.0;
    const auto xb = bufferOf<T>(sig);
    Halide::Runtime::Buffer<T> r1(129), r2(129);
    r1.fill(static_cast<T>(1.0));
    r2.fill(static_cast<T>(2.0));

    for (int taps : {16, 63, 64}) {
        for (auto pad : {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
            const auto y1 = vdsp::sinc_resample(xb, r1, taps, pad);
            check(y1.data() != xb.data() && !y1.device_dirty(), "output owns current host storage");
            bool exact1 = (y1.width() == 129);
            for (int i = 0; i < 129; ++i) {
                exact1 = exact1 && std::memcmp(&y1(i), &xb(i), sizeof(T)) == 0;
            }
            check(exact1, "ratio=1 reproduces input bit-exactly for odd/even taps");

            const auto y2 = vdsp::sinc_resample(xb, r2, taps, pad);
            bool exact2 = (y2.width() == 258);
            for (int i = 0; i < 129; ++i) {
                exact2 = exact2 && std::memcmp(&y2(2 * i), &xb(i), sizeof(T)) == 0;
            }
            check(exact2, "ratio=2 reproduces integer samples bit-exactly");
        }
    }

    // DC preservation across the entire buffer (including boundaries) for Clamp/Reflect/Circular.
    Halide::Runtime::Buffer<T> dc(97);
    dc.fill(static_cast<T>(0.37));
    const auto rSweep = bufferOf<T>(makeRatios<T>(97, 0));
    for (auto pad : {vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
        const auto y = vdsp::sinc_resample(dc, rSweep, 64, pad);
        double worst = 0.0;
        for (int o = 0; o < y.width(); ++o) {
            worst = std::max(worst, std::abs(static_cast<double>(y(o)) - static_cast<double>(dc(0))));
        }
        check(worst < dcTol, "Clamp/Reflect/Circular preserve constant DC everywhere");
    }
}

template<typename T> void testLengthHelpers() {
    const auto ratios = makeRatios<T>(250, 0);
    const auto rb = bufferOf<T>(ratios);
    const std::size_t totalOut = vdsp::sinc_resample_output_length(rb);
    check(totalOut >= 1, "totalOut positive");

    // Check that the requested prefix is minimal.
    for (std::size_t m :
         {std::size_t{1}, std::size_t{2}, std::size_t{17}, totalOut / 2, totalOut - 1, totalOut}) {
        if (m == 0 || m > totalOut) continue;
        const std::size_t lIn = vdsp::sinc_resample_input_length(rb, m);
        check(lIn >= 1 && lIn <= ratios.size(), "input_length within bounds");

        const int len = static_cast<int>(lIn);
        check(vdsp::sinc_resample_output_length(rb.cropped(0, 0, len)) >= m,
              "prefix of input_length produces at least m outputs");
        if (len > 1) {
            check(vdsp::sinc_resample_output_length(rb.cropped(0, 0, len - 1)) < m,
                  "input_length - 1 produces fewer than m outputs");
        }
    }

    if constexpr (std::is_same_v<T, double>) {
        Halide::Runtime::Buffer<double> r48to44(48000);
        r48to44.fill(44100.0 / 48000.0);
        check(vdsp::sinc_resample_output_length(r48to44) == 44100,
              "compensated double sum of 48000 * (44100/48000) gives exact 44100");
        // Output index 44099 lands at 44099 / 0.91875 = 47998.91, requiring 47999 input samples.
        check(vdsp::sinc_resample_input_length(r48to44, 44100) == 47999,
              "input_length for 44100 outputs at 44100/48000 gives minimal prefix 47999");
    }
}

template<typename T> void testConcurrency() {
    const auto sig = makeSignal(512, 99);
    const auto xb = bufferOf<T>(sig);
    const auto rb = bufferOf<T>(makeRatios<T>(512, 0));
    const auto ref32 = vdsp::sinc_resample(xb, rb, 32, vdsp::ReflectPad);
    const auto ref64 = vdsp::sinc_resample(xb, rb, 64, vdsp::CircularPad);

    const auto table = vdsp::sinc_resample(xb, 1.25, 31);
    const auto farrow = vdsp::sinc_resample(xb, std::sqrt(2.0), 32);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid] {
            for (int iter = 0; iter < 6; ++iter) {
                const bool use64 = ((tid + iter) % 2) == 0;
                const auto fixed = use64 ? vdsp::sinc_resample(xb, 1.25, 31)
                                         : vdsp::sinc_resample(xb, std::sqrt(2.0), 32);
                const auto &fixedRef = use64 ? table : farrow;
                if (fixed.width() != fixedRef.width() ||
                    std::memcmp(fixed.data(), fixedRef.data(), sizeof(T) * fixed.width()))
                    ok = false;
                const auto y = use64 ? vdsp::sinc_resample(xb, rb, 64, vdsp::CircularPad)
                                     : vdsp::sinc_resample(xb, rb, 32, vdsp::ReflectPad);
                const auto &ref = use64 ? ref64 : ref32;
                if (y.width() != ref.width()) {
                    ok = false;
                    return;
                }
                for (int i = 0; i < y.width(); ++i) {
                    if (y(i) != ref(i)) {
                        ok = false;
                        return;
                    }
                }
            }
        });
    }
    for (auto &th : threads) th.join();
    check(ok, "concurrent calls across tap counts are deterministic");
}

template<typename T> void testErrors() {
    Halide::Runtime::Buffer<T> x(32), r(32);
    x.fill(static_cast<T>(0.2));
    r.fill(static_cast<T>(1.0));

    expectInvalid("taps=0 rejected", [&] { vdsp::sinc_resample(x, r, 0); });
    expectInvalid("taps=1 rejected", [&] { vdsp::sinc_resample(x, r, 1); });
    expectInvalid("taps>16384 rejected", [&] { vdsp::sinc_resample(x, r, 16385); });
    expectInvalid("invalid padding rejected",
                  [&] { vdsp::sinc_resample(x, r, 16, static_cast<vdsp::SincPadding>(99)); });
    expectInvalid("mismatched x/ratios length rejected", [&] {
        Halide::Runtime::Buffer<T> rShort(16);
        rShort.fill(static_cast<T>(1.0));
        vdsp::sinc_resample(x, rShort, 16);
    });
    for (const T bad :
         {T{0}, T{-0.5}, std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity()}) {
        auto invalid = r.copy();
        invalid(31) = bad;
        expectInvalid("invalid ratio rejected", [&] { vdsp::sinc_resample(x, invalid, 16); });
        expectInvalid("output length checks ratios",
                      [&] { vdsp::sinc_resample_output_length(invalid); });
        expectInvalid("input length checks suffix",
                      [&] { vdsp::sinc_resample_input_length(invalid, 1); });
    }
    expectInvalid("undefined signal rejected",
                  [&] { vdsp::sinc_resample(Halide::Runtime::Buffer<T>{}, r, 16); });
    expectInvalid("empty ratios rejected",
                  [&] { vdsp::sinc_resample_output_length(Halide::Runtime::Buffer<T>(0)); });
    expectInvalid("output overflow > INT32_MAX rejected", [&] {
        Halide::Runtime::Buffer<T> xSmall(4), rHuge(4);
        xSmall.fill(static_cast<T>(0.1));
        rHuge.fill(static_cast<T>(1e9));
        vdsp::sinc_resample(xSmall, rHuge, 8);
    });
    expectInvalid("input length rejects overflow after the requested prefix", [&] {
        Halide::Runtime::Buffer<T> huge(2);
        huge(0) = 1;
        huge(1) = std::numeric_limits<T>::max();
        vdsp::sinc_resample_input_length(huge, 1);
    });
    expectInvalid("stale CPU signal rejected", [&] {
        auto stale = x.copy();
        stale.set_host_dirty(false);
        stale.set_device_dirty();
        vdsp::sinc_resample(stale, r, 8);
    });
    expectInvalid("non-zero min x rejected", [&] {
        Halide::Runtime::Buffer<T> shifted(32);
        shifted.fill(static_cast<T>(0.1));
        shifted.set_min(1);
        vdsp::sinc_resample(shifted, r, 16);
    });
    expectInvalid("2D x rejected", [&] {
        Halide::Runtime::Buffer<T> x2d(32, 1);
        x2d.fill(static_cast<T>(0.1));
        vdsp::sinc_resample(x2d, r, 16);
    });
    expectInvalid("device_dirty ratios rejected", [&] {
        Halide::Runtime::Buffer<T> rDirty(32);
        rDirty.fill(static_cast<T>(1.0));
        rDirty.set_host_dirty(false);
        rDirty.set_device_dirty();
        vdsp::sinc_resample_output_length(rDirty);
    });
    expectInvalid("input_length outputs=0 rejected", [&] { vdsp::sinc_resample_input_length(r, 0); });
    expectInvalid("input_length outputs exceeding capacity rejected",
                  [&] { vdsp::sinc_resample_input_length(r, 33); });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid("GPU double rejected",
                      [&] { vdsp::sinc_resample(x, r, 16, vdsp::ZeroPad, vdsp::Backend::Cuda); });
    }
}

int testGpu() {
    int tested = 0;
    for (auto backend : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) {
            continue;
        }
        ++tested;
        const auto *device = vdsp::device_interface(backend);
        for (int taps : {32, 63, 64, 128}) {
            for (auto pad : {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
                const auto sig = makeSignal(1024, static_cast<unsigned>(300 + taps));
                const auto ratios = makeRatios<float>(sig.size(), 0);
                auto x = bufferOf<float>(sig);
                const auto r = bufferOf<float>(ratios);
                const auto expected = reference(toDouble(x), ratios, taps, pad);

                expectInvalid("GPU rejects implicit upload",
                              [&] { vdsp::sinc_resample(x, r, taps, pad, backend); });
                expectInvalid("fixed GPU rejects implicit upload",
                              [&] { vdsp::sinc_resample(x, 1.25, taps, pad, backend); });
                if (x.copy_to_device(device)) {
                    throw std::runtime_error("GPU upload failed");
                }
                for (FixedRate rate : {FixedRate{147.0 / 160, 147, 160}, FixedRate{std::sqrt(2.0)}}) {
                    auto fixed = vdsp::sinc_resample(x, rate.ratio, taps, pad, backend);
                    check(fixed.device_dirty() && fixed.raw_buffer()->device != 0,
                          "fixed output stays on GPU");
                    if (fixed.copy_to_host()) throw std::runtime_error("GPU download failed");
                    check(relativeRms(toDouble(fixed), fixedReference(toDouble(x), rate, taps, pad)) <
                              1e-4,
                          "GPU fixed rate matches reference");
                }
                auto y = vdsp::sinc_resample(x, r, taps, pad, backend);
                check(y.device_dirty() && y.raw_buffer()->device != 0,
                      "GPU output stays device-resident");
                check(static_cast<std::size_t>(y.width()) == expected.size(),
                      "GPU output length matches");
                if (y.copy_to_host()) {
                    throw std::runtime_error("GPU download failed");
                }
                check(relativeRms(toDouble(y), expected) < 1e-4, "GPU matches reference");
            }
        }
    }
    if (!tested) {
        std::printf("SKIP: no GPU backend built\n");
        return 77;
    }
    std::printf("GPU tests: %d backend(s), %d failure(s)\n", tested, g_failures);
    return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        return testGpu();
    }
    testTableDivider();
    testFixedPlanning();
    testFixed<float>(1e-5);
    testFixed<double>(1e-9);
    testAgainstReference<float>(1e-5);
    testAgainstReference<double>(1e-9);
    testMatchesFixedRate<float>(1e-5);
    testMatchesFixedRate<double>(1e-9);
    testIdentityAndDc<float>(1e-5);
    testIdentityAndDc<double>(1e-11);
    testLengthHelpers<float>();
    testLengthHelpers<double>();
    testConcurrency<float>();
    testConcurrency<double>();
    testErrors<float>();
    testErrors<double>();
    if (g_failures) {
        std::printf("CPU tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("CPU tests: all passed\n");
    return 0;
}
