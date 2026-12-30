// Compare both kernels with direct double-precision Kaiser-sinc evaluation.
#include "vdsp/interp.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"
#include "core/utils/divider.hpp"
#include "ops/interp/weights.hpp"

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

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::interp::Padding;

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
        if (term <= sum * 1e-17) break;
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

double readPadded(const std::vector<double> &x, int rel, Padding pad) {
    const int n = static_cast<int>(x.size());
    if (rel >= 0 && rel < n) return x[rel];
    switch (pad) {
    case Padding::ZeroPad:
        return 0.0;
    case Padding::ClampPad:
        return x[std::clamp(rel, 0, n - 1)];
    case Padding::ReflectPad: {
        if (n <= 1) return x[0];
        const long long p = 2LL * (n - 1);
        const long long m = ((static_cast<long long>(rel) % p) + p) % p;
        const long long idx = m < n ? m : (p - m);
        return x[idx];
    }
    case Padding::CircularPad: {
        const long long nl = n;
        const long long idx = ((static_cast<long long>(rel) % nl) + nl) % nl;
        return x[idx];
    }
    }
    return 0.0;
}

double directSample(const std::vector<double> &x, const std::vector<double> &window, int i, double phase,
                    Padding pad) {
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
                              Padding pad) {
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
        while (i + 1 < n && phi[i + 1] <= target) ++i;
        const double phase = (target - phi[i]) / ratiosT[i];
        y[o] = directSample(x, window, i, phase, pad);
    }
    return y;
}

std::vector<double> makeSignal(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> x(n);
    for (auto &v : x) v = 0.05 * dist(rng);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] += 0.4 * std::sin(2.0 * pi * 0.031 * i) + 0.25 * std::cos(2.0 * pi * 0.077 * i);
    }
    return x;
}

template<typename T>
std::vector<T> makeRatios(std::size_t n, int mode) {
    std::vector<T> r(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double frac = static_cast<double>(i) / n;
        double val = 1.0;
        if (mode == 0) val = 1.0 + 0.45 * std::sin(2.0 * pi * 3.0 * frac);
        else if (mode == 1) val = (i < n / 2) ? 0.45 : 2.15;
        else val = 44100.0 / 48000.0;
        r[i] = static_cast<T>(val);
    }
    return r;
}

template<typename T, typename U>
Buffer<T> bufferOf(const std::vector<U> &v) {
    Buffer<T> b(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) b[i] = static_cast<T>(v[i]);
    return b;
}

template<typename T>
std::vector<double> toDouble(const Buffer<T> &b) {
    std::vector<double> v(b.size());
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<double>(b[i]);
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

std::vector<double> fixedReference(const std::vector<double> &x, FixedRate rate, int taps,
                                   Padding pad) {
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
    constexpr int kMaxFactor = 4096;
    constexpr uint32_t limit = std::numeric_limits<int32_t>::max();
    std::mt19937 rng(147);
    for (uint32_t p = 1; p <= kMaxFactor; ++p) {
        const auto [magic, shift] = vdsp::detail::make_divider(p);
        const auto verify = [&](uint32_t x) {
            const uint32_t high = (uint64_t(x) * magic) >> 32;
            const uint32_t quotient = p == 1 ? x : (high >> shift);
            check(quotient == x / p, "table divider matches unsigned division");
        };
        for (uint32_t x : {0u, 1u, p - 1, p, p + 1, limit - limit % p, limit - 1, limit}) verify(x);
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
    using vdsp::interp::calc_input_length;
    using vdsp::interp::calc_output_length;
    constexpr std::size_t limit = std::numeric_limits<int32_t>::max();
    check(calc_output_length(44100, 48000.0 / 44100) == 48000 &&
              calc_output_length(48000, 44100.0 / 48000) == 44100,
          "standard audio pairs recover exact lengths");
    check(calc_output_length(1, std::numeric_limits<double>::denorm_min()) == 1 &&
              calc_input_length(1, std::numeric_limits<double>::denorm_min()) == 1,
          "subnormal ratio produces one output");
    check(calc_output_length(limit, 1) == limit && calc_input_length(limit, 1) == limit,
          "INT32_MAX is inclusive");
    for (int q : {1, 3, 147, 160, 4095, 4096}) {
        for (int p = 1; p <= 4096; p += 7) {
            const double r = double(p) / q;
            check(calc_output_length(q, r) == std::size_t(p), "bounded fraction is recovered");
            const double above = std::nextafter(r, std::numeric_limits<double>::infinity());
            check(calc_output_length(q, above) == std::size_t(p + 1) &&
                      calc_input_length(p + 1, above) <= std::size_t(q),
                  "one ULP above a fraction is never snapped");
        }
    }
    std::mt19937 rng(38);
    for (int trial = 0; trial < 10000; ++trial) {
        const double rate = std::uniform_real_distribution<double>(0.05, 4)(rng);
        const std::size_t m = 1 + rng() % 100000000;
        const auto n = calc_input_length(m, rate);
        check(calc_output_length(n, rate) >= m && (n == 1 || calc_output_length(n - 1, rate) < m),
              "fixed clock gives the minimal input prefix");
    }
    for (auto n : {std::size_t(0), limit + 1, std::numeric_limits<std::size_t>::max()}) {
        expectInvalid("invalid input length", [&] { (void)calc_output_length(n, 1.0); });
        expectInvalid("invalid requested length", [&] { (void)calc_input_length(n, 1.0); });
    }
    for (double rate : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
        expectInvalid("invalid fixed ratio", [&] { (void)calc_output_length(2, rate); });
        expectInvalid("invalid fixed inverse", [&] { (void)calc_input_length(2, rate); });
    }
    for (double rate : {2.0, std::nextafter(1.0, 2.0), std::numeric_limits<double>::max()})
        expectInvalid("output overflow", [&] { (void)calc_output_length(limit, rate); });
    for (double rate : {0.5, 1e-300})
        expectInvalid("input overflow", [&] { (void)calc_input_length(limit, rate); });
}

template<typename T>
void testFixed(double tolerance) {
    double tableWorst = 0, farrowWorst = 0;
    const auto compare = [&](int n, FixedRate rate, int taps) {
        const auto x = bufferOf<T>(makeSignal(n, 47 + taps));
        const auto planned = vdsp::interp::calc_output_length(n, rate.ratio);
        for (auto pad : {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
            const auto y = vdsp::interp::sinc(x, rate.ratio, taps, pad);
            const auto ref = fixedReference(toDouble(x), rate, taps, pad);
            check(planned == ref.size() && planned == y.size(),
                  "fixed output length is independent of taps");
            check(y.data() != x.data() && !y.device_dirty(), "fixed output owns host storage");
            const auto err = relativeRms(toDouble(y), ref);
            auto &worst = rate.p && rate.p * taps <= 4000000 ? tableWorst : farrowWorst;
            worst = std::isfinite(err) ? std::max(worst, err) : err;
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
    x[0] = -T(0);
    x[256] = -T(0);
    x[512] = std::numeric_limits<T>::quiet_NaN();
    for (int taps : {64, 16384}) {
        const auto y = vdsp::interp::sinc(x, 257.0 / 256, taps);
        for (int i = 0; i < 3; ++i)
            check(y.size() > std::size_t(i * 257) &&
                      std::memcmp(&x[i * 256], &y[i * 257], sizeof(T)) == 0,
                  "phase zero preserves signed zero and NaN bits on both paths");
    }
    const auto y = vdsp::interp::sinc(x, 1.0, 63);
    check(y.size() == x.size() && std::memcmp(x.data(), y.data(), sizeof(T) * x.size()) == 0,
          "fixed identity");
    auto binary = bufferOf<T>(makeSignal(4097, 39));
    binary[4096] = -T(0);
    const auto hit = vdsp::interp::sinc(binary, 4097.0 / 4096, 40);
    check(hit.size() > 4097 && std::memcmp(&binary[4096], &hit[4097], sizeof(T)) == 0,
          "noncompact binary ratio preserves exact nonzero clock hits");
    x.fill(T(0.37));
    for (auto pad : {Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
        for (auto rate : {0.75, std::sqrt(2.0)}) {
            const auto dc = vdsp::interp::sinc(x, rate, 64, pad);
            check(dc.size() == vdsp::interp::calc_output_length(x.size(), rate), "fixed DC length");
            for (std::size_t i = 0; i < dc.size(); ++i)
                check(std::abs(dc[i] - x[0]) < tolerance, "fixed DC preserved");
        }
    }
    expectInvalid("bad fixed rate", [&] { (void)vdsp::interp::sinc(x, 0.0, 3); });
    expectInvalid("bad fixed tap count", [&] { (void)vdsp::interp::sinc(x, 0.5, 16385); });
}

template<typename T>
void testAgainstReference(double tolerance) {
    double worst = 0;
    const int tapList[] = {2, 3, 4, 16, 24, 31, 32, 40, 48, 63, 64, 128, 255, 256};
    const Padding pads[] = {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad,
                            Padding::CircularPad};
    for (int taps : tapList) {
        for (int mode = 0; mode < 3; ++mode) {
            const std::size_t n = mode == 1 ? 19 : 600;
            const auto xb = bufferOf<T>(makeSignal(n, static_cast<unsigned>(100 + taps + mode)));
            const auto ratios = makeRatios<T>(n, mode);
            const auto rb = bufferOf<T>(ratios);
            for (auto pad : pads) {
                const auto expected = reference(toDouble(xb), ratios, taps, pad);
                const auto y = vdsp::interp::sinc(xb, rb, taps, pad);
                check(y.size() == expected.size(), "output length matches reference");
                check(vdsp::interp::calc_output_length(rb) == expected.size(),
                      "output_length helper matches output extent");
                const double err = relativeRms(toDouble(y), expected);
                worst = std::isfinite(err) ? std::max(worst, err) : err;
                check(err < tolerance, "variable rate matches direct reference");
                if (!(err < tolerance)) {
                    std::printf("  FAIL detail: taps=%d mode=%d pad=%d err=%.3e tol=%.1e\n", taps, mode,
                                static_cast<int>(pad), err, tolerance);
                }
            }
        }
    }
    for (auto pad : pads) {
        Buffer<T> x1{static_cast<T>(0.75)}, r1{static_cast<T>(3.2)};
        const auto y1 = vdsp::interp::sinc(x1, r1, 16384, pad);
        check(y1.size() == 4, "L=1 r=3.2 produces ceil(3.2)=4 samples");
        const auto exp1 = reference<T>({static_cast<double>(x1[0])}, {r1[0]}, 16384, pad);
        const double err = relativeRms(toDouble(y1), exp1);
        worst = std::isfinite(err) ? std::max(worst, err) : err;
        check(err < tolerance, "L=1 matches reference");
    }
    std::printf("CPU %s max relative RMS %.3e (limit %.1e)\n",
                std::is_same_v<T, float> ? "float" : "double", worst, tolerance);
}

template<typename T>
void testMatchesFixedRate(double tolerance) {
    const auto x = bufferOf<T>(makeSignal(800, 501));
    Buffer<T> ratios(x.size());
    for (double rate : {0.625, 1.25, 1.5, 2.0}) {
        ratios.fill(static_cast<T>(rate));
        for (int taps : {2, 31, 64}) {
            const auto variable = vdsp::interp::sinc(x, ratios, taps);
            const auto fixed = vdsp::interp::sinc(x, rate, taps);
            check(relativeRms(toDouble(variable), toDouble(fixed)) < tolerance,
                  "dyadic rates agree across clocks");
        }
    }
}

template<typename T>
void testIdentityAndDc(double dcTol) {
    auto sig = makeSignal(129, 77);
    sig[0] = -0.0;
    const auto xb = bufferOf<T>(sig);
    Buffer<T> r1(129, static_cast<T>(1.0)), r2(129, static_cast<T>(2.0));

    for (int taps : {16, 63, 64}) {
        for (auto pad : {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
            const auto y1 = vdsp::interp::sinc(xb, r1, taps, pad);
            check(y1.data() != xb.data() && !y1.device_dirty(), "output owns current host storage");
            bool exact1 = (y1.size() == 129);
            for (std::size_t i = 0; i < 129; ++i) {
                exact1 = exact1 && std::memcmp(&y1[i], &xb[i], sizeof(T)) == 0;
            }
            check(exact1, "ratio=1 reproduces input bit-exactly for odd/even taps");

            const auto y2 = vdsp::interp::sinc(xb, r2, taps, pad);
            bool exact2 = (y2.size() == 258);
            for (std::size_t i = 0; i < 129; ++i) {
                exact2 = exact2 && std::memcmp(&y2[2 * i], &xb[i], sizeof(T)) == 0;
            }
            check(exact2, "ratio=2 reproduces integer samples bit-exactly");
        }
    }

    Buffer<T> dc(97, static_cast<T>(0.37));
    const auto rSweep = bufferOf<T>(makeRatios<T>(97, 0));
    for (auto pad : {Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
        const auto y = vdsp::interp::sinc(dc, rSweep, 64, pad);
        check(y.size() == vdsp::interp::calc_output_length(rSweep), "DC output length");
        for (const auto value : y) {
            check(std::abs(static_cast<double>(value) - dc[0]) < dcTol,
                  "Clamp/Reflect/Circular preserve constant DC everywhere");
        }
    }
}

template<typename T>
void testLengthHelpers() {
    const auto ratios = makeRatios<T>(250, 0);
    const auto rb = bufferOf<T>(ratios);
    const std::size_t totalOut = vdsp::interp::calc_output_length(rb);
    check(totalOut >= 1, "totalOut positive");

    for (std::size_t m :
         {std::size_t{1}, std::size_t{2}, std::size_t{17}, totalOut / 2, totalOut - 1, totalOut}) {
        if (m == 0 || m > totalOut) continue;
        const std::size_t lIn = vdsp::interp::calc_input_length(rb, m);
        check(lIn >= 1 && lIn <= ratios.size(), "input_length within bounds");

        Buffer<T> prefix(rb.data(), lIn);
        check(vdsp::interp::calc_output_length(prefix) >= m,
              "prefix of input_length produces at least m outputs");
        if (lIn > 1) {
            Buffer<T> prev(rb.data(), lIn - 1);
            check(vdsp::interp::calc_output_length(prev) < m,
                  "input_length - 1 produces fewer than m outputs");
        }
    }

    if constexpr (std::is_same_v<T, double>) {
        Buffer<double> r48to44(48000, 44100.0 / 48000.0);
        check(vdsp::interp::calc_output_length(r48to44) == 44100,
              "compensated double sum of 48000 * (44100/48000) gives exact 44100");
        check(vdsp::interp::calc_input_length(r48to44, 44100) == 47999,
              "input_length for 44100 outputs at 44100/48000 gives minimal prefix 47999");
    }
}

template<typename T>
void testConcurrency() {
    const auto sig = makeSignal(512, 99);
    const auto xb = bufferOf<T>(sig);
    const auto rb = bufferOf<T>(makeRatios<T>(512, 0));
    const auto ref32 = vdsp::interp::sinc(xb, rb, 32, Padding::ReflectPad);
    const auto ref64 = vdsp::interp::sinc(xb, rb, 64, Padding::CircularPad);

    const auto table = vdsp::interp::sinc(xb, 1.25, 31);
    const auto farrow = vdsp::interp::sinc(xb, std::sqrt(2.0), 32);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid] {
            for (int iter = 0; iter < 6; ++iter) {
                const bool use64 = ((tid + iter) % 2) == 0;
                const auto fixed = use64 ? vdsp::interp::sinc(xb, 1.25, 31)
                                         : vdsp::interp::sinc(xb, std::sqrt(2.0), 32);
                const auto &fixedRef = use64 ? table : farrow;
                if (fixed.size() != fixedRef.size() ||
                    std::memcmp(fixed.data(), fixedRef.data(), sizeof(T) * fixed.size()))
                    ok = false;
                const auto y = use64 ? vdsp::interp::sinc(xb, rb, 64, Padding::CircularPad)
                                     : vdsp::interp::sinc(xb, rb, 32, Padding::ReflectPad);
                const auto &ref = use64 ? ref64 : ref32;
                if (y.size() != ref.size()) {
                    ok = false;
                    return;
                }
                for (std::size_t i = 0; i < y.size(); ++i) {
                    if (y[i] != ref[i]) {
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

template<typename T>
void testErrors() {
    Buffer<T> x(32, static_cast<T>(0.2)), r(32, static_cast<T>(1.0));

    using vdsp::interp::sinc_into;
    Buffer<T> dst(48);
    auto *ptr = dst.data();
    auto fixed = vdsp::interp::sinc(x, 1.5, 16);
    check(&sinc_into(dst, x, 1.5, 16) == &dst && ptr == dst.data(), "reuse destination");
    check(std::equal(dst.begin(), dst.end(), fixed.begin()), "fixed-rate destination values");
    expectInvalid("reject wrong size", [&] { sinc_into(dst, x, r, 16); });
    Buffer<T> aliased{T(0.25), T(1.75), T(0.75), T(1.25)};
    Buffer<T> samples{T(1), T(4), T(2), T(7)};
    auto expected = vdsp::interp::sinc(samples, aliased, 16);
    ptr = samples.data();
    sinc_into(samples, samples, aliased, 16);
    check(ptr == samples.data() && std::equal(samples.begin(), samples.end(), expected.begin()),
          "alias with input");
    expected = vdsp::interp::sinc(samples, aliased, 16);
    ptr = aliased.data();
    sinc_into(aliased, samples, aliased, 16);
    check(ptr == aliased.data() && std::equal(aliased.begin(), aliased.end(), expected.begin()),
          "alias with ratios");
    T data[]{T(1), T(2), T(3), T(4), T(5)};
    Buffer<T> src(data, 4, true), overlap(data + 1, 4, true);
    sinc_into(overlap, src, 1., 8);
    check(data[1] == T(1) && data[4] == T(4), "external view overlap");
    expectInvalid("taps=0 rejected", [&] { (void)vdsp::interp::sinc(x, r, 0); });
    expectInvalid("taps=1 rejected", [&] { (void)vdsp::interp::sinc(x, r, 1); });
    expectInvalid("taps>16384 rejected", [&] { (void)vdsp::interp::sinc(x, r, 16385); });
    for (int value : {99, 256, 257, -1, -256}) {
        expectInvalid("invalid padding rejected",
                      [&] { (void)vdsp::interp::sinc(x, r, 16, static_cast<Padding>(value)); });
    }
    expectInvalid("mismatched x/ratios length rejected", [&] {
        Buffer<T> rShort(16, static_cast<T>(1.0));
        (void)vdsp::interp::sinc(x, rShort, 16);
    });
    for (const T bad :
         {T{0}, T{-0.5}, std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity()}) {
        Buffer<T> invalid(r);
        invalid[31] = bad;
        expectInvalid("invalid ratio rejected", [&] { (void)vdsp::interp::sinc(x, invalid, 16); });
        expectInvalid("output length checks ratios",
                      [&] { (void)vdsp::interp::calc_output_length(invalid); });
        expectInvalid("input length checks suffix",
                      [&] { (void)vdsp::interp::calc_input_length(invalid, 1); });
    }
    expectInvalid("output overflow > INT32_MAX rejected", [&] {
        Buffer<T> xSmall(4, static_cast<T>(0.1)), rHuge(4, static_cast<T>(1e9));
        (void)vdsp::interp::sinc(xSmall, rHuge, 8);
    });
    expectInvalid("input length rejects overflow after the requested prefix", [&] {
        Buffer<T> huge{static_cast<T>(1), std::numeric_limits<T>::max()};
        (void)vdsp::interp::calc_input_length(huge, 1);
    });
    expectInvalid("input_length outputs=0 rejected", [&] { (void)vdsp::interp::calc_input_length(r, 0); });
    expectInvalid("input_length outputs exceeding capacity rejected",
                  [&] { (void)vdsp::interp::calc_input_length(r, 33); });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid("GPU double rejected",
                      [&] { (void)vdsp::interp::sinc(x, r, 16, Padding::ZeroPad, Backend::Cuda); });
    }
}

template<typename T>
void testNumerical(Backend backend, double tolerance) {
    const auto pad = Padding::ReflectPad;
    auto x = numerical::input<T>(numerical::samples);
    auto ratios = numerical::input<T>(numerical::ratios);
    if (backend != Backend::Cpu) {
        Buffer<double> wide(3, 1.);
        wide.copy_to_device(backend);
        expectInvalid("GPU rejects resident double", [&] {
            (void)vdsp::interp::sinc(wide, 1.25, 16, pad, backend);
        });
        x.copy_to_device(backend);
        auto stale = vdsp::interp::sinc(ratios.copy_to_device(backend), 1., 16);
        expectInvalid("GPU rejects stale host ratios", [&] {
            (void)vdsp::interp::sinc(x, stale, 16, pad, backend);
        });
        expectInvalid("CPU rejects stale host signal", [&] {
            (void)vdsp::interp::sinc(stale, 1., 16, pad, Backend::Cpu);
        });
    }
    auto verify = [&](Buffer<T> &result, const auto &expected) {
        if (backend != Backend::Cpu) {
            check(result.device_dirty(), "GPU result stays on device");
            result.copy_to_host();
        }
        check(relativeRms(toDouble(result), {expected.begin(), expected.end()}) < tolerance,
              "sinc vs NumPy");
    };
    Buffer<T> dst(numerical::sinc_table.size(), T(0));
    if (backend != Backend::Cpu) dst.copy_to_device(backend);
    check(&vdsp::interp::sinc_into(dst, x, 1.25, 31, pad) == &dst, "fixed destination");
    verify(dst, numerical::sinc_table);
    auto farrow = vdsp::interp::sinc(x, std::sqrt(2.), 32, pad);
    verify(farrow, numerical::sinc_farrow);
    const auto *data = x.data();
    vdsp::interp::sinc_into(x, x, ratios, 16, pad);
    check(x.data() == data, "variable alias retains storage");
    verify(x, numerical::sinc_variable);
}

int testGpu() {
    int tested = 0;
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        ++tested;
        testNumerical<float>(backend, 1e-4);
        for (int taps : {2, 3, 16384}) {
            Buffer<float> one(1, 0.25f);
            one.copy_to_device(backend);
            auto y = vdsp::interp::sinc(one, 1.5, taps, Padding::ReflectPad);
            y.copy_to_host();
            check(y.size() == 2 && y[0] == 0.25f && std::abs(y[1] - 0.25f) < 1e-4,
                  "GPU one-sample tap limits");
        }
        for (int taps : {32, 63, 64, 128}) {
            for (auto pad : {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
                const auto sig = makeSignal(1024, static_cast<unsigned>(300 + taps));
                const auto ratios = makeRatios<float>(sig.size(), 0);
                auto x = bufferOf<float>(sig);
                const auto r = bufferOf<float>(ratios);
                const auto expected = reference(toDouble(x), ratios, taps, pad);

                expectInvalid("GPU rejects implicit upload",
                              [&] { (void)vdsp::interp::sinc(x, r, taps, pad, backend); });
                expectInvalid("fixed GPU rejects implicit upload",
                              [&] { (void)vdsp::interp::sinc(x, 1.25, taps, pad, backend); });
                x.copy_to_device(backend);
                auto cpu = vdsp::interp::sinc(x, 1.0, taps, pad, Backend::Cpu);
                check(!cpu.has_device_allocation(), "CPU override returns host-only output");
                expectInvalid("GPU rejects host destination", [&] {
                    vdsp::interp::sinc_into(cpu, x, 1.0, taps, pad, backend);
                });
                expectInvalid("CPU rejects uploaded destination", [&] {
                    vdsp::interp::sinc_into(x, x, 1.0, taps, pad, Backend::Cpu);
                });
                cpu.copy_to_device(backend);
                vdsp::interp::sinc_into(cpu, x, 1.0, taps, pad, backend);
                check(cpu.device_dirty(), "GPU destination is device-dirty");
                cpu.copy_to_host();
                check(toDouble(cpu) == toDouble(x), "GPU identity values");
                for (FixedRate rate : {FixedRate{147.0 / 160, 147, 160}, FixedRate{std::sqrt(2.0)}}) {
                    auto fixed = vdsp::interp::sinc(x, rate.ratio, taps, pad, backend);
                    check(fixed.device_dirty() && fixed.has_device_allocation(),
                          "fixed output stays on GPU");
                    fixed.copy_to_host();
                    check(relativeRms(toDouble(fixed), fixedReference(toDouble(x), rate, taps, pad)) < 1e-4,
                          "GPU fixed rate matches reference");
                }
                auto y = vdsp::interp::sinc(x, r, taps, pad, backend);
                check(y.device_dirty() && y.has_device_allocation(),
                      "GPU output stays device-resident");
                check(y.size() == expected.size(), "GPU output length matches");
                y.copy_to_host();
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
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") return testGpu();
    using vdsp::detail::interp::cached_filter;
    using vdsp::detail::interp::Filter;
    const auto table = cached_filter<float>(Filter::Sinc, 16, 4);
    check(cached_filter<float>(Filter::Upsample, 16, 4).host_dirty(), "upsample table starts host-dirty");
    check(cached_filter<float>(Filter::Decimate, 16, 4).host_dirty(), "decimator starts host-dirty");
    const auto farrow = vdsp::detail::interp::cached_farrow_weights<float>(16);
    check(table.host_dirty(), "polyphase table starts host-dirty");
    check(farrow.coef.host_dirty() && farrow.normalization.host_dirty(),
          "both Farrow weight buffers start host-dirty");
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
    testNumerical<float>(Backend::Cpu, 1e-5);
    testNumerical<double>(Backend::Cpu, 1e-9);
    testErrors<float>();
    testErrors<double>();
    if (g_failures) {
        std::printf("CPU tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("CPU tests: all passed\n");
    return 0;
}
