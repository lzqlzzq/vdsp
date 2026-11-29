// Behavioural tests for vdsp::sinc_resample_fixed_rate against an independent direct
// evaluation of the exact polyphase kernel.
//
//   sinc_fixed_rate_test        CPU contract, float and double
//   sinc_fixed_rate_test --gpu  the same contract on every GPU backend included

#include "vdsp/sinc_fixed_rate.hpp"

#include <HalideBuffer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

constexpr double kPi = 3.14159265358979323846;

// Independent I0: direct power series (production uses its own series).
double besselI0(double x) {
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

std::vector<double> window(int taps) {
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

double sinc(double u) {
    return u == 0.0 ? 1.0 : std::sin(kPi * u) / (kPi * u);
}

struct Case {
    int num;
    int den;
    int start;
    int outputs;
    int half;
};

std::vector<double> reference(const std::vector<double> &x, const Case &c) {
    const int taps = 2 * c.half + 1;
    const auto w0 = window(taps);
    std::vector<double> w(static_cast<std::size_t>(taps));
    std::vector<double> y(static_cast<std::size_t>(c.outputs));
    for (int o = 0; o < c.outputs; ++o) {
        const long long pos = static_cast<long long>(c.start) * c.den +
                              static_cast<long long>(o) * c.num;
        const long long idx = pos / c.den;
        const int q = static_cast<int>(pos % c.den);
        const double dev = static_cast<double>(q) / c.den;
        double sum = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double u = static_cast<double>(t - c.half) - dev;
            w[static_cast<std::size_t>(t)] = w0[static_cast<std::size_t>(t)] * sinc(u);
            sum += w[static_cast<std::size_t>(t)];
        }
        const int base = static_cast<int>(idx) - c.half;
        double acc = 0.0;
        for (int t = 0; t < taps; ++t) {
            acc += w[static_cast<std::size_t>(t)] *
                   x[static_cast<std::size_t>(base + t)];
        }
        y[static_cast<std::size_t>(o)] = acc / sum;
    }
    return y;
}

std::vector<double> makeSignal(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> x(n);
    for (auto &v : x) {
        v = dist(rng);
    }
    return x;
}

int sampleCount(const Case &c) {
    const long long last = static_cast<long long>(c.start) +
                           (static_cast<long long>(c.outputs) - 1) * c.num / c.den;
    return static_cast<int>(last + c.half + 1);
}

template<typename T>
Halide::Runtime::Buffer<T> bufferOf(const std::vector<double> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = static_cast<T>(v[i]);
    }
    return b;
}

template<typename T>
std::vector<double> toDouble(const Halide::Runtime::Buffer<T> &b) {
    std::vector<double> v(static_cast<std::size_t>(b.dim(0).extent()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<double>(b(static_cast<int>(i)));
    }
    return v;
}

double relativeRms(const std::vector<double> &a, const std::vector<double> &b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num / den);
}

template<typename T>
void testAgainstReference(double tolerance) {
    for (const Case c : {Case{1, 1, 8, 200, 8}, Case{160, 147, 40, 2000, 31},
                         Case{147, 160, 40, 2000, 31}, Case{2, 1, 40, 2000, 31},
                         Case{1, 2, 40, 2000, 31}, Case{3, 2, 143, 2000, 127}}) {
        const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(c)), 61);
        const auto expected = reference(signal, c);
        const auto y = vdsp::sinc_resample_fixed_rate(bufferOf<T>(signal), c.num, c.den, c.start,
                                                static_cast<std::size_t>(c.outputs), c.half);
        const double err = relativeRms(toDouble(y), expected);
        check(err < tolerance, "rate vs direct reference");
        check(y.dim(0).extent() == c.outputs, "output length equals outputs");
        if (!(err < tolerance)) {
            std::printf("  case num=%d den=%d half=%d err=%.3e tol=%.1e\n", c.num, c.den,
                        c.half, err, tolerance);
        }
    }
}

template<typename T>
void testIdentity() {
    const int half = 8;
    const int start = 24;
    const int outputs = 200;
    const auto signal = makeSignal(static_cast<std::size_t>(start + outputs + half + 1), 62);
    const auto y = vdsp::sinc_resample_fixed_rate(bufferOf<T>(signal), 1, 1, start, outputs, half);
    bool exact = true;
    for (int o = 0; o < outputs; ++o) {
        exact = exact && y(o) == static_cast<T>(signal[static_cast<std::size_t>(start + o)]);
    }
    check(exact, "rate=1 reproduces x[start+o] bit exactly");
}

template<typename T>
void testDcGain(double tolerance) {
    const Case c{160, 147, 40, 900, 31};
    std::vector<double> signal(static_cast<std::size_t>(sampleCount(c)), 0.37);
    const auto y = vdsp::sinc_resample_fixed_rate(bufferOf<T>(signal), c.num, c.den, c.start,
                                            static_cast<std::size_t>(c.outputs), c.half);
    double worst = 0.0;
    for (int o = 0; o < c.outputs; ++o) {
        worst = std::max(worst, std::abs(static_cast<double>(y(o)) - 0.37));
    }
    check(worst < tolerance, "constant input is reproduced (unity DC)");
}

template<typename T>
void expectInvalid(const char *what, const std::function<void()> &fn) {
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

template<typename T>
void testErrors() {
    const int half = 8;
    const Case c{160, 147, half + 16, 100, half};
    const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(c)), 63);
    const auto x = bufferOf<T>(signal);
    const std::size_t m = c.outputs;

    expectInvalid<T>("num=0 rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, 0, c.den, c.start, m, c.half);
    });
    expectInvalid<T>("den=0 rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, 0, c.start, m, c.half);
    });
    expectInvalid<T>("den too large rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, 5000, 5001, c.start, m, c.half);
    });
    expectInvalid<T>("zero outputs rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start, 0, c.half);
    });
    expectInvalid<T>("zero halfWidth rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start, m, 0);
    });
    expectInvalid<T>("window longer than x rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start, m,
                                 static_cast<std::size_t>(x.dim(0).extent()));
    });
    expectInvalid<T>("first window outside x rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.half - 1, m, c.half);
    });
    expectInvalid<T>("last window outside x rejected", [&] {
        vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start,
                                 static_cast<std::size_t>(x.dim(0).extent()), c.half);
    });
    expectInvalid<T>("two-dimensional x rejected", [&] {
        Halide::Runtime::Buffer<T> x2d(x.dim(0).extent(), 1);
        vdsp::sinc_resample_fixed_rate(x2d, c.num, c.den, c.start, m, c.half);
    });
    auto shifted = x;
    shifted.set_min(1);
    expectInvalid<T>("x with non-zero min rejected", [&] {
        vdsp::sinc_resample_fixed_rate(shifted, c.num, c.den, c.start, m, c.half);
    });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid<T>("GPU double rejected", [&] {
            vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start, m, c.half,
                                     vdsp::Backend::Metal);
        });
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
        for (const Case c : {Case{160, 147, 40, 2000, 31}, Case{3, 2, 143, 2000, 127},
                             Case{147, 160, 40, 1000, 31}}) {
            const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(c)), 71);
            const auto expected = reference(signal, c);
            auto x = bufferOf<float>(signal);
            check([&] {
                try {
                    vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start,
                                             static_cast<std::size_t>(c.outputs), c.half,
                                             backend);
                } catch (const std::invalid_argument &) {
                    return true;
                }
                return false;
            }(), "GPU rejects implicit upload");
            if (x.copy_to_device(device)) {
                throw std::runtime_error("GPU upload failed");
            }
            auto y = vdsp::sinc_resample_fixed_rate(x, c.num, c.den, c.start,
                                              static_cast<std::size_t>(c.outputs), c.half,
                                              backend);
            check(y.device_dirty() && y.raw_buffer()->device != 0,
                  "GPU output stays device-resident");
            check(y.dim(0).extent() == c.outputs, "GPU output length");
            if (y.copy_to_host()) {
                throw std::runtime_error("GPU download failed");
            }
            check(relativeRms(toDouble(y), expected) < 1e-4, "GPU vs reference");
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
    if (argc == 2 && std::string(argv[1]) == "--gpu") {
        return testGpu();
    }
    testAgainstReference<float>(1e-5);
    testAgainstReference<double>(1e-6);
    testIdentity<float>();
    testIdentity<double>();
    testDcGain<float>(1e-5);
    testDcGain<double>(1e-10);
    testErrors<float>();
    testErrors<double>();
    if (g_failures) {
        std::printf("CPU tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("CPU tests: all passed\n");
    return 0;
}
