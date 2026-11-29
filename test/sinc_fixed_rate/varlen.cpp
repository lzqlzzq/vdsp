// Behavioural tests for vdsp::sinc_resample_fixed_rate_varlen: the concatenated
// blocks must match per-block sinc_resample_fixed_rate calls.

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

struct Blocks {
    std::vector<int32_t> starts, lengths;
};

int sampleCount(const Blocks &b, int num, int den, int half) {
    int n = 0;
    for (size_t c = 0; c < b.starts.size(); ++c) {
        const long long last = b.starts[c] + (static_cast<long long>(b.lengths[c]) - 1) * num / den;
        n = std::max<long long>(n, last + half + 1);
    }
    return n;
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

template<typename T>
Halide::Runtime::Buffer<T> bufferOf(const std::vector<double> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = static_cast<T>(v[i]);
    }
    return b;
}

Halide::Runtime::Buffer<int32_t> intsOf(const std::vector<int32_t> &v) {
    Halide::Runtime::Buffer<int32_t> b(static_cast<int>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = v[i];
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
void testAgainstPerBlock(double tolerance) {
    const int num = 160, den = 147, half = 31;
    const Blocks b{{half + 16, 0, half + 4000, half + 9000}, {300, 0, 700, 120}};
    const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(b, num, den, half)), 81);
    const auto x = bufferOf<T>(signal);
    const auto starts = intsOf(b.starts);
    const auto lengths = intsOf(b.lengths);
    const auto y = vdsp::sinc_resample_fixed_rate_varlen(x, num, den, starts, lengths, half);
    std::vector<double> expected;
    for (std::size_t c = 0; c < b.starts.size(); ++c) {
        if (b.lengths[c] == 0) continue;
        const auto part = vdsp::sinc_resample_fixed_rate(x, num, den, b.starts[c],
                                                   static_cast<std::size_t>(b.lengths[c]), half);
        const auto partD = toDouble(part);
        expected.insert(expected.end(), partD.begin(), partD.end());
    }
    check(y.dim(0).extent() == static_cast<int>(expected.size()), "output length equals sum(outputs)");
    check(relativeRms(toDouble(y), expected) < tolerance, "varlen vs per-block");
}

template<typename T>
void testIdentity() {
    const int half = 8;
    const Blocks b{{half + 16, half + 100}, {50, 30}};
    const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(b, 1, 1, half)), 82);
    const auto y = vdsp::sinc_resample_fixed_rate_varlen(bufferOf<T>(signal), 1, 1,
                                                   intsOf(b.starts), intsOf(b.lengths), half);
    bool exact = true;
    int i = 0;
    for (std::size_t c = 0; c < b.starts.size(); ++c) {
        for (int j = 0; j < b.lengths[c]; ++j, ++i) {
            exact = exact && y(i) == static_cast<T>(signal[static_cast<std::size_t>(b.starts[c] + j)]);
        }
    }
    check(exact, "rate=1 varlen reproduces x[start+j] bit exactly");
}

template<typename T>
void testDcGain(double tolerance) {
    const int half = 31;
    const Blocks b{{half + 16, half + 3000}, {200, 400}};
    std::vector<double> signal(static_cast<std::size_t>(sampleCount(b, 160, 147, half)), 0.37);
    const auto y = vdsp::sinc_resample_fixed_rate_varlen(bufferOf<T>(signal), 160, 147,
                                                   intsOf(b.starts), intsOf(b.lengths), half);
    double worst = 0.0;
    for (int i = 0; i < y.dim(0).extent(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(y(i)) - 0.37));
    }
    check(worst < tolerance, "varlen constant input is reproduced");
}

template<typename T>
void testErrors() {
    const int half = 8;
    const Blocks b{{half + 16, half + 100}, {50, 30}};
    const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(b, 160, 147, half)), 83);
    const auto x = bufferOf<T>(signal);
    const auto starts = intsOf(b.starts);
    const auto lengths = intsOf(b.lengths);

    expectInvalid<T>("mismatched starts/outputs rejected", [&] {
        auto shortLengths = intsOf({50});
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, starts, shortLengths, half);
    });
    expectInvalid<T>("empty blocks rejected", [&] {
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, intsOf({}), intsOf({}), half);
    });
    expectInvalid<T>("block start below zero rejected", [&] {
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, intsOf({-1}), intsOf({10}), half);
    });
    expectInvalid<T>("first window outside x rejected", [&] {
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, intsOf({half - 1}), intsOf({10}), half);
    });
    expectInvalid<T>("last window outside x rejected", [&] {
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, intsOf({half}), intsOf({x.dim(0).extent()}),
                                        half);
    });
    expectInvalid<T>("zero halfWidth rejected", [&] {
        vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, starts, lengths, 0);
    });
    expectInvalid<T>("two-dimensional x rejected", [&] {
        Halide::Runtime::Buffer<T> x2d(x.dim(0).extent(), 1);
        vdsp::sinc_resample_fixed_rate_varlen(x2d, 160, 147, starts, lengths, half);
    });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid<T>("GPU double rejected", [&] {
            vdsp::sinc_resample_fixed_rate_varlen(x, 160, 147, starts, lengths, half,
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
        const int num = 160, den = 147, half = 31;
        const Blocks b{{half + 16, half + 4000}, {300, 700}};
        const auto signal = makeSignal(static_cast<std::size_t>(sampleCount(b, num, den, half)), 91);
        std::vector<double> expected;
        for (std::size_t c = 0; c < b.starts.size(); ++c) {
            const auto part = vdsp::sinc_resample_fixed_rate(bufferOf<float>(signal), num, den,
                                                       b.starts[c],
                                                       static_cast<std::size_t>(b.lengths[c]), half);
            const auto partD = toDouble(part);
            expected.insert(expected.end(), partD.begin(), partD.end());
        }
        auto x = bufferOf<float>(signal);
        check([&] {
            try {
                vdsp::sinc_resample_fixed_rate_varlen(x, num, den, intsOf(b.starts), intsOf(b.lengths),
                                                half, backend);
            } catch (const std::invalid_argument &) {
                return true;
            }
            return false;
        }(), "GPU varlen rejects implicit upload");
        if (x.copy_to_device(device)) {
            throw std::runtime_error("upload failed");
        }
        auto deviceStarts = intsOf(b.starts);
        if (deviceStarts.copy_to_device(device)) {
            throw std::runtime_error("metadata upload failed");
        }
        deviceStarts.set_device_dirty();
        expectInvalid<float>("GPU varlen rejects device-current block metadata", [&] {
            vdsp::sinc_resample_fixed_rate_varlen(x, num, den, deviceStarts, intsOf(b.lengths),
                                           half, backend);
        });
        auto y = vdsp::sinc_resample_fixed_rate_varlen(x, num, den, intsOf(b.starts), intsOf(b.lengths),
                                                 half, backend);
        check(y.device_dirty() && y.raw_buffer()->device != 0, "GPU varlen stays device-resident");
        check(y.dim(0).extent() == static_cast<int>(expected.size()), "GPU varlen output length");
        if (y.copy_to_host()) {
            throw std::runtime_error("download failed");
        }
        check(relativeRms(toDouble(y), expected) < 1e-4, "GPU varlen vs per-block");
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
    testAgainstPerBlock<float>(1e-5);
    testAgainstPerBlock<double>(1e-6);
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
