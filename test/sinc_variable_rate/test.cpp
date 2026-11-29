// Behavioural tests for vdsp::sinc_resample_variable_rate against an independent direct
// evaluation of the documented windowed-sinc formula.
//
//   sinc_variable_rate_test        CPU contract, float and double
//   sinc_variable_rate_test --gpu  the same contract on every GPU backend included in the build

#include "vdsp/sinc_variable_rate.hpp"

#include <HalideBuffer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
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

// Independent I0: direct power series (the pipeline uses the A&S polynomial).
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
    std::vector<double> w(static_cast<size_t>(taps));
    for (int t = 0; t < taps; ++t) {
        const double r = 2.0 * t / (taps - 1) - 1.0;
        w[static_cast<size_t>(t)] =
            besselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
    }
    return w;
}

std::vector<double> reference(const std::vector<double> &x,
                              const std::vector<double> &grid, int halfWidth) {
    const int taps = 2 * halfWidth + 1;
    const auto w0 = window(taps);
    std::vector<double> w(static_cast<size_t>(taps));
    std::vector<double> y(grid.size());
    for (size_t o = 0; o < grid.size(); ++o) {
        const double p = grid[o];
        const double id = std::nearbyint(p);
        const double dev = p - id;
        double sum = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double u = (t - halfWidth) - dev;
            w[static_cast<size_t>(t)] =
                w0[static_cast<size_t>(t)] *
                (u == 0.0 ? 1.0 : std::sin(kPi * u) / (kPi * u));
            sum += w[static_cast<size_t>(t)];
        }
        const int base = static_cast<int>(id) - halfWidth;
        double acc = 0.0;
        for (int t = 0; t < taps; ++t) {
            acc += w[static_cast<size_t>(t)] * x[static_cast<size_t>(base + t)];
        }
        y[o] = acc / sum;
    }
    return y;
}

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = v[i];
    }
    return b;
}

template<typename T>
Halide::Runtime::Buffer<T> bufferOf(const std::vector<double> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = static_cast<T>(v[i]);
    }
    return b;
}

template<typename T>
std::vector<double> toDouble(const Halide::Runtime::Buffer<T> &b) {
    std::vector<double> v(static_cast<size_t>(b.dim(0).extent()));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<double>(b(static_cast<int>(i)));
    }
    return v;
}

double relativeRms(const std::vector<double> &a, const std::vector<double> &b) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        e += d * d;
        r += b[i] * b[i];
    }
    return std::sqrt(e / (r + 1e-300));
}

std::vector<double> makeSignal(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.25);
    std::vector<double> x(n);
    if (n > 2) {
        x[0] = 0.1;
        x[1] = -0.1;
    }
    for (size_t i = 0; i < n; ++i) {
        x[i] += nd(rng);
    }
    return x;
}

struct Grid {
    std::vector<double> positions;
    int samples;
};

Grid makeGrid(int halfWidth, int outputs, double rate, double warp, unsigned seed) {
    Grid g;
    const int taps = 2 * halfWidth + 1;
    g.samples = static_cast<int>(static_cast<double>(outputs) * rate) + 2 * taps + 97;
    g.positions.resize(static_cast<size_t>(outputs));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.15, 0.15);
    for (int o = 0; o < outputs; ++o) {
        g.positions[static_cast<size_t>(o)] = static_cast<double>(halfWidth + taps) +
                                              o * rate + warp * std::sin(o / 37.0) +
                                              jitter(rng);
    }
    return g;
}

void expectInvalid(const char *what, const std::function<void()> &fn) {
    try {
        fn();
        check(false, what);
    } catch (const std::invalid_argument &) {
    } catch (const std::runtime_error &) {
        check(false, what);
    }
}

template<typename T>
void testAgainstReference(double tolerance, const char *label) {
    for (int halfWidth : {31, 8, 255}) {
        const int outputs = halfWidth == 255 ? 4000 : 2000;
        const auto g = makeGrid(halfWidth, outputs, 0.93, 40.0, 11);
        const auto signal = makeSignal(static_cast<size_t>(g.samples), 12);
        const auto expected = reference(signal, g.positions, halfWidth);
        const auto x = bufferOf<T>(signal);
        const auto grid = toBuffer(g.positions);
        const auto y = vdsp::sinc_resample_variable_rate(x, grid, static_cast<size_t>(halfWidth));
        check(y.dim(0).extent() == outputs, "output length equals grid length");
        const auto got = toDouble(y);
        check(relativeRms(got, expected) < tolerance, label);
    }
}

void testIntegerAndHalfPhase() {
    const int halfWidth = 31;
    const int taps = 2 * halfWidth + 1;
    const auto g = makeGrid(halfWidth, 150, 2.0, 0.0, 21);
    const auto signal = makeSignal(static_cast<size_t>(g.samples), 22);
    const auto x = bufferOf<float>(signal);
    std::vector<double> integers(static_cast<size_t>(g.positions.size()));
    std::vector<double> halves(static_cast<size_t>(g.positions.size()));
    for (size_t o = 0; o < integers.size(); ++o) {
        const double id = halfWidth + taps + 2.0 * static_cast<double>(o);
        integers[o] = id;
        halves[o] = id + 0.5;
    }
    const auto yi = vdsp::sinc_resample_variable_rate(x, toBuffer(integers), halfWidth);
    // The Farrow polynomial is a fit, not an interpolant at dev = 0, so
    // integer positions are close to x[idx] rather than bit exact.
    double worst = 0.0;
    for (size_t o = 0; o < integers.size(); ++o) {
        const int idx = static_cast<int>(integers[o]);
        worst = std::max(worst, std::abs(static_cast<double>(yi(static_cast<int>(o))) -
                                         static_cast<double>(x(idx))));
    }
    check(worst < 1e-5, "integer positions match x (float)");

    const auto expected = reference(signal, halves, halfWidth);
    const auto yh = vdsp::sinc_resample_variable_rate(x, toBuffer(halves), halfWidth);
    check(relativeRms(toDouble(yh), expected) < 1e-5, "half-phase positions vs reference");
}

template<typename T>
void testDcGain(double tolerance) {
    const int halfWidth = 20;
    const auto g = makeGrid(halfWidth, 900, 0.77, 30.0, 31);
    std::vector<double> signal(static_cast<size_t>(g.samples), 0.375);
    const auto x = bufferOf<T>(signal);
    const auto y = vdsp::sinc_resample_variable_rate(x, toBuffer(g.positions), halfWidth);
    double worst = 0.0;
    for (int o = 0; o < y.dim(0).extent(); ++o) {
        worst = std::max(worst, std::abs(static_cast<double>(y(o)) - 0.375));
    }
    check(worst < tolerance, "constant input is reproduced (unity DC)");
}

template<typename T>
void testErrors() {
    const int halfWidth = 8;
    const auto g = makeGrid(halfWidth, 40, 1.0, 0.0, 41);
    const auto signal = makeSignal(static_cast<size_t>(g.samples), 42);
    const auto x = bufferOf<T>(signal);
    const auto grid = toBuffer(g.positions);

    auto bad = g.positions;
    bad[3] = -4.0;
    expectInvalid("position below x rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, toBuffer(bad), halfWidth); });

    bad = g.positions;
    bad[5] = static_cast<double>(g.samples) - 1.0;
    expectInvalid("window past x rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, toBuffer(bad), halfWidth); });

    bad = g.positions;
    bad[7] = std::numeric_limits<double>::quiet_NaN();
    expectInvalid("non-finite position rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, toBuffer(bad), halfWidth); });

    expectInvalid("zero halfWidth rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, grid, 0); });

    expectInvalid("window longer than x rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, grid,
                                            static_cast<std::size_t>(g.samples)); });

    expectInvalid("halfWidth overflow rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, grid, std::numeric_limits<std::size_t>::max()); });

    auto wide = toBuffer(g.positions);
    wide.set_min(1);
    expectInvalid("grid with non-zero min rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x, wide, halfWidth); });

    auto x2d = Halide::Runtime::Buffer<T>(static_cast<int>(signal.size()), 1);
    expectInvalid("two-dimensional x rejected",
                  [&] { vdsp::sinc_resample_variable_rate(x2d, grid, halfWidth); });

    expectInvalid("GPU double rejected",
                  [&] { vdsp::sinc_resample_variable_rate(bufferOf<double>(signal), grid, halfWidth,
                                            vdsp::Backend::Metal); });
}

int testGpu() {
    int tested = 0;
    for (auto backend : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) {
            continue;
        }
        ++tested;
        const auto *device = vdsp::device_interface(backend);
        for (int halfWidth : {31, 127}) {
            const auto g = makeGrid(halfWidth, 2000, 0.93, 40.0, 51);
            const auto signal = makeSignal(static_cast<size_t>(g.samples), 52);
            const auto expected = reference(signal, g.positions, halfWidth);
            auto x = bufferOf<float>(signal);
            check([&] {
                try {
                    vdsp::sinc_resample_variable_rate(x, toBuffer(g.positions), halfWidth, backend);
                } catch (const std::invalid_argument &) {
                    return true;
                }
                return false;
            }(), "GPU rejects implicit upload");
            if (x.copy_to_device(device)) {
                throw std::runtime_error("GPU upload failed");
            }
            auto y = vdsp::sinc_resample_variable_rate(x, toBuffer(g.positions), halfWidth, backend);
            check(y.device_dirty() && y.raw_buffer()->device != 0,
                  "GPU output stays device-resident");
            check(y.dim(0).extent() == static_cast<int>(g.positions.size()),
                  "GPU output length");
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
    testAgainstReference<float>(1e-5, "float vs direct reference");
    testAgainstReference<double>(1e-6, "double vs direct reference");
    testIntegerAndHalfPhase();
    testDcGain<float>(1e-4);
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
