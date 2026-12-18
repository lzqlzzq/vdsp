// Each packed sequence must match a separate call, including padded samples.
#include "vdsp/sinc_resample.hpp"
#include "vdsp/varlen.hpp"

#include <HalideBuffer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>
#include <type_traits>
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

using std::numbers::pi;

template<typename T> Halide::Runtime::Buffer<T> makeSeqSignal(int n, double scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.1);
    Halide::Runtime::Buffer<T> b(n);
    for (int i = 0; i < n; ++i) {
        const double s = scale * (0.6 * std::sin(2.0 * pi * 0.04 * i) + dist(rng));
        b(i) = static_cast<T>(s);
    }
    b.set_host_dirty();
    return b;
}

template<typename T> Halide::Runtime::Buffer<T> makeSeqRatios(int n, double base, double mod) {
    Halide::Runtime::Buffer<T> r(n);
    for (int i = 0; i < n; ++i) {
        const double frac = static_cast<double>(i) / n;
        r(i) = static_cast<T>(base + mod * std::sin(2.0 * pi * 2.0 * frac));
    }
    r.set_host_dirty();
    return r;
}

template<typename T>
double maxAbsDiff(const Halide::Runtime::Buffer<T> &a, const Halide::Runtime::Buffer<T> &b) {
    if (a.width() != b.width()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (int i = 0; i < a.width(); ++i) {
        const double diff = std::abs(static_cast<double>(a(i)) - b(i));
        if (!std::isfinite(diff)) return diff;
        worst = std::max(worst, diff);
    }
    return worst;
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

template<typename T> void testMatchesPerSequence(double tol) {
    // Mix short and long signals with sharp level changes at sequence boundaries.
    const int lengths[] = {1, 5, 180, 19, 420};
    const double scales[] = {500.0, 0.5, 0.0, -300.0, 1.0};
    const double baseRates[] = {2.5, 0.7, 1.35, 1.0, 0.65};
    const double mods[] = {0.0, 0.2, 0.3, 0.0, 0.15};

    std::vector<Halide::Runtime::Buffer<T>> signals, ratiosBatch;
    for (int c = 0; c < 5; ++c) {
        if (c == 2) {
            Halide::Runtime::Buffer<T> dc(lengths[c]);
            dc.fill(static_cast<T>(0.37));
            dc.set_host_dirty();
            signals.push_back(std::move(dc));
        } else {
            signals.push_back(makeSeqSignal<T>(lengths[c], scales[c], static_cast<unsigned>(40 + c)));
        }
        ratiosBatch.push_back(makeSeqRatios<T>(lengths[c], baseRates[c], mods[c]));
    }

    const auto [xb, indices] = vdsp::pack_varlen(signals);
    const auto [rb, rIndices] = vdsp::pack_varlen(ratiosBatch);
    check(indices == rIndices, "signal and ratio indices match");

    for (int taps : {2, 31, 64, 128}) {
        for (auto pad : {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
            for (double rate : {0.75, 1.25, std::sqrt(2.0)}) {
                auto [fixed, starts] = vdsp::sinc_resample_varlen(xb, rate, taps, pad, indices);
                if (pad == vdsp::ZeroPad) {
                    const auto implicit = vdsp::sinc_resample_varlen(xb, rate, taps, indices);
                    check(implicit.second == starts && maxAbsDiff(fixed, implicit.first) == 0,
                          "fixed default padding is zero");
                }
                auto seq = vdsp::unpack_varlen(std::move(fixed), starts);
                check(seq.size() == signals.size(), "fixed unpacked count");
                for (std::size_t c = 0; c < seq.size(); ++c) {
                    const auto solo = vdsp::sinc_resample(signals[c], rate, taps, pad);
                    check(maxAbsDiff(seq[c], solo) <= tol, "isolated fixed sequence");
                }
            }
            auto [yb, outIndices] = vdsp::sinc_resample_varlen(xb, rb, taps, pad, indices);
            if (pad == vdsp::ZeroPad) {
                const auto implicit = vdsp::sinc_resample_varlen(xb, rb, taps, indices);
                check(implicit.second == outIndices && maxAbsDiff(yb, implicit.first) == 0,
                      "variable default padding is zero");
            }
            const auto unpacked = vdsp::unpack_varlen(std::move(yb), outIndices);
            check(unpacked.size() == signals.size(), "unpacked count matches batch size");
            if (unpacked.size() != signals.size()) continue;
            for (std::size_t c = 0; c < signals.size(); ++c) {
                const auto solo = vdsp::sinc_resample(signals[c], ratiosBatch[c], taps, pad);
                check(unpacked[c].width() == solo.width(), "per-sequence output length matches");
                check(maxAbsDiff(unpacked[c], solo) <= tol,
                      "varlen sequence matches independent single-sequence call");
            }
        }
    }
}

template<typename T> void testErrors() {
    Halide::Runtime::Buffer<T> x(40), r(40);
    x.fill(static_cast<T>(0.2));
    r.fill(static_cast<T>(1.0));

    expectInvalid("combined fixed overflow before allocation",
                  [&] { vdsp::sinc_resample_varlen(x, 60000000.0, 16, {0, 20}); });
    expectInvalid("fixed duplicate sequence starts",
                  [&] { vdsp::sinc_resample_varlen(x, 1.5, 16, {0, 5, 5}); });
    expectInvalid("empty indices rejected", [&] { vdsp::sinc_resample_varlen(x, r, 16, {}); });
    expectInvalid("non-zero first index rejected",
                  [&] { vdsp::sinc_resample_varlen(x, r, 16, {2, 10}); });
    expectInvalid("non-increasing indices rejected",
                  [&] { vdsp::sinc_resample_varlen(x, r, 16, {0, 15, 15}); });
    expectInvalid("decreasing indices rejected",
                  [&] { vdsp::sinc_resample_varlen(x, r, 16, {0, 20, 10}); });
    expectInvalid("index >= length rejected", [&] { vdsp::sinc_resample_varlen(x, r, 16, {0, 40}); });
    expectInvalid("mismatched x/ratios length rejected", [&] {
        Halide::Runtime::Buffer<T> rShort(20);
        rShort.fill(static_cast<T>(1.0));
        vdsp::sinc_resample_varlen(x, rShort, 16, {0, 10});
    });
    expectInvalid("taps=1 rejected", [&] { vdsp::sinc_resample_varlen(x, r, 1, {0, 10}); });
    expectInvalid("combined output overflow rejected before allocation", [&] {
        Halide::Runtime::Buffer<T> huge(40);
        huge.fill(T{60000000});
        vdsp::sinc_resample_varlen(x, huge, 16, {0, 20});
    });
    expectInvalid("oversized index rejected before narrowing", [&] {
        vdsp::sinc_resample_varlen(x, r, 16, {0, std::numeric_limits<std::size_t>::max()});
    });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid("GPU double rejected", [&] {
            vdsp::sinc_resample_varlen(x, r, 16, vdsp::ZeroPad, {0, 10}, vdsp::Backend::Cuda);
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
        std::vector<Halide::Runtime::Buffer<float>> hostSignals, gpuSignals, ratiosBatch;
        const int lengths[] = {7, 200, 350};
        for (int c = 0; c < 3; ++c) {
            auto s =
                makeSeqSignal<float>(lengths[c], c == 0 ? 50.0 : 1.0, static_cast<unsigned>(90 + c));
            auto sGpu = s.copy();
            if (sGpu.copy_to_device(device)) {
                throw std::runtime_error("GPU upload failed");
            }
            hostSignals.push_back(std::move(s));
            gpuSignals.push_back(std::move(sGpu));
            ratiosBatch.push_back(makeSeqRatios<float>(lengths[c], 0.8 + 0.35 * c, 0.15));
        }

        auto [xbGpu, indices] = vdsp::pack_varlen(gpuSignals);
        auto [rb, _] = vdsp::pack_varlen(ratiosBatch);
        for (auto pad : {vdsp::ZeroPad, vdsp::ClampPad, vdsp::ReflectPad, vdsp::CircularPad}) {
            for (double rate : {1.25, std::sqrt(2.0)}) {
                auto [fixed, starts] =
                    vdsp::sinc_resample_varlen(xbGpu, rate, 64, pad, indices, backend);
                check(fixed.device_dirty() && fixed.raw_buffer()->device != 0,
                      "fixed packed output stays on device");
                if (fixed.copy_to_host()) throw std::runtime_error("GPU download failed");
                for (std::size_t c = 0; c < starts.size(); ++c) {
                    const auto ref = vdsp::sinc_resample(hostSignals[c], rate, 64, pad);
                    for (int i = 0; i < ref.width(); ++i)
                        check(std::abs(fixed(static_cast<int>(starts[c]) + i) - ref(i)) < 1e-4,
                              "GPU fixed packed result matches CPU");
                }
            }
            auto [ybGpu, outIndices] = vdsp::sinc_resample_varlen(xbGpu, rb, 64, pad, indices, backend);
            check(ybGpu.device_dirty() && ybGpu.raw_buffer()->device != 0,
                  "GPU varlen output stays on device");
            auto unpackedGpu = vdsp::unpack_varlen(std::move(ybGpu), outIndices);
            check(unpackedGpu.size() == hostSignals.size(), "GPU output sequence count");
            if (unpackedGpu.size() != hostSignals.size()) continue;
            for (std::size_t c = 0; c < hostSignals.size(); ++c) {
                if (unpackedGpu[c].copy_to_host()) {
                    throw std::runtime_error("GPU download failed");
                }
                const auto cpuRef =
                    vdsp::sinc_resample(hostSignals[c], ratiosBatch[c], 64, pad, vdsp::Backend::Cpu);
                check(unpackedGpu[c].width() == cpuRef.width(), "GPU varlen sequence length");
                check(maxAbsDiff(unpackedGpu[c], cpuRef) < 1e-4, "GPU varlen matches CPU solo");
            }
        }
    }
    if (!tested) {
        std::printf("SKIP: no GPU backend built\n");
        return 77;
    }
    std::printf("GPU varlen tests: %d backend(s), %d failure(s)\n", tested, g_failures);
    return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        return testGpu();
    }
    testMatchesPerSequence<float>(1e-6);
    testMatchesPerSequence<double>(1e-12);
    testErrors<float>();
    testErrors<double>();
    if (g_failures) {
        std::printf("CPU varlen tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("CPU varlen tests: all passed\n");
    return 0;
}
