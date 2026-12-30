// Each packed sequence must match a separate call, including padded samples.
#include "vdsp/interp.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"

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

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;
using vdsp::interp::Padding;

int g_failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

using std::numbers::pi;

template<typename T>
Buffer<T> makeSeqSignal(std::size_t n, double scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 0.1);
    Buffer<T> b(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double s = scale * (0.6 * std::sin(2.0 * pi * 0.04 * i) + dist(rng));
        b[i] = static_cast<T>(s);
    }
    return b;
}

template<typename T>
Buffer<T> makeSeqRatios(std::size_t n, double base, double mod) {
    Buffer<T> r(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double frac = static_cast<double>(i) / n;
        r[i] = static_cast<T>(base + mod * std::sin(2.0 * pi * 2.0 * frac));
    }
    return r;
}

template<typename T>
double maxAbsDiff(const Buffer<T> &a, const Buffer<T> &b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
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

template<typename T>
void testMatchesPerSequence(double tol) {
    const std::size_t lengths[] = {1, 5, 180, 19, 420};
    const double scales[] = {500.0, 0.5, 0.0, -300.0, 1.0};
    const double baseRates[] = {2.5, 0.7, 1.35, 1.0, 0.65};
    const double mods[] = {0.0, 0.2, 0.3, 0.0, 0.15};

    std::vector<Buffer<T>> signals, ratiosBatch;
    for (int c = 0; c < 5; ++c) {
        if (c == 2) {
            signals.emplace_back(lengths[c], static_cast<T>(0.37));
        } else {
            signals.push_back(makeSeqSignal<T>(lengths[c], scales[c], static_cast<unsigned>(40 + c)));
        }
        ratiosBatch.push_back(makeSeqRatios<T>(lengths[c], baseRates[c], mods[c]));
    }

    PackedBuffer<T> px(signals);
    PackedBuffer<T> pr(ratiosBatch);
    check(px.indices() == pr.indices(), "signal and ratio indices match");

    const auto [plannedVarLen, plannedVarIdx] = vdsp::interp::calc_output_length(pr);
    const auto [plannedVarLen2, plannedVarIdx2] =
        vdsp::interp::calc_output_length(pr.buffer(), pr.indices());
    check(plannedVarLen == plannedVarLen2 && plannedVarIdx == plannedVarIdx2,
          "packed calc_output_length overloads agree");

    for (int taps : {2, 31, 64, 128}) {
        for (auto pad : {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
            for (double rate : {0.75, 1.25, std::sqrt(2.0)}) {
                auto fixed = vdsp::interp::sinc(px, rate, taps, pad);
                const auto [expLen, expIdx] =
                    vdsp::interp::calc_output_length(px.size(), rate, px.indices());
                check(fixed.size() == expLen && fixed.indices() == expIdx,
                      "fixed packed length planning matches");
                if (pad == Padding::ZeroPad) {
                    const auto implicit = vdsp::interp::sinc(px, rate, taps);
                    check(implicit.indices() == fixed.indices() &&
                              maxAbsDiff(fixed.buffer(), implicit.buffer()) == 0,
                          "fixed default padding is zero");
                }
                auto seq = std::move(fixed).unpack(true);
                check(seq.size() == signals.size(), "fixed unpacked count");
                if (seq.size() != signals.size()) continue;
                for (std::size_t c = 0; c < seq.size(); ++c) {
                    const auto solo = vdsp::interp::sinc(signals[c], rate, taps, pad);
                    check(maxAbsDiff(seq[c], solo) <= tol, "isolated fixed sequence");
                }
            }
            auto yb = vdsp::interp::sinc(px, pr, taps, pad);
            check(yb.size() == plannedVarLen && yb.indices() == plannedVarIdx,
                  "variable packed length planning matches");
            if (pad == Padding::ZeroPad) {
                const auto implicit = vdsp::interp::sinc(px, pr.buffer(), taps);
                check(implicit.indices() == yb.indices() &&
                          maxAbsDiff(yb.buffer(), implicit.buffer()) == 0,
                      "variable default padding is zero");
            }
            const auto unpacked = std::move(yb).unpack(true);
            check(unpacked.size() == signals.size(), "unpacked count matches batch size");
            if (unpacked.size() != signals.size()) continue;
            for (std::size_t c = 0; c < signals.size(); ++c) {
                const auto solo = vdsp::interp::sinc(signals[c], ratiosBatch[c], taps, pad);
                check(unpacked[c].size() == solo.size(), "per-sequence output length matches");
                check(maxAbsDiff(unpacked[c], solo) <= tol,
                      "varlen sequence matches independent single-sequence call");
            }
        }
    }
}

template<typename T>
void testErrors() {
    PackedBuffer<T> px(Buffer<T>(40, static_cast<T>(0.2)), {0, 20});
    Buffer<T> r(40, static_cast<T>(1.0));

    PackedBuffer<T> wrong(r, {0, 19}), pr(r, px.indices()), out(r, px.indices());
    expectInvalid("wrong output indices", [&] { vdsp::interp::sinc_into(wrong, px, pr, 16); });
    auto *data = out.buffer().data();
    vdsp::interp::sinc_into(out, px, pr, 16);
    check(data == out.buffer().data() && maxAbsDiff(out.buffer(), px.buffer()) == 0,
          "reuse packed output");
    vdsp::interp::sinc_into(out, out, 1., 16);
    check(data == out.buffer().data() && maxAbsDiff(out.buffer(), px.buffer()) == 0,
          "packed alias");
    PackedBuffer<T> one(px.buffer(), {0});
    auto solo = vdsp::interp::sinc(one, r, 16);
    check(solo.indices() == one.indices() && maxAbsDiff(solo.buffer(), one.buffer()) == 0,
          "one-sequence variable clock");
    expectInvalid("combined fixed overflow before allocation",
                  [&] { (void)vdsp::interp::sinc(px, 60000000.0, 16); });
    expectInvalid("mismatched x/ratios length rejected", [&] {
        Buffer<T> rShort(20, static_cast<T>(1.0));
        (void)vdsp::interp::sinc(px, rShort, 16);
    });
    expectInvalid("mismatched packed ratios indices rejected", [&] {
        PackedBuffer<T> prBad(r, {0, 10});
        (void)vdsp::interp::sinc(px, prBad, 16);
    });
    expectInvalid("taps=1 rejected", [&] { (void)vdsp::interp::sinc(px, r, 1); });
    expectInvalid("combined output overflow rejected before allocation", [&] {
        Buffer<T> huge(40, T{60000000});
        (void)vdsp::interp::sinc(px, huge, 16);
    });
    if constexpr (std::is_same_v<T, double>) {
        expectInvalid("GPU double rejected",
                      [&] { (void)vdsp::interp::sinc(px, r, 16, vdsp::interp::Padding::ZeroPad, Backend::Cuda); });
    }
}

template<typename T>
void testNumerical(Backend backend, double tolerance) {
    const auto pad = Padding::ReflectPad;
    PackedBuffer<T> x(numerical::input<T>(numerical::samples), numerical::starts);
    PackedBuffer<T> ratios(numerical::input<T>(numerical::ratios), numerical::starts);
    if (backend != Backend::Cpu) {
        PackedBuffer<double> wide(Buffer<double>(3, 1.), {0, 1});
        wide.copy_to_device(backend);
        expectInvalid("GPU rejects resident packed double", [&] {
            (void)vdsp::interp::sinc(wide, 1.25, 16, pad, backend);
        });
        expectInvalid("GPU rejects implicit packed upload", [&] {
            (void)vdsp::interp::sinc(x, ratios, 16, pad, backend);
        });
        x.copy_to_device(backend);
        ratios.copy_to_device(backend);
        auto stale = vdsp::interp::sinc(ratios, 1., 16);
        expectInvalid("GPU rejects stale packed ratios", [&] {
            (void)vdsp::interp::sinc(x, stale, 16, pad, backend);
        });
        expectInvalid("CPU rejects stale packed signal", [&] {
            (void)vdsp::interp::sinc(stale, 1., 16, pad, Backend::Cpu);
        });
    }
    auto verify = [&](PackedBuffer<T> &result) {
        if (backend != Backend::Cpu) {
            check(result.buffer().device_dirty(), "packed result stays on device");
            result.copy_to_host();
        }
        const auto &expected = numerical::sinc_packed;
        check(result.indices() == numerical::starts, "packed NumPy sequence starts");
        if (result.size() != expected.size()) {
            check(false, "packed NumPy output length");
            return;
        }
        double error = 0, energy = 0;
        for (std::size_t j = 0; j < result.size(); ++j) {
            const double diff = result.buffer()[j] - expected[j];
            error += diff * diff;
            energy += expected[j] * expected[j];
        }
        check(std::sqrt(error / energy) < tolerance, "packed sinc vs NumPy");
    };
    auto y = vdsp::interp::sinc(x, ratios.buffer(), 16, pad);
    verify(y);
    const auto *data = x.buffer().data();
    vdsp::interp::sinc_into(x, x, ratios, 16, pad);
    check(x.buffer().data() == data, "packed variable alias retains storage");
    verify(x);
}

int testGpu() {
    int tested = 0;
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        ++tested;
        testNumerical<float>(backend, 1e-4);
        std::vector<Buffer<float>> hostSignals, gpuSignals, ratiosBatch;
        const std::size_t lengths[] = {1, 7, 200, 350};
        for (int c = 0; c < 4; ++c) {
            auto s = makeSeqSignal<float>(lengths[c], c == 0 ? 50.0 : 1.0, static_cast<unsigned>(90 + c));
            Buffer<float> sGpu(s);
            sGpu.copy_to_device(backend);
            hostSignals.push_back(std::move(s));
            gpuSignals.push_back(std::move(sGpu));
            ratiosBatch.push_back(makeSeqRatios<float>(lengths[c], 0.8 + 0.35 * c, 0.15));
        }

        PackedBuffer<float> xbGpu(gpuSignals);
        PackedBuffer<float> rb(ratiosBatch);
        for (int taps : {2, 3, 16384}) {
            PackedBuffer<float> small(Buffer<float>{0.25f, 0.5f, -0.25f}, {0, 1});
            const auto ref = vdsp::interp::sinc(small, 1.5, taps, Padding::ReflectPad);
            small.copy_to_device(backend);
            auto y = vdsp::interp::sinc(small, 1.5, taps, Padding::ReflectPad);
            y.copy_to_host();
            check(y.indices() == ref.indices() && maxAbsDiff(y.buffer(), ref.buffer()) < 1e-4,
                  "GPU packed tap limits");
        }
        for (auto pad : {Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
            for (double rate : {1.25, std::sqrt(2.0)}) {
                auto fixed = vdsp::interp::sinc(xbGpu, rate, 64, pad, backend);
                check(fixed.buffer().device_dirty() && fixed.buffer().has_device_allocation(),
                      "fixed packed output stays on device");
                fixed.copy_to_host();
                const auto seq = std::move(fixed).unpack(true);
                check(seq.size() == hostSignals.size(), "GPU fixed output sequence count");
                if (seq.size() != hostSignals.size()) continue;
                for (std::size_t c = 0; c < seq.size(); ++c) {
                    const auto ref = vdsp::interp::sinc(hostSignals[c], rate, 64, pad);
                    check(maxAbsDiff(seq[c], ref) < 1e-4, "GPU fixed packed result matches CPU");
                }
            }
            auto ybGpu = vdsp::interp::sinc(xbGpu, rb, 64, pad, backend);
            check(ybGpu.buffer().device_dirty() && ybGpu.buffer().has_device_allocation(),
                  "GPU varlen output stays on device");
            auto unpackedGpu = std::move(ybGpu).unpack(true);
            check(unpackedGpu.size() == hostSignals.size(), "GPU output sequence count");
            if (unpackedGpu.size() != hostSignals.size()) continue;
            for (std::size_t c = 0; c < hostSignals.size(); ++c) {
                unpackedGpu[c].copy_to_host();
                const auto cpuRef =
                    vdsp::interp::sinc(hostSignals[c], ratiosBatch[c], 64, pad, Backend::Cpu);
                check(unpackedGpu[c].size() == cpuRef.size(), "GPU varlen sequence length");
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
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") return testGpu();
    testMatchesPerSequence<float>(1e-6);
    testMatchesPerSequence<double>(1e-12);
    testNumerical<float>(Backend::Cpu, 1e-5);
    testNumerical<double>(Backend::Cpu, 1e-9);
    testErrors<float>();
    testErrors<double>();
    if (g_failures) {
        std::printf("CPU varlen tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("CPU varlen tests: all passed\n");
    return 0;
}
