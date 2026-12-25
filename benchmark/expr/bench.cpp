// Chained expression-template pipeline & affine folding benchmark.
#include "vdsp/vdsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template<typename Fn>
double medianMs(Fn &&fn, int reps) {
    fn();  // warm up
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main() {
    constexpr std::size_t n = 48000 * 5;
    std::mt19937 rng(17);
    std::normal_distribution<double> dist(0.0, 0.25);

    vdsp::Buffer<float> x(n), y(n), cut(n, 2000.0f);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(dist(rng));
        y[i] = static_cast<float>(dist(rng));
    }

    const double affineFoldedMs = medianMs([&] {
        auto out = (0.7f * x + 0.3f * y + 0.1f).eval();
        (void)out;
    }, 21);

    const double affineManualMs = medianMs([&] {
        auto a = (0.7f * x).eval();
        auto b = (0.3f * y).eval();
        auto c = (a + b).eval();
        auto out = (c + 0.1f).eval();
        (void)out;
    }, 21);

    const double chainMs = medianMs([&] {
        auto out = ((x | vdsp::fir::lowpass(cut, 48000.0, 63, 256) |
                     vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256)) + 0.25f * x).eval();
        (void)out;
    }, 11);

    const double stepByStepMs = medianMs([&] {
        auto s1 = vdsp::fir::lowpass(x, cut, 48000.0, 63, 256).eval();
        auto s2 = vdsp::biquad::lowpass(s1, cut, 48000.0, 0.707, 256).eval();
        auto s3 = (0.25f * x).eval();
        auto out = (s2 + s3).eval();
        (void)out;
    }, 11);

    const double ratio = 147.0 / 160.0;
    const std::size_t m = vdsp::interp::calc_output_length(n, ratio);
    vdsp::Buffer<float> cutOut(m, 3000.0f);
    const double multiRateMs = medianMs([&] {
        auto out = (x | vdsp::fir::lowpass(cut, 48000.0, 63, 256) |
                    vdsp::interp::sinc(ratio, 64) |
                    vdsp::biquad::lowpass(cutOut, 44100.0, 0.707, 256)).eval();
        (void)out;
    }, 11);

    std::printf("expr_bench (N=%zu, float32, CPU)\n", n);
    std::printf("  affine folded (0.7*x + 0.3*y + 0.1): %.3f ms  vs manual 4-pass: %.3f ms  (%.2fx)\n",
                affineFoldedMs, affineManualMs, affineManualMs / affineFoldedMs);
    std::printf("  chain (fir|biquad + 0.25*x):         %.3f ms  vs step-by-step:  %.3f ms  (%.2fx)\n",
                chainMs, stepByStepMs, stepByStepMs / chainMs);
    std::printf("  multi-rate (fir|interp|biquad):      %.3f ms  (M=%zu)\n", multiRateMs, m);
    return 0;
}
