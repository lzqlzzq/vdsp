// CPU backend: single-sequence biquad, allocating and in-place, f32 vs f64.

#include "vdsp/biquad.hpp"
#include "common.hpp"

#include <cstdio>

int main() {
    const int n = 10 * static_cast<int>(example::kSf);
    const int chunk = 256;
    const auto xF = example::makeSignalF(n, 1);
    const auto cutF = example::makeCutoffF(n, 100.0, 5000.0);
    const auto xD = example::makeSignalD(xF);
    const auto cutD = example::makeCutoffD(cutF);

    auto xFb = example::toBuffer(xF);
    auto cutFb = example::toBuffer(cutF);
    auto xDb = example::toBuffer(xD);
    auto cutDb = example::toBuffer(cutD);

    std::printf("CPU backend (double recursion)\n");

    // Reference: double path.
    const auto ref = vdsp::biquad<double>(xDb, cutDb, example::kSf, example::kQ,
                                          static_cast<size_t>(chunk), vdsp::LowPass);
    const auto refV = example::toVectorD(ref);
    const double tRef = example::timeBestMs(20, [&]() {
        const auto out = vdsp::biquad<double>(xDb, cutDb, example::kSf, example::kQ,
                                              static_cast<size_t>(chunk), vdsp::LowPass);
        (void)out;
    });

    // float path.
    const double tF32 = example::timeBestMs(20, [&]() {
        const auto out = vdsp::biquad<float>(xFb, cutFb, example::kSf, example::kQ,
                                             static_cast<size_t>(chunk), vdsp::LowPass);
        (void)out;
    });
    const auto outF = vdsp::biquad<float>(xFb, cutFb, example::kSf, example::kQ,
                                          static_cast<size_t>(chunk), vdsp::LowPass);
    const auto outFV = example::toVectorD(outF);

    // In-place path: bit-identical to the allocating path.
    auto inPlace = example::toBuffer(xF);
    vdsp::biquad_<float>(inPlace, cutFb, example::kSf, example::kQ,
                         static_cast<size_t>(chunk), vdsp::LowPass);
    if (inPlace.raw_buffer()->host == nullptr) {
        std::printf("in-place failed\n");
        return 1;
    }
    double maxDiff = 0.0;
    for (int i = 0; i < n; ++i) {
        maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(inPlace(i)) - outF(i)));
    }

    std::printf("  f64: %.2f ms   f32: %.2f ms   (%d samples, chunk %d)\n", tRef, tF32, n,
                chunk);
    std::printf("  f32 vs f64 relative RMS: %.1f dB\n",
                example::relRmsDb(outFV, refV));
    std::printf("  in-place vs allocating max abs diff: %g\n", maxDiff);
    return 0;
}
