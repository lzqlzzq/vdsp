// CPU backend: single-sequence biquad, allocating and in-place, f32 vs f64.

#include "vdsp/biquad.hpp"
#include "common.hpp"

#include <cstdio>

int main() {
    const int n = 10 * static_cast<int>(example::kSf);
    const double gainDb = 6.0;
    const size_t chunk = 256;
    const auto xF = example::makeSignalF(n, 1);
    const auto cutF = example::makeCutoffF(n, 100.0, 5000.0);
    const auto xD = example::toDouble(xF);
    const auto cutD = example::toDouble(cutF);

    auto xFb = example::toBuffer(xF);
    auto cutFb = example::toBuffer(cutF);
    auto xDb = example::toBuffer(xD);
    auto cutDb = example::toBuffer(cutD);

    std::printf("CPU peaking EQ, %+.1f dB (double recursion)\n", gainDb);

    const auto ref = vdsp::biquad::peaking(xDb, cutDb, example::kSf, example::kQ, gainDb, chunk);
    const auto refV = example::toVectorD(ref);
    const double tRef = example::timeBestMs(20, [&]() {
        const auto out = vdsp::biquad::peaking(xDb, cutDb, example::kSf, example::kQ, gainDb, chunk);
        (void)out;
    });

    const double tF32 = example::timeBestMs(20, [&]() {
        const auto out = vdsp::biquad::peaking(xFb, cutFb, example::kSf, example::kQ, gainDb, chunk);
        (void)out;
    });
    const auto outF = vdsp::biquad::peaking(xFb, cutFb, example::kSf, example::kQ, gainDb, chunk);
    const auto outFV = example::toVectorD(outF);

    auto inPlace = example::toBuffer(xF);
    const auto *origPtr = inPlace.data();
    vdsp::biquad::peaking_(inPlace, cutFb, example::kSf, example::kQ, gainDb, chunk);
    if (inPlace.data() != origPtr) {
        std::printf("in-place failed\n");
        return 1;
    }
    double maxDiff = 0.0;
    for (int i = 0; i < n; ++i) {
        maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(inPlace[i]) - outF[i]));
    }

    std::printf("  f64: %.2f ms   f32: %.2f ms   (%d samples, chunk %zu)\n", tRef, tF32, n, chunk);
    std::printf("  f32 vs f64 relative RMS: %.1f dB\n", example::relRmsDb(outFV, refV));
    std::printf("  in-place vs allocating max abs diff: %g\n", maxDiff);
    return 0;
}
