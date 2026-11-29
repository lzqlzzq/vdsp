// CPU backend: varlen (packed sequences).  Indices here are multiples of the
// chunk size, so each sequence is filtered exactly like an independent
// biquad() call on that sequence (this is the packed-sequence contract).

#include "vdsp/biquad.hpp"
#include "vdsp/varlen.hpp"
#include "common.hpp"

#include <cstdio>

int main() {
    const int chunk = 256;
    // Lengths chosen as multiples of the chunk size.
    const std::vector<int> lengths = {96000, 128000, 48640, 207360};
    std::vector<Halide::Runtime::Buffer<float>> signals, cutoffs;
    for (int len : lengths) {
        signals.push_back(example::toBuffer(example::makeSignalF(len, 2)));
        cutoffs.push_back(example::toBuffer(example::makeCutoffF(len, 100.0, 5000.0)));
    }
    const auto [xb, indices] = vdsp::pack_varlen(signals);
    const auto cb = vdsp::pack_varlen(cutoffs).first;
    const int n = xb.width();

    std::printf("CPU varlen backend, %zu sequences, %d samples, chunk %d\n", indices.size(), n,
                chunk);

    const double tPacked = example::timeBestMs(10, [&]() {
        const auto out = vdsp::biquad_varlen<float>(xb, cb, example::kSf, example::kQ, indices,
                                                    static_cast<size_t>(chunk), vdsp::LowPass);
        (void)out;
    });
    auto packed = vdsp::biquad_varlen<float>(xb, cb, example::kSf, example::kQ, indices,
                                                   static_cast<size_t>(chunk), vdsp::LowPass);

    // Compare every sequence with an independent call on that sequence.
    const auto sequences = vdsp::unpack_varlen(std::move(packed), indices);
    double maxDiff = 0.0;
    for (size_t s = 0; s < indices.size(); ++s) {
        const auto solo = vdsp::biquad<float>(signals[s], cutoffs[s], example::kSf, example::kQ,
                                              static_cast<size_t>(chunk), vdsp::LowPass);
        for (int i = 0; i < solo.width(); ++i) {
            maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(solo(i)) - static_cast<double>(sequences[s](i))));
        }
    }
    std::printf("  packed time: %.2f ms\n", tPacked);
    std::printf("  packed vs per-sequence max abs diff: %g\n", maxDiff);
    return 0;
}
