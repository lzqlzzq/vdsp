// CPU backend: packed variable-length biquad sequences.

#include "vdsp/biquad.hpp"
#include "common.hpp"

#include <cstdio>

int main() {
    const size_t chunk = 256;
    const std::vector<int> lengths = {96000, 128000, 48640, 207360};
    std::vector<vdsp::Buffer<float>> signals, cutoffs;
    for (int len : lengths) {
        signals.push_back(example::toBuffer(example::makeSignalF(len, 2)));
        cutoffs.push_back(example::toBuffer(example::makeCutoffF(len, 100.0, 5000.0)));
    }
    vdsp::PackedBuffer<float> xb(signals);
    vdsp::PackedBuffer<float> cb(cutoffs);

    std::printf("CPU varlen backend, %zu sequences, %zu samples, chunk %zu\n",
                xb.num_sequences(), xb.size(), chunk);

    const double tPacked = example::timeBestMs(10, [&]() {
        const auto out = (xb | vdsp::biquad::lowpass(cb, example::kSf, example::kQ, chunk)).eval();
        (void)out;
    });
    auto packed = (xb | vdsp::biquad::lowpass(cb, example::kSf, example::kQ, chunk)).eval();

    const auto sequences = std::move(packed).unpack(true);
    double maxDiff = 0.0;
    for (size_t s = 0; s < sequences.size(); ++s) {
        const auto solo =
            vdsp::biquad::lowpass(signals[s], cutoffs[s], example::kSf, example::kQ, chunk).eval();
        for (size_t i = 0; i < solo.size(); ++i) {
            maxDiff = std::max(maxDiff,
                               std::fabs(static_cast<double>(solo[i]) - static_cast<double>(sequences[s][i])));
        }
    }
    std::printf("  packed time: %.2f ms\n", tPacked);
    std::printf("  packed vs per-sequence max abs diff: %g\n", maxDiff);
    return 0;
}
