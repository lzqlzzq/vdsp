#include "vdsp/sinc_resample.hpp"
#include "vdsp/varlen.hpp"

#include <cmath>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

int main() {
    using std::numbers::pi;
    struct Sequence {
        int length;
        float rate;
    };
    const Sequence batch[] = {{12000, 0.8f}, {18000, 1.25f}, {9600, 1.5f}};
    std::vector<Halide::Runtime::Buffer<float>> signals, ratios;
    for (const auto &[length, rate] : batch) {
        auto &x = signals.emplace_back(length);
        auto &r = ratios.emplace_back(length);
        for (int i = 0; i < length; ++i) {
            x(i) = static_cast<float>(std::sin(2.0 * pi * 330.0 * i / 48000.0));
            r(i) = rate + 0.1f * static_cast<float>(std::cos(2.0 * pi * i / length));
        }
    }

    const auto [xb, indices] = vdsp::pack_varlen(std::move(signals));
    const auto [rb, ratioIndices] = vdsp::pack_varlen(std::move(ratios));
    if (indices != ratioIndices) return 1;
    auto [fixed, starts] = vdsp::sinc_resample_varlen(xb, 1.5, 63, vdsp::ClampPad, indices);
    if (starts.size() != indices.size() || fixed.width() != 59400) return 1;

    auto [yb, outIndices] = vdsp::sinc_resample_varlen(xb, rb, 64, indices);
    const auto unpacked = vdsp::unpack_varlen(std::move(yb), outIndices);
    if (unpacked.size() != 3) {
        return 1;
    }
    std::printf("sinc_resample varlen: packed_in=%d outs=[%d, %d, %d]\n", xb.width(),
                unpacked[0].width(), unpacked[1].width(), unpacked[2].width());
    return 0;
}
