#include "vdsp/interp.hpp"

#include <cmath>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

int main() {
    using std::numbers::pi;
    struct Sequence {
        std::size_t length;
        float rate;
    };
    const Sequence batch[] = {{12000, 0.8f}, {18000, 1.25f}, {9600, 1.5f}};
    std::vector<vdsp::Buffer<float>> signals, ratios;
    for (const auto &[length, rate] : batch) {
        auto &x = signals.emplace_back(length);
        auto &r = ratios.emplace_back(length);
        for (std::size_t i = 0; i < length; ++i) {
            x[i] = static_cast<float>(std::sin(2.0 * pi * 330.0 * i / 48000.0));
            r[i] = rate + 0.1f * static_cast<float>(std::cos(2.0 * pi * i / length));
        }
    }

    vdsp::PackedBuffer<float> xb(std::move(signals));
    vdsp::PackedBuffer<float> rb(std::move(ratios));
    if (xb.indices() != rb.indices()) return 1;
    auto fixed = vdsp::interp::sinc(xb, 1.5, 63, vdsp::interp::Padding::ClampPad);
    if (fixed.num_sequences() != xb.num_sequences() || fixed.size() != 59400) return 1;

    const auto [count, starts] = vdsp::interp::calc_upsample_output_length(xb.size(), 2, xb.indices());
    vdsp::PackedBuffer<float> high(vdsp::Buffer<float>(count), starts);
    vdsp::interp::upsample_into(high, xb, 2);
    const auto originalRate = vdsp::interp::decimate(high, 2);
    if (originalRate.size() != xb.size() || originalRate.indices() != xb.indices()) return 1;

    auto yb = vdsp::interp::sinc(xb, rb, 64);
    const auto unpacked = std::move(yb).unpack(true);
    if (unpacked.size() != 3) return 1;
    std::printf("interp varlen: packed_in=%zu outs=[%zu, %zu, %zu]\n", xb.size(),
                unpacked[0].size(), unpacked[1].size(), unpacked[2].size());
    return 0;
}
