#include "vdsp/interp.hpp"

#include <cmath>
#include <cstdio>
#include <numbers>

int main() {
    constexpr std::size_t n = 48000;
    using std::numbers::pi;
    vdsp::Buffer<float> x(n), ratios(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(0.5 * std::sin(2.0 * pi * 440.0 * i / 48000.0));
        ratios[i] = static_cast<float>(1.0 + 0.25 * std::sin(2.0 * pi * i / n));
    }

    constexpr double ratio = 44100.0 / 48000.0;
    const auto fixed = vdsp::interp::sinc(x, ratio, 63, vdsp::interp::Padding::ReflectPad);
    if (vdsp::interp::calc_output_length(n, ratio) != 44100 || fixed.size() != 44100) return 1;
    std::printf("Fixed rate: %zu outputs at 44.1 kHz\n", fixed.size());

    const auto expectedLen = vdsp::interp::calc_output_length(ratios);
    const auto halfInput = vdsp::interp::calc_input_length(ratios, expectedLen / 2);
    const auto y = vdsp::interp::sinc(x, ratios, 64, vdsp::interp::Padding::ReflectPad);
    if (y.size() != expectedLen) {
        std::printf("unexpected output length\n");
        return 1;
    }
    std::printf("interp CPU: in=%zu out=%zu taps=64 input_for_half=%zu\n", n, expectedLen,
                halfInput);
    const auto ramp = vdsp::interp::linear(x, ratio);
    vdsp::Buffer<float> curve(expectedLen);
    vdsp::interp::cubic_into(curve, x, ratios, vdsp::interp::Padding::ClampPad);
    if (ramp.size() != fixed.size() || curve.size() != y.size()) return 1;

    const auto low = vdsp::interp::decimate(x, 3);
    const auto restored = vdsp::interp::upsample(low, 3);
    if (low.size() != vdsp::interp::calc_decimate_output_length(n, 3) || restored.size() != n)
        return 1;
    std::printf("Integer conversion %zu -> %zu -> %zu samples\n", n, low.size(), restored.size());
    return 0;
}
