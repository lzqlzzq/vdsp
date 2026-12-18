#include "vdsp/sinc_resample.hpp"

#include <cmath>
#include <cstdio>
#include <numbers>

int main() {
    constexpr int n = 48000;
    using std::numbers::pi;
    Halide::Runtime::Buffer<float> x(n), ratios(n);
    for (int i = 0; i < n; ++i) {
        x(i) = static_cast<float>(0.5 * std::sin(2.0 * pi * 440.0 * i / 48000.0));
        // Smooth time-varying output/input ratio sweep between 0.75x and 1.25x.
        ratios(i) = static_cast<float>(1.0 + 0.25 * std::sin(2.0 * pi * i / n));
    }

    constexpr double ratio = 44100.0 / 48000.0;
    const auto fixed = vdsp::sinc_resample(x, ratio, 63, vdsp::ReflectPad);
    if (vdsp::sinc_resample_output_length(n, ratio) != 44100 || fixed.width() != 44100) return 1;
    std::printf("Fixed rate: %d outputs at 44.1 kHz\n", fixed.width());

    const auto expectedLen = vdsp::sinc_resample_output_length(ratios);
    const auto halfInput = vdsp::sinc_resample_input_length(ratios, expectedLen / 2);
    const auto y = vdsp::sinc_resample(x, ratios, 64, vdsp::ReflectPad);
    if (static_cast<std::size_t>(y.width()) != expectedLen) {
        std::printf("unexpected output length\n");
        return 1;
    }
    std::printf("sinc_resample CPU: in=%d out=%zu taps=64 input_for_half=%zu\n", n, expectedLen,
                halfInput);
    return 0;
}
