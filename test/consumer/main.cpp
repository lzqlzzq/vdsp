#include <vdsp/biquad.hpp>
#include <vdsp/sinc_fixed_rate.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>

static_assert(!vdsp::BiquadSample<int>);

int main() {
    Halide::Runtime::Buffer<double> x(19), cut(19);
    x.fill(0.25); cut.fill(1000.0);
    auto y = vdsp::biquad(x, cut, 48000, 0.707, 8, vdsp::LowPass);
    const double w = 2 * 3.14159265358979323846 * 1000 / 48000;
    const double b0 = (1 - std::cos(w)) / (2 * (1 + std::sin(w) / (2 * 0.707)));
    if (y.dim(0).extent() != 19 || std::abs(y(0) - 0.25 * b0) > 1e-12) return 1;
    const auto data = x.data();
    vdsp::biquad_(x, cut, 48000, 0.707, 8, vdsp::LowPass);
    if (x.data() != data) return 1;
    for (int i = 0; i < 19; ++i) if (x(i) != y(i)) return 1;

    const auto rate = vdsp::sinc_resample_fixed_rate(x, 1, 1, 4, 8, 4);
    Halide::Runtime::Buffer<std::int32_t> starts(2), lengths(2);
    starts(0) = 4;
    starts(1) = 8;
    lengths.fill(4);
    const auto batch = vdsp::sinc_resample_fixed_rate_varlen(x, 1, 1, starts, lengths, 4);
    if (rate.width() != 8 || batch.width() != 8) return 1;
    for (int i = 0; i < 8; ++i) if (rate(i) != x(4 + i) || batch(i) != rate(i)) return 1;

    std::puts("installed runtime-only consumer passed");
}
