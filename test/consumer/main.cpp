#include <vdsp/biquad.hpp>
#include <cmath>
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
    std::puts("installed runtime-only consumer passed");
}
