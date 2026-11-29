#include <vdsp/biquad.hpp>
#include <vdsp/sinc_fixed_rate.hpp>
#include <vdsp/sinc_variable_rate.hpp>
#include <vdsp/varlen.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>

static_assert(!vdsp::BiquadSample<int>);
static_assert(!vdsp::SincSample<int>);
static_assert(!vdsp::VarlenSample<std::uint16_t> && !vdsp::VarlenSample<float *>);

template<vdsp::VarlenSample T>
bool varlenConsumer() {
    Halide::Runtime::Buffer<T> x(3);
    x.fill(static_cast<T>(7));
    const auto copies = vdsp::unpack_varlen(x, {0, 1});
    auto packed = vdsp::pack_varlen(copies);
    auto views = vdsp::unpack_varlen(std::move(packed.first), packed.second);
    const auto result = vdsp::pack_varlen(std::move(views));
    return result.first.width() == 3 && result.first(2) == static_cast<T>(7);
}

int main() {
    if (!varlenConsumer<float>() || !varlenConsumer<double>() ||
        !varlenConsumer<std::int32_t>() || !varlenConsumer<std::uint32_t>() ||
        !varlenConsumer<std::int64_t>() || !varlenConsumer<std::uint64_t>()) return 1;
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

    // A constant signal must be reproduced at integer grid positions.
    Halide::Runtime::Buffer<float> sx(64);
    sx.fill(0.5f);
    Halide::Runtime::Buffer<double> grid(8);
    grid.fill(16.0);
    auto sy = vdsp::sinc_resample_variable_rate(sx, grid, 8);
    if (sy.dim(0).extent() != 8) return 1;
    for (int i = 0; i < 8; ++i) if (sy(i) != 0.5f) return 1;
    const auto sequences = vdsp::unpack_varlen(sy, {0, 3});
    const auto [packed, indices] = vdsp::pack_varlen(sequences);
    if (indices != std::vector<std::size_t>{0, 3} || packed.width() != 8) return 1;
    for (int i = 0; i < 8; ++i) if (packed(i) != sy(i)) return 1;
    auto single = vdsp::unpack_varlen(std::move(sy), {0});
    const auto pointer = single[0].data();
    auto moved = vdsp::pack_varlen(std::move(single));
    if (!single.empty() || moved.first.data() != pointer) return 1;
    auto views = vdsp::unpack_varlen(std::move(moved.first), {0, 3});
    if (moved.first.data() || views[0].data() != pointer || views[1].data() != pointer + 3 ||
        views[1].dim(0).min() != 0 || views[1](4) != 0.5f) return 1;

    std::puts("installed runtime-only consumer passed");
}
