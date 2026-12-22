#include <vdsp/fir.hpp>
#include <vdsp/biquad.hpp>
#include <vdsp/sinc_interp.hpp>
#include <vdsp/varlen.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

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
    Halide::Runtime::Buffer<float> signal(9), cutoff(9);
    signal.fill(1); cutoff.fill(2);
    auto filtered = vdsp::fir::lowpass(signal, cutoff, 10, 9, 3);
    if (filtered.width() != 9 || !std::isfinite(filtered(4))) return 1;
    if (!varlenConsumer<float>() || !varlenConsumer<double>() ||
        !varlenConsumer<std::int32_t>() || !varlenConsumer<std::uint32_t>() ||
        !varlenConsumer<std::int64_t>() || !varlenConsumer<std::uint64_t>()) return 1;
    Halide::Runtime::Buffer<double> x(19), cut(19);
    x.fill(0.25); cut.fill(1000.0);
    auto y = vdsp::biquad(x, cut, 48000, 0.707, 8, vdsp::LowPass);
    const double w = 2 * std::numbers::pi * 1000 / 48000;
    const double b0 = (1 - std::cos(w)) / (2 * (1 + std::sin(w) / (2 * 0.707)));
    if (y.dim(0).extent() != 19 || std::abs(y(0) - 0.25 * b0) > 1e-12) return 1;
    const auto data = x.data();
    vdsp::biquad_(x, cut, 48000, 0.707, 8, vdsp::LowPass);
    if (x.data() != data) return 1;
    for (int i = 0; i < 19; ++i) if (x(i) != y(i)) return 1;

    auto rate = vdsp::sinc_interp(x, 1.0, 9);
    if (vdsp::sinc_interp_output_length(19, 2.0) != 38 ||
        vdsp::sinc_interp_input_length(20, 2.0) != 10) return 1;
    const std::vector<std::size_t> starts{0, 9};
    const auto batch = vdsp::sinc_interp_varlen(x, 1.0, 9, starts);
    const auto fixed = vdsp::sinc_interp_varlen(x, 2.0, 8, vdsp::ClampPad, starts);
    if (rate.width() != 19 || batch.second != starts || batch.first.width() != 19 ||
        fixed.first.width() != 38 || fixed.second != std::vector<std::size_t>{0, 18}) return 1;
    for (int i = 0; i < 19; ++i) {
        if (rate(i) != x(i) || batch.first(i) != x(i) || fixed.first(2 * i) != x(i)) return 1;
    }

    Halide::Runtime::Buffer<double> vrRatios(19);
    vrRatios.fill(2.0);
    if (vdsp::sinc_interp_output_length(vrRatios) != 38 ||
        vdsp::sinc_interp_input_length(vrRatios, 20) != 10) return 1;
    const auto vrSingle = vdsp::sinc_interp(x, vrRatios, 8, vdsp::ReflectPad);
    if (vrSingle.width() != 38) return 1;
    for (int i = 0; i < 19; ++i) if (vrSingle(2 * i) != x(i)) return 1;
    auto [vrBatch, vrIdx] = vdsp::sinc_interp_varlen(
        x, vrRatios, 8, vdsp::CircularPad, {0, 9});
    const auto vrDefault = vdsp::sinc_interp_varlen(x, vrRatios, 8, starts);
    if (vrDefault.second != vrIdx || vrDefault.first.width() != 38) return 1;
    const auto vrUnpacked = vdsp::unpack_varlen(std::move(vrBatch), vrIdx);
    if (vrIdx != std::vector<std::size_t>{0, 18} || vrUnpacked.size() != 2 ||
        vrUnpacked[0].width() != 18 || vrUnpacked[1].width() != 20) return 1;
    for (int i = 0; i < 10; ++i) if (vrUnpacked[1](2 * i) != x(9 + i)) return 1;

    const auto sequences = vdsp::unpack_varlen(rate, {0, 3});
    const auto [packed, indices] = vdsp::pack_varlen(sequences);
    if (indices != std::vector<std::size_t>{0, 3} || packed.width() != 19) return 1;
    for (int i = 0; i < 19; ++i) if (packed(i) != rate(i)) return 1;
    auto single = vdsp::unpack_varlen(std::move(rate), {0});
    const auto pointer = single[0].data();
    auto moved = vdsp::pack_varlen(std::move(single));
    if (!single.empty() || moved.first.data() != pointer) return 1;
    auto views = vdsp::unpack_varlen(std::move(moved.first), {0, 3});
    if (moved.first.data() || views[0].data() != pointer || views[1].data() != pointer + 3 ||
        views[1].dim(0).min() != 0 || views[1](4) != x(7)) return 1;

    std::puts("installed runtime-only consumer passed");
}
