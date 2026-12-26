#include <vdsp/vdsp.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

static_assert(!vdsp::Sample<int>);
static_assert(!vdsp::BufferElement<std::uint16_t> && !vdsp::BufferElement<float *>);

template<vdsp::BufferElement T>
bool packedConsumer() {
    vdsp::Buffer<T> x(3, static_cast<T>(7));
    vdsp::PackedBuffer<T> p(x, {0, 1});
    const auto copies = p.unpack(false);
    vdsp::PackedBuffer<T> repacked(copies);
    auto views = std::move(repacked).unpack(true);
    const vdsp::PackedBuffer<T> result(std::move(views), true);
    return result.size() == 3 && result.buffer()[2] == static_cast<T>(7);
}

template<typename B, typename Stage>
concept PipeInPlaceAssignable = requires(B &b, Stage &&stage) { b |= std::forward<Stage>(stage); };

int main() {
    auto rates = vdsp::interp::sinc(2.0, 16) | vdsp::interp::sinc(0.5, 16);
    static_assert(!PipeInPlaceAssignable<vdsp::Buffer<float>, decltype(rates)>);
    vdsp::Buffer<float> signal(9, 1.0f), cutoff(9, 2.0f);
    if ((signal | rates).eval().size() != signal.size()) return 1;
    auto filtered = (signal | vdsp::fir::lowpass(cutoff, 10, 9, 3)).eval();
    if (filtered.size() != 9 || !std::isfinite(filtered[4])) return 1;

    if (!packedConsumer<float>() || !packedConsumer<double>() ||
        !packedConsumer<std::int32_t>() || !packedConsumer<std::uint32_t>() ||
        !packedConsumer<std::int64_t>() || !packedConsumer<std::uint64_t>()) return 1;

    vdsp::Buffer<double> x(19, 0.25), cut(19, 1000.0);
    auto y = vdsp::biquad::lowpass(x, cut, 48000, 0.707, 8).eval();
    const double w = 2 * std::numbers::pi * 1000 / 48000;
    const double b0 = (1 - std::cos(w)) / (2 * (1 + std::sin(w) / (2 * 0.707)));
    if (y.size() != 19 || std::abs(y[0] - 0.25 * b0) > 1e-12) return 1;

    const auto *data = x.data();
    x |= vdsp::biquad::lowpass(cut, 48000, 0.707, 8);
    if (x.data() != data) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (x[i] != y[i]) return 1;
    }

    auto rate = vdsp::interp::sinc(x, 1.0, 9).eval();
    if (vdsp::interp::calc_output_length(19, 2.0) != 38 ||
        vdsp::interp::calc_input_length(20, 2.0) != 10) return 1;

    const std::vector<std::size_t> starts{0, 9};
    vdsp::PackedBuffer<double> px(x, starts);
    const auto batch = (px | vdsp::interp::sinc(1.0, 9)).eval();
    const auto fixed = (px | vdsp::interp::sinc(2.0, 8, vdsp::interp::Padding::ClampPad)).eval();
    if (rate.size() != 19 || batch.indices() != starts || batch.size() != 19 ||
        fixed.size() != 38 || fixed.indices() != std::vector<std::size_t>{0, 18}) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (rate[i] != x[i] || batch.buffer()[i] != x[i] || fixed.buffer()[2 * i] != x[i]) return 1;
    }

    vdsp::Buffer<double> vrRatios(19, 2.0);
    if (vdsp::interp::calc_output_length(vrRatios) != 38 ||
        vdsp::interp::calc_input_length(vrRatios, 20) != 10) return 1;
    const auto vrSingle =
        vdsp::interp::sinc(x, vrRatios, 8, vdsp::interp::Padding::ReflectPad).eval();
    if (vrSingle.size() != 38) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (vrSingle[2 * i] != x[i]) return 1;
    }

    auto vrBatch =
        (px | vdsp::interp::sinc(vrRatios, 8, vdsp::interp::Padding::CircularPad)).eval();
    auto [vrBuf, vrIdx] = std::move(vrBatch);
    vdsp::PackedBuffer<double> vrPacked(std::move(vrBuf), vrIdx);
    const auto vrUnpacked = std::move(vrPacked).unpack(true);
    if (vrIdx != std::vector<std::size_t>{0, 18} || vrUnpacked.size() != 2 ||
        vrUnpacked[0].size() != 18 || vrUnpacked[1].size() != 20) return 1;
    for (std::size_t i = 0; i < 10; ++i) {
        if (vrUnpacked[1][2 * i] != x[9 + i]) return 1;
    }

    // Expression-template arithmetic & pipeline chain.
    auto mixed = ((x | vdsp::fir::lowpass(cut, 48000, 9, 8)) * 0.5 + 0.5 * x).eval();
    if (mixed.size() != 19 || !std::isfinite(mixed[10])) return 1;

    std::puts("installed runtime-only consumer passed");
    return 0;
}
