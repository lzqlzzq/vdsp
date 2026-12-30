#include <vdsp/vdsp.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

static_assert(vdsp::Signal<const vdsp::PackedBuffer<double> &>);
static_assert(!vdsp::Signal<vdsp::Buffer<std::int32_t>>);
static_assert(vdsp::CompatibleBuffer<vdsp::Buffer<float>, vdsp::PackedBuffer<float>>);
static_assert(!vdsp::CompatibleBuffer<vdsp::PackedBuffer<float>, vdsp::Buffer<float>>);
static_assert(!vdsp::CompatibleBuffer<vdsp::Buffer<double>, vdsp::Buffer<float>>);
static_assert(!vdsp::Sample<int>);
static_assert(!vdsp::BufferElement<std::uint16_t> && !vdsp::BufferElement<float *>);

template<vdsp::BufferElement T>
bool packed_consumer() {
    vdsp::Buffer<T> x(3, static_cast<T>(7));
    vdsp::PackedBuffer<T> p(x, {0, 1});
    const auto copies = p.unpack(false);
    vdsp::PackedBuffer<T> repacked(copies);
    auto views = std::move(repacked).unpack(true);
    const vdsp::PackedBuffer<T> result(std::move(views), true);
    return result.size() == 3 && result.buffer()[2] == static_cast<T>(7);
}

int main() {
    vdsp::Buffer<float> signal(9, 1.0f), cutoff(9, 2.0f);
    if (vdsp::interp::sinc(vdsp::interp::sinc(signal, 2.0, 16), 0.5, 16).size() != signal.size()) return 1;
    const auto high = vdsp::interp::upsample(signal, 3);
    if (high.size() != vdsp::interp::calc_upsample_output_length(signal.size(), 3)) return 1;
    vdsp::Buffer<float> low(vdsp::interp::calc_decimate_output_length(high.size(), 3));
    if (&vdsp::interp::decimate_into(low, high, 3) != &low || low.size() != signal.size()) return 1;
    if (vdsp::interp::linear(signal, 1.5).size() != 14) return 1;
    auto filtered = vdsp::fir::lowpass(signal, cutoff, 10, 9, 3);
    if (filtered.size() != 9 || !(std::abs(filtered[8] - 1.0f) < 1e-5f)) return 1;

    if (!packed_consumer<float>() || !packed_consumer<double>() ||
        !packed_consumer<std::int32_t>() || !packed_consumer<std::uint32_t>() ||
        !packed_consumer<std::int64_t>() || !packed_consumer<std::uint64_t>()) return 1;

    vdsp::Buffer<double> x(19, 0.25), cut(19, 1000.0);
    auto y = vdsp::biquad::lowpass(x, cut, 48000, 0.707, 8);
    const double w = 2 * std::numbers::pi * 1000 / 48000;
    const double b0 = (1 - std::cos(w)) / (2 * (1 + std::sin(w) / (2 * 0.707)));
    if (y.size() != 19 || !(std::abs(y[0] - 0.25 * b0) < 1e-12)) return 1;

    const auto *data = x.data();
    vdsp::biquad::lowpass_(x, cut, 48000, 0.707, 8);
    if (x.data() != data) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (x[i] != y[i]) return 1;
    }

    auto eq = vdsp::biquad::peaking(x, cut, 48000, 0.707, 6.0, 8);
    auto inplace = vdsp::biquad::filter(x, cut, 48000, 0.707, 8, vdsp::biquad::Type::LowShelf,
                                        vdsp::Backend::Cpu);
    vdsp::biquad::filter_(inplace, cut, 48000, 0.707, 8, vdsp::biquad::Type::Peaking, 6.0,
                          vdsp::Backend::Cpu);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(eq[i]) || !(std::abs(eq[i] - inplace[i]) < 1e-12)) return 1;
    }

    auto rate = vdsp::interp::sinc(x, 1.0, 9);
    if (vdsp::interp::calc_output_length(19, 2.0) != 38 ||
        vdsp::interp::calc_input_length(20, 2.0) != 10) return 1;

    const std::vector<std::size_t> starts{0, 9};
    vdsp::PackedBuffer<double> px(x, starts);
    constexpr double identity[]{1, 0, 0, 1, 0, 0};
    auto restored = vdsp::iir::preemphasis(px, 0.5);
    vdsp::iir::deemphasis_(restored, 0.5);
    vdsp::iir::sosfilt_(restored, identity);
    auto phase = vdsp::iir::filtfilt(restored, identity, vdsp::iir::Padding::None);
    if (phase.indices() != starts ||
        !(std::abs(vdsp::iir::dc_blocker(phase).buffer()[9] - x[9]) < 1e-12)) return 1;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!(std::abs(phase.buffer()[i] - x[i]) < 1e-12)) return 1;
    }
    const auto batch = vdsp::interp::sinc(px, 1.0, 9);
    const auto fixed = vdsp::interp::sinc(px, 2.0, 8, vdsp::interp::Padding::ClampPad);
    if (rate.size() != 19 || batch.indices() != starts || batch.size() != 19 ||
        fixed.size() != 38 || fixed.indices() != std::vector<std::size_t>{0, 18}) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (rate[i] != x[i] || batch.buffer()[i] != x[i] || fixed.buffer()[2 * i] != x[i]) return 1;
    }

    vdsp::Buffer<double> vrRatios(19, 2.0);
    if (vdsp::interp::calc_output_length(vrRatios) != 38 ||
        vdsp::interp::calc_input_length(vrRatios, 20) != 10) return 1;
    auto curve = vdsp::interp::cubic(px, vrRatios);
    if (curve.indices() != fixed.indices() || curve.size() != fixed.size()) return 1;
    const auto vrSingle =
        vdsp::interp::sinc(x, vrRatios, 8, vdsp::interp::Padding::ReflectPad);
    if (vrSingle.size() != 38) return 1;
    for (std::size_t i = 0; i < 19; ++i) {
        if (vrSingle[2 * i] != x[i]) return 1;
    }

    auto vrBatch =
        vdsp::interp::sinc(px, vrRatios, 8, vdsp::interp::Padding::CircularPad);
    auto [vrBuf, vrIdx] = std::move(vrBatch);
    vdsp::PackedBuffer<double> vrPacked(std::move(vrBuf), vrIdx);
    const auto vrUnpacked = std::move(vrPacked).unpack(true);
    if (vrIdx != std::vector<std::size_t>{0, 18} || vrUnpacked.size() != 2 ||
        vrUnpacked[0].size() != 18 || vrUnpacked[1].size() != 20) return 1;
    for (std::size_t i = 0; i < 10; ++i) {
        if (vrUnpacked[1][2 * i] != x[9 + i]) return 1;
    }

    auto mixed = vdsp::fir::lowpass(rate, cut, 48000, 9, 8);
    // All nine weights are positive here. The step response increases over this interval.
    if (mixed.size() != 19 || !(rate[2] < mixed[10] && mixed[10] < rate[10])) return 1;

    std::puts("installed runtime-only consumer passed");
    return 0;
}
