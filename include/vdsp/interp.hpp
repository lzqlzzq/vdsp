#pragma once

#include "vdsp/expr.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp::interp {

using vdsp::Sample;

enum class Padding { ZeroPad, ClampPad, ReflectPad, CircularPad };

namespace detail {

struct FixedRateTag {};

template<typename InExpr, typename RateCap, Sample T, bool Packed>
struct InterpSincExpr : vdsp::ExprBase<InterpSincExpr<InExpr, RateCap, T, Packed>, T, Packed> {
    InExpr input;
    RateCap rate;
    double fixedRatio;
    std::size_t taps;
    Padding padding;

    InterpSincExpr(InExpr in, RateCap r, double ratio, std::size_t numTaps, Padding pad)
        : input(std::move(in)), rate(std::move(r)), fixedRatio(ratio), taps(numTaps), padding(pad) {}

    std::int32_t lower(vdsp::detail::FlatGraph &graph) const {
        if (const auto existing = graph.find_expr(this->id()); existing >= 0) return existing;
        const auto inIdx = input.lower(graph);
        vdsp::detail::FlatNode node;
        node.exprId = this->id();
        node.kind = vdsp::detail::OpKind::InterpSinc;
        node.in0 = inIdx;
        if constexpr (std::same_as<RateCap, FixedRateTag>) {
            node.p0 = fixedRatio;
            node.e1 = 0;
        } else {
            node.ctrl0 = vdsp::detail::control_storage(rate);
            node.ctrl0Indices = vdsp::detail::control_indices(rate);
            node.e1 = 1;
        }
        node.s0 = taps;
        node.e0 = static_cast<std::uint8_t>(padding);
        node.packed = Packed;
        return graph.add_node(node);
    }
};

struct InterpSincFixedStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = false;

    double ratio;
    std::size_t taps;
    Padding padding;

    template<SignalInput In>
    auto operator()(In &&in) const {
        auto sig = vdsp::detail::capture_signal(std::forward<In>(in));
        return InterpSincExpr<decltype(sig), FixedRateTag, signal_sample_t<In>, signal_is_packed_v<In>>(
            std::move(sig), FixedRateTag{}, ratio, taps, padding);
    }
};

template<typename CCap>
struct InterpSincVarStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = false;
    using control_type = typename CCap::value_object;

    CCap ratios;
    std::size_t taps;
    Padding padding;

    template<SignalInput In>
        requires CompatibleControl<In, control_type>
    auto operator()(In &&in) const {
        auto sig = vdsp::detail::capture_signal(std::forward<In>(in));
        return InterpSincExpr<decltype(sig), CCap, signal_sample_t<In>, signal_is_packed_v<In>>(
            std::move(sig), ratios, 0.0, taps, padding);
    }
};

}  // namespace detail

// Pipe stage closures (preserves_length = false)
inline auto sinc(double ratio, std::size_t taps, Padding padding = Padding::ZeroPad) {
    return detail::InterpSincFixedStage{{}, ratio, taps, padding};
}

template<ControlInput C>
auto sinc(C &&ratios, std::size_t taps, Padding padding = Padding::ZeroPad) {
    auto cap = vdsp::detail::capture_object(std::forward<C>(ratios));
    return detail::InterpSincVarStage<decltype(cap)>{
        {}, std::move(cap), taps, padding};
}

// Direct functional builders
template<SignalInput In>
auto sinc(In &&x, double ratio, std::size_t taps, Padding padding = Padding::ZeroPad) {
    return sinc(ratio, taps, padding)(std::forward<In>(x));
}

template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto sinc(In &&x, C &&ratios, std::size_t taps, Padding padding = Padding::ZeroPad) {
    return sinc(std::forward<C>(ratios), taps, padding)(std::forward<In>(x));
}

// Generic resampling clock length-planning helpers
std::size_t calc_output_length(std::size_t inputLength, double ratio);
std::size_t calc_input_length(std::size_t outputs, double ratio);

template<Sample T>
std::size_t calc_output_length(const Buffer<T> &ratios);

template<Sample T>
std::size_t calc_input_length(const Buffer<T> &ratios, std::size_t outputs);

std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    std::size_t inputLength, double ratio, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    const Buffer<T> &ratios, const std::vector<std::size_t> &indices);

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    const PackedBuffer<T> &ratios);

}  // namespace vdsp::interp
