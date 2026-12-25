#pragma once

#include "vdsp/expr.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace vdsp::biquad {

using vdsp::Sample;

enum class Type { LowPass, HighPass };

namespace detail {

template<typename InExpr, typename CCap, Sample T, bool Packed>
struct BiquadExpr : vdsp::ExprBase<BiquadExpr<InExpr, CCap, T, Packed>, T, Packed> {
    InExpr input;
    CCap cutOff;
    double sf;
    double Q;
    std::size_t chunkSize;
    Type type;

    BiquadExpr(InExpr in, CCap cut, double sampleRate, double q, std::size_t chunk, Type t)
        : input(std::move(in)), cutOff(std::move(cut)), sf(sampleRate), Q(q), chunkSize(chunk), type(t) {}

    std::int32_t lower(vdsp::detail::FlatGraph &graph) const {
        if (const auto existing = graph.find_expr(this->id()); existing >= 0) return existing;
        const auto inIdx = input.lower(graph);
        vdsp::detail::FlatNode node;
        node.exprId = this->id();
        node.kind = vdsp::detail::OpKind::Biquad;
        node.in0 = inIdx;
        node.ctrl0 = vdsp::detail::control_storage(cutOff);
        node.ctrl0Indices = vdsp::detail::control_indices(cutOff);
        node.p0 = sf;
        node.p1 = Q;
        node.s0 = chunkSize;
        node.e0 = static_cast<std::uint8_t>(type);
        node.packed = Packed;
        return graph.add_node(node);
    }
};

template<typename CCap>
struct BiquadStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = true;
    using control_type = typename CCap::value_object;

    CCap cutOff;
    double sf;
    double Q;
    std::size_t chunkSize;
    Type type;

    template<SignalInput In>
        requires CompatibleControl<In, control_type>
    auto operator()(In &&in) const {
        auto sig = vdsp::detail::capture_signal(std::forward<In>(in));
        return BiquadExpr<decltype(sig), CCap, signal_sample_t<In>, signal_is_packed_v<In>>(
            std::move(sig), cutOff, sf, Q, chunkSize, type);
    }
};

}  // namespace detail

// Pipe stage closures (preserves_length = true)
template<ControlInput C>
auto filter(C &&cutOff, double sf, double Q, std::size_t chunkSize, Type type) {
    auto cap = vdsp::detail::capture_object(std::forward<C>(cutOff));
    return detail::BiquadStage<decltype(cap)>{
        {}, std::move(cap), sf, Q, chunkSize, type};
}

template<ControlInput C>
auto lowpass(C &&cutOff, double sf, double Q, std::size_t chunkSize) {
    return filter(std::forward<C>(cutOff), sf, Q, chunkSize, Type::LowPass);
}

template<ControlInput C>
auto highpass(C &&cutOff, double sf, double Q, std::size_t chunkSize) {
    return filter(std::forward<C>(cutOff), sf, Q, chunkSize, Type::HighPass);
}

// Direct functional builders
template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto filter(In &&x, C &&cutOff, double sf, double Q, std::size_t chunkSize, Type type) {
    return filter(std::forward<C>(cutOff), sf, Q, chunkSize, type)(std::forward<In>(x));
}

template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto lowpass(In &&x, C &&cutOff, double sf, double Q, std::size_t chunkSize) {
    return filter(std::forward<In>(x), std::forward<C>(cutOff), sf, Q, chunkSize, Type::LowPass);
}

template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto highpass(In &&x, C &&cutOff, double sf, double Q, std::size_t chunkSize) {
    return filter(std::forward<In>(x), std::forward<C>(cutOff), sf, Q, chunkSize, Type::HighPass);
}

}  // namespace vdsp::biquad
