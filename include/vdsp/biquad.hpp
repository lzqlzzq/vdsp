#pragma once

#include "vdsp/expr.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace vdsp::biquad {

using vdsp::Sample;

enum class Type { LowPass, HighPass };

namespace detail {

using vdsp::detail::ControlRef;

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_biquad_expr(BasicExpr<T, Packed> in, ControlRef<T> cutOff,
                                     double sf, double Q, std::size_t chunkSize, Type type);

template<ControlInput C>
struct BiquadStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = true;

    ControlRef<control_sample_t<C>> cutOff;
    double sf;
    double Q;
    std::size_t chunkSize;
    Type type;

    template<SignalInput In>
        requires CompatibleControl<In, C>
    auto operator()(In &&in) const {
        return make_biquad_expr(vdsp::detail::as_expr(std::forward<In>(in)), cutOff,
                                sf, Q, chunkSize, type);
    }
};

}  // namespace detail

// Pipe stage closures (preserves_length = true)
template<ControlInput C>
auto filter(C &&cutOff, double sf, double Q, std::size_t chunkSize, Type type) {
    return detail::BiquadStage<std::remove_cvref_t<C>>{
        {}, detail::ControlRef<control_sample_t<C>>(std::forward<C>(cutOff)), sf, Q, chunkSize, type};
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
