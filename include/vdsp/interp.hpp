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

using vdsp::detail::ControlRef;

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_sinc_fixed_expr(BasicExpr<T, Packed> in, double ratio,
                                         std::size_t taps, Padding padding);

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_sinc_var_expr(BasicExpr<T, Packed> in, ControlRef<T> ratios,
                                       std::size_t taps, Padding padding);

struct InterpSincFixedStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = false;

    double ratio;
    std::size_t taps;
    Padding padding;

    template<SignalInput In>
    auto operator()(In &&in) const {
        return make_sinc_fixed_expr(vdsp::detail::as_expr(std::forward<In>(in)), ratio, taps, padding);
    }
};

template<ControlInput C>
struct InterpSincVarStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = false;

    ControlRef<control_sample_t<C>> ratios;
    std::size_t taps;
    Padding padding;

    template<SignalInput In>
        requires CompatibleControl<In, C>
    auto operator()(In &&in) const {
        return make_sinc_var_expr(vdsp::detail::as_expr(std::forward<In>(in)), ratios,
                                taps, padding);
    }
};

}  // namespace detail

// Pipe stage closures (preserves_length = false)
inline auto sinc(double ratio, std::size_t taps, Padding padding = Padding::ZeroPad) {
    return detail::InterpSincFixedStage{{}, ratio, taps, padding};
}

template<ControlInput C>
auto sinc(C &&ratios, std::size_t taps, Padding padding = Padding::ZeroPad) {
    return detail::InterpSincVarStage<std::remove_cvref_t<C>>{
        {}, detail::ControlRef<control_sample_t<C>>(std::forward<C>(ratios)), taps, padding};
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
