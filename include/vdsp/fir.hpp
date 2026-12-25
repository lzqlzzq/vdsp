#pragma once

#include "vdsp/expr.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace vdsp::fir {

using vdsp::Sample;

enum class Window { Kaiser, Hann, Hamming, Blackman };

// All Boundary modes preserve sequence length (same-mode N -> N, preserves_length = true):
// Causal: zero-state causal filter (delay = 0, x[m] = 0 for m < 0).
// ZeroPad / ClampPad / ReflectPad / CircularPad: centered linear-phase filter
// (delay = floor((taps - 1) / 2)) with per-sequence two-sided boundary extension.
enum class Boundary { Causal, ZeroPad, ClampPad, ReflectPad, CircularPad };

namespace detail {

using vdsp::detail::ControlRef;

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_fir_expr(BasicExpr<T, Packed> in, ControlRef<T> lowCutOff,
                                  std::optional<ControlRef<T>> highCutOff, double sf,
                                  std::size_t taps, std::size_t chunkSize, std::uint8_t response,
                                  Window window, Boundary boundary);

template<ControlInput C1, ControlInput C2 = C1>
struct FirStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = true;
    using T = control_sample_t<C1>;

    ControlRef<T> lowCutOff;
    std::optional<ControlRef<T>> highCutOff;
    double sf;
    std::size_t taps;
    std::size_t chunkSize;
    std::uint8_t response;
    Window window;
    Boundary boundary;

    template<SignalInput In>
        requires CompatibleControl<In, C1> && CompatibleControl<In, C2>
    auto operator()(In &&in) const {
        return make_fir_expr(vdsp::detail::as_expr(std::forward<In>(in)), lowCutOff, highCutOff,
                             sf, taps, chunkSize, response, window, boundary);
    }
};

template<ControlInput C>
auto make_single_stage(C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
                       std::uint8_t response, Window window, Boundary boundary) {
    return FirStage<std::remove_cvref_t<C>>{
        {}, ControlRef<control_sample_t<C>>(std::forward<C>(cutOff)), std::nullopt,
        sf, taps, chunkSize, response, window, boundary};
}

template<ControlInput C1, ControlInput C2>
auto make_band_stage(C1 &&lowCutOff, C2 &&highCutOff, double sf, std::size_t taps,
                     std::size_t chunkSize, std::uint8_t response, Window window, Boundary boundary) {
    using Ref = ControlRef<control_sample_t<C1>>;
    return FirStage<std::remove_cvref_t<C1>, std::remove_cvref_t<C2>>{
        {}, Ref(std::forward<C1>(lowCutOff)), Ref(std::forward<C2>(highCutOff)),
        sf, taps, chunkSize, response, window, boundary};
}

}  // namespace detail

// Pipe stage closures (preserves_length = true)
template<ControlInput C>
auto lowpass(C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
             Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return detail::make_single_stage(std::forward<C>(cutOff), sf, taps, chunkSize, 0, window, boundary);
}

template<ControlInput C>
auto highpass(C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return detail::make_single_stage(std::forward<C>(cutOff), sf, taps, chunkSize, 1, window, boundary);
}

template<ControlInput C1, ControlInput C2>
    requires std::same_as<control_sample_t<C1>, control_sample_t<C2>>
auto bandpass(C1 &&lowCutOff, C2 &&highCutOff, double sf,
              std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return detail::make_band_stage(std::forward<C1>(lowCutOff), std::forward<C2>(highCutOff),
                                   sf, taps, chunkSize, 2, window, boundary);
}

template<ControlInput C1, ControlInput C2>
    requires std::same_as<control_sample_t<C1>, control_sample_t<C2>>
auto bandstop(C1 &&lowCutOff, C2 &&highCutOff, double sf,
              std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return detail::make_band_stage(std::forward<C1>(lowCutOff), std::forward<C2>(highCutOff),
                                   sf, taps, chunkSize, 3, window, boundary);
}

// Direct functional builders
template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto lowpass(In &&x, C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
             Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return lowpass(std::forward<C>(cutOff), sf, taps, chunkSize, window, boundary)(std::forward<In>(x));
}

template<SignalInput In, ControlInput C>
    requires CompatibleControl<In, C>
auto highpass(In &&x, C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return highpass(std::forward<C>(cutOff), sf, taps, chunkSize, window, boundary)(std::forward<In>(x));
}

template<SignalInput In, ControlInput C1, ControlInput C2>
    requires CompatibleControl<In, C1> && CompatibleControl<In, C2>
auto bandpass(In &&x, C1 &&lowCutOff, C2 &&highCutOff, double sf,
              std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return bandpass(std::forward<C1>(lowCutOff), std::forward<C2>(highCutOff),
                    sf, taps, chunkSize, window, boundary)(std::forward<In>(x));
}

template<SignalInput In, ControlInput C1, ControlInput C2>
    requires CompatibleControl<In, C1> && CompatibleControl<In, C2>
auto bandstop(In &&x, C1 &&lowCutOff, C2 &&highCutOff, double sf,
              std::size_t taps, std::size_t chunkSize,
              Window window = Window::Kaiser, Boundary boundary = Boundary::Causal) {
    return bandstop(std::forward<C1>(lowCutOff), std::forward<C2>(highCutOff),
                    sf, taps, chunkSize, window, boundary)(std::forward<In>(x));
}

}  // namespace vdsp::fir
