#pragma once

#include "vdsp/expr.hpp"

#include <cstddef>
#include <cstdint>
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

struct EmptyControl {};

template<typename InExpr, typename C1Cap, typename C2Cap, Sample T, bool Packed>
struct FirExpr : vdsp::ExprBase<FirExpr<InExpr, C1Cap, C2Cap, T, Packed>, T, Packed> {
    InExpr input;
    C1Cap lowCutOff;
    C2Cap highCutOff;
    double sf;
    std::size_t taps;
    std::size_t chunkSize;
    std::uint8_t response;
    Window window;
    Boundary boundary;

    FirExpr(InExpr in, C1Cap low, C2Cap high, double sampleRate, std::size_t numTaps,
            std::size_t chunk, std::uint8_t resp, Window win, Boundary bnd)
        : input(std::move(in)),
          lowCutOff(std::move(low)),
          highCutOff(std::move(high)),
          sf(sampleRate),
          taps(numTaps),
          chunkSize(chunk),
          response(resp),
          window(win),
          boundary(bnd) {}

    std::int32_t lower(vdsp::detail::FlatGraph &graph) const {
        if (const auto existing = graph.find_expr(this->id()); existing >= 0) return existing;
        const auto inIdx = input.lower(graph);
        vdsp::detail::FlatNode node;
        node.exprId = this->id();
        node.kind = vdsp::detail::OpKind::Fir;
        node.in0 = inIdx;
        node.ctrl0 = vdsp::detail::control_storage(lowCutOff);
        node.ctrl0Indices = vdsp::detail::control_indices(lowCutOff);
        if constexpr (!std::same_as<C2Cap, EmptyControl>) {
            node.ctrl1 = vdsp::detail::control_storage(highCutOff);
            node.ctrl1Indices = vdsp::detail::control_indices(highCutOff);
        }
        node.p0 = sf;
        node.s0 = taps;
        node.s1 = chunkSize;
        node.e0 = response;
        node.e1 = static_cast<std::uint8_t>(window);
        node.e2 = static_cast<std::uint8_t>(boundary);
        node.packed = Packed;
        return graph.add_node(node);
    }
};

template<typename C1Cap, typename C2Cap>
struct FirStage : vdsp::detail::StageTag {
    static constexpr bool preserves_length = true;
    using control1_type = typename C1Cap::value_object;

    C1Cap lowCutOff;
    C2Cap highCutOff;
    double sf;
    std::size_t taps;
    std::size_t chunkSize;
    std::uint8_t response;
    Window window;
    Boundary boundary;

    template<SignalInput In>
        requires CompatibleControl<In, control1_type> &&
                 (std::same_as<C2Cap, EmptyControl> ||
                  CompatibleControl<In, typename C2Cap::value_object>)
    auto operator()(In &&in) const {
        auto sig = vdsp::detail::capture_signal(std::forward<In>(in));
        return FirExpr<decltype(sig), C1Cap, C2Cap, signal_sample_t<In>, signal_is_packed_v<In>>(
            std::move(sig), lowCutOff, highCutOff, sf, taps, chunkSize, response, window, boundary);
    }
};

template<ControlInput C>
auto make_single_stage(C &&cutOff, double sf, std::size_t taps, std::size_t chunkSize,
                       std::uint8_t response, Window window, Boundary boundary) {
    auto cap = vdsp::detail::capture_object(std::forward<C>(cutOff));
    return FirStage<decltype(cap), EmptyControl>{
        {}, std::move(cap), EmptyControl{}, sf, taps, chunkSize, response, window, boundary};
}

template<ControlInput C1, ControlInput C2>
auto make_band_stage(C1 &&lowCutOff, C2 &&highCutOff, double sf, std::size_t taps,
                     std::size_t chunkSize, std::uint8_t response, Window window, Boundary boundary) {
    auto c1 = vdsp::detail::capture_object(std::forward<C1>(lowCutOff));
    auto c2 = vdsp::detail::capture_object(std::forward<C2>(highCutOff));
    return FirStage<decltype(c1), decltype(c2)>{
        {}, std::move(c1), std::move(c2), sf, taps, chunkSize, response, window, boundary};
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
