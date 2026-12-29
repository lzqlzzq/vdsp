#pragma once

namespace vdsp::halide::interp {
enum class Mode { Table, Farrow };
inline constexpr int kMaxTaps = 16384;
inline constexpr int kSubPhases = 16;
inline constexpr int kFarrowOrder = 5;
inline constexpr int kPolyTerms = kFarrowOrder + 1;
}  // namespace vdsp::halide::interp
