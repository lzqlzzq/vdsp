#pragma once

namespace vdsp::iir {

// Eight full CPU SOS chunks fit in a 1021-sample sequence. Use a power of
// two for the first-order float output gather and for the GPU schedules.
inline constexpr int chunk_size(bool gpu, bool firstOrder) {
    return gpu || firstOrder ? 256 : 120;
}

// The low bits describe chunk i in signal order. The high bits store the
// logical index of the chunk at position i in the CPU work order.
inline constexpr int resetAtStart = 1;
inline constexpr int resetInside = 2;
inline constexpr int chunkIndexShift = 2;

}  // namespace vdsp::iir
