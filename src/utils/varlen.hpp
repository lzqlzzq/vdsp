#pragma once

#include <HalideBuffer.h>
#include "vdsp/backend.hpp"

namespace vdsp::detail {
Halide::Runtime::Buffer<void> crop_varlen_buffer(Halide::Runtime::Buffer<void> source,
                                                Backend backend, int start, int length);
}  // namespace vdsp::detail
