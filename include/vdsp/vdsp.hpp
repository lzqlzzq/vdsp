#pragma once

// Umbrella header for direct DSP operators and buffer types.
// Excludes <vdsp/pipeline.hpp> so standard consumers compile without Halide headers.
#include "vdsp/backend.hpp"
#include "vdsp/buffer.hpp"
#include "vdsp/biquad.hpp"
#include "vdsp/fir.hpp"
#include "vdsp/iir.hpp"
#include "vdsp/interp.hpp"
