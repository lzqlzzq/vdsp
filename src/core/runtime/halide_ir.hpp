#pragma once

#include <Halide.h>
#include <cstdint>
#include <vector>

namespace vdsp::halide_ir {
using namespace Halide;

namespace fir {
Func build_fir_pipeline(bool packed, const Target &target, Type type, ImageParam x, ImageParam h,
                        ImageParam plan, Expr base, Expr taps, Expr mode, Expr magic, Expr shift);
}

namespace biquad {
struct BiquadStageGraph {
    Func meanLog, coef, chunkQ, chunkM, chunkState, yc, out;
    std::vector<Argument> args;
};

BiquadStageGraph build_biquad_stage_graph(const Target &target = get_host_target());
}

inline Expr mul_high_u32(Expr a, Expr b, bool split) {
    if (!split) return cast<uint32_t>((cast<uint64_t>(a) * cast<uint64_t>(b)) >> 32);
    // Metal needs four 16-bit products and a carry instead of a widening multiply.
    const Expr al = a & 65535, ah = a >> 16;
    const Expr bl = b & 65535, bh = b >> 16;
    const Expr cross = ah * bl + ((al * bl) >> 16);
    return ah * bh + (cross >> 16) + (((cross & 65535) + al * bh) >> 16);
}

// Use the multiplier and shift for a positive divisor. A zero multiplier means one.
inline Expr fast_div_u32(Expr n, Expr magic, Expr shift, const Target &target) {
    const Expr high = mul_high_u32(cast<uint32_t>(n), magic, target.has_gpu_feature());
    return select(magic == 0, n, cast<int32_t>(high >> cast<uint32_t>(shift)));
}

// A tap can extend at most 8192 samples beyond an endpoint. Both periods
// are >= len, so after the first subtraction at most 13 bits remain.
// Cap the shifted divisor to prevent overflow on long sequences.
inline Expr periodic_remainder(Expr dist, Expr period) {
    Expr r = dist - period;
    const Expr d = min(period, 8192);
    for (int bit = 12; bit >= 0; --bit) {
        const Expr step = d << bit;
        r -= select(r >= step, step, 0);
    }
    return select(dist < period, dist, r);
}

inline void schedule_1d(Func &out, Var o, Expr extent, Type type, const Target &target) {
    Var tile, lane;
    out.compute_root().bound(o, 0, extent);
    if (target.has_gpu_feature()) {
        out.gpu_tile(o, tile, lane, 128, TailStrategy::GuardWithIf);
    } else {
        out.split(o, tile, lane, 4096, TailStrategy::GuardWithIf)
            .parallel(tile)
            .vectorize(lane, target.natural_vector_size(type), TailStrategy::GuardWithIf);
    }
}
}  // namespace vdsp::halide_ir
