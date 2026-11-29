#pragma once

// Internal pipeline for vdsp::sinc_resample_variable_rate (not part of the public API).
//
// Grid-driven fractional-delay interpolation with a direct-form Farrow weight:
//
//   u        = 2 * dev,  dev in [-0.5, 0.5]
//   w_o(t)   = sum_j coef(t,j) u^j
//   y[o]     = (sum_t w_o(t) x[idx[o] - halfWidth + t]) / sum_j S_j u^j
//
// The normalized Kaiser-windowed-sinc kernel is approximated per tap by a
// degree-kFarrowOrder polynomial in u; coefficients and the DC denominator
// S_j are designed on the host (see farrow.hpp) and passed as small input
// buffers.  Compared with the previous phase table this removes the per-call
// table build and the per-thread table rows: the coefficient array is shared
// by every output, so it is a broadcast/L1 load, and x is the only streamed
// input.
//
// The CPU schedule splits the tap loop into kLanes independent partial sums so
// the tap axis vectorizes with contiguous loads from x and from each
// coefficient row; the GPU builds a serial per-output reduction (one register
// accumulator, tap loop unrolled by 4) instead.

#include <type_traits>
#include <vector>

#include "farrow.hpp"
#include "vdsp/sinc_variable_rate.hpp"
#include "Halide.h"

namespace vdsp::detail::sinc_variable_rate {

using namespace Halide;

inline Expr D(double v) {
    return Expr(v);
}

constexpr int kLanes = 4;

template<typename T>
struct HalideScalarType;
template<>
struct HalideScalarType<float> {
    static Type type() {
        return Float(32);
    }
};
template<>
struct HalideScalarType<double> {
    static Type type() {
        return Float(64);
    }
};

struct SincInputs {
    ImageParam x, idx, dev, coef, den;
    std::vector<Argument> args;
};

struct SincGraph {
    Func part, tail, acc, out;
    Var p, t, o, l8;
    RVar rt;
    Expr taps, m;
    std::vector<Argument> args;
};

template<typename T>
SincInputs makeJitInputs() {
    ImageParam x(HalideScalarType<T>::type(), 1, "x");
    ImageParam idx(Int(32), 1, "idx");
    ImageParam dev(HalideScalarType<T>::type(), 1, "dev");
    ImageParam coef(HalideScalarType<T>::type(), 2, "coef");
    ImageParam den(HalideScalarType<T>::type(), 1, "den");
    SincInputs in;
    in.x = x;
    in.idx = idx;
    in.dev = dev;
    in.coef = coef;
    in.den = den;
    in.args = {x, idx, dev, coef, den};
    return in;
}

template<typename T, bool Gpu = false>
SincGraph buildAlgorithm(const SincInputs &in) {
    SincGraph g;
    Var p("p"), t("t"), o("o"), l8("l8");
    g.p = p;
    g.t = t;
    g.o = o;
    g.l8 = l8;
    // Grid length: the loop domain of the output.  Taps come from the
    // coefficient buffer extent.
    g.m = in.idx.dim(0).extent();
    const Expr taps32 = in.coef.dim(0).extent();
    g.taps = taps32;
    const Expr N = in.x.dim(0).extent();
    const Expr h32 = (taps32 - 1) / 2;
    // Clamping the base (not each tap) keeps the window contiguous for the
    // vectorizer while making the load provably in bounds.  The host rejects
    // positions whose window does not fit inside x, so this is a no-op at run
    // time.
    const Expr base = clamp(in.idx(o) - h32, 0, max(N - taps32, 0));

    const Expr u = cast<T>(D(2.0)) * in.dev(o);
    Expr den = in.den(kFarrowOrder);
    for (int j = kFarrowOrder - 1; j >= 0; --j) {
        den = den * u + in.den(j);
    }
    auto weight = [&](const Expr &tt) -> Expr {
        Expr w = in.coef(tt, kFarrowOrder);
        for (int j = kFarrowOrder - 1; j >= 0; --j) {
            w = w * u + in.coef(tt, j);
        }
        return w;
    };

    if constexpr (Gpu) {
        // GPU: one thread per output, serial tap loop, one register
        // accumulator, unrolled by 4 for load/ILP.
        g.acc = Func("acc");
        g.acc(o) = cast<T>(0.0f);
        RDom rt(0, taps32);
        g.rt = rt;
        g.acc(o) += weight(rt) * in.x(base + rt);
        g.out = Func("out");
        g.out(o) = g.acc(o) / den;
    } else {
        const Expr full = taps32 / kLanes;
        const Expr rem = taps32 - full * kLanes;
        g.part = Func("part");
        g.part(l8, o) = cast<T>(0.0f);
        RDom rr(0, full);
        g.part(l8, o) += weight(rr * kLanes + l8) * in.x(base + rr * kLanes + l8);

        g.tail = Func("tail");
        g.tail(o) = cast<T>(0.0f);
        RDom trt(0, max(rem, 1));
        const Expr tTail = full * kLanes + trt;
        const Expr tSafe = min(tTail, taps32 - 1);
        g.tail(o) += select(trt < rem, weight(tSafe) * in.x(base + tSafe), cast<T>(0.0f));

        g.out = Func("out");
        Expr total = g.part(0, o);
        for (int j = 1; j < kLanes; ++j) {
            total += g.part(j, o);
        }
        g.out(o) = (total + g.tail(o)) / den;
    }

    g.args = in.args;
    return g;
}

// ---------------------------------------------------------------------------
// CPU schedule: the tap loop is kLanes independent partial sums vectorized
// across lanes; coefficient rows and x are contiguous across the vector.
// ---------------------------------------------------------------------------
template<typename T>
void scheduleCpu(SincGraph &g) {
    const Expr task = max(256, g.m / 256);
    g.out.compute_root().parallel(g.o, task, TailStrategy::GuardWithIf);
    g.part.compute_at(g.out, g.o);
    g.part.update(0).vectorize(g.l8, kLanes);
    g.tail.compute_at(g.out, g.o);
}

// ---------------------------------------------------------------------------
// GPU schedule: one thread per output sample, serial tap loop, one register
// accumulator, unrolled by 4.  Coefficients and the denominator are tiny
// input buffers; float only.
// ---------------------------------------------------------------------------
template<typename T>
void scheduleGpu(SincGraph &g) {
    static_assert(std::is_same_v<T, float>, "GPU sinc_variable_rate supports float only");
    Var bo("o_b"), to("o_t");
    g.out.compute_root()
        .bound(g.o, 0, g.m)
        .gpu_tile(g.o, bo, to, 128, TailStrategy::GuardWithIf);
    g.acc.compute_at(g.out, to);
    g.acc.update(0).unroll(g.rt, 4, TailStrategy::GuardWithIf);
}

template<typename T>
Callable compilePipeline(const Target &target) {
    if constexpr (std::is_same_v<T, float>) {
        if (target.has_gpu_feature()) {
            SincGraph g = buildAlgorithm<T, true>(makeJitInputs<T>());
            scheduleGpu<T>(g);
            return g.out.compile_to_callable(g.args, target);
        }
    }
    SincGraph g = buildAlgorithm<T>(makeJitInputs<T>());
    scheduleCpu<T>(g);
    return g.out.compile_to_callable(g.args, target);
}

}  // namespace vdsp::detail::sinc_variable_rate
