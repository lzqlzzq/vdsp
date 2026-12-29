#include "core/runtime/halide_ir.hpp"

namespace vdsp::halide_ir::fir {
using namespace Halide;
using Halide::Expr;

// Build and schedule the linear-phase symmetric FIR convolution pipeline.
// Stores only the left half of the symmetric impulse response h(0..ceil(taps/2)-1, row)
// and folds mirrored tap pairs x(pos + delay - t) + x(pos + delay - (taps - 1) + t) before
// multiplying by h(t, row).
Func build_fir_pipeline(bool packed, const Target &target, Type type, ImageParam x, ImageParam h,
                        ImageParam plan, Expr base, Expr taps, Expr mode, Expr magic, Expr shift) {
    const bool gpu = target.has_gpu_feature();
    const int lanes = gpu ? 1 : target.natural_vector_size(type);
    const int width = 4 * lanes;

    Var o, lane, k, oo, oi;
    Func meta, part, tail, edge, out;

    // 1. Resolve per-output global position, active sequence bounds, and coefficient row.
    Expr total = x.dim(0).extent();
    Expr pairs = taps / 2;
    Expr delay = select(mode == 0, 0, (taps - 1) / 2);
    Expr index = packed ? Expr(o) : fast_div_u32(o, magic, shift, target);
    index = unsafe_promise_clamped(index, 0, plan.dim(1).extent() - 1);
    Expr start = packed ? Expr(plan(1, index)) : Expr(0);
    Expr length = packed ? Expr(plan(2, index)) : total;
    meta(o) = Tuple(base + o, start, length, plan(0, index));

    Expr pos = meta(o)[0];
    Expr s = meta(o)[1];
    Expr len = meta(o)[2];
    Expr row = unsafe_promise_clamped(meta(o)[3], 0, h.dim(1).extent() - 1);
    Expr rel = pos - s;
    Expr inside = base + o - start >= taps - 1 - delay && base + o - start < length - delay;

    auto sample = [&](Expr i) { return x(unsafe_promise_clamped(i, 0, total - 1)); };
    auto coef = [&](Expr i) { return h(unsafe_promise_clamped(i, 0, h.dim(0).extent() - 1), row); };
    auto product = [&](Expr t) {
        return coef(t) * (sample(pos + delay - t) + sample(pos + delay - (taps - 1) + t));
    };
    // Halide can hoist scalar loads above a one-trip SSE2 tail guard (ADR 0003).
    auto safe_sample = [&](Expr i) { return x(clamp(i, 0, total - 1)); };
    auto safe_coef = [&](Expr i) { return h(clamp(i, 0, h.dim(0).extent() - 1), row); };
    auto safe_product = [&](Expr t) {
        return safe_coef(t) *
               (safe_sample(pos + delay - t) + safe_sample(pos + delay - (taps - 1) + t));
    };

    // 2. Interior fast path: 4x SIMD-unrolled symmetric tap-pair accumulation + remainder/tail.
    Expr zero = cast(type, 0);
    part(lane, k, o) = zero;
    RDom rt(0, pairs / width);
    rt.where(inside);
    part(lane, k, o) += product(rt * width + k * lanes + lane);

    RDom rest(0, (pairs % width) / lanes);
    rest.where(inside);
    part(lane, 0, o) += product((pairs / width) * width + rest * lanes + lane);

    if (!gpu) {
        if (lanes == 2) {
            tail(o) = select(inside && (pairs % 2 == 1), safe_product(pairs - 1), zero);
        } else {
            tail(o) = zero;
            RDom tr(0, pairs % lanes);
            tr.where(inside);
            tail(o) += product((pairs / lanes) * lanes + tr);
        }
    }

    // 3. Boundary path (!inside): Causal (0), ZeroPad (1), ClampPad (2), ReflectPad (3), CircularPad (4).
    // RDom bounds cannot reference o or meta; Halide trims these interval predicates to loop bounds.
    edge(o) = zero;
    Expr erLo = select(mode <= 1, clamp(delay - (len - 1 - rel), 0, taps), 0);
    Expr erHi = select(mode <= 1, min(rel, taps) + delay + 1, taps);
    RDom er(0, taps);
    er.where(er >= erLo && er < erHi);
    er.where(!inside);
    Expr origin = cast<uint32_t>(er);
    Expr p = cast<uint32_t>(rel) + cast<uint32_t>(delay);
    Expr size = cast<uint32_t>(len);
    Expr before = p < origin;
    Expr dist = select(before, origin - p, p - origin);
    Expr period = select(mode == 3, max(2 * (size - 1), 1), size);
    Expr rem = periodic_remainder(dist, period);
    Expr mapped =
        select(mode == 3, min(rem, period - rem), mode == 4,
               select(before && rem != 0, size - rem, rem), select(before, 0, min(dist, size - 1)));
    Expr source = select(mode <= 1, pos + (delay - er), s + cast<int32_t>(mapped));
    edge(o) += coef(min(er, taps - 1 - er)) * sample(source);

    // 4. Combine partial accumulators and add the unpaired center tap when taps is odd.
    Expr sum = edge(o);
    for (int l = 0; l < lanes; ++l)
        sum += (part(l, 0, o) + part(l, 1, o)) + (part(l, 2, o) + part(l, 3, o));
    if (!gpu) sum += tail(o);
    out(o) =
        sum + select(inside && taps % 2 == 1,
                     coef(min(pairs, (taps - 1) / 2)) * sample(max(pos + (delay - pairs), 0)), zero);

    // 5. Target schedule (512-sample parallel CPU tiles or 128-thread GPU blocks).
    if (gpu)
        out.compute_root().gpu_tile(o, oo, oi, 128, TailStrategy::GuardWithIf);
    else
        out.compute_root().split(o, oo, oi, 512, TailStrategy::GuardWithIf).parallel(oo);
    meta.compute_at(out, oi);
    part.compute_at(out, oi).unroll(k);
    part.update(0).reorder(lane, k, rt).unroll(k);
    if (!gpu) {
        part.vectorize(lane);
        part.update(0).vectorize(lane);
        part.update(1).vectorize(lane);
        tail.compute_at(out, oi);
    }
    edge.compute_at(out, oi);
    edge.update().specialize(mode <= 1);
    edge.update().specialize(mode == 2);
    return out;
}
}  // namespace vdsp::halide_ir::fir

namespace {
class FirGenerator : public Halide::Generator<FirGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1}, h{"h", 2};
    Input<Halide::Buffer<int32_t>> plan{"plan", 2};
    Input<int32_t> base{"base"}, taps{"taps"}, mode{"mode"};
    Input<uint32_t> magic{"magic"};
    Input<int32_t> shift{"shift"};
    Output<Halide::Buffer<>> output{"output", 1};
    void configure() {
        x.set_type(sample_type);
        h.set_type(sample_type);
        output.set_type(sample_type);
    }
    void generate() {
        output = vdsp::halide_ir::fir::build_fir_pipeline(varlen, get_target(), sample_type, x, h, plan,
                                                          base, taps, mode, magic, shift);
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(FirGenerator, vdsp_fir)
