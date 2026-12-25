#pragma once
#include <Halide.h>
#include <numbers>
#include <stdexcept>

namespace vdsp::detail::fir {
using namespace Halide;
using Halide::Expr;
inline Expr chunkQuotient(Expr n, Expr magic, Expr shift, const Target &target) {
    const Expr a = cast<uint32_t>(n);
    Expr high;
    if (target.has_gpu_feature()) {
        // Four 16-bit products keep device arithmetic in 32 bits.
        const Expr al = a & 65535, ah = a >> 16;
        const Expr bl = magic & 65535, bh = magic >> 16;
        const Expr cross = ah * bl + ((al * bl) >> 16);
        high = ah * bh + (cross >> 16) + (((cross & 65535) + al * bh) >> 16);
    } else {
        high = cast<uint32_t>((cast<uint64_t>(a) * cast<uint64_t>(magic)) >> 32);
    }
    return select(magic == 0, n, cast<int32_t>(high >> cast<uint32_t>(shift)));
}

inline Expr boundaryRemainder(Expr dist, Expr period) {
    Expr r = dist - period;
    const Expr d = min(period, 8192);
    for (int bit = 12; bit >= 0; --bit) {
        const Expr step = d << bit;
        r -= select(r >= step, step, 0);
    }
    return select(dist < period, dist, r);
}
inline Func pipeline(bool packed, const Target &target, Type type, ImageParam x, ImageParam h,
                     ImageParam plan, Expr base, Expr taps, Expr mode, Expr magic, Expr shift) {
    const bool gpu = target.has_gpu_feature();
    const int lanes = gpu ? 1 : target.natural_vector_size(type), width = 4 * lanes;
    Var o, lane, k, oo, oi;
    Func meta, part, tail, edge, out;
    Expr total = x.dim(0).extent(), pairs = taps / 2, delay = select(mode == 0, 0, (taps - 1) / 2);
    Expr index = packed ? Expr(o) : chunkQuotient(o, magic, shift, target);
    index = unsafe_promise_clamped(index, 0, plan.dim(1).extent() - 1);
    Expr start = packed ? Expr(plan(1, index)) : Expr(0),
         length = packed ? Expr(plan(2, index)) : total;
    meta(o) = Tuple(base + o, start, length, plan(0, index));
    Expr pos = meta(o)[0], s = meta(o)[1], len = meta(o)[2],
         row = unsafe_promise_clamped(meta(o)[3], 0, h.dim(1).extent() - 1);
    Expr rel = pos - s,
         inside = base + o - start >= taps - 1 - delay && base + o - start < length - delay;
    auto sample = [&](Expr i) { return x(unsafe_promise_clamped(i, 0, total - 1)); };
    auto coef = [&](Expr i) { return h(unsafe_promise_clamped(i, 0, h.dim(0).extent() - 1), row); };
    auto product = [&](Expr t) {
        return coef(t) * (sample(pos + delay - t) + sample(pos + delay - (taps - 1) + t));
    };
    // Halide can hoist scalar loads above a one-trip SSE2 tail guard.
    auto safeSample = [&](Expr i) { return x(clamp(i, 0, total - 1)); };
    auto safeCoef = [&](Expr i) { return h(clamp(i, 0, h.dim(0).extent() - 1), row); };
    auto safeProduct = [&](Expr t) {
        return safeCoef(t) *
               (safeSample(pos + delay - t) + safeSample(pos + delay - (taps - 1) + t));
    };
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
            tail(o) = select(inside && (pairs % 2 == 1), safeProduct(pairs - 1), zero);
        } else {
            tail(o) = zero;
            RDom tr(0, pairs % lanes);
            tr.where(inside);
            tail(o) += product((pairs / lanes) * lanes + tr);
        }
    }
    edge(o) = zero;
    // RDom bounds cannot reference o or meta. Halide trims these interval
    // predicates to loop bounds. Limit rel before adding delay to avoid overflow.
    Expr erLo = select(mode <= 1, clamp(delay - (len - 1 - rel), 0, taps), 0);
    Expr erHi = select(mode <= 1, min(rel, taps) + delay + 1, taps);
    RDom er(0, taps);
    er.where(er >= erLo && er < erHi);
    er.where(!inside);
    Expr origin = cast<uint32_t>(er), p = cast<uint32_t>(rel) + cast<uint32_t>(delay),
         size = cast<uint32_t>(len);
    Expr before = p < origin, dist = select(before, origin - p, p - origin);
    Expr period = select(mode == 3, max(2 * (size - 1), 1), size);
    Expr rem = boundaryRemainder(dist, period);
    Expr mapped =
        select(mode == 3, min(rem, period - rem), mode == 4,
               select(before && rem != 0, size - rem, rem), select(before, 0, min(dist, size - 1)));
    Expr source = select(mode <= 1, pos + (delay - er), s + cast<int32_t>(mapped));
    edge(o) += coef(min(er, taps - 1 - er)) * sample(source);
    Expr sum = edge(o);
    for (int l = 0; l < lanes; ++l)
        sum += (part(l, 0, o) + part(l, 1, o)) + (part(l, 2, o) + part(l, 3, o));
    if (!gpu)
        sum += tail(o);
    // Clamp the speculative center load on edge outputs.
    out(o) =
        sum + select(inside && taps % 2 == 1,
                     coef(min(pairs, (taps - 1) / 2)) * sample(max(pos + (delay - pairs), 0)), zero);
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
} // namespace vdsp::detail::fir
