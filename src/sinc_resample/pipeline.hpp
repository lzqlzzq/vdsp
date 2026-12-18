#pragma once

#include "farrow.hpp"
#include <Halide.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vdsp::detail::sinc_resample {

using namespace Halide;

inline Expr mulHigh(Expr a, Expr b, bool metal) {
    if (!metal) return cast<uint32_t>((cast<uint64_t>(a) * cast<uint64_t>(b)) >> 32);
    // Metal needs four 16-bit products and a carry instead of a widening multiply.
    const Expr al = a & 65535, ah = a >> 16;
    const Expr bl = b & 65535, bh = b >> 16;
    const Expr cross = ah * bl + ((al * bl) >> 16);
    return ah * bh + (cross >> 16) + (((cross & 65535) + al * bh) >> 16);
}

struct PipelineInputs {
    Expr outputs, q, magic, shift;
    ImageParam outStart;
    ImageParam x, idx, phase, weights, den;
    Expr padMode;
    ImageParam seqStart, seqLen, seqId;
};

struct PipelineGraph {
    Func meta{"meta"}, part{"part"}, tail{"tail"}, moments{"moments"}, edge{"edge"}, out{"out"};
    Var o{"o"}, lane{"lane"}, k{"k"};
    RVar rt;
    Expr m, n, taps, padMode, phases, shortClock;
    int lanes;
};

// A tap can extend at most 8192 samples beyond an endpoint. Both periods
// are >= len, so after the first subtraction at most 13 bits remain.
// Cap the shifted divisor to prevent overflow on long sequences.
inline Expr boundaryRemainder(Expr dist, Expr period) {
    static_assert(kMaxTaps == 16384);
    Expr r = dist - period;
    const Expr d = min(period, 8192);
    for (int bit = 12; bit >= 0; --bit) {
        const Expr step = d << bit;
        r -= select(r >= step, step, 0);
    }
    return select(dist < period, dist, r);
}

inline PipelineGraph buildAlgorithm(const PipelineInputs &in, Mode mode, bool varlen,
                                    Type sampleType, const Target &target) {
    PipelineGraph g;
    const bool table = mode == Mode::Table;
    const bool gpu = target.has_gpu_feature();
    const int lanes = g.lanes = gpu ? 1 : target.natural_vector_size(sampleType);
    const int chains = table ? (gpu ? 1 : 4) : kPolyTerms;
    const int width = table ? chains * lanes : lanes;
    const Var &o = g.o, &lane = g.lane, &k = g.k;
    g.padMode = in.padMode;
    g.m = table ? in.outputs : in.idx.dim(0).extent();
    const Expr taps = g.taps = in.weights.dim(0).extent();
    const Expr n = g.n = in.x.dim(0).extent();
    const Expr left = (taps - 1) / 2, right = taps / 2;
    const Expr zero = cast(sampleType, 0);
    Expr start = 0, len = n, offset = o;
    if (varlen) {
        const Expr blocks = in.seqStart.dim(0).extent();
        const Expr c = clamp(in.seqId(o), 0, blocks - 1);
        start = in.seqStart(c);
        len = in.seqLen(c);
        if (table) offset = o - in.outStart(c);
    }

    Expr center, row, z = zero, copy;
    if (table) {
        g.phases = in.weights.dim(1).extent();
        const Expr p = cast<uint32_t>(g.phases);
        const Expr q = cast<uint32_t>(in.q);
        const auto divide = [&](Expr x) {
            const Expr hi = mulHigh(x, in.magic, target.has_feature(Target::Metal));
            return select(g.phases == 1, x, hi >> cast<uint32_t>(in.shift));
        };
        // Both dividends fit 31 bits, even if offset * q would overflow.
        const Expr x = cast<uint32_t>(offset);
        // Short CPU calls can skip the first quotient when the entire
        // numerator fits in 31 bits. Packed offsets are bounded by m - 1.
        Expr whole = divide(x);
        if (!gpu) {
            g.shortClock = cast<uint64_t>(g.m - 1) * cast<uint64_t>(q) <= INT32_MAX;
            whole = select(g.shortClock, cast<uint32_t>(0), whole);
        }
        const Expr partial = (x - whole * p) * q;
        const Expr extra = divide(partial);
        center = start + cast<int32_t>(whole * q + extra);
        row = cast<int32_t>(partial - extra * p);
        copy = row == 0;
    } else {
        center = in.idx(o);
        const Expr mu = in.phase(o);
        const Expr ph = mu * kSubPhases;
        row = min(cast<int32_t>(ph), kSubPhases - 1);
        z = 2 * (ph - cast(sampleType, row)) - 1;
        copy = mu == zero;
    }
    const Expr rel = center - start;
    const Expr end = cast<uint32_t>(rel) + cast<uint32_t>(right);
    const Expr inside = (rel >= left) && (end < cast<uint32_t>(len));
    // Keep the guards pure. A Func call inside RDom::where prevents Halide
    // from lifting the guard above the tap loop.
    const Expr activeFast = inside && !copy, activeEdge = !inside && !copy;
    g.meta(o) = Tuple(center, rel, start, len, row, z, copy);
    center = g.meta(o)[0];
    const Expr relCenter = g.meta(o)[1];
    start = g.meta(o)[2];
    len = g.meta(o)[3];
    row = g.meta(o)[4];
    z = g.meta(o)[5];
    copy = g.meta(o)[6];

    // Planning bounds the table row and center. The interior predicate
    // proves every tap in the window is inside this sequence. Communicate
    // these bounds to Halide without clamping individual SIMD lanes.
    const auto sample = [&](Expr i) { return in.x(unsafe_promise_clamped(i, 0, n - 1)); };
    const auto coefficient = [&](Expr t, Expr power) -> Expr {
        if (table) return in.weights(t, unsafe_promise_clamped(row, 0, in.weights.dim(1).extent() - 1));
        return in.weights(t, power, unsafe_promise_clamped(row, 0, kSubPhases - 1));
    };
    const auto product = [&](Expr t, Expr power) {
        return coefficient(t, power) * sample(center - left + t);
    };

    // Table chains consume disjoint vectors. Farrow chains share one
    // input vector and accumulate a separate moment for each power.
    g.part(lane, k, o) = zero;
    RDom rt(0, taps / width);
    g.rt = rt;
    rt.where(activeFast);
    const Expr tap = rt * width + lane + (table ? Expr(k * lanes) : Expr(0));
    g.part(lane, k, o) += product(tap, k);
    if (table && !gpu) {
        RDom rest(0, (taps % width) / lanes);
        rest.where(activeFast);
        const Expr t = (taps / width) * width + rest * lanes + lane;
        g.part(lane, 0, o) += product(unsafe_promise_clamped(t, 0, taps - 1), 0);
    }
    if (!gpu) {
        g.tail(k, o) = zero;
        RDom tail(0, taps % lanes);
        tail.where(activeFast);
        const Expr t = (taps / lanes) * lanes + tail;
        g.tail(k, o) += product(unsafe_promise_clamped(t, 0, taps - 1), k);
    }

    // Both center + tap and the reflection period fit uint32, even at
    // INT32_MAX samples. Keep the sign separate for Metal's 32-bit indices.
    const auto boundarySample = [&](Expr t) {
        const Expr pos = cast<uint32_t>(relCenter) + cast<uint32_t>(t);
        const Expr origin = cast<uint32_t>(left);
        const Expr before = pos < origin;
        const Expr dist = select(before, origin - pos, pos - origin);
        const Expr size = cast<uint32_t>(len);
        const Expr period = select(in.padMode == 2, max(2 * (size - 1), 1), size);
        const Expr rem = boundaryRemainder(dist, period);
        const Expr reflected = min(rem, period - rem);
        const Expr circular = select(before && rem != 0, size - rem, rem);
        const Expr clamped = select(before, 0, min(dist, size - 1));
        const Expr mapped = select(in.padMode == 2, reflected, in.padMode == 3, circular, clamped);
        return sample(start + cast<int32_t>(mapped));
    };
    g.edge(k, o) = zero;
    RDom er(0, taps);
    er.where(activeEdge);
    er.where(in.padMode != 0 || ((er >= left - relCenter) && (er < left + min(taps, len - relCenter))));
    g.edge(k, o) += coefficient(er, k) * boundarySample(er);

    const auto moment = [&](Expr j) {
        Expr sum = zero;
        for (int l = 0; l < lanes; ++l) {
            Expr v = g.part(l, j, o);
            if (table && !gpu) v = (v + g.part(l, 1, o)) + (g.part(l, 2, o) + g.part(l, 3, o));
            sum += v;
        }
        if (!gpu) sum += g.tail(j, o);
        return sum + g.edge(j, o);
    };
    Expr value;
    if (table) {
        value = moment(0);
    } else {
        static_assert(kFarrowOrder == 5);
        const Expr z2 = z * z, z4 = z2 * z2;
        const auto polynomial = [&](const auto &coef) {
            const Expr even = (coef(4) * z4 + coef(2) * z2) + coef(0);
            const Expr odd = (coef(5) * z4 + coef(3) * z2) + coef(1);
            return odd * z + even;
        };
        const Expr subphase = unsafe_promise_clamped(row, 0, kSubPhases - 1);
        // Keep SIMD reductions independent of the final polynomial. Fix
        // the numerator evaluation order across single and packed calls.
        g.moments(k, o) = moment(k);
        const Expr numerator = polynomial([&](int j) { return g.moments(j, o); });
        const Expr den = polynomial([&](int j) { return in.den(j, subphase); });
        value = (gpu ? numerator : strict_float(numerator)) / den;
    }
    g.out(o) = select(copy, sample(center), value);
    return g;
}

inline void scheduleCpu(PipelineGraph &g) {
    Var oo("oo"), oi("oi");
    g.out.compute_root().bound(g.o, 0, g.m).split(g.o, oo, oi, 2048, TailStrategy::GuardWithIf).parallel(oo);
    if (g.phases.defined())
        g.out.specialize(g.taps == 64 && g.padMode == 0 && g.phases > 1 && g.shortClock);
    if (g.moments.defined()) g.moments.compute_at(g.out, oi).unroll(g.k);
    g.meta.compute_at(g.out, oi);
    g.part.compute_at(g.out, oi).vectorize(g.lane).unroll(g.k);
    auto main = g.part.update(0);
    main.reorder(g.lane, g.k, g.rt).vectorize(g.lane).unroll(g.k);
    if (g.phases.defined()) {
        main.specialize(g.taps == 64).unroll(g.rt);
        main.specialize((g.n >= g.taps) && (g.taps % (4 * g.lanes) == 0));
        g.part.update(1).vectorize(g.lane);
    }
    main.specialize((g.n >= g.taps) && (g.taps % g.lanes == 0));
    g.tail.compute_at(g.out, oi).unroll(g.k);
    g.tail.update().unroll(g.k);
    g.edge.compute_at(g.out, oi).unroll(g.k);
    g.edge.update().unroll(g.k);
    g.edge.update().specialize(g.padMode == 0);
    g.edge.update().specialize(g.padMode == 1);
}

inline void scheduleGpu(PipelineGraph &g) {
    Var bo("o_b"), to("o_t");
    g.out.compute_root().bound(g.o, 0, g.m).gpu_tile(g.o, bo, to, 128, TailStrategy::GuardWithIf);
    g.meta.compute_at(g.out, to);
    g.part.compute_at(g.out, to).unroll(g.k);
    g.part.update().reorder(g.k, g.rt).unroll(g.k).unroll(g.rt, 4, TailStrategy::GuardWithIf);
    g.edge.compute_at(g.out, to).unroll(g.k);
    g.edge.update().unroll(g.k);
    g.edge.update().specialize(g.padMode == 0);
    g.edge.update().specialize(g.padMode == 1);
}

inline Func buildPipeline(const PipelineInputs &in, Mode mode, bool varlen, Type sampleType,
                          const Target &target) {
    const bool gpu = target.has_gpu_feature();
    if (sampleType != Float(32) && sampleType != Float(64)) {
        throw std::invalid_argument("sinc_resample supports float/double only");
    }
    if (gpu && sampleType != Float(32)) {
        throw std::invalid_argument("GPU sinc_resample supports float only");
    }
    // The host supplies dense (tap, power, subphase) and (power, subphase) tables.
    const Expr taps = in.weights.dim(0).extent();
    in.x.dim(0).set_min(0);
    in.weights.dim(0).set_min(0).set_stride(1);
    if (mode == Mode::Table) {
        in.weights.dim(1).set_min(0).set_stride(taps);
    } else {
        in.weights.dim(1).set_bounds(0, kPolyTerms).set_stride(taps);
        in.weights.dim(2).set_bounds(0, kSubPhases).set_stride(kPolyTerms * taps);
        in.den.dim(0).set_bounds(0, kPolyTerms).set_stride(1);
        in.den.dim(1).set_bounds(0, kSubPhases).set_stride(kPolyTerms);
    }

    auto graph = buildAlgorithm(in, mode, varlen, sampleType, target);
    if (gpu) {
        scheduleGpu(graph);
    } else {
        scheduleCpu(graph);
    }
    return graph.out;
}

inline Callable compilePipeline(const Target &target, Type sampleType, Mode mode, bool varlen) {
    PipelineInputs in;
    in.x = ImageParam(sampleType, 1, "x");
    in.weights = ImageParam(sampleType, mode == Mode::Table ? 2 : 3, "weights");
    Param<int32_t> padMode("padMode"), outputs("outputs"), q("q");
    in.padMode = padMode;
    std::vector<Argument> args{in.x, in.weights, padMode};
    if (mode == Mode::Farrow) {
        in.den = ImageParam(sampleType, 2, "den");
        args.push_back(in.den);
        in.idx = ImageParam(Int(32), 1, "idx");
        in.phase = ImageParam(sampleType, 1, "phase");
        args.insert(args.end(), {in.idx, in.phase});
    } else {
        in.outputs = outputs;
        Param<uint32_t> magic("magic");
        Param<int32_t> shift("shift");
        in.q = q;
        in.magic = magic;
        in.shift = shift;
        args.insert(args.end(), {outputs, q, magic, shift});
    }
    if (varlen) {
        in.seqStart = ImageParam(Int(32), 1, "seqStart");
        in.seqLen = ImageParam(Int(32), 1, "seqLen");
        in.seqId = ImageParam(Int(32), 1, "seqId");
        args.insert(args.end(), {in.seqStart, in.seqLen, in.seqId});
        if (mode == Mode::Table) {
            in.outStart = ImageParam(Int(32), 1, "outStart");
            args.push_back(in.outStart);
        }
    }
    return buildPipeline(in, mode, varlen, sampleType, target).compile_to_callable(args, target);
}

}  // namespace vdsp::detail::sinc_resample
