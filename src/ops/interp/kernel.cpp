#include "weights.hpp"
#include "core/runtime/halide_ir.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace vdsp::halide_ir::interp {

using namespace Halide;
using Halide::Expr;
using vdsp::detail::interp::kFarrowOrder;
using vdsp::detail::interp::kFirChains;
using vdsp::detail::interp::kPolyTerms;
using vdsp::detail::interp::kSubPhases;
using vdsp::detail::interp::kUpsampleVectorBytes;
using vdsp::detail::interp::Mode;

constexpr int kCpuTileSamples = 2048;
constexpr int kGpuBlockThreads = 128;
constexpr int kGpuTapUnroll = 4;
constexpr int kSpecializedTaps = 64;
constexpr int kDecimate3Pairs = 95;
constexpr int kSse2TapUnroll = 8;

struct PipelineInputs {
    Expr outputs, den, magic, shift, num, cubic, factor;
    ImageParam outputStart;
    ImageParam x, centerIndex, fractionalPhase, weights, normalization, padded;
    Expr padMode;
    ImageParam sequenceStart, sequenceLength, sequenceMap;
};

struct PipelineGraph {
    Func meta{"meta"}, part{"part"}, tail{"tail"}, moments{"moments"}, edge{"edge"}, out{"out"};
    Var o{"o"}, lane{"lane"}, k{"k"};
    RVar rt;
    RDom batch, residual;
    Expr m, n, taps, padMode, phases, shortClock;
    int lanes;
    bool symmetric = false;
};

inline bool uses_grid(Mode mode) {
    return mode == Mode::Farrow || mode == Mode::Grid;
}

inline bool polynomial(Mode mode) {
    return mode == Mode::Polynomial || mode == Mode::Grid;
}

// Only three neighbors can cross an endpoint. The largest overhang is two samples.
inline Expr interpolate(const PipelineInputs &in, Expr center, Expr mu, Expr start, Expr len) {
    const Expr rel = center - start, last = len - 1;
    const auto load = [&](Expr index) {
        return in.x(unsafe_promise_clamped(index, 0, in.x.dim(0).extent() - 1));
    };
    const auto neighbor = [&](int delta) {
        const bool before = delta < 0;
        const Expr edge = before ? rel == 0 : rel >= len - delta;
        // For len >= 2 the right overhang is one, except at last + 2.
        // Reflecting two steps past a two-sample row returns its last sample.
        const Expr two = (delta == 2) ? rel == last : cast<bool>(false);
        const Expr endpoint = before ? Expr(0) : last;
        const Expr reflection = before ? Expr(1) : select(two, cast<int32_t>(abs(last - 2)), last - 1);
        const Expr wrapped = before ? last : cast<int32_t>(two);
        const Expr mapped = select(len == 1, 0, in.padMode == 2, reflection,
                                   in.padMode == 3, wrapped, endpoint);
        const Expr index = select(edge, mapped, cast<int32_t>(cast<uint32_t>(rel) + cast<uint32_t>(delta)));
        return select(edge && in.padMode == 0, cast(mu.type(), 0), load(start + index));
    };
    const Expr p = neighbor(-1), x = load(center), y = neighbor(1), q = neighbor(2);
    const Expr linear = (1 - mu) * x + mu * y;
    const Expr a0 = -0.5f * p + 1.5f * x - 1.5f * y + 0.5f * q;
    const Expr a1 = p - 2.5f * x + 2 * y - 0.5f * q;
    const Expr a2 = -0.5f * p + 0.5f * y;
    const Expr cubic = ((a0 * mu + a1) * mu + a2) * mu + x;
    // Fast floating-point simplification can replace the copy with x + 0 and lose signed zero.
    const Type bits = UInt(mu.type().bits());
    const Expr value = select(in.cubic != 0, cubic, linear);
    return reinterpret(mu.type(), select(reinterpret(bits, mu) == 0,
                                         reinterpret(bits, x), reinterpret(bits, value)));
}

inline PipelineGraph build_algorithm(const PipelineInputs &in, Mode mode, bool varlen, Type sampleType,
                                     const Target &target) {
    PipelineGraph g;
    const bool table = mode == Mode::Table;
    const bool decimate = mode == Mode::Decimate;
    g.symmetric = decimate;
    const bool fir = table || decimate;
    const bool gpu = target.has_gpu_feature();
    const int lanes = gpu ? 1 : target.natural_vector_size(sampleType);
    g.lanes = lanes;
    const int chains = fir ? (gpu ? 1 : kFirChains) : kPolyTerms;
    const int width = fir ? chains * lanes : lanes;
    const Var &o = g.o, &lane = g.lane, &k = g.k;
    g.padMode = in.padMode;
    g.m = uses_grid(mode) ? in.centerIndex.dim(0).extent() : in.outputs;
    const Expr n = in.x.dim(0).extent();
    g.n = n;
    const Expr zero = cast(sampleType, 0);
    const bool bySequence = varlen && polynomial(mode) && !gpu;
    Var seq("seq"), local("local");
    Expr start = 0, len = n, offset = o, index = o;
    if (varlen) {
        const Expr blocks = in.sequenceStart.dim(0).extent();
        Expr c;
        if (bySequence) {
            // The host partitions [0, m) into disjoint, nonempty output ranges.
            // Loop over one range at a time to hoist all sequence metadata.
            c = unsafe_promise_clamped(seq, 0, blocks - 1);
            offset = local;
            index = unsafe_promise_clamped(in.outputStart(c) + offset, 0, g.m - 1);
        } else {
            c = clamp(in.sequenceMap(o), 0, blocks - 1);
            if (!uses_grid(mode)) offset = o - in.outputStart(c);
        }
        start = in.sequenceStart(c);
        len = in.sequenceLength(c);
    }
    const auto emit = [&](Expr center, Expr mu) {
        const Expr value = interpolate(in, center, mu, start, len);
        if (bySequence) {
            Func point("point");
            point(local, seq) = value;
            g.out(o) = undef(sampleType);
            const Expr blocks = in.sequenceStart.dim(0).extent();
            // Predicate the vector number, never the lanes. Use a separate
            // scalar update for fewer than one vector of remaining outputs.
            g.batch = RDom(0, lanes, 0, g.m / lanes, 0, blocks, "batch");
            const Expr c = g.batch.z;
            g.batch.where(g.batch.y < in.sequenceMap(c) / lanes);
            const Expr i = g.batch.y * lanes + g.batch.x;
            g.out(unsafe_promise_clamped(in.outputStart(c) + i, 0, g.m - 1)) = point(i, c);

            g.residual = RDom(0, lanes, 0, blocks, "residual");
            const Expr s = g.residual.y;
            const Expr count = in.sequenceMap(s);
            g.residual.where(g.residual.x < count % lanes);
            const Expr j = (count / lanes) * lanes + g.residual.x;
            g.out(unsafe_promise_clamped(in.outputStart(s) + j, 0, g.m - 1)) = point(j, s);
        } else {
            g.out(o) = value;
        }
    };

    // 1. Resolve per-output input center index, subphase row, and exact zero-phase copy flag:
    //    - Table mode divides (offset * den) by num without hardware integer division.
    //    - Farrow mode maps fractionalPhase in [0, 1) onto subinterval row in [0, 15] and z in [-1, 1].
    Expr center, row, z = zero, copy;
    if (decimate) {
        center = start + offset * in.factor;
        row = 0;
        copy = cast<bool>(0);
    } else if (!uses_grid(mode)) {
        g.phases = table ? in.weights.dim(1).extent() : in.num;
        const Expr num = cast<uint32_t>(g.phases);
        const Expr den = cast<uint32_t>(in.den);
        const auto divide = [&](Expr x) {
            const Expr hi = mul_high_u32(x, in.magic, target.has_feature(Target::Metal));
            return select(g.phases == 1, x, hi >> cast<uint32_t>(in.shift));
        };
        const Expr x = cast<uint32_t>(offset);
        Expr whole = divide(x);
        if (!gpu) {
            g.shortClock = cast<uint64_t>(g.m - 1) * cast<uint64_t>(den) <= INT32_MAX;
            whole = select(g.shortClock, cast<uint32_t>(0), whole);
        }
        const Expr partial = (x - whole * num) * den;
        const Expr extra = divide(partial);
        center = start + cast<int32_t>(whole * den + extra);
        row = cast<int32_t>(partial - extra * num);
        if (polynomial(mode)) {
            const Expr mu = cast(sampleType, row) / cast(sampleType, g.phases);
            emit(center, mu);
            return g;
        }
        copy = row == 0;
    } else {
        center = in.centerIndex(index);
        const Expr mu = in.fractionalPhase(index);
        if (polynomial(mode)) {
            emit(center, mu);
            return g;
        }
        const Expr ph = mu * kSubPhases;
        row = min(cast<int32_t>(ph), kSubPhases - 1);
        z = 2 * (ph - cast(sampleType, row)) - 1;
        copy = mu == zero;
    }
    // The decimator reduces pairs at distances 1 through halfLen.
    const Expr taps = in.weights.dim(0).extent() - int(decimate);
    g.taps = taps;
    const Expr left = decimate ? taps : (taps - 1) / 2;
    const Expr right = decimate ? taps : taps / 2;
    const Expr rel = center - start;
    const Expr end = cast<uint32_t>(rel) + cast<uint32_t>(right);
    const Expr inside = (rel >= left) && (end < cast<uint32_t>(len));
    const Expr activeFast = inside && !copy, activeEdge = !inside && !copy;
    g.meta(o) = Tuple(center, rel, start, len, row, z, copy);
    center = g.meta(o)[0];
    const Expr relCenter = g.meta(o)[1];
    start = g.meta(o)[2];
    len = g.meta(o)[3];
    row = g.meta(o)[4];
    z = g.meta(o)[5];
    copy = g.meta(o)[6];

    const auto sample = [&](Expr i) { return in.x(unsafe_promise_clamped(i, 0, n - 1)); };
    const auto coefficient = [&](Expr t, Expr power) -> Expr {
        if (decimate) return in.weights(t + 1);
        if (table) return in.weights(t, unsafe_promise_clamped(row, 0, in.weights.dim(1).extent() - 1));
        return in.weights(t, power, unsafe_promise_clamped(row, 0, kSubPhases - 1));
    };
    const auto product = [&](Expr t, Expr power) {
        if (decimate)
            return coefficient(t, power) * (sample(center - (t + 1)) + sample(center + (t + 1)));
        return coefficient(t, power) * sample(center - left + t);
    };

    // 2. Interior vectorized tap accumulation (4 chains in Table CPU mode, 6 monomial powers in Farrow).
    g.part(lane, k, o) = zero;
    RDom rt(0, taps / width);
    g.rt = rt;
    rt.where(activeFast);
    const Expr tap = rt * width + lane + (fir ? Expr(k * lanes) : Expr(0));
    g.part(lane, k, o) += product(tap, k);
    if (fir && !gpu) {
        RDom rest(0, (taps % width) / lanes);
        rest.where(activeFast);
        const Expr t = (taps / width) * width + rest * lanes + lane;
        g.part(lane, 0, o) += product(unsafe_promise_clamped(t, 0, taps - 1), 0);
    }
    if (!gpu) {
        if (lanes == 2) {
            // ADR 0003: avoid hoisting unsafe_promise_clamped above a one-trip SSE2/NEON tail guard.
            const auto safe_sample = [&](Expr i) { return in.x(clamp(i, 0, n - 1)); };
            const auto safe_coeff = [&](Expr t, Expr power) -> Expr {
                if (decimate) return in.weights(t + 1);
                if (table) return in.weights(t, clamp(row, 0, in.weights.dim(1).extent() - 1));
                return in.weights(t, power, clamp(row, 0, kSubPhases - 1));
            };
            const Expr lastTap = clamp(taps - 1, 0, taps - 1);
            const Expr last = decimate
                                  ? safe_sample(center - taps) + safe_sample(center + min(taps, n - 1 - center))
                                  : safe_sample(center - left + lastTap);
            g.tail(k, o) = select(activeFast && (taps % 2 == 1), safe_coeff(lastTap, k) * last, zero);
        } else {
            g.tail(k, o) = zero;
            RDom tail(0, taps % lanes);
            tail.where(activeFast);
            const Expr t = (taps / lanes) * lanes + tail;
            g.tail(k, o) += product(unsafe_promise_clamped(t, 0, taps - 1), k);
        }
    }

    // 3. Sequence-boundary padding loop (ZeroPad=0, ClampPad=1, ReflectPad=2, CircularPad=3).
    const auto boundary_sample = [&](Expr t) {
        const Expr pos = cast<uint32_t>(relCenter) + cast<uint32_t>(t);
        const Expr origin = cast<uint32_t>(left);
        const Expr before = pos < origin;
        const Expr dist = select(before, origin - pos, pos - origin);
        const Expr size = cast<uint32_t>(len);
        const Expr period = select(in.padMode == 2, max(2 * (size - 1), 1), size);
        const Expr rem = periodic_remainder(dist, period);
        const Expr reflected = min(rem, period - rem);
        const Expr circular = select(before && rem != 0, size - rem, rem);
        const Expr clamped = select(before, 0, min(dist, size - 1));
        const Expr mapped = select(in.padMode == 2, reflected, in.padMode == 3, circular, clamped);
        return sample(start + cast<int32_t>(mapped));
    };
    g.edge(k, o) = zero;
    RDom er(0, taps);
    er.where(activeEdge);
    if (decimate) {
        const Expr distance = er + 1;
        // For zero padding each side needs only one distance test. Select
        // the center for a discarded load so neither index can overflow.
        const Expr hasLeft = distance <= relCenter, hasRight = distance < len - relCenter;
        const Expr zeroPair =
            select(hasLeft, sample(center - select(hasLeft, distance, 0)), zero) +
            select(hasRight, sample(center + select(hasRight, distance, 0)), zero);
        const Expr pair = boundary_sample(left - distance) + boundary_sample(left + distance);
        g.edge(k, o) += coefficient(er, k) * select(in.padMode == 0, zeroPair, pair);
    } else {
        er.where(in.padMode != 0 || ((er >= left - relCenter) && (er < left + min(taps, len - relCenter))));
        g.edge(k, o) += coefficient(er, k) * boundary_sample(er);
    }

    // 4. Reduce vector lanes and evaluate the normalized degree-5 Estrin polynomial in Farrow mode.
    static_assert(kFirChains == 4);  // The pairwise reduction below combines four chains.
    const auto moment = [&](Expr j) {
        Expr sum = zero;
        for (int l = 0; l < lanes; ++l) {
            Expr v = g.part(l, j, o);
            if (fir && !gpu) v = (v + g.part(l, 1, o)) + (g.part(l, 2, o) + g.part(l, 3, o));
            sum += v;
        }
        if (!gpu) sum += g.tail(j, o);
        return sum + g.edge(j, o);
    };
    Expr value;
    if (decimate) {
        value = in.weights(0) * sample(center) + moment(0);
    } else if (table) {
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
        g.moments(k, o) = moment(k);
        const Expr numerator = polynomial([&](int j) { return g.moments(j, o); });
        const Expr normalization = polynomial([&](int j) { return in.normalization(j, subphase); });
        value = (gpu ? numerator : strict_float(numerator)) / normalization;
    }
    g.out(o) = select(copy, sample(center), value);
    return g;
}

inline void schedule_cpu(PipelineGraph &g, Type sampleType, bool varlen) {
    Var oo("oo"), oi("oi");
    g.out.compute_root()
        .bound(g.o, 0, g.m)
        .split(g.o, oo, oi, kCpuTileSamples, TailStrategy::GuardWithIf)
        .parallel(oo);
    if (g.phases.defined())
        g.out.specialize(g.taps == kSpecializedTaps && g.padMode == 0 && g.phases > 1 && g.shortClock);
    // The default 3:1 double filter has 95 pairs. Expose its constant
    // vector and scalar remainders without extending the filter support.
    if (g.symmetric && sampleType == Float(64))
        g.out.specialize(g.taps == kDecimate3Pairs && g.padMode == 0);
    if (g.moments.defined()) g.moments.compute_at(g.out, oi).unroll(g.k);
    // Inline the single-row table clock. Materialize packed metadata once
    // per output to keep the sequence-map clamp outside the tap loops.
    if (varlen || !g.phases.defined()) g.meta.compute_at(g.out, oi);
    g.part.compute_at(g.out, oi).vectorize(g.lane).unroll(g.k);
    auto main = g.part.update(0);
    main.reorder(g.lane, g.k, g.rt).vectorize(g.lane).unroll(g.k);
    if (g.phases.defined() || g.symmetric) {
        main.specialize(g.taps == kSpecializedTaps).unroll(g.rt);
        main.specialize((g.n >= g.taps) && (g.taps % (kFirChains * g.lanes) == 0));
        g.part.update(1).vectorize(g.lane);
    }
    main.specialize((g.n >= g.taps) && (g.taps % g.lanes == 0));
    g.tail.compute_at(g.out, oi).unroll(g.k);
    if (g.tail.num_update_definitions() > 0) g.tail.update().unroll(g.k);
    g.edge.compute_at(g.out, oi).unroll(g.k);
    g.edge.update().unroll(g.k);
    g.edge.update().specialize(g.padMode == 0);
    g.edge.update().specialize(g.padMode == 1);
}

inline void schedule_gpu(PipelineGraph &g) {
    Var bo("o_b"), to("o_t");
    g.out.compute_root().bound(g.o, 0, g.m)
        .gpu_tile(g.o, bo, to, kGpuBlockThreads, TailStrategy::GuardWithIf);
    g.meta.compute_at(g.out, to);
    g.part.compute_at(g.out, to).unroll(g.k);
    g.part.update().reorder(g.k, g.rt).unroll(g.k)
        .unroll(g.rt, kGpuTapUnroll, TailStrategy::GuardWithIf);
    g.edge.compute_at(g.out, to).unroll(g.k);
    g.edge.update().unroll(g.k);
    g.edge.update().specialize(g.padMode == 0);
    g.edge.update().specialize(g.padMode == 1);
}

// Vectorize consecutive inputs for each phase. The host supplies one padded
// row per sequence and compacts the valid prefixes of the packed result.
inline Func build_upsample(const PipelineInputs &in, bool packed, Type sampleType, const Target &target) {
    // Keep four independent XMM vectors live and limit the input window on
    // SSE2. Preserve the four-chain float summation order for long filters.
    const bool packedSse2Double = packed && sampleType == Float(64) &&
                                  target.arch == Target::X86 && !target.has_feature(Target::AVX);
    const int chains = packedSse2Double ? 1 : kFirChains;
    Var r("r"), i("i"), s("s"), k("k");
    Func tail{"up_tail"}, part{"up_part"}, out{"up_out"};
    const Expr rowLength = in.padded.dim(0).extent();
    const Expr taps = in.weights.dim(0).extent();
    const Expr factor = in.weights.dim(1).extent();
    const Expr left = (taps - 1) / 2;
    const Expr n = rowLength - taps + 1;
    const Expr zero = cast(sampleType, 0);
    in.padded.dim(0).set_min(0).set_stride(1);
    in.padded.dim(1).set_min(0).set_stride(rowLength);
    in.weights.dim(0).set_min(0).set_stride(1);
    in.weights.dim(1).set_min(0).set_stride(taps);

    part(r, k, i, s) = zero;
    RDom rt(0, taps / chains);
    rt.where(r > 0);
    const Expr t = rt * chains + k;
    part(r, k, i, s) += in.weights(t, r) * in.padded(i + t, s);
    tail(r, i, s) = zero;
    RDom rem(0, taps % chains);
    rem.where(r > 0);
    const Expr tailTap = (taps / chains) * chains + rem;
    tail(r, i, s) += in.weights(tailTap, r) * in.padded(i + tailTap, s);
    const Expr seq = packed ? Expr(s) : Expr(0);
    Expr sum = zero;
    for (int c = 0; c < chains; ++c) sum += part(r, c, i, seq);
    const Expr value = select(r == 0, in.padded(i + left, seq), sum + tail(r, i, seq));
    if (packed) out(r, i, s) = value;
    else out(r, i) = value;

    const int vectorsPerGroup = packedSse2Double ? 4 : 2;
    const int vectorWidth = std::min(vectorsPerGroup * target.natural_vector_size(sampleType),
                                     kUpsampleVectorBytes / sampleType.bytes());
    out.compute_root().bound(r, 0, factor).bound(i, 0, n);
    if (packed) {
        // The host rounds the input width before it adds the tap halo.
        out.bound(s, 0, in.padded.dim(1).extent())
            .vectorize(i, vectorWidth, TailStrategy::RoundUp).parallel(s);
    } else {
        Var io("up_io"), ii("up_ii");
        out.specialize(n > kCpuTileSamples).split(i, io, ii, kCpuTileSamples, TailStrategy::GuardWithIf)
            .vectorize(ii, vectorWidth, TailStrategy::GuardWithIf).parallel(io);
        out.specialize(n >= vectorWidth).vectorize(i, vectorWidth, TailStrategy::ShiftInwards);
    }
    part.compute_at(out, r).unroll(k);
    auto main = part.update().reorder(k, rt).unroll(k);
    if (packedSse2Double) main.specialize(taps == kSpecializedTaps).unroll(rt, kSse2TapUnroll);
    else if (packed) main.specialize(taps == kSpecializedTaps).unroll(rt);
    tail.compute_at(out, r);
    return out;
}

inline Func build_pipeline(const PipelineInputs &in, Mode mode, bool varlen, Type sampleType,
                           const Target &target) {
    const bool gpu = target.has_gpu_feature();
    if (sampleType != Float(32) && sampleType != Float(64)) {
        throw std::invalid_argument("interp supports float/double only");
    }
    if (gpu && sampleType != Float(32)) {
        throw std::invalid_argument("GPU interp supports float only");
    }
    in.x.dim(0).set_min(0);
    if (mode == Mode::Upsample && !gpu) return build_upsample(in, varlen, sampleType, target);
    // Only CPU targets register this mode. A direct GPU Generator request uses the table graph.
    if (mode == Mode::Upsample) mode = Mode::Table;
    if (polynomial(mode)) {
        auto graph = build_algorithm(in, mode, varlen, sampleType, target);
        if (varlen && !gpu) {
            graph.out.compute_root().bound(graph.o, 0, graph.m);
            // Each worker writes its own interval. Each lane writes a unique offset.
            auto update = graph.out.update(0).allow_race_conditions()
                              .parallel(graph.batch.z).vectorize(graph.batch.x);
            // Drop the high quotient for every row when the entire output
            // clock fits. Retain the two-step divider for long clocks.
            if (graph.shortClock.defined()) update.specialize(graph.shortClock).specialize(in.cubic == 0);
            update.specialize(in.cubic == 0);
            graph.out.update(1).allow_race_conditions().parallel(graph.residual.y);
            return graph.out;
        }
        schedule_1d(graph.out, graph.o, graph.m, sampleType, target);
        graph.out.specialize(in.cubic == 0);
        return graph.out;
    }
    const Expr taps = in.weights.dim(0).extent();
    in.weights.dim(0).set_min(0).set_stride(1);
    if (mode == Mode::Table) {
        in.weights.dim(1).set_min(0).set_stride(taps);
    } else if (mode == Mode::Farrow) {
        in.weights.dim(1).set_bounds(0, kPolyTerms).set_stride(taps);
        in.weights.dim(2).set_bounds(0, kSubPhases).set_stride(kPolyTerms * taps);
        in.normalization.dim(0).set_bounds(0, kPolyTerms).set_stride(1);
        in.normalization.dim(1).set_bounds(0, kSubPhases).set_stride(kPolyTerms);
    }

    auto graph = build_algorithm(in, mode, varlen, sampleType, target);
    if (gpu) {
        schedule_gpu(graph);
    } else {
        schedule_cpu(graph, sampleType, varlen);
    }
    return graph.out;
}

}  // namespace vdsp::halide_ir::interp

namespace {
namespace interp = vdsp::halide_ir::interp;
using interp::Mode;

class InterpGenerator : public Halide::Generator<InterpGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<Mode> mode{"mode", Mode::Table,
                              {{"table", Mode::Table}, {"farrow", Mode::Farrow},
                               {"polynomial", Mode::Polynomial}, {"grid", Mode::Grid},
                               {"decimate", Mode::Decimate}, {"upsample", Mode::Upsample}}};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1};
    Output<Halide::Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type);
        output.set_type(sample_type);
        if (!interp::polynomial(mode)) {
            const int dims = mode == Mode::Decimate ? 1 :
                             (mode == Mode::Table || mode == Mode::Upsample) ? 2 : 3;
            weights = add_input<Halide::Buffer<>>("weights", sample_type, dims);
        }
        if (mode == Mode::Upsample && !get_target().has_gpu_feature()) {
            padded = add_input<Halide::Buffer<>>("padded", sample_type, 2);
            return;
        }
        padMode = add_input<int32_t>("padMode");
        if (interp::polynomial(mode)) cubic = add_input<int32_t>("cubic");
        if (mode == Mode::Polynomial) num = add_input<int32_t>("num");
        if (mode == Mode::Farrow)
            normalization = add_input<Halide::Buffer<>>("normalization", sample_type, 2);
        if (interp::uses_grid(mode)) {
            centerIndex = add_input<Halide::Buffer<int32_t>>("centerIndex", 1);
            fractionalPhase = add_input<Halide::Buffer<>>("fractionalPhase", sample_type, 1);
        } else if (mode == Mode::Decimate) {
            outputs = add_input<int32_t>("outputs");
            factor = add_input<int32_t>("factor");
        } else {
            outputs = add_input<int32_t>("outputs");
            den = add_input<int32_t>("den");
            magic = add_input<uint32_t>("magic");
            shift = add_input<int32_t>("shift");
        }
        if (varlen) {
            sequenceStart = add_input<Halide::Buffer<int32_t>>("sequenceStart", 1);
            sequenceLength = add_input<Halide::Buffer<int32_t>>("sequenceLength", 1);
            sequenceMap = add_input<Halide::Buffer<int32_t>>("sequenceMap", 1);
            if (mode != Mode::Farrow) outputStart = add_input<Halide::Buffer<int32_t>>("outputStart", 1);
        }
    }

    void generate() {
        interp::PipelineInputs in;
        in.x = x;
        if (weights) in.weights = *weights;
        if (padded) in.padded = *padded;
        if (padMode) in.padMode = *padMode;
        if (cubic) in.cubic = *cubic;
        if (num) in.num = *num;
        if (factor) in.factor = *factor;
        if (outputs) in.outputs = *outputs;
        if (normalization) in.normalization = *normalization;
        if (centerIndex) {
            in.centerIndex = *centerIndex;
            in.fractionalPhase = *fractionalPhase;
        } else if (den) {
            in.den = *den;
            in.magic = *magic;
            in.shift = *shift;
        }
        if (sequenceStart) {
            in.sequenceStart = *sequenceStart;
            in.sequenceLength = *sequenceLength;
            in.sequenceMap = *sequenceMap;
            if (outputStart) in.outputStart = *outputStart;
        }
        output = interp::build_pipeline(in, mode, varlen, sample_type, get_target());
    }

private:
    Input<Halide::Buffer<>> *weights = nullptr;
    Input<int32_t> *padMode = nullptr, *cubic = nullptr, *num = nullptr, *factor = nullptr;
    Input<Halide::Buffer<>> *normalization = nullptr, *fractionalPhase = nullptr;
    Input<Halide::Buffer<>> *padded = nullptr;
    Input<Halide::Buffer<int32_t>> *centerIndex = nullptr, *sequenceStart = nullptr,
                                   *sequenceLength = nullptr, *sequenceMap = nullptr,
                                   *outputStart = nullptr;
    Input<int32_t> *outputs = nullptr, *den = nullptr, *shift = nullptr;
    Input<uint32_t> *magic = nullptr;
};
}  // namespace

HALIDE_REGISTER_GENERATOR(InterpGenerator, vdsp_interp)
