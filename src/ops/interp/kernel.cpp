#include "weights.hpp"
#include "core/runtime/halide_ir.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vdsp::halide_ir::interp {

using namespace Halide;
using Halide::Expr;
using vdsp::detail::interp::kFarrowOrder;
using vdsp::detail::interp::kPolyTerms;
using vdsp::detail::interp::kSubPhases;
using vdsp::detail::interp::Mode;

struct PipelineInputs {
    Expr outputs, den, magic, shift;
    ImageParam outputStart;
    ImageParam x, centerIndex, fractionalPhase, weights, normalization;
    Expr padMode;
    ImageParam sequenceStart, sequenceLength, sequenceId;
};

struct PipelineGraph {
    Func meta{"meta"}, part{"part"}, tail{"tail"}, moments{"moments"}, edge{"edge"}, out{"out"};
    Var o{"o"}, lane{"lane"}, k{"k"};
    RVar rt;
    Expr m, n, taps, padMode, phases, shortClock;
    int lanes;
};

inline PipelineGraph build_algorithm(const PipelineInputs &in, Mode mode, bool varlen, Type sampleType,
                                     const Target &target) {
    PipelineGraph g;
    const bool table = mode == Mode::Table;
    const bool gpu = target.has_gpu_feature();
    const int lanes = g.lanes = gpu ? 1 : target.natural_vector_size(sampleType);
    const int chains = table ? (gpu ? 1 : 4) : kPolyTerms;
    const int width = table ? chains * lanes : lanes;
    const Var &o = g.o, &lane = g.lane, &k = g.k;
    g.padMode = in.padMode;
    g.m = table ? in.outputs : in.centerIndex.dim(0).extent();
    const Expr taps = g.taps = in.weights.dim(0).extent();
    const Expr n = g.n = in.x.dim(0).extent();
    const Expr left = (taps - 1) / 2, right = taps / 2;
    const Expr zero = cast(sampleType, 0);
    Expr start = 0, len = n, offset = o;
    if (varlen) {
        const Expr blocks = in.sequenceStart.dim(0).extent();
        const Expr c = clamp(in.sequenceId(o), 0, blocks - 1);
        start = in.sequenceStart(c);
        len = in.sequenceLength(c);
        if (table) offset = o - in.outputStart(c);
    }

    // 1. Resolve per-output input center index, subphase row, and exact zero-phase copy flag:
    //    - Table mode divides (offset * den) by num without hardware integer division.
    //    - Farrow mode maps fractionalPhase in [0, 1) onto subinterval row in [0, 15] and z in [-1, 1].
    Expr center, row, z = zero, copy;
    if (table) {
        g.phases = in.weights.dim(1).extent();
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
        copy = row == 0;
    } else {
        center = in.centerIndex(o);
        const Expr mu = in.fractionalPhase(o);
        const Expr ph = mu * kSubPhases;
        row = min(cast<int32_t>(ph), kSubPhases - 1);
        z = 2 * (ph - cast(sampleType, row)) - 1;
        copy = mu == zero;
    }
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
        if (table) return in.weights(t, unsafe_promise_clamped(row, 0, in.weights.dim(1).extent() - 1));
        return in.weights(t, power, unsafe_promise_clamped(row, 0, kSubPhases - 1));
    };
    const auto product = [&](Expr t, Expr power) {
        return coefficient(t, power) * sample(center - left + t);
    };

    // 2. Interior vectorized tap accumulation (4 chains in Table CPU mode, 6 monomial powers in Farrow).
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
        if (lanes == 2) {
            // ADR 0003: avoid hoisting unsafe_promise_clamped above a one-trip SSE2/NEON tail guard.
            const auto safe_sample = [&](Expr i) { return in.x(clamp(i, 0, n - 1)); };
            const auto safe_coeff = [&](Expr t, Expr power) -> Expr {
                if (table) return in.weights(t, clamp(row, 0, in.weights.dim(1).extent() - 1));
                return in.weights(t, power, clamp(row, 0, kSubPhases - 1));
            };
            const Expr lastTap = clamp(taps - 1, 0, taps - 1);
            g.tail(k, o) = select(activeFast && (taps % 2 == 1),
                                  safe_coeff(lastTap, k) * safe_sample(center - left + lastTap), zero);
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
    er.where(in.padMode != 0 || ((er >= left - relCenter) && (er < left + min(taps, len - relCenter))));
    g.edge(k, o) += coefficient(er, k) * boundary_sample(er);

    // 4. Reduce vector lanes and evaluate the normalized degree-5 Estrin polynomial in Farrow mode.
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
        g.moments(k, o) = moment(k);
        const Expr numerator = polynomial([&](int j) { return g.moments(j, o); });
        const Expr normalization = polynomial([&](int j) { return in.normalization(j, subphase); });
        value = (gpu ? numerator : strict_float(numerator)) / normalization;
    }
    g.out(o) = select(copy, sample(center), value);
    return g;
}

inline void schedule_cpu(PipelineGraph &g) {
    Var oo("oo"), oi("oi");
    g.out.compute_root()
        .bound(g.o, 0, g.m)
        .split(g.o, oo, oi, 2048, TailStrategy::GuardWithIf)
        .parallel(oo);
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
    if (g.tail.num_update_definitions() > 0) g.tail.update().unroll(g.k);
    g.edge.compute_at(g.out, oi).unroll(g.k);
    g.edge.update().unroll(g.k);
    g.edge.update().specialize(g.padMode == 0);
    g.edge.update().specialize(g.padMode == 1);
}

inline void schedule_gpu(PipelineGraph &g) {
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

inline Func build_pipeline(const PipelineInputs &in, Mode mode, bool varlen, Type sampleType,
                           const Target &target) {
    const bool gpu = target.has_gpu_feature();
    if (sampleType != Float(32) && sampleType != Float(64)) {
        throw std::invalid_argument("interp supports float/double only");
    }
    if (gpu && sampleType != Float(32)) {
        throw std::invalid_argument("GPU interp supports float only");
    }
    const Expr taps = in.weights.dim(0).extent();
    in.x.dim(0).set_min(0);
    in.weights.dim(0).set_min(0).set_stride(1);
    if (mode == Mode::Table) {
        in.weights.dim(1).set_min(0).set_stride(taps);
    } else {
        in.weights.dim(1).set_bounds(0, kPolyTerms).set_stride(taps);
        in.weights.dim(2).set_bounds(0, kSubPhases).set_stride(kPolyTerms * taps);
        in.normalization.dim(0).set_bounds(0, kPolyTerms).set_stride(1);
        in.normalization.dim(1).set_bounds(0, kSubPhases).set_stride(kPolyTerms);
    }

    auto graph = build_algorithm(in, mode, varlen, sampleType, target);
    if (gpu) {
        schedule_gpu(graph);
    } else {
        schedule_cpu(graph);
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
    GeneratorParam<Mode> mode{"mode", Mode::Table, {{"table", Mode::Table}, {"farrow", Mode::Farrow}}};
    GeneratorParam<bool> varlen{"varlen", false};
    Input<Halide::Buffer<>> x{"x", 1}, weights{"weights"};
    Input<int32_t> padMode{"padMode"};
    Output<Halide::Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type);
        weights.set_type(sample_type);
        weights.set_dimensions(mode == Mode::Table ? 2 : 3);
        output.set_type(sample_type);
        if (mode == Mode::Farrow) {
            normalization = add_input<Halide::Buffer<>>("normalization", sample_type, 2);
            centerIndex = add_input<Halide::Buffer<int32_t>>("centerIndex", 1);
            fractionalPhase = add_input<Halide::Buffer<>>("fractionalPhase", sample_type, 1);
        } else {
            outputs = add_input<int32_t>("outputs");
            den = add_input<int32_t>("den");
            magic = add_input<uint32_t>("magic");
            shift = add_input<int32_t>("shift");
        }
        if (varlen) {
            sequenceStart = add_input<Halide::Buffer<int32_t>>("sequenceStart", 1);
            sequenceLength = add_input<Halide::Buffer<int32_t>>("sequenceLength", 1);
            sequenceId = add_input<Halide::Buffer<int32_t>>("sequenceId", 1);
            if (mode == Mode::Table) outputStart = add_input<Halide::Buffer<int32_t>>("outputStart", 1);
        }
    }

    void generate() {
        interp::PipelineInputs in;
        in.x = x;
        in.weights = weights;
        in.padMode = padMode;
        if (normalization) in.normalization = *normalization;
        if (centerIndex) {
            in.centerIndex = *centerIndex;
            in.fractionalPhase = *fractionalPhase;
        } else {
            in.outputs = *outputs;
            in.den = *den;
            in.magic = *magic;
            in.shift = *shift;
        }
        if (varlen) {
            in.sequenceStart = *sequenceStart;
            in.sequenceLength = *sequenceLength;
            in.sequenceId = *sequenceId;
            if (outputStart) in.outputStart = *outputStart;
        }
        output = interp::build_pipeline(in, mode, varlen, sample_type, get_target());
    }

private:
    Input<Halide::Buffer<>> *normalization = nullptr, *fractionalPhase = nullptr;
    Input<Halide::Buffer<int32_t>> *centerIndex = nullptr, *sequenceStart = nullptr,
                                   *sequenceLength = nullptr, *sequenceId = nullptr,
                                   *outputStart = nullptr;
    Input<int32_t> *outputs = nullptr, *den = nullptr, *shift = nullptr;
    Input<uint32_t> *magic = nullptr;
};
}  // namespace

HALIDE_REGISTER_GENERATOR(InterpGenerator, vdsp_interp)
