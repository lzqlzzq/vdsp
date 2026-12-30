#include "vdsp/iir.hpp"
#include "core/runtime/halide_ir.hpp"

#include "chunk.hpp"

#include <stdexcept>
#include <vector>

namespace vdsp::halide_ir::iir {
using namespace Halide;

enum class Stage { Sos, Iir1, Pre, Pad, Turn, Crop };

struct Scan {
    Var c{"chunk"}, j{"offset"}, n{"sample"};
    Func q{"terminal"}, state{"boundary"}, initial{"initial"}, rows{"rows"}, out{"result"};
    Expr length, chunks, size;
    int lanes;
};

// A chunk maps s to M*s + q. A reset inside a chunk cancels the M*s term.
Scan build_scan(const Target &target, bool first, Type acc, Type result, ImageParam x,
                ImageParam coeff, ImageParam reset, ImageParam flags, Expr length, Expr regular,
                Expr m00, Expr m01, Expr m10, Expr m11) {
    Scan g;
    const Var c = g.c, j = g.j, n = g.n;
    const int blockSize = vdsp::iir::chunk_size(target.has_gpu_feature(), first);
    const Expr size = g.size = x.dim(0).extent();
    g.length = length;
    const Expr chunks = g.chunks = (size - 1) / blockSize + 1;
    const Expr zero = cast(acc, 0), dz = cast<double>(0);
    const bool gpu = target.has_gpu_feature();
    const bool strict = !gpu && !target.has_feature(Target::FMA);
    auto fp = [&](Expr e) { return strict ? strict_float(e) : e; };

    // Keep the widening cast outside strict_float on checked SSE2 (ADR 0003).
    Func rerunSample("rerunSample");
    rerunSample(n) = cast(acc, x(n));
    auto step = [&](Expr chunk, Expr pos, Expr d1, Expr d2, bool bulk) {
        Expr sample = chunk * blockSize + pos;
        if (!bulk) {
            sample = min(sample, size - 1);
            const Expr clear = reset(min(sample, reset.dim(0).extent() - 1)) != 0;
            d1 = select(clear, zero, d1);
            d2 = select(clear, zero, d2);
        }
        const Expr input = rerunSample(unsafe_promise_clamped(sample, 0, size - 1));
        const Expr y = fp((first ? input : coeff(0) * input) + d1);
        Expr next = coeff(1) * input - coeff(3) * y;
        if (!first) next += d2;
        return Tuple(y, fp(next), first ? zero : fp(coeff(2) * input - coeff(4) * y));
    };

    // The host permutation puts complete chunks without internal resets first.
    // Keep state in registers across the same number of samples in both sweeps.
    constexpr int steps = 4;
    const int lanes = g.lanes = (first ? 1 : 2) * target.natural_vector_size(Float(64));
    const Expr bulkCount = regular / lanes * lanes;
    auto logical = [&](Expr i) {
        return unsafe_promise_clamped(flags(i) >> vdsp::iir::chunkIndexShift, 0, chunks - 1);
    };
    if (first) {
        g.q(c) = zero;
        g.state(c) = dz;
    } else {
        g.q(c) = Tuple(zero, zero);
        g.state(c) = Tuple(dz, dz);
    }
    auto terminal = [&](Expr chunk, Expr start, int width, bool bulk) {
        Expr a = first ? Expr(g.q(chunk)) : Expr(g.q(chunk)[0]);
        Expr b = first ? zero : Expr(g.q(chunk)[1]);
        for (int i = 0; i < width; ++i) {
            const auto t = step(chunk, start + i, a, b, bulk);
            a = t[1];
            b = t[2];
        }
        if (first) g.q(chunk) = a;
        else g.q(chunk) = Tuple(a, b);
    };
    if (gpu) {
        RDom r(0, length);
        terminal(c, r, 1, false);
    } else {
        RDom r(0, blockSize / steps, 0, bulkCount);
        terminal(logical(r.y), steps * r.x, steps, true);
        RDom rest(0, blockSize / steps, bulkCount, regular - bulkCount);
        terminal(logical(rest.y), steps * rest.x, steps, true);
        // The partial final chunk is first in the reversed exceptional suffix.
        // No subsequent chunk needs its terminal state.
        RDom tail(0, blockSize, regular + (chunks - size / blockSize), size / blockSize - regular);
        terminal(logical(tail.y), tail.x, 1, false);
    }

    // Scan in host double precision. Only the small state arrays cross devices.
    RDom s(1, chunks - 1);
    const Expr prev = clamp(s - 1, 0, chunks - 1);
    const Expr start = (flags(s) & vdsp::iir::resetAtStart) != 0;
    const Expr split = (flags(prev) & vdsp::iir::resetInside) != 0;
    auto advance = [&](Expr product, Expr terminal) {
        return select(start, dz, select(split, dz, product) + cast<double>(terminal));
    };
    if (first) {
        g.state(s) = advance(m00 * g.state(prev), g.q(prev));
        g.initial(c) = cast(acc, g.state(c));
    } else {
        const Expr a = g.state(prev)[0], b = g.state(prev)[1];
        g.state(s) = Tuple(advance(m00 * a + m01 * b, g.q(prev)[0]),
                           advance(m10 * a + m11 * b, g.q(prev)[1]));
        g.initial(c) = Tuple(cast(acc, g.state(c)[0]), cast(acc, g.state(c)[1]));
    }

    // Reuse the last one or two output slots as state until the final update.
    const Expr last = length - 1, stateSlot = length - 2;
    g.rows(j, c) = undef(acc);
    if (first) g.rows(stateSlot, c) = g.initial(c);
    else g.rows(scatter(stateSlot, last), c) = gather(g.initial(c)[0], g.initial(c)[1]);
    auto rerun = [&](Expr chunk, Expr start, int width, bool bulk, bool finish = false) {
        Expr a = g.rows(stateSlot, chunk), b = first ? zero : Expr(g.rows(last, chunk));
        std::vector<Expr> locations, values;
        for (int i = 0; i < width; ++i) {
            const Expr pos = finish ? clamp(start + i, 0, length - 1)
                                    : unsafe_promise_clamped(start + i, 0, length - 1);
            const auto t = step(chunk, pos, a, b, bulk);
            locations.push_back(pos);
            values.push_back(t[0]);
            a = t[1];
            b = t[2];
        }
        if (!finish) {
            locations.push_back(stateSlot);
            values.push_back(a);
            if (!first) {
                locations.push_back(last);
                values.push_back(b);
            }
        }
        g.rows(scatter(locations), chunk) = gather(values);
    };
    if (gpu) {
        RDom p(0, stateSlot);
        rerun(c, p, 1, false);
        rerun(c, stateSlot, 2, false, true);
    } else {
        RDom p(0, blockSize / steps - 1, 0, bulkCount);
        rerun(logical(p.y), steps * p.x, steps, true);
        RDom rest(0, blockSize / steps - 1, bulkCount, regular - bulkCount);
        rerun(logical(rest.y), steps * rest.x, steps, true);
        RDom finish(0, regular);
        rerun(logical(finish), length - steps, steps, true, true);
        RDom tail(0, stateSlot, regular, chunks - regular);
        rerun(logical(tail.y), tail.x, 1, false);
        RDom end(regular, chunks - regular);
        rerun(logical(end), stateSlot, 2, false, true);
    }
    g.out(n) = cast(result, g.rows(unsafe_promise_clamped(n % blockSize, 0, length - 1), n / blockSize));
    return g;
}

Func schedule_scan(Scan g, const Target &target, Type result) {
    constexpr auto guard = TailStrategy::GuardWithIf;
    g.state.compute_root().bound(g.c, 0, g.chunks);
    g.rows.bound(g.j, 0, g.length);
    if (target.has_gpu_feature()) {
        g.initial.compute_root().bound(g.c, 0, g.chunks);
        Var block, thread;
        for (Func f : {g.q, g.rows}) {
            f.compute_root().bound(g.c, 0, g.chunks).gpu_tile(g.c, block, thread, 64, guard);
            for (int i = 0; i < f.num_update_definitions(); ++i)
                f.update(i).gpu_tile(g.c, block, thread, 64, guard);
        }
    } else {
        const int lanes = g.lanes;
        g.q.compute_root().bound(g.c, 0, g.chunks);
        g.rows.compute_root().bound(g.c, 0, g.chunks);
        // Each index in the permutation owns one disjoint row. Only the sample
        // dimension carries state. Split the complete prefix into exact vectors.
        auto group = [&](Func f, int i, bool bulk) {
            auto stage = f.update(i);
            RVar row = f.rvars(i).back();
            stage.allow_race_conditions();
            if (bulk) stage.vectorize(row, lanes, guard);
            stage.parallel(row, bulk ? 64 / lanes : 32, guard);
        };
        group(g.q, 0, true);
        g.q.update(1).unscheduled();
        group(g.q, 2, false);
        g.rows.update(0).parallel(g.c, 64, guard);
        group(g.rows, 1, true);
        g.rows.update(2).unscheduled();
        group(g.rows, 3, false);
        group(g.rows, 4, false);
        group(g.rows, 5, false);
    }
    if (!target.has_gpu_feature() && result == Float(64)) return g.rows;
    schedule_1d(g.out, g.n, g.size, result, target);
    return g.out;
}

Expr metadata(ImageParam table, Expr n) {
    const Expr count = table.dim(0).extent();
    return table(unsafe_promise_clamped(select(count == 1, 0, n), 0, count - 1));
}

Func pointwise(Func value, Var n, Expr extent, Type type, const Target &target,
               ImageParam table, Expr initial = {}) {
    if (target.has_gpu_feature()) {
        schedule_1d(value, n, extent, type, target);
        return value;
    }
    // Each update owns a disjoint interval. Vectorize exact multiples only.
    const int lanes = target.natural_vector_size(type);
    const int begin = initial.defined() ? 1 : 0;
    const Expr count = extent - begin;
    constexpr int tileSize = 4096;
    const Expr full = count / tileSize * tileSize;
    const Expr vectors = count / lanes * lanes;
    Func out;
    out(n) = undef(type);
    RDom tile(0, tileSize, 0, count / tileSize);
    Expr i = begin + tile.x + tileSize * tile.y;
    out(i) = value(i);
    RDom rest(begin + full, vectors - full);
    out(rest) = value(rest);
    RDom tail(begin + vectors, count - vectors);
    out(tail) = value(tail);
    if (initial.defined()) out(0) = initial;
    out.compute_root().bound(n, 0, extent);
    out.update(0).allow_race_conditions().vectorize(tile.x, lanes).parallel(tile.y);
    out.update(1).vectorize(rest, lanes);
    out.update(0).specialize(table.dim(0).extent() == 1);
    out.update(2).unscheduled();
    if (initial.defined()) out.update(3).unscheduled();
    return out;
}

Func preemphasis(const Target &target, Type acc, ImageParam x, ImageParam reset, ImageParam coeff) {
    Var n;
    Func out;
    const bool gpu = target.has_gpu_feature();
    const Expr start = (gpu ? n == 0 : cast<bool>(false)) || (reset.dim(0).extent() != 1 && metadata(reset, n) != 0);
    const Expr prev = gpu ? max(n - 1, 0) : Expr(n - 1);
    const Expr value = cast(acc, x(n));
    out(n) = cast(x.type(), select(start, value, value - coeff(0) * cast(acc, x(prev))));
    return pointwise(out, n, x.dim(0).extent(), x.type(), target, reset, x(0));
}

// The two DC shifts cancel when we subtract the last forward sample.
// Restore both offsets only after the backward scan.
Func transform(const Target &target, Stage stage, Type acc, ImageParam x, ImageParam bounds,
               ImageParam ids, Expr pad, Expr mode, Expr extent, ImageParam forward,
               ImageParam backward, ImageParam gain) {
    Var n;
    Func out;
    const Expr id = unsafe_promise_clamped(metadata(ids, n), 0, bounds.dim(1).extent() - 1);
    const Expr lo = bounds(0, id), hi = bounds(1, id);
    const Expr base = lo + id * (2 * pad);
    const Expr end = hi + id * (2 * pad) + 2 * pad;
    auto read = [](ImageParam input, Expr i) -> Expr {
        return input(unsafe_promise_clamped(i, 0, input.dim(0).extent() - 1));
    };
    if (stage == Stage::Turn) {
        out(n) = read(x, end - (n - base)) - read(x, end);
    } else {
        const Expr odd = mode == static_cast<int>(vdsp::iir::Padding::Odd);
        const Expr constant = mode == static_cast<int>(vdsp::iir::Padding::Constant);
        auto padded = [&](Expr i) {
            const Expr edge = i - select(i < lo, i - lo, i > hi, i - hi, 0);
            const Expr delta = select(constant, 0, i - edge);
            const Expr value = cast(acc, read(x, edge - delta));
            return select(odd && i != edge, 2 * cast(acc, read(x, edge)) - value, value);
        };
        const Expr first = padded(lo - pad);
        if (stage == Stage::Pad) {
            out(n) = padded(n - id * (2 * pad) - pad) - first;
        } else {
            const Expr last = read(forward, end) + gain(0) * first;
            out(n) = cast(x.type(), read(backward, end - pad - (n - lo)) + gain(0) * last);
        }
    }
    return pointwise(out, n, extent, stage == Stage::Crop ? x.type() : acc, target, ids);
}
}  // namespace vdsp::halide_ir::iir

namespace {
namespace ir = vdsp::halide_ir::iir;
using ir::Stage;

class IirGenerator : public Halide::Generator<IirGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<Stage> stage{"stage", Stage::Sos, {{"sos", Stage::Sos}, {"iir1", Stage::Iir1},
        {"pre", Stage::Pre}, {"pad", Stage::Pad}, {"turn", Stage::Turn}, {"crop", Stage::Crop}}};
    Input<Buffer<>> x{"x", 1};
    Output<Buffer<>> output{"output"};

    void configure() {
        if (sample_type != Halide::Float(32) &&
            (sample_type != Halide::Float(64) || get_target().has_gpu_feature()))
            throw std::invalid_argument("vdsp::iir: unsupported sample type");
        acc = get_target().has_gpu_feature() ? Halide::Float(32) : Halide::Float(64);
        const bool rows = !get_target().has_gpu_feature() &&
                          (stage == Stage::Sos || (stage == Stage::Iir1 && sample_type == Halide::Float(64)));
        output.set_dimensions(rows ? 2 : 1);
        x.set_type(stage == Stage::Turn ? acc : Halide::Type(sample_type));
        output.set_type(stage == Stage::Sos || stage == Stage::Pad || stage == Stage::Turn
                            ? acc : Halide::Type(sample_type));
        if (stage == Stage::Sos || stage == Stage::Iir1 || stage == Stage::Pre) {
            reset = add_input<Buffer<uint8_t>>("reset", 1);
            coeff = add_input<Buffer<>>("coeff", acc, 1);
            if (stage == Stage::Pre) return;
            flags = add_input<Buffer<int32_t>>("flags", 1);
            regular = add_input<int32_t>("regular");
            length = add_input<int32_t>("length");
            m00 = add_input<double>("m00");
            if (stage == Stage::Iir1) return;
            m01 = add_input<double>("m01");
            m10 = add_input<double>("m10");
            m11 = add_input<double>("m11");
        } else {
            bounds = add_input<Buffer<int32_t>>("bounds", 2);
            ids = add_input<Buffer<int32_t>>("ids", 1);
            pad = add_input<int32_t>("pad");
            mode = add_input<int32_t>("mode");
            extent = add_input<int32_t>("extent");
            if (stage == Stage::Crop) {
                forward = add_input<Buffer<>>("forward", acc, 1);
                backward = add_input<Buffer<>>("backward", acc, 1);
                gain = add_input<Buffer<>>("gain", acc, 1);
            }
        }
    }

    void generate() {
        if (stage == Stage::Pre) {
            output = ir::preemphasis(get_target(), acc, x, *reset, *coeff);
        } else if (stage == Stage::Iir1 || stage == Stage::Sos) {
            const bool first = stage == Stage::Iir1;
            const auto type = first ? Halide::Type(sample_type) : acc;
            auto entry = [](auto *p) { return p ? Halide::Expr(*p) : Halide::Expr(0.0); };
            auto graph = ir::build_scan(get_target(), first, acc, type, x, *coeff, *reset, *flags,
                                        *length, *regular, *m00, entry(m01), entry(m10), entry(m11));
            output = ir::schedule_scan(graph, get_target(), type);
        } else {
            auto image = [](auto *p) { return p ? Halide::ImageParam(*p) : Halide::ImageParam(); };
            output = ir::transform(get_target(), stage, acc, x, *bounds, *ids, *pad, *mode, *extent,
                                   image(forward), image(backward), image(gain));
        }
    }

private:
    Halide::Type acc;
    Input<Buffer<uint8_t>> *reset{};
    Input<Buffer<>> *coeff{}, *forward{}, *backward{}, *gain{};
    Input<Buffer<int32_t>> *bounds{}, *ids{}, *flags{};
    Input<int32_t> *length{}, *regular{}, *pad{}, *mode{}, *extent{};
    Input<double> *m00{}, *m01{}, *m10{}, *m11{};
};
}  // namespace
HALIDE_REGISTER_GENERATOR(IirGenerator, vdsp_iir)
