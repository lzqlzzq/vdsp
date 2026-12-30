// Each chunk maps its incoming state to M * state + q. Scan the maps in
// double precision on the host, then rerun each chunk from its boundary state.
// The recurrence uses double on CPU and float on GPU.

#include "vdsp/biquad.hpp"
#include "core/runtime/halide_ir.hpp"

#include <algorithm>
#include <numbers>
#include <type_traits>
#include <vector>

namespace vdsp::halide_ir::biquad {

using namespace Halide;
using Halide::Expr;

inline Expr f64(double v) {
    return Expr(v);
}

// Reduce positive normal binary64 values to m * 2^e, with
// 1/sqrt(2) <= m <= sqrt(2). The remaining log is 2*atanh(u).
// The omitted tail is bounded by 2*|u|^21 / (21*(1-u*u)).
inline Expr fast_log_f64(Expr x, Expr exponentOffset = 0) {
    const Expr floor = f64(1e-30);
    const Expr raw = select(x < floor, reinterpret<uint64_t>(floor), reinterpret<uint64_t>(x));
    const Expr bits = raw + Expr(uint64_t{0x00095f619980c433});
    const Expr e = cast<int32_t>(cast<uint32_t>(bits >> 52)) - 1023;
    const Expr m = reinterpret<double>((bits & Expr(uint64_t{0x000fffffffffffff})) +
                                       Expr(uint64_t{0x3fe6a09e667f3bcd}));
    const Expr u = (m - f64(1.0)) / (m + f64(1.0));
    const Expr w = u * u;
    // Use Estrin evaluation for the degree-9 polynomial in w.
    const Expr w2 = w * w, w4 = w2 * w2, w8 = w4 * w4;
    const Expr even =
        (f64(1.0) + w2 * f64(1.0 / 5)) + w4 * (f64(1.0 / 9) + w2 * f64(1.0 / 13)) + w8 * f64(1.0 / 17);
    const Expr odd = (f64(1.0 / 3) + w2 * f64(1.0 / 7)) + w4 * (f64(1.0 / 11) + w2 * f64(1.0 / 15)) +
                     w8 * f64(1.0 / 19);
    const Expr poly = even + w * odd;
    // Keep the exponent products separate to avoid folding the split constant.
    const Expr ln2_hi = f64(0x1.62e42fefa0000p-1);
    const Expr ln2_lo = f64(0x1.cf79abc9e3b3ap-40);
    const Expr ed = cast<double>(e + exponentOffset);
    return strict_float(ed * ln2_hi + ed * ln2_lo) + (u + u) * poly;
}

inline constexpr int logTile = 64;

struct PipelineGraph {
    Func logLanes{"logLanes"}, subchunkLogLanes{"subchunkLogLanes"};
    Func tileLog{"tileLog"}, subchunkTileLog{"subchunkTileLog"};
    Func meanLog;      // per-chunk sum of logs of the cutoff (double, host)
    Func coef;         // per-chunk RBJ coefficients (double, host), (b0,b1,b2,a1,a2)
    Func coefF;        // coef rounded to AccT (device-facing)
    Func chunkQ;       // per-chunk zero-state terminal state q (AccT)
    Func chunkM;       // per-chunk M = A^len in the Chebyshev basis (double, host)
    Func chunkState;   // chunk boundary states from the affine scan (double, host)
    Func chunkStateF;  // chunkState rounded to AccT (device-facing)
    Func yc;           // chunk-major output (AccT)
    Func out;          // final sample-order output

    Func subchunkLogSum;      // per-subchunk sum of logs (double, host)
    Func subchunkCoef;        // per-subchunk coefficients (double, host)
    Func subchunkCoefF;       // subchunkCoef rounded to AccT (device-facing)
    Func splitTerminalState;  // terminal state of the last subchunk of a split chunk (AccT)
    Func splitOut;            // one output row per split chunk
    Func merged;              // CPU varlen row merge (chunk-major sample order)

    Var n, c, j, p, k, ls{"ls"};
    Expr numSamples;
    Expr chunkSizeE;
    Expr numChunks;
    Expr controlChunks;
    Expr splitChunkCount;
    Expr subchunkCount;
};

// Generator inputs and JIT parameters bind to the same ImageParam and Expr types.
template<typename T, typename AccT, bool Varlen, bool Gather>
PipelineGraph build_algorithm(const Target &target, const auto &in) {
    static_assert(!Varlen || Gather, "varlen requires gather");
    Var n("n"), c("c"), j("j"), p("p"), k("k");
    const ImageParam x = in.x, cutOff = in.cutOff;
    const ImageParam chunkStart = in.chunkStart, chunkLen = in.chunkLen, chunkReset = in.chunkReset;
    ImageParam chunkToSplitRow, subchunkStart, subchunkLen, splitChunkId, splitLastSubchunk,
        sampleToSubchunk;
    Expr splitChunkCount, subchunkCount;
    if constexpr (Varlen) {
        chunkToSplitRow = in.chunkToSplitRow;
        subchunkStart = in.subchunkStart;
        subchunkLen = in.subchunkLen;
        splitChunkId = in.splitChunkId;
        splitLastSubchunk = in.splitLastSubchunk;
        sampleToSubchunk = in.sampleToSubchunk;
        splitChunkCount = in.splitChunkCount;
        subchunkCount = in.subchunkCount;
    }
    const Expr sf = in.sf, Q = in.Q, chunkSize = in.chunkSize;
    const Expr chunkMagic = in.chunkMagic, chunkShift = in.chunkShift, numChunks = in.numChunks;
    const Expr biquadType = in.biquadType, gainDb = in.gainDb;

    auto ac = [&](const Expr &e) { return cast<AccT>(e); };
    auto acc_constant = [&](double v) { return cast<AccT>(f64(v)); };
    // Keep the rerun recurrence in the same order for standalone and
    // multi-target SSE2 builds. Leave FMA and GPU scheduling unrestricted.
    const bool strictRecurrence = !target.has_feature(Target::FMA) && !target.has_gpu_feature();
    auto strict_fp = [&](const Expr &e) { return strictRecurrence ? strict_float(e) : e; };

    PipelineGraph graph;
    graph.n = n;
    graph.c = c;
    graph.j = j;
    graph.p = p;
    graph.k = k;

    Expr N = x.dim(0).extent();
    Expr startE = chunkStart(c);
    Expr lenE = chunkLen(c);
    graph.numSamples = N;
    graph.chunkSizeE = chunkSize;
    graph.numChunks = numChunks;
    graph.controlChunks = numChunks;
    Expr controlIndex = c;
    const Expr controlSamples = cutOff.dim(0).extent();
    if constexpr (!Gather) {
        // The host can supply one representative chunk for a constant, full-chunk wave.
        // Reuse the original ordered reduction so the coefficient rounding stays unchanged.
        const Expr shared = controlSamples < N;
        graph.controlChunks = select(shared, 1, numChunks);
        controlIndex = unsafe_promise_clamped(select(shared, 0, c), 0, graph.controlChunks - 1);
    }
    graph.splitChunkCount = splitChunkCount;
    graph.subchunkCount = subchunkCount;

    graph.meanLog = Func("meanLog");

    auto sample_index = [&](Expr offset) {
        // Starts and lengths partition [0, N). Only the last chunk can be short.
        return unsafe_promise_clamped(startE + select(offset < lenE, offset, 0), 0, N - 1);
    };
    // Each full tile multiplies 64 mantissas in [1, 2) and sums their exponents.
    // Uniform tiles repeat one log in sample order to preserve low-cutoff rounding.
    auto accumulate_log = [&](Func f, Func partial, Func tileLog, Var block, Expr start, Expr length) {
        const Var ls = graph.ls, tile("tile");
        const int lanes = target.natural_vector_size(Float(64));
        const Expr base = start + tile * logTile;
        const Expr center = cast<double>(cutOff(unsafe_promise_clamped(base, 0, controlSamples - 1)));
        const Expr mask = Expr(uint64_t{0x000fffffffffffff});
        const Expr one = Expr(uint64_t{0x3ff0000000000000});
        Expr product = f64(1.0), exponent = Expr(uint64_t{0}), same = cast<bool>(true);
        for (int i = 0; i < logTile; i += lanes) {
            const Expr n = unsafe_promise_clamped(base + i + ls, 0, controlSamples - 1);
            const Expr x = cast<double>(cutOff(n));
            const Expr raw = reinterpret<uint64_t>(select(x < f64(1e-30), f64(1e-30), x));
            product *= reinterpret<double>((raw & mask) | one);
            exponent += raw >> 52;
            same = same && x == center;
        }
        partial(ls, tile, block) = Tuple(product, exponent, same);
        f(block) = f64(0.0);
        // Compute one log per full tile before the sample-order reduction.
        Expr tProduct = partial(0, tile, block)[0];
        Expr tExponent = partial(0, tile, block)[1];
        Expr tSame = partial(0, tile, block)[2];
        for (int i = 1; i < lanes; ++i) {
            tProduct = tProduct * partial(i, tile, block)[0];
            tExponent = tExponent + partial(i, tile, block)[1];
            tSame = tSame && partial(i, tile, block)[2];
        }
        const Expr tE = cast<int32_t>(tExponent) - logTile * 1023;
        const Expr tAnchor =
            cast<double>(cutOff(unsafe_promise_clamped(start + tile * logTile, 0, controlSamples - 1)));
        tileLog(tile, block) = fast_log_f64(select(tSame, tAnchor, tProduct), select(tSame, 0, tE));
        RDom r(0, logTile, 0, chunkSize / logTile);
        r.where(r.y < length / logTile);
        same = partial(0, r.y, block)[2];
        for (int i = 1; i < lanes; ++i) {
            same = same && partial(i, r.y, block)[2];
        }
        r.where(r.x < select(same, logTile, 1));
        f(block) = strict_float(f(block) + tileLog(r.y, block));
        // Only full tiles reach the vector loads. Visit the remaining
        // samples individually, including one-sample chunks and subchunks.
        RDom tail(0, logTile - 1);
        tail.where(tail < length % logTile);
        const Expr i =
            unsafe_promise_clamped(start + (length / logTile) * logTile + tail, 0, controlSamples - 1);
        f(block) = strict_float(f(block) + fast_log_f64(cast<double>(cutOff(i))));
    };
    accumulate_log(graph.meanLog, graph.logLanes, graph.tileLog, c, startE, lenE);

    // Clamp the geometric mean before RBJ coefficient design.
    auto design_coeffs = [&](const Expr &logSum, const Expr &count) {
        const Expr fc =
            clamp(exp(logSum / cast<double>(count)), sf * f64(1e-9), sf * f64(0.5) * f64(1.0 - 1e-6));
        const Expr w0 = f64(2.0 * std::numbers::pi) * fc / sf;
        const Expr cw = cos(w0);
        const Expr sw = sin(w0);
        const Expr alpha = sw / (f64(2.0) * Q);
        using Filter = vdsp::biquad::Type;
        auto is = [&](Filter type) { return biquadType == static_cast<int32_t>(type); };
        const Expr one = f64(1.0), two = f64(2.0);
        const Expr A = select(gainDb == f64(0.0), one, pow(f64(10.0), gainDb / f64(40.0)));
        const Expr beta = two * sqrt(A) * alpha;
        const Expr plus = A + one, minus = A - one;
        const Expr lp = one - cw, hp = one + cw;
        const Expr a0 = one + alpha, a1 = -two * cw, a2 = one - alpha;

        // Select the six RBJ coefficients before normalization. Shelves exchange
        // the numerator and denominator terms and scale the numerator by A.
        const Expr low = plus - minus * cw, low1 = two * (minus - plus * cw);
        const Expr high = plus + minus * cw, high1 = -two * (minus + plus * cw);
        const Tuple coeffs = select(
            is(Filter::LowPass), Tuple(lp / two, lp, lp / two, a0, a1, a2),
            is(Filter::HighPass), Tuple(hp / two, -hp, hp / two, a0, a1, a2),
            is(Filter::BandPass), Tuple(alpha, f64(0.0), -alpha, a0, a1, a2),
            is(Filter::Notch), Tuple(one, a1, one, a0, a1, a2),
            is(Filter::AllPass), Tuple(a2, a1, a0, a0, a1, a2),
            is(Filter::Peaking), Tuple(one + alpha * A, a1, one - alpha * A,
                                       one + alpha / A, a1, one - alpha / A),
            is(Filter::LowShelf), Tuple(A * (low + beta), A * low1, A * (low - beta),
                                        high + beta, high1, high - beta),
            Tuple(A * (high + beta), A * high1, A * (high - beta), low + beta, low1, low - beta));
        return Tuple(coeffs[0] / coeffs[3], coeffs[1] / coeffs[3], coeffs[2] / coeffs[3],
                     coeffs[4] / coeffs[3], coeffs[5] / coeffs[3]);
    };
    graph.coef = Func("coef");  // (b0, b1, b2, a1, a2)
    graph.coef(c) = design_coeffs(graph.meanLog(controlIndex), lenE);

    auto b0 = [&](const Expr &chunk) { return graph.coef(chunk)[0]; };
    auto b1 = [&](const Expr &chunk) { return graph.coef(chunk)[1]; };
    auto b2 = [&](const Expr &chunk) { return graph.coef(chunk)[2]; };
    auto a1 = [&](const Expr &chunk) { return graph.coef(chunk)[3]; };
    auto a2 = [&](const Expr &chunk) { return graph.coef(chunk)[4]; };

    // Round coefficients to the recurrence type on the host.
    graph.coefF = Func("coefF");
    graph.coefF(c) = Tuple(ac(b0(c)), ac(b1(c)), ac(b2(c)), ac(a1(c)), ac(a2(c)));
    auto cb0 = [&](const Expr &chunk) { return graph.coefF(chunk)[0]; };
    auto cb1 = [&](const Expr &chunk) { return graph.coefF(chunk)[1]; };
    auto cb2 = [&](const Expr &chunk) { return graph.coefF(chunk)[2]; };
    auto ca1 = [&](const Expr &chunk) { return graph.coefF(chunk)[3]; };
    auto ca2 = [&](const Expr &chunk) { return graph.coefF(chunk)[4]; };

    graph.subchunkLogSum = Func("subchunkLogSum");
    graph.subchunkCoef = Func("subchunkCoef");
    graph.subchunkCoefF = Func("subchunkCoefF");
    if constexpr (Varlen) {
        accumulate_log(graph.subchunkLogSum, graph.subchunkLogLanes, graph.subchunkTileLog, p,
                       subchunkStart(p), subchunkLen(p));
        graph.subchunkCoef(p) = design_coeffs(graph.subchunkLogSum(p), subchunkLen(p));
        graph.subchunkCoefF(p) = Tuple(ac(graph.subchunkCoef(p)[0]), ac(graph.subchunkCoef(p)[1]),
                                       ac(graph.subchunkCoef(p)[2]), ac(graph.subchunkCoef(p)[3]),
                                       ac(graph.subchunkCoef(p)[4]));
    }
    auto pb0 = [&](const Expr &subchunk) { return graph.subchunkCoefF(subchunk)[0]; };
    auto pb1 = [&](const Expr &subchunk) { return graph.subchunkCoefF(subchunk)[1]; };
    auto pb2 = [&](const Expr &subchunk) { return graph.subchunkCoefF(subchunk)[2]; };
    auto pa1 = [&](const Expr &subchunk) { return graph.subchunkCoefF(subchunk)[3]; };
    auto pa2 = [&](const Expr &subchunk) { return graph.subchunkCoefF(subchunk)[4]; };

    // Only the last chunk can be short and its terminal state is unused.
    // Reading its first sample for the padding keeps all accesses in range.
    graph.chunkQ = Func("chunkQ");
    graph.chunkQ(c) = Tuple(acc_constant(0.0), acc_constant(0.0));
    RDom rm(1, chunkSize);
    Expr xm = ac(x(sample_index(rm - 1)));
    Expr ym = cb0(c) * xm + graph.chunkQ(c)[0];
    graph.chunkQ(c) = Tuple(cb1(c) * xm - ca1(c) * ym + graph.chunkQ(c)[1], cb2(c) * xm - ca2(c) * ym);

    // Compute M = A^len by repeated squaring in the basis (A, I).
    // The companion matrix satisfies A^2 = -a1 A - a2 I.
    graph.chunkM = Func("chunkM");
    graph.chunkM(c) = Tuple(f64(0.0), f64(1.0), f64(1.0), f64(0.0));  // (mc, md, pc, pd)
    RDom rb(0, 31);
    Expr take = (((cast<int32_t>(lenE) >> rb) & 1) != 0);
    Expr mc_old = graph.chunkM(c)[0];
    Expr md_old = graph.chunkM(c)[1];
    Expr pc_old = graph.chunkM(c)[2];
    Expr pd_old = graph.chunkM(c)[3];
    Expr prod = pc_old * mc_old;
    graph.chunkM(c) =
        Tuple(select(take, pc_old * md_old + pd_old * mc_old - a1(c) * prod, mc_old),
              select(take, pd_old * md_old - a2(c) * prod, md_old),
              pc_old * (f64(2.0) * pd_old - a1(c) * pc_old), pd_old * pd_old - a2(c) * pc_old * pc_old);

    graph.splitTerminalState = Func("splitTerminalState");
    if constexpr (Varlen) {
        graph.splitTerminalState(k) = Tuple(acc_constant(0.0), acc_constant(0.0));
        const Expr lastSubchunk = clamp(splitLastSubchunk(k), 0, subchunkCount - 1);
        const Expr lastStart = clamp(subchunkStart(lastSubchunk), 0, N - 1);
        const Expr lastLength = clamp(subchunkLen(lastSubchunk), 0, chunkSize);
        RDom rq(1, chunkSize);
        rq.where(rq <= lastLength);
        const Expr xq = ac(x(unsafe_promise_clamped(lastStart + (rq - 1), 0, N - 1)));
        const Expr yq = pb0(lastSubchunk) * xq + graph.splitTerminalState(k)[0];
        graph.splitTerminalState(k) =
            Tuple(pb1(lastSubchunk) * xq - pa1(lastSubchunk) * yq + graph.splitTerminalState(k)[1],
                  pb2(lastSubchunk) * xq - pa2(lastSubchunk) * yq);
    }

    // Scan the chunk maps in double precision.
    graph.chunkState = Func("chunkState");
    graph.chunkState(c) = Tuple(f64(0.0), f64(0.0));
    RDom rs(1, numChunks - 1);
    Expr prev = clamp(rs - 1, 0, numChunks - 1);
    Expr mc = graph.chunkM(prev)[0];
    Expr md = graph.chunkM(prev)[1];
    if constexpr (Varlen) {
        // An internal reset makes M zero. The last subchunk supplies q.
        const Expr isSplit = chunkToSplitRow(prev) >= 0;
        const Expr ci = clamp(chunkToSplitRow(prev), 0, splitChunkCount - 1);
        const Expr q0 =
            cast<double>(select(isSplit, graph.splitTerminalState(ci)[0], graph.chunkQ(prev)[0]));
        const Expr q1 =
            cast<double>(select(isSplit, graph.splitTerminalState(ci)[1], graph.chunkQ(prev)[1]));
        const Expr mscale = select(isSplit, f64(0.0), f64(1.0));
        const Expr m00 = mscale * (md - a1(prev) * mc);
        const Expr m01 = mscale * mc;
        const Expr m10 = mscale * (-a2(prev) * mc);
        const Expr m11 = mscale * md;
        graph.chunkState(rs) =
            Tuple(select(chunkReset(rs) != 0, f64(0.0),
                         m00 * graph.chunkState(prev)[0] + m01 * graph.chunkState(prev)[1] + q0),
                  select(chunkReset(rs) != 0, f64(0.0),
                         m10 * graph.chunkState(prev)[0] + m11 * graph.chunkState(prev)[1] + q1));
    } else {
        const Expr m00 = md - a1(prev) * mc;
        const Expr m01 = mc;
        const Expr m10 = -a2(prev) * mc;
        const Expr m11 = md;
        // Aligned batches only need the reset mask. Single sequences pass zeros.
        graph.chunkState(rs) =
            Tuple(select(chunkReset(rs) != 0, f64(0.0),
                         m00 * graph.chunkState(prev)[0] + m01 * graph.chunkState(prev)[1] +
                             cast<double>(graph.chunkQ(prev)[0])),
                  select(chunkReset(rs) != 0, f64(0.0),
                         m10 * graph.chunkState(prev)[0] + m11 * graph.chunkState(prev)[1] +
                             cast<double>(graph.chunkQ(prev)[1])));
    }

    // Round the boundary state once before the device stages.
    graph.chunkStateF = Func("chunkStateF");
    graph.chunkStateF(c) = Tuple(ac(graph.chunkState(c)[0]), ac(graph.chunkState(c)[1]));

    // Widen the input sample before strict_float visits the recurrence (ADR 0003).
    // Leave rerunSample inlined so no extra buffer is allocated.
    Func rerunSample("rerunSample");
    rerunSample(n) = ac(x(n));

    // Store d1 and d2 in the last two output slots until the final update.
    // Scatter reads both states before either write. For length one, the slots coincide.
    auto rerun = [&](Func y, Var block, Expr chunk, bool split) {
        const Expr first = unsafe_promise_clamped(max(chunkSize - 2, 0), 0, chunkSize - 1);
        const Expr last = chunkSize - 1;
        const Expr s0 = graph.chunkStateF(chunk)[0];
        const Expr s1 = graph.chunkStateF(chunk)[1];
        y(j, block) = undef<AccT>();
        y(scatter(first, last), block) = gather(s0, select(chunkSize == 1, s0, s1));

        auto step = [&](Expr pos, Expr d1, Expr d2) {
            const Expr sample = chunkStart(chunk) + pos;
            const Expr xx = rerunSample(unsafe_promise_clamped(select(sample < N, sample, N - 1), 0, N - 1));
            Expr b = cb0(chunk), bOne = cb1(chunk), bTwo = cb2(chunk);
            Expr aOne = ca1(chunk), aTwo = ca2(chunk);
            if (split) {
                const Expr id =
                    unsafe_promise_clamped(sampleToSubchunk(pos, block), 0, subchunkCount - 1);
                const Expr reset = (pos != 0) && (sample == subchunkStart(id));
                d1 = select(reset, acc_constant(0.0), d1);
                d2 = select(reset, acc_constant(0.0), d2);
                b = pb0(id);
                bOne = pb1(id);
                bTwo = pb2(id);
                aOne = pa1(id);
                aTwo = pa2(id);
            }
            const Expr value = strict_fp(b * xx + d1);
            return Tuple(value, strict_fp(bOne * xx - aOne * value + d2),
                         strict_fp(bTwo * xx - aTwo * value));
        };
        // Keep several consecutive state transitions in registers. This
        // amortizes the strided stores of the two state slots across samples.
        auto run_group = [&](Expr start, Expr count, int width) {
            RDom r(start, count);
            Expr d1 = y(first, block), d2 = y(last, block);
            std::vector<Expr> locations, values;
            for (int i = 0; i < width; ++i) {
                const Expr pos = unsafe_promise_clamped(r * width + i, 0, chunkSize - 1);
                const auto next = step(pos, d1, d2);
                locations.push_back(pos);
                values.push_back(next[0]);
                d1 = next[1];
                d2 = next[2];
            }
            locations.insert(locations.end(), {first, last});
            values.insert(values.end(), {d1, d2});
            y(scatter(locations), block) = gather(values);
        };
        if (split && target.has_gpu_feature()) {
            run_group(0, first, 1);
        } else {
            run_group(0, first / 4, 4);
            run_group((first / 4) * 4, first % 4, 1);
        }
        const auto a = step(first, y(first, block), y(last, block));
        const auto b = step(last, a[1], a[2]);
        y(scatter(first, last), block) = gather(a[0], select(chunkSize == 1, a[0], b[0]));
    };
    graph.yc = Func("yc");
    rerun(graph.yc, c, c, false);
    if constexpr (Varlen) {
        graph.splitOut = Func("splitOut");
        rerun(graph.splitOut, k, unsafe_promise_clamped(splitChunkId(k), 0, numChunks - 1), true);
        if (!target.has_gpu_feature()) {
            // Merge normal and split output rows once in chunk-major order so the
            // final gather becomes a contiguous copy instead of per-sample row lookup.
            graph.merged = Func("merged");
            const Expr splitRow = chunkToSplitRow(c);
            const Expr row =
                unsafe_promise_clamped(select(splitRow == -1, 0, splitRow), 0, splitChunkCount - 1);
            graph.merged(j, c) =
                select(splitRow >= 0, graph.splitOut(j, row), graph.yc(j, c));
        }
    }

    // Keep the recurrence in AccT through the last sample. In-place calls
    // delay writeback until the input and any overlapping cutoff are consumed.
    if constexpr (Gather) {
        const Expr idx =
            unsafe_promise_clamped(fast_div_u32(n, chunkMagic, chunkShift, target), 0, numChunks - 1);
        const Expr offset = unsafe_promise_clamped(n - idx * chunkSize, 0, chunkSize - 1);
        Expr value = graph.yc(offset, idx);
        if constexpr (Varlen) {
            if (!target.has_gpu_feature()) {
                value = graph.merged(offset, idx);
            } else {
                const Expr splitRow = chunkToSplitRow(idx);
                const Expr row =
                    unsafe_promise_clamped(select(splitRow == -1, 0, splitRow), 0, splitChunkCount - 1);
                value = select(splitRow >= 0, graph.splitOut(offset, row), value);
            }
        }
        graph.out = Func("out");
        graph.out(n) = cast<T>(value);
    } else if constexpr (std::is_same_v<T, AccT>) {
        graph.out = graph.yc;
    } else {
        graph.out = Func("out");
        graph.out(j, c) = cast<T>(graph.yc(j, c));
    }
    return graph;
}

// Coefficients and the affine scan always run on the host. The log sums
// vectorize contiguous samples. The recurrence vectorizes independent chunks.
template<bool Varlen> void schedule_host(PipelineGraph &g, const Target &target) {
    const int lanes = target.natural_vector_size(Float(64));
    constexpr auto guard = TailStrategy::GuardWithIf;
    auto logs = [&](Func f, Func partial, Func tileLog, Var block, Expr count) {
        partial.compute_at(f, f.rvars()[1])
            .store_in(MemoryType::Stack)
            .bound(g.ls, 0, lanes)
            .vectorize(g.ls);
        tileLog.compute_at(f, f.rvars()[1]).store_in(MemoryType::Stack);
        f.compute_root().bound(block, 0, count).parallel(block, 64, guard);
        f.update(0).parallel(block, 64, guard);
        f.update(1).parallel(block, 64, guard);
    };
    logs(g.meanLog, g.logLanes, g.tileLog, g.c, g.controlChunks);
    g.chunkM.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    g.chunkM.update().vectorize(g.c, lanes, guard).parallel(g.c, 64 / lanes, guard);
    g.coef.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    g.chunkState.compute_root().bound(g.c, 0, g.numChunks);
    if constexpr (Varlen) {
        logs(g.subchunkLogSum, g.subchunkLogLanes, g.subchunkTileLog, g.p, g.subchunkCount);
        g.subchunkCoef.compute_root().bound(g.p, 0, g.subchunkCount).parallel(g.p, 64, guard);
    }
}

template<typename T, typename AccT, bool Varlen, bool Gather>
void schedule_cpu(PipelineGraph &g, const Target &target) {
    schedule_host<Varlen>(g, target);
    constexpr auto guard = TailStrategy::GuardWithIf;
    const int lanes = target.natural_vector_size(Float(64));
    const int outLanes = target.natural_vector_size(Halide::type_of<T>());
    // Use smaller tasks for long chunks to limit the L2 working set.
    // Keep 64-chunk tasks outside this range.
    constexpr int denseMinChunkSize = 1024;
    constexpr int denseMinChunks = 512;
    constexpr int denseMaxChunks = 8192;
    constexpr int denseChunksPerTask = 8;
    const Expr denseTask = g.chunkSizeE >= denseMinChunkSize && g.numChunks >= denseMinChunks &&
                           g.numChunks <= denseMaxChunks;
    g.chunkQ.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    // The outer loop counts vectors. Use at least one vector per task on wide targets.
    const int qLanes = 2 * lanes;
    Stage chunkQUpdate = g.chunkQ.update();
    chunkQUpdate.specialize(denseTask)
        .vectorize(g.c, qLanes, guard)
        .parallel(g.c, std::max(1, denseChunksPerTask / qLanes), guard);
    // Avoid a guarded double-width vector when there are too few independent chunks.
    chunkQUpdate.specialize(g.numChunks >= qLanes)
        .vectorize(g.c, qLanes, guard)
        .parallel(g.c, 64 / qLanes, guard);
    chunkQUpdate.vectorize(g.c, lanes, guard).parallel(g.c, 64 / lanes, guard);

    auto rerun = [&](Func y, Var block, Expr count, bool bulk) {
        y.compute_root().bound(block, 0, count).bound(g.j, 0, g.chunkSizeE);
        for (int i = 0; i < y.num_update_definitions(); ++i) {
            auto update = y.update(i);
            // Vectorize the four-sample update. Its tail has at most three samples.
            if (bulk && i == 1) update.vectorize(block, lanes, guard);
            update.parallel(block, bulk && i == 1 ? 64 / lanes : 64, guard);
        }
    };
    rerun(g.yc, g.c, g.numChunks, true);
    if constexpr (Varlen) {
        g.splitTerminalState.compute_root().bound(g.k, 0, g.splitChunkCount).parallel(g.k, 64, guard);
        g.splitTerminalState.update().parallel(g.k, 64, guard);
        rerun(g.splitOut, g.k, g.splitChunkCount, false);
        if (g.merged.defined()) {
            g.merged.compute_root()
                .bound(g.j, 0, g.chunkSizeE)
                .bound(g.c, 0, g.numChunks)
                .parallel(g.c, 64, guard);
            g.merged.specialize(g.chunkSizeE >= outLanes)
                .vectorize(g.j, outLanes, TailStrategy::ShiftInwards)
                .always_partition(g.j);
        }
    }
    if constexpr (Gather) {
        Var no("no"), ni("ni");
        g.out.compute_root()
            .bound(g.n, 0, g.numSamples)
            .split(g.n, no, ni, 4096, guard)
            .vectorize(ni, outLanes, guard)
            .parallel(no);
    } else if constexpr (!std::is_same_v<T, AccT>) {
        g.out.compute_root()
            .bound(g.c, 0, g.numChunks)
            .bound(g.j, 0, g.chunkSizeE)
            .parallel(g.c, 64, guard);
        g.out.specialize(g.chunkSizeE >= outLanes)
            .vectorize(g.j, outLanes, TailStrategy::ShiftInwards)
            .always_partition(g.j);
    }
}

template<typename T, typename AccT, bool Varlen, bool Gather>
void schedule_gpu(PipelineGraph &g, const Target &target) {
    schedule_host<Varlen>(g, target);
    constexpr auto guard = TailStrategy::GuardWithIf;
    g.coefF.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    g.chunkStateF.compute_root().bound(g.c, 0, g.numChunks);
    auto device = [&](Func f, Var block, Expr count) {
        Var b("b"), t("t");
        f.compute_root().bound(block, 0, count).gpu_tile(block, b, t, 64, guard);
        for (int i = 0; i < f.num_update_definitions(); ++i)
            f.update(i).gpu_tile(block, b, t, 64, guard);
    };
    device(g.chunkQ, g.c, g.numChunks);
    if constexpr (Varlen) {
        g.subchunkCoefF.compute_root().bound(g.p, 0, g.subchunkCount).parallel(g.p, 16, guard);
        device(g.splitTerminalState, g.k, g.splitChunkCount);
        g.splitOut.bound(g.j, 0, g.chunkSizeE);
        device(g.splitOut, g.k, g.splitChunkCount);
    }
    g.yc.bound(g.j, 0, g.chunkSizeE);
    device(g.yc, g.c, g.numChunks);
    if constexpr (Gather) device(g.out, g.n, g.numSamples);
}

template<typename T, typename AccT, bool Varlen, bool Gather>
PipelineGraph build_pipeline(const Target &target, const auto &in) {
    auto graph = build_algorithm<T, AccT, Varlen, Gather>(target, in);
    if (target.has_gpu_feature()) {
        schedule_gpu<T, AccT, Varlen, Gather>(graph, target);
    } else {
        schedule_cpu<T, AccT, Varlen, Gather>(graph, target);
    }
    return graph;
}

// Benchmark the double-precision, single-sequence gather path.
BiquadStageGraph build_biquad_stage_graph(const Target &target) {
    struct StageInputs {
        ImageParam x{Float(64), 1, "x"}, cutOff{Float(64), 1, "cutOff"};
        ImageParam chunkStart{Int(32), 1, "chunkStart"}, chunkLen{Int(32), 1, "chunkLen"};
        ImageParam chunkReset{UInt(8), 1, "chunkReset"};
        Param<double> sf{"sf"}, Q{"Q"}, gainDb{"gainDb"};
        Param<int32_t> chunkSize{"chunkSize"};
        Param<uint32_t> chunkMagic{"chunkMagic"};
        Param<int32_t> chunkShift{"chunkShift"}, numChunks{"numChunks"}, biquadType{"biquadType"};
    } in;
    auto g = build_pipeline<double, double, false, true>(target, in);
    return {g.meanLog, g.coef, g.chunkQ, g.chunkM, g.chunkState, g.yc, g.out,
            {in.x, in.cutOff, in.chunkStart, in.chunkLen, in.chunkReset, in.sf, in.Q,
             in.chunkSize, in.chunkMagic, in.chunkShift, in.numChunks, in.biquadType, in.gainDb}};
}

}  // namespace vdsp::halide_ir::biquad

namespace {
class BiquadGenerator : public Halide::Generator<BiquadGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false}, gather{"gather", false};
    Input<Buffer<>> x{"x", 1}, cutOff{"cutOff", 1};
    Input<Buffer<int32_t>> chunkStart{"chunkStart", 1}, chunkLen{"chunkLen", 1};
    Input<Buffer<uint8_t>> chunkReset{"chunkReset", 1};
    Input<Buffer<int32_t>> *chunkToSplitRowInput = nullptr;
    Input<Buffer<int32_t>> *subchunkStartInput = nullptr;
    Input<Buffer<int32_t>> *subchunkLenInput = nullptr;
    Input<Buffer<int32_t>> *splitChunkIdInput = nullptr;
    Input<Buffer<int32_t>> *splitLastSubchunkInput = nullptr;
    Input<Buffer<int32_t>> *sampleToSubchunkInput = nullptr;
    Input<int32_t> *splitChunkCountInput = nullptr;
    Input<int32_t> *subchunkCountInput = nullptr;
    Input<double> sf{"sf"}, Q{"Q"};
    Input<int32_t> chunkSize{"chunkSize"};
    Input<uint32_t> chunkMagic{"chunkMagic"};
    Input<int32_t> chunkShift{"chunkShift"}, numChunks{"numChunks"}, biquadType{"biquadType"};
    Input<double> gainDb{"gainDb"};
    Output<Buffer<>> output{"output"};

    void configure() {
        if (varlen) {
            chunkToSplitRowInput = add_input<Buffer<int32_t>>("chunkToSplitRow", 1);
            subchunkStartInput = add_input<Buffer<int32_t>>("subchunkStart", 1);
            subchunkLenInput = add_input<Buffer<int32_t>>("subchunkLen", 1);
            splitChunkIdInput = add_input<Buffer<int32_t>>("splitChunkId", 1);
            splitLastSubchunkInput = add_input<Buffer<int32_t>>("splitLastSubchunk", 1);
            sampleToSubchunkInput = add_input<Buffer<int32_t>>("sampleToSubchunk", 2);
            splitChunkCountInput = add_input<int32_t>("splitChunkCount");
            subchunkCountInput = add_input<int32_t>("subchunkCount");
        }
        x.set_type(sample_type);
        cutOff.set_type(sample_type);
        output.set_type(sample_type);
        output.set_dimensions(gather ? 1 : 2);
    }

    template<typename T, typename AccT, bool Varlen, bool Gather> void build() {
        if constexpr (Varlen) {
            struct Inputs {
                Input<Buffer<>> &x, &cutOff;
                Input<Buffer<int32_t>> &chunkStart, &chunkLen;
                Input<Buffer<uint8_t>> &chunkReset;
                Input<double> &sf, &Q;
                Input<int32_t> &chunkSize;
                Input<uint32_t> &chunkMagic;
                Input<int32_t> &chunkShift, &numChunks, &biquadType;
                Input<double> &gainDb;
                Input<Buffer<int32_t>> &chunkToSplitRow, &subchunkStart, &subchunkLen, &splitChunkId,
                    &splitLastSubchunk, &sampleToSubchunk;
                Input<int32_t> &splitChunkCount, &subchunkCount;
            } in{x,
                 cutOff,
                 chunkStart,
                 chunkLen,
                 chunkReset,
                 sf,
                 Q,
                 chunkSize,
                 chunkMagic,
                 chunkShift,
                 numChunks,
                 biquadType,
                 gainDb,
                 *chunkToSplitRowInput,
                 *subchunkStartInput,
                 *subchunkLenInput,
                 *splitChunkIdInput,
                 *splitLastSubchunkInput,
                 *sampleToSubchunkInput,
                 *splitChunkCountInput,
                 *subchunkCountInput};
            output =
                vdsp::halide_ir::biquad::build_pipeline<T, AccT, true, Gather>(get_target(), in).out;
        } else {
            output =
                vdsp::halide_ir::biquad::build_pipeline<T, AccT, false, Gather>(get_target(), *this)
                    .out;
        }
    }

    template<typename T, typename AccT> void build_mode() {
        if (varlen)
            build<T, AccT, true, true>();
        else if (gather)
            build<T, AccT, false, true>();
        else
            build<T, AccT, false, false>();
    }

    void generate() {
        if (varlen && !gather) throw std::invalid_argument("varlen requires gather");
        if (sample_type == Halide::Float(64)) {
            if (get_target().has_gpu_feature())
                throw std::invalid_argument("GPU biquad supports float only");
            build_mode<double, double>();
        } else if (sample_type == Halide::Float(32)) {
            if (get_target().has_gpu_feature())
                build_mode<float, float>();
            else
                build_mode<float, double>();
        } else
            throw std::invalid_argument("biquad supports float/double only");
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(BiquadGenerator, vdsp_biquad)
