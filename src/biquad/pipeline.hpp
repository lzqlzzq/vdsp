#pragma once

// Internal pipeline graph for vdsp::biquad (not part of the public API).
//
// The AOT Generator, JIT adapter and stage benchmark use this graph.
//
// The file is split into two halves, following Halide's algorithm/schedule
// separation:
//
//   buildAlgorithm<T, AccT, Varlen, Gather>()  - pure Func definitions only
//   scheduleCpu<...>(graph)                    - CPU schedule
//   scheduleGpu<...>(graph)                    - GPU schedule (Metal/CUDA/...)
//
// T    is the sample type of the input/output buffers (float or double).
// AccT is the type used for the per-sample recursion; CPU pipelines use double
// (state carry is double regardless of T), GPU pipelines use float under the
// biquad mixed-precision contract. Chunk coefficients and the chunk
// boundary scan are always designed/computed in double on the host (the GPU
// schedule keeps those stages on the host and rounds their values to AccT in
// the coefF / chunkStateF staging Funcs before feeding the device).
//
// The reference recursion, transposed direct form II with coefficients
// constant per chunk:
//
//   y[n] = b0 x[n] + d1
//   d1'  = b1 x[n] - a1 y[n] + d2
//   d2'  = b2 x[n] - a2 y[n]
//
// which is a linear state-space system
//
//   s[n+1] = A s[n] + B x[n],   y[n] = C s[n] + D x[n]
//   A = [[-a1, 1], [-a2, 0]],  B = [b1 - a1*b0, b2 - a2*b0], C = [1, 0], D = b0
//
// Within chunk c the map is affine, s[end] = M_c * s[begin] + q_c, with
// M_c = A_c^len and q_c the zero-state terminal state.  The chunk boundary
// states are an exact affine scan, so the blockwise implementation reproduces
// the serial recursion (up to floating point reassociation).
//
// Stage 1 (per chunk, parallel):   M_c, q_c              (tuple reductions)
// Stage 2 (across chunks, serial): s_c = M_{c-1} s_{c-1} + q_{c-1}
// Stage 3 (per chunk, parallel):   rerun the chunk filter starting from s_c
//
// varlen additionally selects out "crossing" chunks (chunks that contain
// internal sequence boundaries) and splits them into pieces at those
// boundaries.  Each piece is one constant-coefficient block: piece 0 continues
// from the chunk's incoming state, every following piece starts from zero.  A
// crossing chunk has M = 0 (the boundary discards the incoming state), its q
// comes from its last piece, and its outputs are produced by a compact
// piece-level kernel that the final gather merges back into sample order.

#include <type_traits>
#include <vector>

#include "vdsp/biquad.hpp"
#include "Halide.h"

namespace vdsp {
namespace detail {

using namespace Halide;

// Halide has no implicit conversion from double to Expr (it is ambiguous
// between the int and float constructors), so wrap double constants.
inline Expr D(double v) {
    return Expr(v);
}

// Reduce positive normal binary64 values to m * 2^e, with
// 1/sqrt(2) <= m <= sqrt(2). The remaining log is 2*atanh(u).
// The omitted tail is bounded by 2*|u|^21 / (21*(1-u*u)).
inline Expr fastLnPositiveF64(Expr x, Expr exponentOffset = 0) {
    const Expr floor = D(1e-30);
    const Expr raw = select(x < floor, reinterpret<uint64_t>(floor), reinterpret<uint64_t>(x));
    const Expr bits = raw + Expr(uint64_t{0x00095f619980c433});
    const Expr e = cast<int32_t>(cast<uint32_t>(bits >> 52)) - 1023;
    const Expr m = reinterpret<double>((bits & Expr(uint64_t{0x000fffffffffffff})) +
                                       Expr(uint64_t{0x3fe6a09e667f3bcd}));
    const Expr u = (m - D(1.0)) / (m + D(1.0));
    const Expr w = u * u;
    // Estrin's scheme for the degree-9 polynomial in w = u^2:
    //   poly = sum_{k=0..9} w^k / (2k+1),  log(m) = 2*atanh(u) = (2u) * poly.
    // The binary tree keeps the FMA dependency chain much shorter than the
    // 10-deep serial Horner loop it replaces.
    const Expr w2 = w * w, w4 = w2 * w2, w8 = w4 * w4;
    const Expr even = (D(1.0) + w2 * D(1.0 / 5)) + w4 * (D(1.0 / 9) + w2 * D(1.0 / 13)) +
                      w8 * D(1.0 / 17);
    const Expr odd = (D(1.0 / 3) + w2 * D(1.0 / 7)) + w4 * (D(1.0 / 11) + w2 * D(1.0 / 15)) +
                     w8 * D(1.0 / 19);
    const Expr poly = even + w * odd;
    // Keep the exponent products separate to avoid folding the split constant.
    const Expr ln2_hi = D(0x1.62e42fefa0000p-1);
    const Expr ln2_lo = D(0x1.cf79abc9e3b3ap-40);
    const Expr ed = cast<double>(e + exponentOffset);
    return strict_float(ed * ln2_hi + ed * ln2_lo) + (u + u) * poly;
}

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

inline constexpr int logTile = 64;

struct PipelineGraph {
    // ---- algorithm Funcs -------------------------------------------------
    Func logLanes{"logLanes"}, pieceLogLanes{"pieceLogLanes"};
    Func tileLog{"tileLog"}, pieceTileLog{"pieceTileLog"};
    Func meanLog;     // per-chunk sum of logs of the cutoff (double, host)
    Func coef;        // per-chunk RBJ coefficients (double, host), (b0,b1,b2,a1,a2)
    Func coefF;       // coef rounded to AccT (device-facing)
    Func chunkQ;      // per-chunk zero-state terminal state q (AccT)
    Func chunkM;      // per-chunk M = A^len in the Chebyshev basis (double, host)
    Func chunkState;  // chunk boundary states from the affine scan (double, host)
    Func chunkStateF; // chunkState rounded to AccT (device-facing)
    Func yc;          // chunk-major output (T)
    Func out;         // final sample-order output
    // varlen crossing pieces:
    Func meanLogPiece;  // per-piece sum of logs (double, host)
    Func pieceCoef;     // per-piece coefficients (double, host)
    Func pieceCoefF;    // pieceCoef rounded to AccT (device-facing)
    Func crossQ;        // terminal state of the last piece of a crossing chunk (AccT)
    Func crossOut;      // one output row per crossing chunk

    // pure variables (stored so the schedule functions can use the same ones)
    Var n, c, j, p, k, ls{"ls"};
    // domain sizes (Exprs over Params / buffer extents)
    Expr numSamples;
    Expr chunkSizeE;
    Expr numChunks;
    Expr numCross;
    Expr numPieces;
    std::vector<Argument> args;
};

// ---------------------------------------------------------------------------
// Algorithm: buffer parameters, coefficient design and all Func definitions.
// ---------------------------------------------------------------------------
struct PipelineInputs {
    ImageParam x, cutOff, chunkStart, chunkLen, chunkReset, crossIndex;
    ImageParam pieceStart, pieceLen, crossChunk, crossLastPiece, crossPiece;
    Expr sf, Q, chunkSize, chunkMagic, chunkShift, numChunks, numCross, numPieces, biquadType;
    std::vector<Argument> args;
};

template<typename T, bool Varlen>
PipelineInputs makeJitInputs() {
    Param<double> sf("sf");
    Param<double> Q("Q");
    Param<int32_t> chunkSize("chunkSize");
    Param<uint32_t> chunkMagic("chunkMagic");
    Param<int32_t> chunkShift("chunkShift");
    Param<int32_t> numChunks("numChunks");
    Param<int32_t> biquadType("biquadType");

    ImageParam x(HalideScalarType<T>::type(), 1, "x");
    ImageParam cutOff(HalideScalarType<T>::type(), 1, "cutOff");
    ImageParam chunkStart(Int(32), 1, "chunkStart");
    ImageParam chunkLen(Int(32), 1, "chunkLen");
    // varlen only.  The chunk grid stays global; chunks that contain internal
    // sequence boundaries ("crossing" chunks) are selected out and every such
    // chunk is split into pieces at its boundaries.  Each piece has its own
    // coefficients; piece 0 continues from the chunk's incoming state (the tail
    // of the previous sequence), pieces >= 1 start from zero state (heads of
    // new sequences).
    ImageParam chunkReset(UInt(8), 1, "chunkReset");
    ImageParam crossIndex(Int(32), 1, "crossIndex");
    ImageParam pieceStart(Int(32), 1, "pieceStart");
    ImageParam pieceLen(Int(32), 1, "pieceLen");
    ImageParam crossChunk(Int(32), 1, "crossChunk");
    ImageParam crossLastPiece(Int(32), 1, "crossLastPiece");
    // Piece ID indexed by (sample offset, crossing chunk).
    ImageParam crossPiece(Int(32), 2, "crossPiece");
    Param<int32_t> numCross("numCross");
    Param<int32_t> numPieces("numPieces");
    PipelineInputs in;
    in.x = x;
    in.cutOff = cutOff;
    in.chunkStart = chunkStart;
    in.chunkLen = chunkLen;
    in.chunkReset = chunkReset;
    in.crossIndex = crossIndex;
    in.pieceStart = pieceStart;
    in.pieceLen = pieceLen;
    in.crossChunk = crossChunk;
    in.crossLastPiece = crossLastPiece;
    in.crossPiece = crossPiece;
    in.sf = sf;
    in.Q = Q;
    in.chunkSize = chunkSize;
    in.chunkMagic = chunkMagic;
    in.chunkShift = chunkShift;
    in.numChunks = numChunks;
    in.numCross = numCross;
    in.numPieces = numPieces;
    in.biquadType = biquadType;
    in.args = {x, cutOff, chunkStart, chunkLen, chunkReset};
    if constexpr (Varlen) {
        in.args.push_back(crossIndex);
        in.args.push_back(pieceStart);
        in.args.push_back(pieceLen);
        in.args.push_back(crossChunk);
        in.args.push_back(crossLastPiece);
        in.args.push_back(crossPiece);
    }
    in.args.push_back(sf);
    in.args.push_back(Q);
    in.args.push_back(chunkSize);
    in.args.push_back(chunkMagic);
    in.args.push_back(chunkShift);
    in.args.push_back(numChunks);
    if constexpr (Varlen) {
        in.args.push_back(numCross);
        in.args.push_back(numPieces);
    }
    in.args.push_back(biquadType);

    return in;
}

template<typename T, typename AccT, bool Varlen, bool Gather = true>
PipelineGraph buildAlgorithm(const Target &target, const PipelineInputs &in = makeJitInputs<T, Varlen>()) {
    static_assert(!Varlen || Gather, "varlen requires gather");
    Var n("n"), c("c"), j("j"), p("p"), k("k");
    const auto &x = in.x;
    const auto &cutOff = in.cutOff;
    const auto &chunkStart = in.chunkStart;
    const auto &chunkLen = in.chunkLen;
    const auto &chunkReset = in.chunkReset;
    const auto &crossIndex = in.crossIndex;
    const auto &pieceStart = in.pieceStart;
    const auto &pieceLen = in.pieceLen;
    const auto &crossChunk = in.crossChunk;
    const auto &crossLastPiece = in.crossLastPiece;
    const auto &crossPiece = in.crossPiece;
    const auto &sf = in.sf;
    const auto &Q = in.Q;
    const auto &chunkSize = in.chunkSize;
    const auto &numChunks = in.numChunks;
    const auto &numCross = in.numCross;
    const auto &numPieces = in.numPieces;
    const auto &biquadType = in.biquadType;
    // The crossing kernel runs only when both domains are nonempty.

    // Wrap a value into the recursion type of this instantiation.
    auto ac = [&](const Expr &e) { return cast<AccT>(e); };
    auto K = [&](double v) { return cast<AccT>(D(v)); };
    // Keep the rerun recurrence in the same order for standalone and
    // multi-target SSE2 builds. Leave FMA and GPU scheduling unrestricted.
    const bool strictRecurrence = !target.has_feature(Target::FMA) && !target.has_gpu_feature();
    auto strictFp = [&](const Expr &e) { return strictRecurrence ? strict_float(e) : e; };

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
    graph.numCross = numCross;
    graph.numPieces = numPieces;

    // ---- per-chunk cutoff: sum of logs of the per-sample cutoff (double) ---
    graph.meanLog = Func("meanLog");

    auto sampleIndex = [&](Expr offset) {
        // Starts and lengths partition [0, N). Only the last chunk can be short.
        return unsafe_promise_clamped(startE + select(offset < lenE, offset, 0), 0, N - 1);
    };
    // For each complete tile, accumulate mantissa products and exact binary
    // exponent sums in parallel. All 64 mantissas are in [1, 2), so the
    // combined product is below 2^64 for every valid input. Uniform tiles
    // repeat one log in sample order to preserve scalar rounding at low cutoff.
    auto accumulateLog = [&](Func f, Func partial, Func tileLog, Var block, Expr start, Expr length) {
        const Var ls = graph.ls, tile("tile");
        const int lanes = target.natural_vector_size(Float(64));
        const Expr base = start + tile * logTile;
        const Expr center = cast<double>(cutOff(unsafe_promise_clamped(base, 0, N - 1)));
        const Expr mask = Expr(uint64_t{0x000fffffffffffff});
        const Expr one = Expr(uint64_t{0x3ff0000000000000});
        Expr product = D(1.0), exponent = Expr(uint64_t{0}), same = cast<bool>(true);
        for (int i = 0; i < logTile; i += lanes) {
            const Expr n = unsafe_promise_clamped(base + i + ls, 0, N - 1);
            const Expr x = cast<double>(cutOff(n));
            const Expr raw = reinterpret<uint64_t>(select(x < D(1e-30), D(1e-30), x));
            product *= reinterpret<double>((raw & mask) | one);
            exponent += raw >> 52;
            same = same && x == center;
        }
        partial(ls, tile, block) = Tuple(product, exponent, same);
        f(block) = D(0.0);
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
            cast<double>(cutOff(unsafe_promise_clamped(start + tile * logTile, 0, N - 1)));
        tileLog(tile, block) = fastLnPositiveF64(select(tSame, tAnchor, tProduct), select(tSame, 0, tE));
        RDom r(0, logTile, 0, chunkSize / logTile);
        r.where(r.y < length / logTile);
        same = partial(0, r.y, block)[2];
        for (int i = 1; i < lanes; ++i) {
            same = same && partial(i, r.y, block)[2];
        }
        r.where(r.x < select(same, logTile, 1));
        f(block) = strict_float(f(block) + tileLog(r.y, block));
        // Only full tiles reach the vector loads. Visit the remaining
        // samples individually, including one-sample chunks and pieces.
        RDom tail(0, logTile - 1);
        tail.where(tail < length % logTile);
        const Expr i = unsafe_promise_clamped(start + (length / logTile) * logTile + tail, 0, N - 1);
        f(block) = strict_float(f(block) + fastLnPositiveF64(cast<double>(cutOff(i))));
    };
    accumulateLog(graph.meanLog, graph.logLanes, graph.tileLog, c, startE, lenE);

    // ---- RBJ coefficient design (double, one trig pass per block) ---------
    // Clamp the geometric mean before coefficient design.
    auto designCoeffs = [&](const Expr &logSum, const Expr &count) {
        const Expr fc = clamp(exp(logSum / cast<double>(count)), sf * D(1e-9),
                              sf * D(0.5) * D(1.0 - 1e-6));
        const Expr w0 = D(2.0 * 3.14159265358979323846) * fc / sf;
        const Expr cw = cos(w0);
        const Expr sw = sin(w0);
        const Expr alpha = sw / (D(2.0) * Q);
        const Expr a0 = D(1.0) + alpha;
        const Expr lowpass = biquadType == static_cast<int32_t>(LowPass);
        const Expr cb0 = select(lowpass, (D(1.0) - cw) / D(2.0) / a0,
                                (D(1.0) + cw) / D(2.0) / a0);
        const Expr cb1 = select(lowpass, (D(1.0) - cw) / a0, -(D(1.0) + cw) / a0);
        const Expr ca1 = (-D(2.0) * cw) / a0;
        const Expr ca2 = (D(1.0) - alpha) / a0;
        return Tuple(cb0, cb1, cb0, ca1, ca2);
    };
    graph.coef = Func("coef");  // (b0, b1, b2, a1, a2)
    graph.coef(c) = designCoeffs(graph.meanLog(c), lenE);

    // Double-precision accessors: used by the host-side chunk map (M).
    auto b0 = [&](const Expr &chunk) { return graph.coef(chunk)[0]; };
    auto b1 = [&](const Expr &chunk) { return graph.coef(chunk)[1]; };
    auto b2 = [&](const Expr &chunk) { return graph.coef(chunk)[2]; };
    auto a1 = [&](const Expr &chunk) { return graph.coef(chunk)[3]; };
    auto a2 = [&](const Expr &chunk) { return graph.coef(chunk)[4]; };

    // Device-facing copy of the coefficients: rounded to AccT on the host
    // (CPU: identity, GPU: double design -> float values for the device).
    graph.coefF = Func("coefF");
    graph.coefF(c) = Tuple(ac(b0(c)), ac(b1(c)), ac(b2(c)), ac(a1(c)), ac(a2(c)));
    auto cb0 = [&](const Expr &chunk) { return graph.coefF(chunk)[0]; };
    auto cb1 = [&](const Expr &chunk) { return graph.coefF(chunk)[1]; };
    auto cb2 = [&](const Expr &chunk) { return graph.coefF(chunk)[2]; };
    auto ca1 = [&](const Expr &chunk) { return graph.coefF(chunk)[3]; };
    auto ca2 = [&](const Expr &chunk) { return graph.coefF(chunk)[4]; };

    // ---- per-piece coefficients (varlen only, double + AccT copy) ---------
    graph.meanLogPiece = Func("meanLogPiece");
    graph.pieceCoef = Func("pieceCoef");
    graph.pieceCoefF = Func("pieceCoefF");
    if constexpr (Varlen) {
        accumulateLog(graph.meanLogPiece, graph.pieceLogLanes, graph.pieceTileLog, p, pieceStart(p),
                      pieceLen(p));
        graph.pieceCoef(p) = designCoeffs(graph.meanLogPiece(p), pieceLen(p));
        graph.pieceCoefF(p) = Tuple(ac(graph.pieceCoef(p)[0]), ac(graph.pieceCoef(p)[1]),
                                    ac(graph.pieceCoef(p)[2]), ac(graph.pieceCoef(p)[3]),
                                    ac(graph.pieceCoef(p)[4]));
    }
    auto pb0 = [&](const Expr &piece) { return graph.pieceCoefF(piece)[0]; };
    auto pb1 = [&](const Expr &piece) { return graph.pieceCoefF(piece)[1]; };
    auto pb2 = [&](const Expr &piece) { return graph.pieceCoefF(piece)[2]; };
    auto pa1 = [&](const Expr &piece) { return graph.pieceCoefF(piece)[3]; };
    auto pa2 = [&](const Expr &piece) { return graph.pieceCoefF(piece)[4]; };

    // ---- stage 1a: zero-state terminal state q per chunk (AccT) -----------
    // Only the last chunk can be short and its terminal state is unused.
    // Reading its first sample for the padding keeps all accesses in range.
    graph.chunkQ = Func("chunkQ");
    graph.chunkQ(c) = Tuple(K(0.0), K(0.0));
    RDom rm(1, chunkSize);
    Expr xm = ac(x(sampleIndex(rm - 1)));
    Expr ym = cb0(c) * xm + graph.chunkQ(c)[0];
    graph.chunkQ(c) = Tuple(cb1(c) * xm - ca1(c) * ym + graph.chunkQ(c)[1],
                            cb2(c) * xm - ca2(c) * ym);

    // ---- stage 1b: M = A^len via Chebyshev-basis fast exponentiation ------
    // For the companion matrix A, A^n = mc_n A + md_n I.  In that basis
    // composition (matrix product) and squaring are
    //
    //   (c1 A + d1 I)(c2 A + d2 I)
    //       = (c1 d2 + d1 c2 - a1 c1 c2) A + (d1 d2 - a2 c1 c2) I
    //   (c A + d I)^2 = c (2 d - a1 c) A + (d^2 - a2 c^2) I
    //
    // so repeated squaring over the bits of len costs a handful of flops per
    // chunk instead of 4 extra per-sample recursions.  This stays double (it
    // runs on the host in the GPU schedule).
    graph.chunkM = Func("chunkM");
    graph.chunkM(c) = Tuple(D(0.0), D(1.0), D(1.0), D(0.0));  // (mc, md, pc, pd)
    RDom rb(0, 31);
    Expr take = (((cast<int32_t>(lenE) >> rb) & 1) != 0);
    Expr mc_old = graph.chunkM(c)[0];
    Expr md_old = graph.chunkM(c)[1];
    Expr pc_old = graph.chunkM(c)[2];
    Expr pd_old = graph.chunkM(c)[3];
    Expr prod = pc_old * mc_old;
    graph.chunkM(c) = Tuple(
        select(take, pc_old * md_old + pd_old * mc_old - a1(c) * prod, mc_old),
        select(take, pd_old * md_old - a2(c) * prod, md_old),
        pc_old * (D(2.0) * pd_old - a1(c) * pc_old),
        pd_old * pd_old - a2(c) * pc_old * pc_old);

    // ---- crossing chunks: q from the last piece, starting from zero ------
    graph.crossQ = Func("crossQ");
    if constexpr (Varlen) {
        graph.crossQ(k) = Tuple(K(0.0), K(0.0));
        const Expr lp = clamp(crossLastPiece(k), 0, numPieces - 1);
        const Expr lpStart = clamp(pieceStart(lp), 0, N - 1);
        const Expr lpLen = clamp(pieceLen(lp), 0, chunkSize);
        RDom rq(1, chunkSize);
        rq.where(rq <= lpLen);
        const Expr xq = ac(x(unsafe_promise_clamped(lpStart + (rq - 1), 0, N - 1)));
        const Expr yq = pb0(lp) * xq + graph.crossQ(k)[0];
        graph.crossQ(k) = Tuple(
            pb1(lp) * xq - pa1(lp) * yq + graph.crossQ(k)[1],
            pb2(lp) * xq - pa2(lp) * yq);
    }

    // ---- stage 2: exact affine scan over chunk boundary states (double) ---
    graph.chunkState = Func("chunkState");
    graph.chunkState(c) = Tuple(D(0.0), D(0.0));
    RDom rs(1, numChunks - 1);
    Expr prev = clamp(rs - 1, 0, numChunks - 1);
    Expr mc = graph.chunkM(prev)[0];
    Expr md = graph.chunkM(prev)[1];
    if constexpr (Varlen) {
        // A crossing chunk discards the incoming state at its internal
        // boundary, so its map is M = 0 and q comes from crossQ.  A chunk that
        // starts exactly on a sequence boundary is reset before being used.
        const Expr cross = crossIndex(prev) >= 0;
        const Expr ci = clamp(crossIndex(prev), 0, numCross - 1);
        const Expr q0 = cast<double>(select(cross, graph.crossQ(ci)[0], graph.chunkQ(prev)[0]));
        const Expr q1 = cast<double>(select(cross, graph.crossQ(ci)[1], graph.chunkQ(prev)[1]));
        const Expr mscale = select(cross, D(0.0), D(1.0));
        const Expr m00 = mscale * (md - a1(prev) * mc);
        const Expr m01 = mscale * mc;
        const Expr m10 = mscale * (-a2(prev) * mc);
        const Expr m11 = mscale * md;
        graph.chunkState(rs) = Tuple(
            select(chunkReset(rs) != 0, D(0.0),
                   m00 * graph.chunkState(prev)[0] + m01 * graph.chunkState(prev)[1] + q0),
            select(chunkReset(rs) != 0, D(0.0),
                   m10 * graph.chunkState(prev)[0] + m11 * graph.chunkState(prev)[1] + q1));
    } else {
        const Expr m00 = md - a1(prev) * mc;
        const Expr m01 = mc;
        const Expr m10 = -a2(prev) * mc;
        const Expr m11 = md;
        // A chunk that starts on a sequence boundary is reset before use. This
        // matches the varlen scan for the numCross == 0 case, so the varlen
        // entry points can reuse the direct/gather kernels there. Single-sequence
        // calls pass an all-zero reset buffer and keep the original behavior.
        graph.chunkState(rs) = Tuple(
            select(chunkReset(rs) != 0, D(0.0),
                   m00 * graph.chunkState(prev)[0] + m01 * graph.chunkState(prev)[1] +
                       cast<double>(graph.chunkQ(prev)[0])),
            select(chunkReset(rs) != 0, D(0.0),
                   m10 * graph.chunkState(prev)[0] + m11 * graph.chunkState(prev)[1] +
                       cast<double>(graph.chunkQ(prev)[1])));
    }

    // Device-facing copy of the scan state (AccT).  CPU: identity; GPU: the
    // double scan state is rounded to float once, before the device stages.
    graph.chunkStateF = Func("chunkStateF");
    graph.chunkStateF(c) = Tuple(ac(graph.chunkState(c)[0]), ac(graph.chunkState(c)[1]));

    // ---- stage 3: rerun each chunk from its boundary state ----------------
    // Reuse the final two destinations as d1 and d2. A multi-scatter reads
    // both old states before writing either new state. The final update
    // replaces these two slots with their actual outputs. For length one
    // the slots coincide and both final stores write the same sample.
    auto rerun = [&](Func y, Var block, Expr chunk, bool crossing) {
        const Expr first = unsafe_promise_clamped(max(chunkSize - 2, 0), 0, chunkSize - 1);
        const Expr last = chunkSize - 1;
        const Expr s0 = graph.chunkStateF(chunk)[0];
        const Expr s1 = graph.chunkStateF(chunk)[1];
        y(j, block) = undef<AccT>();
        y(scatter(first, last), block) = gather(s0, select(chunkSize == 1, s0, s1));

        auto step = [&](Expr pos, Expr d1, Expr d2) {
            const Expr sample = chunkStart(chunk) + pos;
            const Expr xx = ac(x(unsafe_promise_clamped(
                select(sample < N, sample, N - 1), 0, N - 1)));
            Expr b = cb0(chunk), bOne = cb1(chunk), aOne = ca1(chunk), aTwo = ca2(chunk);
            if (crossing) {
                const Expr id = unsafe_promise_clamped(crossPiece(pos, block), 0, numPieces - 1);
                const Expr reset = (pos != 0) && (sample == pieceStart(id));
                d1 = select(reset, K(0.0), d1);
                d2 = select(reset, K(0.0), d2);
                b = pb0(id); bOne = pb1(id); aOne = pa1(id); aTwo = pa2(id);
            }
            const Expr value = strictFp(b * xx + d1);
            return Tuple(value, strictFp(bOne * xx - aOne * value + d2),
                         strictFp(b * xx - aTwo * value));
        };
        // Keep several consecutive state transitions in registers. This
        // amortizes the strided stores of the two state slots across samples.
        auto runGroup = [&](Expr start, Expr count, int width) {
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
        if (crossing) {
            runGroup(0, first, 1);
        } else {
            runGroup(0, first / 4, 4);
            runGroup((first / 4) * 4, first % 4, 1);
        }
        const auto a = step(first, y(first, block), y(last, block));
        const auto b = step(last, a[1], a[2]);
        y(scatter(first, last), block) = gather(a[0], select(chunkSize == 1, a[0], b[0]));
    };
    graph.yc = Func("yc");
    rerun(graph.yc, c, c, false);
    if constexpr (Varlen) {
        graph.crossOut = Func("crossOut");
        rerun(graph.crossOut, k, unsafe_promise_clamped(crossChunk(k), 0, numChunks - 1), true);
    }

    // Keep the recurrence in AccT through the last sample. In-place calls
    // delay writeback until the input and any overlapping cutoff are consumed.
    if constexpr (Gather) {
        const Expr idx = unsafe_promise_clamped(
            chunkQuotient(n, in.chunkMagic, in.chunkShift, target), 0, numChunks - 1);
        const Expr offset = unsafe_promise_clamped(n - idx * chunkSize, 0, chunkSize - 1);
        Expr value = graph.yc(offset, idx);
        if constexpr (Varlen) {
            const Expr cross = crossIndex(idx);
            const Expr row = unsafe_promise_clamped(select(cross == -1, 0, cross), 0, numCross - 1);
            value = select(cross >= 0, graph.crossOut(offset, row), value);
        }
        graph.out = Func("out");
        graph.out(n) = cast<T>(value);
    } else if constexpr (std::is_same_v<T, AccT>) {
        graph.out = graph.yc;
    } else {
        graph.out = Func("out");
        graph.out(j, c) = cast<T>(graph.yc(j, c));
    }
    graph.args = in.args;
    return graph;
}

// Coefficients and the affine scan always run on the host. The log sums
// vectorize contiguous samples. The recurrence vectorizes independent chunks.
template<bool Varlen>
void scheduleHost(PipelineGraph &g, const Target &target) {
    const int lanes = target.natural_vector_size(Float(64));
    constexpr auto guard = TailStrategy::GuardWithIf;
    auto logs = [&](Func f, Func partial, Func tileLog, Var block, Expr count) {
        partial.compute_at(f, f.rvars()[1]).store_in(MemoryType::Stack)
            .bound(g.ls, 0, lanes).vectorize(g.ls);
        tileLog.compute_at(f, f.rvars()[1]).store_in(MemoryType::Stack);
        f.compute_root().bound(block, 0, count).parallel(block, 64, guard);
        f.update(0).parallel(block, 64, guard);
        f.update(1).parallel(block, 64, guard);
    };
    logs(g.meanLog, g.logLanes, g.tileLog, g.c, g.numChunks);
    g.chunkM.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    g.chunkM.update().vectorize(g.c, lanes, guard).parallel(g.c, 64 / lanes, guard);
    g.coef.compute_root().bound(g.c, 0, g.numChunks).parallel(g.c, 64, guard);
    g.chunkState.compute_root().bound(g.c, 0, g.numChunks);
    if constexpr (Varlen) {
        logs(g.meanLogPiece, g.pieceLogLanes, g.pieceTileLog, g.p, g.numPieces);
        g.pieceCoef.compute_root().bound(g.p, 0, g.numPieces).parallel(g.p, 64, guard);
    }
}

template<typename T, typename AccT, bool Varlen, bool Gather>
void scheduleCpu(PipelineGraph &g, const Target &target) {
    scheduleHost<Varlen>(g, target);
    constexpr auto guard = TailStrategy::GuardWithIf;
    const int lanes = target.natural_vector_size(Float(64));
    const int outLanes = target.natural_vector_size(halide_type_of<T>());
    g.chunkQ.compute_root().bound(g.c, 0, g.numChunks)
        .parallel(g.c, 64, guard);
    // The outer loop counts vectors. Keep 64 chunks per task, including
    // the 256-chunk case where four threads can work independently.
    g.chunkQ.update().vectorize(g.c, lanes, guard).parallel(g.c, 64 / lanes, guard);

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
        g.crossQ.compute_root().bound(g.k, 0, g.numCross).parallel(g.k, 64, guard);
        g.crossQ.update().parallel(g.k, 64, guard);
        rerun(g.crossOut, g.k, g.numCross, false);
    }
    if constexpr (Gather) {
        Var no("no"), ni("ni");
        g.out.compute_root().bound(g.n, 0, g.numSamples)
            .split(g.n, no, ni, 4096, guard).vectorize(ni, outLanes, guard).parallel(no);
    } else if constexpr (!std::is_same_v<T, AccT>) {
        g.out.compute_root().bound(g.c, 0, g.numChunks).bound(g.j, 0, g.chunkSizeE)
            .parallel(g.c, 64, guard);
        g.out.specialize(g.chunkSizeE >= outLanes)
            .vectorize(g.j, outLanes, TailStrategy::ShiftInwards).always_partition(g.j);
    }
}

template<typename T, typename AccT, bool Varlen, bool Gather>
void scheduleGpu(PipelineGraph &g, const Target &target) {
    scheduleHost<Varlen>(g, target);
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
        g.pieceCoefF.compute_root().bound(g.p, 0, g.numPieces).parallel(g.p, 16, guard);
        device(g.crossQ, g.k, g.numCross);
        g.crossOut.bound(g.j, 0, g.chunkSizeE);
        device(g.crossOut, g.k, g.numCross);
    }
    g.yc.bound(g.j, 0, g.chunkSizeE);
    device(g.yc, g.c, g.numChunks);
    if constexpr (Gather) device(g.out, g.n, g.numSamples);
}

// ---------------------------------------------------------------------------
// Convenience wrappers.
// ---------------------------------------------------------------------------

// CPU-scheduled graph, double recursion state (the portable library path).
template<typename T, bool Varlen, bool Gather = true>
PipelineGraph buildPipelineGraph(const Target &target = get_host_target()) {
    PipelineGraph graph = buildAlgorithm<T, double, Varlen, Gather>(target);
    scheduleCpu<T, double, Varlen, Gather>(graph, target);
    return graph;
}

// Build + schedule for an explicit target.  A GPU target uses the GPU schedule
// only for a float recursion (AccT = float, the supported GPU policy); all
// other combinations use the CPU schedule with double recursion.
template<typename T, typename AccT, bool Varlen, bool Gather>
Callable compilePipeline(const Target &target) {
    PipelineGraph graph = buildAlgorithm<T, AccT, Varlen, Gather>(target);
    constexpr bool kRecursionIsFloat = std::is_same_v<AccT, float>;
    if (kRecursionIsFloat && target.has_gpu_feature()) {
        scheduleGpu<T, AccT, Varlen, Gather>(graph, target);
    } else {
        scheduleCpu<T, AccT, Varlen, Gather>(graph, target);
    }
    return graph.out.compile_to_callable(graph.args, target);
}

}  // namespace detail
}  // namespace vdsp
