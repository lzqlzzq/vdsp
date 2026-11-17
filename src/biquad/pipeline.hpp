#pragma once

// Internal pipeline graph for vdsp::biquad (not part of the public API).
//
// The same graph is used by the AOT Generator, the JIT adapter, by the
// stage-timing benchmark and by the Metal benchmark, so the algorithm can
// never drift between them.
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

struct PipelineGraph {
    // ---- algorithm Funcs -------------------------------------------------
    Func meanLog;     // per-chunk logmeanexp of the cutoff (double, host)
    Func coef;        // per-chunk RBJ coefficients (double, host), (b0,b1,b2,a1,a2)
    Func coefF;       // coef rounded to AccT (device-facing)
    Func chunkQ;      // per-chunk zero-state terminal state q (AccT)
    Func chunkM;      // per-chunk M = A^len in the Chebyshev basis (double, host)
    Func chunkState;  // chunk boundary states from the affine scan (double, host)
    Func chunkStateF; // chunkState rounded to AccT (device-facing)
    Func g;           // per-chunk filter state before each sample (AccT)
    Func yc;          // chunk-major output (T)
    Func out;         // final sample-order output (Gather mode only)
    // varlen crossing pieces:
    Func meanLogPiece;  // per-piece logmeanexp (double, host)
    Func pieceCoef;     // per-piece coefficients (double, host)
    Func pieceCoefF;    // pieceCoef rounded to AccT (device-facing)
    Func crossQ;        // terminal state of the last piece of a crossing chunk (AccT)
    Func pieceState;    // filter state before each piece sample (AccT)
    Func pieceOut;      // per-piece output (T)

    // pure variables (stored so the schedule functions can use the same ones)
    Var n, c, j, p, k;
    // domain sizes (Exprs over Params / buffer extents)
    Expr numSamples;
    Expr chunkSizeE;
    Expr numChunks;
    Expr numCrossE;
    Expr numPiecesE;
    Expr numCrossSafe;
    Expr numPiecesSafe;
    std::vector<Argument> args;
};

// ---------------------------------------------------------------------------
// Algorithm: buffer parameters, coefficient design and all Func definitions.
// ---------------------------------------------------------------------------
struct PipelineInputs {
    ImageParam x, cutOff, chunkStart, chunkLen, chunkReset, crossIndex, pieceStart, pieceLen, pieceZero, pieceChunk, crossLastPiece, samplePiece, samplePieceOff;
    Expr sf, Q, chunkSize, numChunks, numCross, numPieces, biquadType;
    std::vector<Argument> args;
};

template<typename T, bool Varlen>
PipelineInputs makeJitInputs() {
    Param<double> sf("sf");
    Param<double> Q("Q");
    Param<int32_t> chunkSize("chunkSize");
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
    [[maybe_unused]] ImageParam chunkReset(UInt(8), 1, "chunkReset");
    [[maybe_unused]] ImageParam crossIndex(Int(32), 1, "crossIndex");
    [[maybe_unused]] ImageParam pieceStart(Int(32), 1, "pieceStart");
    [[maybe_unused]] ImageParam pieceLen(Int(32), 1, "pieceLen");
    [[maybe_unused]] ImageParam pieceZero(Int(32), 1, "pieceZero");
    [[maybe_unused]] ImageParam pieceChunk(Int(32), 1, "pieceChunk");
    [[maybe_unused]] ImageParam crossLastPiece(Int(32), 1, "crossLastPiece");
    [[maybe_unused]] ImageParam samplePiece(Int(32), 1, "samplePiece");
    [[maybe_unused]] ImageParam samplePieceOff(Int(32), 1, "samplePieceOff");
    [[maybe_unused]] Param<int32_t> numCross("numCross");
    [[maybe_unused]] Param<int32_t> numPieces("numPieces");
    PipelineInputs in;
    in.x = x;
    in.cutOff = cutOff;
    in.chunkStart = chunkStart;
    in.chunkLen = chunkLen;
    in.chunkReset = chunkReset;
    in.crossIndex = crossIndex;
    in.pieceStart = pieceStart;
    in.pieceLen = pieceLen;
    in.pieceZero = pieceZero;
    in.pieceChunk = pieceChunk;
    in.crossLastPiece = crossLastPiece;
    in.samplePiece = samplePiece;
    in.samplePieceOff = samplePieceOff;
    in.sf = sf;
    in.Q = Q;
    in.chunkSize = chunkSize;
    in.numChunks = numChunks;
    in.numCross = numCross;
    in.numPieces = numPieces;
    in.biquadType = biquadType;
    in.args = {x, cutOff, chunkStart, chunkLen};
    if constexpr (Varlen) {
        in.args.push_back(chunkReset);
        in.args.push_back(crossIndex);
        in.args.push_back(pieceStart);
        in.args.push_back(pieceLen);
        in.args.push_back(pieceZero);
        in.args.push_back(pieceChunk);
        in.args.push_back(crossLastPiece);
        in.args.push_back(samplePiece);
        in.args.push_back(samplePieceOff);
    }
    in.args.push_back(sf);
    in.args.push_back(Q);
    in.args.push_back(chunkSize);
    in.args.push_back(numChunks);
    if constexpr (Varlen) {
        in.args.push_back(numCross);
        in.args.push_back(numPieces);
    }
    in.args.push_back(biquadType);

    return in;
}

template<typename T, typename AccT, bool Varlen, bool Gather = true>
PipelineGraph buildAlgorithm(const PipelineInputs &in = makeJitInputs<T, Varlen>()) {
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
    const auto &pieceZero = in.pieceZero;
    const auto &pieceChunk = in.pieceChunk;
    const auto &crossLastPiece = in.crossLastPiece;
    const auto &samplePiece = in.samplePiece;
    const auto &samplePieceOff = in.samplePieceOff;
    const auto &sf = in.sf;
    const auto &Q = in.Q;
    const auto &chunkSize = in.chunkSize;
    const auto &numChunks = in.numChunks;
    const auto &numCross = in.numCross;
    const auto &numPieces = in.numPieces;
    const auto &biquadType = in.biquadType;
    // Safe extents for the (possibly empty) crossing/piece domains.
    Expr numCrossS = max(numCross, 1);
    Expr numPiecesS = max(numPieces, 1);

    // Wrap a value into the recursion type of this instantiation.
    auto ac = [&](const Expr &e) { return cast<AccT>(e); };
    auto K = [&](double v) { return cast<AccT>(D(v)); };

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
    graph.numCrossE = numCross;
    graph.numPiecesE = numPieces;
    graph.numCrossSafe = numCrossS;
    graph.numPiecesSafe = numPiecesS;

    // ---- per-chunk cutoff: logmeanexp of the per-sample cutoff (double) ---
    graph.meanLog = Func("meanLog");
    graph.meanLog(c) = D(0.0);
    RDom rc(0, chunkSize);
    Expr cutSample = cast<double>(cutOff(clamp(startE + rc, 0, N - 1)));
    graph.meanLog(c) += select(rc < lenE, log(max(cutSample, D(1e-30))), D(0.0));

    // ---- RBJ coefficient design (double, one trig pass per block) ---------
    // Clamp to a safe range: the logmeanexp is positive, but it may land on or
    // above Nyquist if the caller's automation does; tests keep well inside.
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
        graph.meanLogPiece(p) = D(0.0);
        RDom rp(0, chunkSize);
        const Expr pStart = clamp(pieceStart(p), 0, N - 1);
        const Expr pLen = clamp(pieceLen(p), 0, chunkSize);
        const Expr cs = cast<double>(cutOff(clamp(pStart + rp, 0, N - 1)));
        graph.meanLogPiece(p) += select(rp < pLen, log(max(cs, D(1e-30))), D(0.0));
        graph.pieceCoef(p) = designCoeffs(graph.meanLogPiece(p), pLen);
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
    // Every chunk is run at its full chunkSize length, with no per-sample "is
    // this sample still inside the chunk" mask.  That is exact for full chunks,
    // and for a short chunk (the last chunk of the signal) the terminal state is
    // never consumed: the next chunk starts a new sequence, and out-of-sequence
    // samples only affect outputs at j >= len, which the gather never reads
    // (causality).  The only remaining length-dependent consumer is the cutoff
    // average above.
    graph.chunkQ = Func("chunkQ");
    graph.chunkQ(c) = Tuple(K(0.0), K(0.0));
    RDom rm(1, chunkSize);
    Expr xm = ac(x(clamp(startE + rm - 1, 0, N - 1)));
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
        const Expr lp = clamp(crossLastPiece(k), 0, numPiecesS - 1);
        const Expr lpStart = clamp(pieceStart(lp), 0, N - 1);
        const Expr lpLen = clamp(pieceLen(lp), 0, chunkSize);
        RDom rq(1, chunkSize);
        const Expr xq = ac(x(clamp(lpStart + rq - 1, 0, N - 1)));
        const Expr yq = pb0(lp) * xq + graph.crossQ(k)[0];
        graph.crossQ(k) = Tuple(
            select(rq <= lpLen, pb1(lp) * xq - pa1(lp) * yq + graph.crossQ(k)[1],
                   graph.crossQ(k)[0]),
            select(rq <= lpLen, pb2(lp) * xq - pa2(lp) * yq, graph.crossQ(k)[1]));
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
        const Expr ci = clamp(crossIndex(prev), 0, numCrossS - 1);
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
        graph.chunkState(rs) = Tuple(
            m00 * graph.chunkState(prev)[0] + m01 * graph.chunkState(prev)[1] +
                cast<double>(graph.chunkQ(prev)[0]),
            m10 * graph.chunkState(prev)[0] + m11 * graph.chunkState(prev)[1] +
                cast<double>(graph.chunkQ(prev)[1]));
    }

    // Device-facing copy of the scan state (AccT).  CPU: identity; GPU: the
    // double scan state is rounded to float once, before the device stages.
    graph.chunkStateF = Func("chunkStateF");
    graph.chunkStateF(c) = Tuple(ac(graph.chunkState(c)[0]), ac(graph.chunkState(c)[1]));

    // ---- stage 3: rerun each chunk from its exact boundary state (AccT) ---
    // g(c, j) is the filter state *before* sample j of chunk c.
    graph.g = Func("g");
    graph.g(c, j) = Tuple(graph.chunkStateF(c)[0], graph.chunkStateF(c)[1]);
    RDom rg(1, chunkSize - 1);
    Expr xg = ac(x(clamp(startE + rg - 1, 0, N - 1)));
    Expr yg = cb0(c) * xg + graph.g(c, rg - 1)[0];
    graph.g(c, rg) = Tuple(cb1(c) * xg - ca1(c) * yg + graph.g(c, rg - 1)[1],
                           cb2(c) * xg - ca2(c) * yg);

    // yc is the per-sample output.  In Gather mode it is the internal
    // chunk-major buffer used by the in-place path and the varlen merge.  In
    // direct mode it is the pipeline output itself and is declared as yc(j, c)
    // so that its default storage layout is exactly the sample order
    // (index = j + c*chunkSize = n): the allocating path can hand it a padded
    // caller buffer and return it cropped to N, with no gather pass.
    auto ycValue = [&](const Expr &cc, const Expr &jj) {
        const Expr st = chunkStart(cc);
        const Expr xv = ac(x(clamp(st + jj, 0, N - 1)));
        return cast<T>(cb0(cc) * xv + graph.g(cc, jj)[0]);
    };
    graph.yc = Func("yc");
    if constexpr (Gather) {
        graph.yc(c, j) = ycValue(c, j);
    } else {
        graph.yc(j, c) = ycValue(c, j);
    }

    // ---- crossing pieces: filter states and outputs (varlen only) ---------
    // pieceState(p, j) is the state before sample j of piece p.  Piece 0
    // inherits the state entering its chunk; every following piece starts from
    // zero (its first sample is a sequence start).
    graph.pieceState = Func("pieceState");
    graph.pieceOut = Func("pieceOut");
    if constexpr (Varlen) {
        const Expr pc = clamp(pieceChunk(p), 0, numChunks - 1);
        const Expr zero = pieceZero(p) != 0;
        graph.pieceState(p, j) = Tuple(
            select(zero, K(0.0), graph.chunkStateF(pc)[0]),
            select(zero, K(0.0), graph.chunkStateF(pc)[1]));
        RDom rj(1, chunkSize);
        const Expr ps0 = clamp(pieceStart(p), 0, N - 1);
        const Expr xp = ac(x(clamp(ps0 + rj - 1, 0, N - 1)));
        const Expr yp = pb0(p) * xp + graph.pieceState(p, rj - 1)[0];
        graph.pieceState(p, rj) = Tuple(
            pb1(p) * xp - pa1(p) * yp + graph.pieceState(p, rj - 1)[1],
            pb2(p) * xp - pa2(p) * yp);
        graph.pieceOut(p, j) = cast<T>(pb0(p) * ac(x(clamp(ps0 + j, 0, N - 1))) +
                                       graph.pieceState(p, j)[0]);
    }

    // ---- gather the chunk-major output back to sample order ---------------
    // The chunk grid is global, so this mapping is the same for fixed and
    // varlen modes (sample index n = chunk * chunkSize + lane).
    if constexpr (Gather) {
        const Expr chunkIdx = clamp(n / chunkSize, 0, numChunks - 1);
        const Expr sampleInChunk = clamp(n - chunkIdx * chunkSize, 0, chunkSize - 1);
        graph.out = Func("out");
        if constexpr (Varlen) {
            // Non-crossing samples come from the bulk chunk output; crossing
            // samples are taken from their piece's dedicated kernel.
            const Expr pid = samplePiece(n);
            const Expr pOff = samplePieceOff(n);
            const Expr pieceVal = graph.pieceOut(clamp(pid, 0, numPiecesS - 1),
                                                 clamp(pOff, 0, chunkSize - 1));
            graph.out(n) = select(pid >= 0, pieceVal, graph.yc(chunkIdx, sampleInChunk));
        } else {
            graph.out(n) = graph.yc(chunkIdx, sampleInChunk);
        }
    }

    graph.args = in.args;

    return graph;
}

// ---------------------------------------------------------------------------
// CPU schedule.  Cheap reductions and the serial scan run on the host, the
// per-chunk filters use the task pool.
// ---------------------------------------------------------------------------
template<typename T, typename AccT, bool Varlen, bool Gather>
void scheduleCpu(PipelineGraph &graph) {
    Expr taskSize = max(1, graph.numChunks / 256);
    auto chunkParallel = [&](Func f) {
        f.compute_root()
            .bound(graph.c, 0, graph.numChunks)
            .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    };
    auto chunkUpdate = [&](Func f) {
        f.update(0).parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    };

    chunkParallel(graph.meanLog);
    chunkUpdate(graph.meanLog);
    chunkParallel(graph.coef);
    chunkParallel(graph.coefF);
    chunkParallel(graph.chunkQ);
    chunkUpdate(graph.chunkQ);
    chunkParallel(graph.chunkM);
    chunkUpdate(graph.chunkM);
    graph.chunkState.compute_root().bound(graph.c, 0, graph.numChunks);
    graph.chunkStateF.compute_root().bound(graph.c, 0, graph.numChunks);

    if constexpr (Varlen) {
        Expr pieceTask = max(1, graph.numPiecesSafe / 256);
        graph.meanLogPiece.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.meanLogPiece.update(0).parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.pieceCoef.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.pieceCoefF.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        Expr crossTask = max(1, graph.numCrossSafe / 64);
        graph.crossQ.compute_root()
            .bound(graph.k, 0, graph.numCrossSafe)
            .parallel(graph.k, crossTask, TailStrategy::GuardWithIf);
        graph.crossQ.update(0).parallel(graph.k, crossTask, TailStrategy::GuardWithIf);
        graph.pieceOut.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .bound(graph.j, 0, graph.chunkSizeE)
            .reorder(graph.j, graph.p)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.pieceState.compute_at(graph.pieceOut, graph.p);
    }

    if constexpr (Gather) {
        // c outer (parallel), j inner; g is computed once per chunk.
        graph.yc.compute_root()
            .bound(graph.c, 0, graph.numChunks)
            .bound(graph.j, 0, graph.chunkSizeE)
            .reorder(graph.j, graph.c)
            // j contiguous: the chunk-major buffer is then already in sample
            // order, so the gather pass reads and writes sequentially.
            .reorder_storage(graph.j, graph.c)
            .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
        graph.g.compute_at(graph.yc, graph.c);
        Var no("no"), ni("ni");
        Expr gatherTask = min(4096, graph.numSamples);
        graph.out.compute_root()
            .split(graph.n, no, ni, gatherTask, TailStrategy::ShiftInwards)
            .parallel(no);
    } else {
        // Same traversal, but yc is declared (j, c): its default storage layout
        // is already the sample order.
        graph.yc.compute_root()
            .bound(graph.j, 0, graph.chunkSizeE)
            .bound(graph.c, 0, graph.numChunks)
            .reorder(graph.j, graph.c)
            .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
        graph.g.compute_at(graph.yc, graph.c);
    }
}

// ---------------------------------------------------------------------------
// GPU schedule (Metal / CUDA / OpenCL via Halide's Default_GPU).
//
// The coefficient design and the serial chunk scan stay on the host (double);
// the per-chunk filters run on the device (AccT).  Halide inserts the small
// host<->device copies around the device-facing staging Funcs (coefF,
// chunkStateF), so a single merged pipeline does the whole job.
// ---------------------------------------------------------------------------
template<typename T, typename AccT, bool Varlen, bool Gather>
void scheduleGpu(PipelineGraph &graph) {
    constexpr int kThreads = 64;
    Expr taskSize = max(1, graph.numChunks / 256);

    // ---- host stages (double, cheap or precision-sensitive) --------------
    graph.meanLog.compute_root()
        .bound(graph.c, 0, graph.numChunks)
        .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    graph.meanLog.update(0).parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    graph.coef.compute_root()
        .bound(graph.c, 0, graph.numChunks)
        .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    graph.coefF.compute_root()
        .bound(graph.c, 0, graph.numChunks)
        .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    graph.chunkM.compute_root()
        .bound(graph.c, 0, graph.numChunks)
        .parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    graph.chunkM.update(0).parallel(graph.c, taskSize, TailStrategy::GuardWithIf);
    // The scan is serial along the chunk dimension, so it runs on the host.
    graph.chunkState.compute_root().bound(graph.c, 0, graph.numChunks);
    graph.chunkStateF.compute_root().bound(graph.c, 0, graph.numChunks);

    // ---- device stages ----------------------------------------------------
    {
        Var bc("q_b"), tc("q_t");
        graph.chunkQ.compute_root()
            .bound(graph.c, 0, graph.numChunks)
            .gpu_tile(graph.c, bc, tc, kThreads, TailStrategy::GuardWithIf);
        graph.chunkQ.update(0).gpu_tile(graph.c, bc, tc, kThreads, TailStrategy::GuardWithIf);
    }

    if constexpr (Varlen) {
        Expr pieceTask = max(1, graph.numPiecesSafe / 256);
        graph.meanLogPiece.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.meanLogPiece.update(0).parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.pieceCoef.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        graph.pieceCoefF.compute_root()
            .bound(graph.p, 0, graph.numPiecesSafe)
            .parallel(graph.p, pieceTask, TailStrategy::GuardWithIf);
        {
            Var bc("kq_b"), tc("kq_t");
            graph.crossQ.compute_root()
                .bound(graph.k, 0, graph.numCrossSafe)
                .gpu_tile(graph.k, bc, tc, kThreads, TailStrategy::GuardWithIf);
            graph.crossQ.update(0).gpu_tile(graph.k, bc, tc, kThreads, TailStrategy::GuardWithIf);
        }
        {
            Var bc("po_b"), tc("po_t");
            graph.pieceOut.compute_root()
                .bound(graph.p, 0, graph.numPiecesSafe)
                .bound(graph.j, 0, graph.chunkSizeE)
                .reorder(graph.j, graph.p)  // p outer: pieceState once per piece
                .gpu_tile(graph.p, bc, tc, kThreads, TailStrategy::GuardWithIf);
            graph.pieceState.compute_at(graph.pieceOut, tc);
        }
    }

    if constexpr (Gather) {
        {
            Var bc("y_b"), tc("y_t");
            graph.yc.compute_root()
                .bound(graph.c, 0, graph.numChunks)
                .bound(graph.j, 0, graph.chunkSizeE)
                .reorder(graph.j, graph.c)  // c outer: g is computed once per chunk
                .reorder_storage(graph.j, graph.c)
                .gpu_tile(graph.c, bc, tc, kThreads, TailStrategy::GuardWithIf);
            graph.g.compute_at(graph.yc, tc);
        }
        Var bn("n_b"), tn("n_t");
        graph.out.compute_root()
            .bound(graph.n, 0, graph.numSamples)
            .gpu_tile(graph.n, bn, tn, 256, TailStrategy::GuardWithIf);
    } else {
        Var bc("y_b"), tc("y_t");
        graph.yc.compute_root()
            .bound(graph.j, 0, graph.chunkSizeE)
            .bound(graph.c, 0, graph.numChunks)
            .reorder(graph.j, graph.c)  // c outer: g is computed once per chunk
            .gpu_tile(graph.c, bc, tc, kThreads, TailStrategy::GuardWithIf);
        graph.g.compute_at(graph.yc, tc);
    }
}

// ---------------------------------------------------------------------------
// Convenience wrappers.
// ---------------------------------------------------------------------------

// CPU-scheduled graph, double recursion state (the portable library path).
template<typename T, bool Varlen, bool Gather = true>
PipelineGraph buildPipelineGraph() {
    PipelineGraph graph = buildAlgorithm<T, double, Varlen, Gather>();
    scheduleCpu<T, double, Varlen, Gather>(graph);
    return graph;
}

// Build + schedule for an explicit target.  A GPU target uses the GPU schedule
// only for a float recursion (AccT = float, the supported GPU policy); all
// other combinations use the CPU schedule with double recursion.
template<typename T, typename AccT, bool Varlen, bool Gather>
Callable compilePipeline(const Target &target) {
    PipelineGraph graph = buildAlgorithm<T, AccT, Varlen, Gather>();
    constexpr bool kRecursionIsFloat = std::is_same_v<AccT, float>;
    if (kRecursionIsFloat && target.has_gpu_feature()) {
        scheduleGpu<T, AccT, Varlen, Gather>(graph);
    } else {
        scheduleCpu<T, AccT, Varlen, Gather>(graph);
    }
    if constexpr (Gather) {
        return graph.out.compile_to_callable(graph.args, target);
    } else {
        return graph.yc.compile_to_callable(graph.args, target);
    }
}

}  // namespace detail
}  // namespace vdsp
