#include "vdsp/biquad.hpp"
#include "runtime/runtime.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "pipeline.hpp"
#include <utility>
#else
#include "biquad_kernels.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vdsp {
namespace {
struct Prepared {
    Halide::Runtime::Buffer<int32_t> start, len;
    Halide::Runtime::Buffer<uint8_t> reset;
    Halide::Runtime::Buffer<int32_t> crossIndex, pieceStart, pieceLen, pieceZero,
        pieceChunk, crossLastPiece, samplePiece, samplePieceOff;
    double sf, Q;
    int32_t samples, chunkSize, numChunks, numCross = 0, numPieces = 0;
    BiquadType type;
};
struct ChunkMeta {
    std::vector<int32_t> start;
    std::vector<int32_t> len;
    // varlen only:
    std::vector<uint8_t> chunkReset;      // 1: chunk starts on a sequence start
    std::vector<int32_t> crossIndex;      // per chunk: crossing id or -1
    std::vector<int32_t> pieceStart;      // per piece: global first sample
    std::vector<int32_t> pieceLen;        // per piece: length
    std::vector<int32_t> pieceZero;       // per piece: 1 => start from zero state
    std::vector<int32_t> pieceChunk;      // per piece: owning chunk
    std::vector<int32_t> crossLastPiece;  // per crossing chunk: last piece id
    std::vector<int32_t> samplePiece;     // per sample: piece id or -1
    std::vector<int32_t> samplePieceOff;  // per sample: offset inside the piece
    // Effective chunk length; the result only depends on the chunk partition.
    int32_t chunkSize = 1;
    int32_t numCross = 0;
    int32_t numPieces = 0;
};

ChunkMeta buildChunkMeta(int32_t numSamples, int32_t chunkSize,
                         const std::vector<size_t> *indices) {
    ChunkMeta meta;
    meta.chunkSize = std::min(chunkSize, numSamples);
    const int32_t eff = meta.chunkSize;
    const int32_t numChunks = 1 + (numSamples - 1) / eff;
    meta.start.resize(numChunks);
    meta.len.resize(numChunks);
    meta.chunkReset.assign(numChunks, 0);
    for (int32_t c = 0; c < numChunks; ++c) {
        const int32_t begin = c * eff;
        meta.start[c] = begin;
        meta.len[c] = std::min(eff, numSamples - begin);
    }
    if (indices == nullptr) {
        return meta;
    }

    meta.crossIndex.assign(numChunks, -1);
    // Internal boundaries (strictly inside a chunk), grouped by chunk.
    std::vector<std::vector<int32_t>> relsByChunk(static_cast<size_t>(numChunks));
    for (size_t index : *indices) {
        const int32_t n = static_cast<int32_t>(index);
        const int32_t c = n / eff;
        const int32_t rel = n - c * eff;
        if (rel == 0) {
            meta.chunkReset[static_cast<size_t>(c)] = 1;
        } else {
            relsByChunk[static_cast<size_t>(c)].push_back(rel);
        }
    }

    meta.samplePiece.assign(static_cast<size_t>(numSamples), -1);
    meta.samplePieceOff.assign(static_cast<size_t>(numSamples), 0);
    for (int32_t c = 0; c < numChunks; ++c) {
        const std::vector<int32_t> &rels = relsByChunk[static_cast<size_t>(c)];
        if (rels.empty()) {
            continue;
        }
        const int32_t crossingId = meta.numCross++;
        meta.crossIndex[static_cast<size_t>(c)] = crossingId;
        int32_t prev = 0;
        for (size_t t = 0; t <= rels.size(); ++t) {
            const int32_t next = (t < rels.size()) ? rels[t] : meta.len[static_cast<size_t>(c)];
            if (next <= prev) {
                continue;
            }
            const int32_t pieceId = meta.numPieces++;
            const int32_t ps = meta.start[static_cast<size_t>(c)] + prev;
            const int32_t pl = next - prev;
            meta.pieceStart.push_back(ps);
            meta.pieceLen.push_back(pl);
            meta.pieceZero.push_back(t == 0 ? 0 : 1);
            meta.pieceChunk.push_back(c);
            for (int32_t n = ps; n < ps + pl; ++n) {
                meta.samplePiece[static_cast<size_t>(n)] = pieceId;
                meta.samplePieceOff[static_cast<size_t>(n)] = n - ps;
            }
            prev = next;
        }
        meta.crossLastPiece.push_back(meta.numPieces - 1);
    }
    return meta;
}

// Build a Halide buffer from a vector; empty vectors become a 1-element buffer
// of zeros so that the (empty) crossing/piece domains stay well defined.
template<typename U>
Halide::Runtime::Buffer<U> makeMetaBuffer(const std::vector<U> &values) {
    const int32_t extent = static_cast<int32_t>(std::max<size_t>(values.size(), 1));
    Halide::Runtime::Buffer<U> buffer(extent);
    for (int32_t i = 0; i < extent; ++i) {
        buffer(i) = (i < static_cast<int32_t>(values.size())) ? values[static_cast<size_t>(i)] : U{};
    }
    return buffer;
}

void validateDesign(double sf, double Q, size_t chunkSize, BiquadType type) {
    if (!std::isfinite(sf) || sf <= 0.0) {
        throw std::invalid_argument("vdsp::biquad: sf (sample rate) must be finite and positive");
    }
    if (!std::isfinite(Q) || Q <= 0.0) {
        throw std::invalid_argument("vdsp::biquad: Q must be finite and positive");
    }
    if (chunkSize == 0) {
        throw std::invalid_argument("vdsp::biquad: chunkSize must be positive");
    }
    if (chunkSize > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1)) {
        throw std::invalid_argument("vdsp::biquad: chunkSize is too large");
    }
    if (type != LowPass && type != HighPass) {
        throw std::invalid_argument("vdsp::biquad: unknown BiquadType");
    }
}

void validateIndices(const std::vector<size_t> &indices, int32_t numSamples) {
    if (indices.empty()) {
        throw std::invalid_argument("vdsp::biquad: indices must not be empty");
    }
    if (indices.front() != 0) {
        throw std::invalid_argument("vdsp::biquad: indices.front() must be 0");
    }
    for (size_t i = 1; i < indices.size(); ++i) {
        if (indices[i] <= indices[i - 1]) {
            throw std::invalid_argument("vdsp::biquad: indices must be strictly increasing");
        }
    }
    if (indices.back() >= static_cast<size_t>(numSamples)) {
        throw std::invalid_argument("vdsp::biquad: each sequence start index must be inside x");
    }
}

Prepared prepare(int32_t samples, double sf, double Q, std::size_t chunkSize,
                 BiquadType type, const std::vector<std::size_t> *indices) {
    validateDesign(sf, Q, chunkSize, type);
    if (indices) validateIndices(*indices, samples);
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(chunkSize), samples);
    const int32_t chunks = 1 + (samples - 1) / length;
    if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
    const auto meta = buildChunkMeta(samples, length, indices);
    Prepared p;
    p.sf = sf; p.Q = Q; p.samples = samples; p.chunkSize = length;
    p.numChunks = chunks; p.numCross = meta.numCross; p.numPieces = meta.numPieces;
    p.type = type;
    p.start = makeMetaBuffer(meta.start);
    p.len = makeMetaBuffer(meta.len);
    p.crossIndex = makeMetaBuffer(meta.crossIndex);
    p.pieceStart = makeMetaBuffer(meta.pieceStart);
    p.pieceLen = makeMetaBuffer(meta.pieceLen);
    p.pieceZero = makeMetaBuffer(meta.pieceZero);
    p.pieceChunk = makeMetaBuffer(meta.pieceChunk);
    p.crossLastPiece = makeMetaBuffer(meta.crossLastPiece);
    p.samplePiece = makeMetaBuffer(meta.samplePiece);
    p.samplePieceOff = makeMetaBuffer(meta.samplePieceOff);
    p.reset = makeMetaBuffer(meta.chunkReset);
    return p;
}

template<typename T>
void validateSignal(const Halide::Runtime::Buffer<T> &buffer, const char *name) {
    if (buffer.type() != halide_type_of<T>()) {
        throw std::invalid_argument(std::string("vdsp::biquad: ") + name + " has an invalid sample type");
    }
    if (buffer.dimensions() != 1 || (buffer.raw_buffer()->host == nullptr && buffer.raw_buffer()->device == 0)) {
        throw std::invalid_argument(std::string("vdsp::biquad: ") + name +
                                    " must be a defined one-dimensional buffer");
    }
    if (buffer.dim(0).stride() != 1) {
        throw std::invalid_argument(std::string("vdsp::biquad: ") + name +
                                    " must be contiguous (stride 1)");
    }
    if (buffer.dim(0).min() != 0) {
        throw std::invalid_argument(std::string("vdsp::biquad: ") + name +
                                    " must start at index 0");
    }
}

template<typename T>
int32_t checkedNumSamples(const Halide::Runtime::Buffer<T> &x,
                          const Halide::Runtime::Buffer<T> &cutOff) {
    validateSignal(x, "x");
    validateSignal(cutOff, "cutOff");
    const int64_t n = x.dim(0).extent();
    if (n <= 0) {
        throw std::invalid_argument("vdsp::biquad: x must be non-empty");
    }
    if (n != static_cast<int64_t>(cutOff.dim(0).extent())) {
        throw std::invalid_argument("vdsp::biquad: cutOff must have the same length as x");
    }
    if (n > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vdsp::biquad: signal is too long for the int32 index space");
    }
    return static_cast<int32_t>(n);
}

template<typename T>
void validateCutOffValues(const Halide::Runtime::Buffer<T> &cutOff) {
    const int32_t n = cutOff.dim(0).extent();
    for (int32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(cutOff(i));
        if (!std::isfinite(v) || v <= 0.0) {
            throw std::invalid_argument(
                "vdsp::biquad: cutOff values must be finite and positive (frequencies in Hz)");
        }
    }
}


template<BiquadSample T>
Prepared checkAndPrepare(const Halide::Runtime::Buffer<T> &x,
                                const Halide::Runtime::Buffer<T> &cutOff,
                                double sf, double Q, std::size_t chunkSize,
                                BiquadType type, const std::vector<std::size_t> *indices,
                                Backend backend) {
    const int32_t n = checkedNumSamples(x, cutOff);
    if (backend != Backend::Cpu && !std::is_same_v<T, float>)
        throw std::invalid_argument("vdsp::biquad: GPU supports float only; select CPU for double");
    runtime::require_input("biquad", backend, *x.raw_buffer());
    runtime::require_host("biquad", "cutOff (FP64 island)", *cutOff.raw_buffer());
    validateCutOffValues(cutOff);
    return prepare(n, sf, Q, chunkSize, type, indices);
}

#if VDSP_USE_JIT
template<typename T, typename AccT>
Halide::Callable compile(bool varlen, bool gather, const Halide::Target &target) {
    if (varlen) return detail::compilePipeline<T, AccT, true, true>(target);
    if (gather) return detail::compilePipeline<T, AccT, false, true>(target);
    return detail::compilePipeline<T, AccT, false, false>(target);
}
#endif

template<BiquadSample T>
void run(const Prepared &p, const Halide::Runtime::Buffer<T> &x,
         const Halide::Runtime::Buffer<T> &cutOff, Halide::Runtime::Buffer<T> &out,
         bool varlen, bool gather, Backend backend) {
#if VDSP_USE_JIT
    static runtime::JitCache<std::pair<bool, bool>> cache;
    auto fn = cache.get("biquad", backend, std::pair{varlen, gather}, [&](const Halide::Target &target) {
        if constexpr (std::is_same_v<T, double>) return compile<double, double>(varlen, gather, target);
        else return backend == Backend::Cpu ? compile<float, double>(varlen, gather, target) :
                                             compile<float, float>(varlen, gather, target);
    });
    if (!varlen) {
        runtime::invoke("biquad", backend, out, fn, x, cutOff, p.start, p.len,
            p.sf, p.Q, p.chunkSize, p.numChunks, static_cast<int32_t>(p.type));
        return;
    }
#else
    auto fn = varlen ? generated::biquad_varlen(backend, x.type()) :
                      (gather ? generated::biquad_gather(backend, x.type()) : generated::biquad_direct(backend, x.type()));
#endif
    using runtime::raw;
    runtime::invoke("biquad", backend, out, fn,
        raw(x), raw(cutOff), raw(p.start), raw(p.len), raw(p.reset),
        raw(p.crossIndex), raw(p.pieceStart), raw(p.pieceLen), raw(p.pieceZero),
        raw(p.pieceChunk), raw(p.crossLastPiece), raw(p.samplePiece), raw(p.samplePieceOff),
        p.sf, p.Q, p.chunkSize, p.numChunks, p.numCross, p.numPieces, static_cast<int32_t>(p.type));
}
}  // namespace

template<BiquadSample T>
Halide::Runtime::Buffer<T> biquad(const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff, double sf, double Q,
    std::size_t chunkSize, BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, nullptr, backend);
    Halide::Runtime::Buffer<T> out(p.chunkSize, p.numChunks);
    run(p, x, cutOff, out, false, false, backend);
    // Contiguous (lane, chunk) storage is sample order; retain both allocations
    // and dirty flags while flattening/cropping only the public descriptor.
    out.raw_buffer()->dimensions = 1;
    out.raw_buffer()->dim[0].extent = p.samples;
    return out;
}

template<BiquadSample T>
Halide::Runtime::Buffer<T> &biquad_(Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff, double sf, double Q,
    std::size_t chunkSize, BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, nullptr, backend);
    run(p, x, cutOff, x, false, true, backend);
    return x;
}

template<BiquadSample T>
Halide::Runtime::Buffer<T> biquad_varlen(const Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff, double sf, double Q,
    const std::vector<std::size_t> &indices, std::size_t chunkSize,
    BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, &indices, backend);
    Halide::Runtime::Buffer<T> out(p.samples);
    run(p, x, cutOff, out, true, true, backend);
    return out;
}

template<BiquadSample T>
Halide::Runtime::Buffer<T> &biquad_varlen_(Halide::Runtime::Buffer<T> &x,
    const Halide::Runtime::Buffer<T> &cutOff, double sf, double Q,
    const std::vector<std::size_t> &indices, std::size_t chunkSize,
    BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, &indices, backend);
    run(p, x, cutOff, x, true, true, backend);
    return x;
}

template Halide::Runtime::Buffer<float> biquad<float>(
    const Halide::Runtime::Buffer<float> &, const Halide::Runtime::Buffer<float> &, double, double,
    std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<float> &biquad_<float>(
    Halide::Runtime::Buffer<float> &, const Halide::Runtime::Buffer<float> &, double, double,
    std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<float> biquad_varlen<float>(
    const Halide::Runtime::Buffer<float> &, const Halide::Runtime::Buffer<float> &, double, double,
    const std::vector<std::size_t> &, std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<float> &biquad_varlen_<float>(
    Halide::Runtime::Buffer<float> &, const Halide::Runtime::Buffer<float> &, double, double,
    const std::vector<std::size_t> &, std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<double> biquad<double>(
    const Halide::Runtime::Buffer<double> &, const Halide::Runtime::Buffer<double> &, double, double,
    std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<double> &biquad_<double>(
    Halide::Runtime::Buffer<double> &, const Halide::Runtime::Buffer<double> &, double, double,
    std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<double> biquad_varlen<double>(
    const Halide::Runtime::Buffer<double> &, const Halide::Runtime::Buffer<double> &, double, double,
    const std::vector<std::size_t> &, std::size_t, BiquadType, Backend);

template Halide::Runtime::Buffer<double> &biquad_varlen_<double>(
    Halide::Runtime::Buffer<double> &, const Halide::Runtime::Buffer<double> &, double, double,
    const std::vector<std::size_t> &, std::size_t, BiquadType, Backend);

}  // namespace vdsp
