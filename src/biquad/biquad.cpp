#include "vdsp/biquad.hpp"
#include "runtime/runtime.hpp"
#include "utils/divider.hpp"
#include "utils/validation.hpp"
#include "parameters.hpp"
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
#include <type_traits>

namespace vdsp {
using Halide::Runtime::Buffer;

namespace {
struct Prepared {
    Buffer<int32_t> start, len;
    Buffer<uint8_t> reset;
    Buffer<int32_t> crossIndex, pieceStart, pieceLen, crossChunk, crossLastPiece, crossPiece;
    detail::Divider divider;
    double sf, Q;
    int32_t samples, chunkSize, numChunks, numCross = 0, numPieces = 0;
    BiquadType type;
};

// Allocate lookup rows only for chunks with internal sequence starts.
void preparePieces(Prepared &p, const std::vector<std::size_t> &indices) {
    std::vector<int32_t> starts, lengths, chunks, last;
    for (size_t i = 0; i < indices.size();) {
        const int32_t n = static_cast<int32_t>(indices[i]);
        const int32_t c = n / p.chunkSize;
        const int32_t begin = p.start(c);
        if (n == begin) {
            p.reset(c) = 1;
            ++i;
            continue;
        }
        if (p.numCross == 0) {
            p.crossIndex = Buffer<int32_t>(p.numChunks);
            p.crossIndex.fill(-1);
        }
        p.crossIndex(c) = p.numCross++;
        chunks.push_back(c);
        const int32_t end = begin + p.len(c);
        int32_t prev = begin;
        while (i < indices.size() && indices[i] < static_cast<size_t>(end)) {
            const int32_t next = static_cast<int32_t>(indices[i++]);
            starts.push_back(prev);
            lengths.push_back(next - prev);
            prev = next;
        }
        starts.push_back(prev);
        lengths.push_back(end - prev);
        last.push_back(static_cast<int32_t>(starts.size()) - 1);
    }
    if (p.numCross == 0) return;
    p.numPieces = static_cast<int32_t>(starts.size());
    p.crossIndex.set_host_dirty();

    auto makeBuffer = [](const std::vector<int32_t> &v) {
        Buffer<int32_t> b(static_cast<int32_t>(v.size()));
        std::copy(v.begin(), v.end(), b.data());
        b.set_host_dirty();
        return b;
    };
    p.pieceStart = makeBuffer(starts);
    p.pieceLen = makeBuffer(lengths);
    p.crossChunk = makeBuffer(chunks);
    p.crossLastPiece = makeBuffer(last);
    p.crossPiece = Buffer<int32_t>(p.chunkSize, p.numCross);
    int32_t piece = 0;
    for (int32_t k = 0; k < p.numCross; ++k) {
        int32_t *row = &p.crossPiece(0, k);
        const int32_t base = p.start(chunks[k]);
        for (; piece <= last[k]; ++piece) {
            const int32_t offset = starts[piece] - base;
            std::fill_n(row + offset, lengths[piece], piece);
        }
        // Only the final chunk can have padding.
        std::fill(row + p.len(chunks[k]), row + p.chunkSize, last[k]);
    }
    p.crossPiece.set_host_dirty();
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

Prepared prepare(int32_t samples, double sf, double Q, std::size_t chunkSize, BiquadType type,
                 const std::vector<std::size_t> *indices) {
    validateDesign(sf, Q, chunkSize, type);
    if (indices) detail::require_indices("biquad", *indices, samples);
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(chunkSize), samples);
    const int32_t chunks = 1 + (samples - 1) / length;
    if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
    Prepared p;
    p.sf = sf;
    p.Q = Q;
    p.samples = samples;
    p.chunkSize = length;
    p.numChunks = chunks;
    p.type = type;
    p.divider = detail::makeDivider(length);
    p.start = Buffer<int32_t>(chunks);
    p.len = Buffer<int32_t>(chunks);
    p.reset = Buffer<uint8_t>(chunks);
    for (int32_t c = 0; c < chunks; ++c) {
        p.start(c) = c * length;
        p.len(c) = std::min(length, samples - c * length);
        p.reset(c) = 0;
    }
    p.start.set_host_dirty();
    p.len.set_host_dirty();
    if (indices) preparePieces(p, *indices);
    p.reset.set_host_dirty();
    return p;
}

template<BiquadSample T>
Prepared checkAndPrepare(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                         std::size_t chunkSize, BiquadType type, const std::vector<std::size_t> *indices,
                         Backend backend) {
    const int32_t n = detail::require_1d_buffer("biquad", "x", x);
    if (detail::require_1d_buffer("biquad", "cutOff", cutOff) != n)
        throw std::invalid_argument("vdsp::biquad: cutOff must have the same length as x");
    if (backend != Backend::Cpu && !std::is_same_v<T, float>)
        throw std::invalid_argument("vdsp::biquad: GPU supports float only; select CPU for double");
    runtime::require_input("biquad", backend, *x.raw_buffer());
    runtime::require_host("biquad", "cutOff (FP64 island)", *cutOff.raw_buffer());
    if (detail::invalidCutOffCount(cutOff.data(), n) != 0)
        throw std::invalid_argument(
            "vdsp::biquad: cutOff values must be finite and positive (frequencies in Hz)");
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
void run(const Prepared &p, const Buffer<T> &x, const Buffer<T> &cutOff, Buffer<T> &out, bool varlen,
         bool gather, Backend backend) {
#if VDSP_USE_JIT
    static runtime::JitCache<std::pair<bool, bool>> cache;
    auto fn = cache.get("biquad", backend, std::pair{varlen, gather}, [&](const Halide::Target &target) {
        if constexpr (std::is_same_v<T, double>)
            return compile<double, double>(varlen, gather, target);
        else
            return backend == Backend::Cpu ? compile<float, double>(varlen, gather, target)
                                           : compile<float, float>(varlen, gather, target);
    });
    if (!varlen) {
        runtime::invoke("biquad", backend, out, fn, x, cutOff, p.start, p.len, p.reset, p.sf, p.Q,
                        p.chunkSize, p.divider.magic, p.divider.shift, p.numChunks,
                        static_cast<int32_t>(p.type));
        return;
    }
#else
    auto fn = varlen ? generated::biquad_varlen(backend, x.type())
                     : (gather ? generated::biquad_gather(backend, x.type())
                               : generated::biquad_direct(backend, x.type()));
#endif
    using runtime::raw;
    runtime::invoke("biquad", backend, out, fn, raw(x), raw(cutOff), raw(p.start), raw(p.len),
                    raw(p.reset), raw(p.crossIndex), raw(p.pieceStart), raw(p.pieceLen),
                    raw(p.crossChunk), raw(p.crossLastPiece), raw(p.crossPiece), p.sf, p.Q, p.chunkSize,
                    p.divider.magic, p.divider.shift, p.numChunks, p.numCross, p.numPieces,
                    static_cast<int32_t>(p.type));
}

template<BiquadSample T>
Buffer<T> runDirect(const Prepared &p, const Buffer<T> &x, const Buffer<T> &cutOff, Backend backend) {
    Buffer<T> out(p.chunkSize, p.numChunks);
    run(p, x, cutOff, out, false, false, backend);
    // Flatten the descriptor without changing allocation ownership or dirty flags.
    out.raw_buffer()->dimensions = 1;
    out.raw_buffer()->dim[0].extent = p.samples;
    return out;
}
}  // namespace

template<BiquadSample T>
Buffer<T> biquad(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q, std::size_t chunkSize,
                 BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, nullptr, backend);
    return runDirect(p, x, cutOff, backend);
}

template<BiquadSample T>
Buffer<T> &biquad_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q, std::size_t chunkSize,
                   BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, nullptr, backend);
    run(p, x, cutOff, x, false, true, backend);
    return x;
}

template<BiquadSample T>
Buffer<T> biquad_varlen(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                        const std::vector<std::size_t> &indices, std::size_t chunkSize, BiquadType type,
                        Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, &indices, backend);
    if (p.numCross == 0) return runDirect(p, x, cutOff, backend);
    Buffer<T> out(p.samples);
    run(p, x, cutOff, out, true, true, backend);
    return out;
}

template<BiquadSample T>
Buffer<T> &biquad_varlen_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, double Q,
                          const std::vector<std::size_t> &indices, std::size_t chunkSize,
                          BiquadType type, Backend backend) {
    const auto p = checkAndPrepare(x, cutOff, sf, Q, chunkSize, type, &indices, backend);
    // Reuse the gather kernel for chunk-aligned resets.
    run(p, x, cutOff, x, p.numCross != 0, true, backend);
    return x;
}

#define VDSP_INSTANTIATE_BIQUAD(T)                                                                      \
    template Buffer<T> biquad<T>(const Buffer<T> &, const Buffer<T> &, double, double, std::size_t,     \
                                 BiquadType, Backend);                                                  \
    template Buffer<T> &biquad_<T>(Buffer<T> &, const Buffer<T> &, double, double, std::size_t,         \
                                   BiquadType, Backend);                                                \
    template Buffer<T> biquad_varlen<T>(const Buffer<T> &, const Buffer<T> &, double, double,           \
                                        const std::vector<std::size_t> &, std::size_t, BiquadType,      \
                                        Backend);                                                       \
    template Buffer<T> &biquad_varlen_<T>(Buffer<T> &, const Buffer<T> &, double, double,               \
                                          const std::vector<std::size_t> &, std::size_t, BiquadType,    \
                                          Backend);

VDSP_INSTANTIATE_BIQUAD(float)
VDSP_INSTANTIATE_BIQUAD(double)

#undef VDSP_INSTANTIATE_BIQUAD

}  // namespace vdsp
