#include "vdsp/biquad.hpp"
#include "core/runtime/operator.hpp"
#include "core/utils/divider.hpp"
#include "biquad_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace vdsp::biquad {
namespace {
using detail::make_divider;
using runtime::host_metadata;

struct ChunkPlan {
    // Global fixed-size chunk grid covering [0, samples).
    Halide::Runtime::Buffer<int32_t> start, len;
    Halide::Runtime::Buffer<uint8_t> reset;

    // Sparse metadata populated only when a packed sequence start falls inside a chunk:
    // - chunkToSplitRow(c) maps global chunk c to split-row k in [0, splitChunkCount), or -1.
    // - sampleToSubchunk(pos, k) maps intra-chunk offset pos to subchunk id p in [0, subchunkCount).
    Halide::Runtime::Buffer<int32_t> chunkToSplitRow, sampleToSubchunk;
    std::vector<int32_t> subchunkStart, subchunkLen, splitChunkId, splitLastSubchunk;

    detail::Divider divider;
    int32_t samples = 0;
    int32_t chunkSize = 0;
    int32_t numChunks = 0;
    int32_t splitChunkCount = 0;
    int32_t subchunkCount = 0;

    bool has_split_chunks() const noexcept { return splitChunkCount > 0; }
};

// Partition chunks crossed by packed sequence boundaries into independent subchunks.
// Sequence starts that land exactly on a chunk boundary need only reset(c) = 1.
void plan_split_chunks(ChunkPlan &p, std::span<const std::size_t> indices) {
    auto &starts = p.subchunkStart;
    auto &lengths = p.subchunkLen;
    auto &chunks = p.splitChunkId;
    auto &last = p.splitLastSubchunk;
    for (std::size_t i = 0; i < indices.size();) {
        const int32_t n = static_cast<int32_t>(indices[i]);
        const int32_t c = n / p.chunkSize;
        const int32_t begin = p.start(c);
        if (n == begin) {
            p.reset(c) = 1;
            ++i;
            continue;
        }
        if (!p.has_split_chunks()) {
            p.chunkToSplitRow = host_metadata<int32_t>(p.numChunks);
            p.chunkToSplitRow.fill(-1);
        }
        p.chunkToSplitRow(c) = p.splitChunkCount++;
        chunks.push_back(c);
        const int32_t end = begin + p.len(c);
        int32_t prev = begin;
        while (i < indices.size() && indices[i] < static_cast<std::size_t>(end)) {
            const int32_t next = static_cast<int32_t>(indices[i++]);
            starts.push_back(prev);
            lengths.push_back(next - prev);
            prev = next;
        }
        starts.push_back(prev);
        lengths.push_back(end - prev);
        last.push_back(static_cast<int32_t>(starts.size()) - 1);
    }
    if (!p.has_split_chunks()) return;
    p.subchunkCount = static_cast<int32_t>(starts.size());
    p.sampleToSubchunk = host_metadata<int32_t>(p.chunkSize, p.splitChunkCount);
    int32_t subchunk = 0;
    for (int32_t k = 0; k < p.splitChunkCount; ++k) {
        int32_t *row = &p.sampleToSubchunk(0, k);
        const int32_t base = p.start(chunks[k]);
        for (; subchunk <= last[k]; ++subchunk) {
            const int32_t offset = starts[subchunk] - base;
            std::fill_n(row + offset, lengths[subchunk], subchunk);
        }
        std::fill(row + p.len(chunks[k]), row + p.chunkSize, last[k]);
    }
}

void validate_parameters(double sf, double Q, std::size_t chunkSize, Type type) {
    if (!std::isfinite(sf) || sf <= 0.0) {
        throw std::invalid_argument("vdsp::biquad: sf (sample rate) must be finite and positive");
    }
    if (!std::isfinite(Q) || Q <= 0.0) {
        throw std::invalid_argument("vdsp::biquad: Q must be finite and positive");
    }
    if (chunkSize == 0) {
        throw std::invalid_argument("vdsp::biquad: chunkSize must be positive");
    }
    if (chunkSize > static_cast<std::size_t>(std::numeric_limits<int32_t>::max() - 1)) {
        throw std::invalid_argument("vdsp::biquad: chunkSize is too large");
    }
    if (type != Type::LowPass && type != Type::HighPass) {
        throw std::invalid_argument("vdsp::biquad: unknown biquad::Type");
    }
}

ChunkPlan plan_chunks(int32_t samples, std::size_t chunkSize, std::span<const std::size_t> indices) {
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(chunkSize), samples);
    const int32_t chunks = 1 + (samples - 1) / length;
    if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
    }
    ChunkPlan p;
    p.samples = samples;
    p.chunkSize = length;
    p.numChunks = chunks;
    p.divider = make_divider(static_cast<std::uint32_t>(length));
    p.start = host_metadata<int32_t>(chunks);
    p.len = host_metadata<int32_t>(chunks);
    p.reset = host_metadata<uint8_t>(chunks);
    for (int32_t c = 0; c < chunks; ++c) {
        p.start(c) = c * length;
        p.len(c) = std::min(length, samples - c * length);
        p.reset(c) = 0;
    }
    if (!indices.empty()) plan_split_chunks(p, indices);
    return p;
}

template<Sample T>
void run_filter(runtime::CallContext<T> &ctx, runtime::HostInput<T> cutOff, double sf, double Q,
                std::size_t chunkSize, Type type) {
    validate_parameters(sf, Q, chunkSize, type);
    if (detail::has_invalid_cutoff(cutOff.data(), cutOff.size()))
        detail::invalid("biquad", "cutOff values must be finite and positive (frequencies in Hz)");

    auto p = plan_chunks(ctx.input_size(), chunkSize, ctx.indices());
    // Allocating calls without split chunks write directly into a 2D (chunkSize x numChunks) buffer
    // and flatten in O(1); in-place calls use 1D gather so overlapping inputs/cutoffs are read first.
    const bool direct = ctx.can_alloc_2d_output() && !p.has_split_chunks();
    auto &out = direct ? ctx.alloc_2d_output(p.chunkSize, p.numChunks, p.samples)
                       : ctx.ensure_output(p.samples);
    auto submit = [&](auto selector, auto &&...extra) {
        ctx.enqueue(out, selector, cutOff.buffer(), p.start, p.len, p.reset, sf, Q, p.chunkSize,
                    p.divider.magic, p.divider.shift, p.numChunks, static_cast<int32_t>(type),
                    extra...);
    };
    if (p.has_split_chunks()) {
        submit(kernels::biquad_varlen<T>, p.chunkToSplitRow, ctx.host_buffer(p.subchunkStart),
               ctx.host_buffer(p.subchunkLen), ctx.host_buffer(p.splitChunkId),
               ctx.host_buffer(p.splitLastSubchunk), p.sampleToSubchunk, p.splitChunkCount,
               p.subchunkCount);
    } else {
        submit(direct ? kernels::biquad_direct<T> : kernels::biquad_gather<T>);
    }
}

template<Signal S, typename Dst, CompatibleBuffer<S> C>
decltype(auto) apply(const S &x, Dst dst, const C &cutOff, double sf, double Q, std::size_t chunkSize,
                     Type type, std::optional<Backend> backend) {
    return runtime::run_same_length<S>("biquad", x, dst, backend, true, [&](auto &ctx) {
        run_filter(ctx, ctx.require_host_input(cutOff, "cutOff"), sf, Q, chunkSize, type);
    });
}
}  // namespace

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         std::optional<Backend> backend) {
    return apply(x, nullptr, cutOff, sf, Q, chunkSize, type, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           std::optional<Backend> backend) {
    return apply(x, &x, cutOff, sf, Q, chunkSize, type, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S lowpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &lowpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
            std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::LowPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S highpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
           std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &highpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
             std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::HighPass, backend);
}

VDSP_INSTANTIATE_CONTROL(filter);
VDSP_INSTANTIATE_CONTROL(filter_);
VDSP_INSTANTIATE_CONTROL(lowpass);
VDSP_INSTANTIATE_CONTROL(lowpass_);
VDSP_INSTANTIATE_CONTROL(highpass);
VDSP_INSTANTIATE_CONTROL(highpass_);

}  // namespace vdsp::biquad
