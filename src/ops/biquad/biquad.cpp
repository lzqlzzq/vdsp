#include "vdsp/biquad.hpp"
#include "core/runtime/operator.hpp"
#include "core/utils/divider.hpp"
#include "biquad_kernels.hpp"

#include <algorithm>
#include <atomic>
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

void validate_parameters(double sf, double Q, std::size_t chunkSize, Type type, double gainDb) {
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
    if (type < Type::LowPass || type > Type::HighShelf) {
        throw std::invalid_argument("vdsp::biquad: unknown biquad::Type");
    }
    if (!std::isfinite(gainDb) || std::abs(gainDb) > 200.0) {
        throw std::invalid_argument("vdsp::biquad: gainDb must be finite and in [-200, 200]");
    }
}

// Combine the comparison masks so the compiler can vectorize the cutoff scan.
template<Sample T>
bool has_invalid_batch_cutoff(const T *values, std::int32_t length) {
    const T zero = T(0), max = std::numeric_limits<T>::max();
    bool bad = false;
    for (std::int32_t i = 0; i < length; ++i) {
        const T v = values[i];
        bad |= !(v > zero && v <= max);
    }
    return bad;
}

// Validate a wave and identify constant controls without storing per-task results.
// A matching block inherits the validity of the first sample.
template<Sample T>
bool validate_wave_cutoff(const T *values, int32_t count, bool fullChunks) {
    constexpr int32_t samplesPerTask = 65536;
    const bool checkConstant = fullChunks && values[0] == values[count - 1] &&
                               !has_invalid_batch_cutoff(values, 1);
    std::atomic<bool> invalid{false}, different{false};
    const int taskCount = 1 + (count - 1) / samplesPerTask;
    runtime::for_each_host_task("biquad", taskCount, [&](int i) noexcept {
        const int32_t start = i * samplesPerTask;
        const int32_t n = std::min(samplesPerTask, count - start);
        const T *data = values + start;
        if (checkConstant) {
            bool changed = false;
            for (int32_t j = 0; j < n; ++j) changed |= data[j] != values[0];
            if (!changed) return;
            different.store(true, std::memory_order_relaxed);
        }
        if (has_invalid_batch_cutoff(data, n)) invalid.store(true, std::memory_order_relaxed);
    });
    if (invalid.load(std::memory_order_relaxed))
        detail::invalid("biquad", "cutOff values must be finite and positive (frequencies in Hz)");
    return checkConstant && !different.load(std::memory_order_relaxed);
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
                std::size_t chunkSize, Type type, double gainDb) {
    validate_parameters(sf, Q, chunkSize, type, gainDb);
    const std::int32_t samples = ctx.input_size();
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(chunkSize), samples);
    const int32_t chunks = 1 + (samples - 1) / length;

    // Limit the working set for split batches and batches with many chunks.
    // Start each wave at a sequence start on the global chunk grid.
    constexpr std::int32_t waveTargetSamples = 768000;
    constexpr std::int32_t waveChunkThreshold = 65536;
    const auto indices = ctx.indices();
    auto wave_end = [&](std::size_t s0, std::int32_t base) {
        std::size_t s1 = s0 + 1;
        while (s1 < indices.size()) {
            const std::int32_t end = static_cast<std::int32_t>(indices[s1]);
            if (end - base >= waveTargetSamples &&
                indices[s1] % static_cast<std::size_t>(length) == 0) {
                break;
            }
            ++s1;
        }
        return s1;
    };
    bool wave = false;
    if (ctx.is_cpu() && ctx.can_alloc_2d_output() && ctx.is_multi_sequence() &&
        samples > waveTargetSamples) {
        bool split = false;
        for (std::size_t s = 1; s < indices.size(); ++s) {
            if (indices[s] % static_cast<std::size_t>(length) != 0) {
                split = true;
                break;
            }
        }
        wave = (split || chunks >= waveChunkThreshold) && wave_end(0, 0) < indices.size();
    }
    if (wave) {
        if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
        }
        auto &out = ctx.alloc_2d_output(length, chunks, samples);
        std::vector<std::size_t> localIndices;
        for (std::size_t s0 = 0; s0 < indices.size();) {
            const std::int32_t base = static_cast<std::int32_t>(indices[s0]);
            const std::size_t s1 = wave_end(s0, base);
            const std::int32_t end =
                s1 < indices.size() ? static_cast<std::int32_t>(indices[s1]) : samples;
            const std::int32_t waveSamples = end - base;
            const bool constant =
                validate_wave_cutoff(cutOff.data() + base, waveSamples, waveSamples % length == 0);
            localIndices.clear();
            localIndices.reserve(s1 - s0);
            for (std::size_t q = s0; q < s1; ++q) localIndices.push_back(indices[q] - base);
            auto wp = plan_chunks(waveSamples, chunkSize, localIndices);
            auto waveX = ctx.input_view(base, waveSamples);
            const int32_t controls = constant && !wp.has_split_chunks() ? length : waveSamples;
            Halide::Runtime::Buffer<T> waveCut(cutOff.buffer().data() + base, controls);
            if (!wp.has_split_chunks()) {
                Halide::Runtime::Buffer<T> waveOut(out.data() + base, wp.chunkSize, wp.numChunks);
                waveOut.set_host_dirty();
                ctx.enqueue_view(waveOut, waveX, kernels::biquad_direct<T>, waveCut, wp.start,
                                 wp.len, wp.reset, sf, Q, wp.chunkSize, wp.divider.magic,
                                 wp.divider.shift, wp.numChunks, static_cast<int32_t>(type), gainDb);
            } else {
                Halide::Runtime::Buffer<T> waveOut(out.data() + base, waveSamples);
                waveOut.set_host_dirty();
                ctx.enqueue_view(waveOut, waveX, kernels::biquad_varlen<T>, waveCut, wp.start,
                                 wp.len, wp.reset, sf, Q, wp.chunkSize, wp.divider.magic,
                                 wp.divider.shift, wp.numChunks, static_cast<int32_t>(type), gainDb,
                                 wp.chunkToSplitRow, ctx.host_buffer(wp.subchunkStart),
                                 ctx.host_buffer(wp.subchunkLen),
                                 ctx.host_buffer(wp.splitChunkId),
                                 ctx.host_buffer(wp.splitLastSubchunk), wp.sampleToSubchunk,
                                 wp.splitChunkCount, wp.subchunkCount);
            }
            s0 = s1;
        }
        return;
    }

    if (has_invalid_batch_cutoff(cutOff.data(), cutOff.size()))
        detail::invalid("biquad", "cutOff values must be finite and positive (frequencies in Hz)");

    auto p = plan_chunks(samples, chunkSize, indices);
    // Allocating calls without split chunks write directly into a 2D (chunkSize x numChunks) buffer
    // and flatten in O(1); in-place calls use 1D gather so overlapping inputs/cutoffs are read first.
    const bool direct = ctx.can_alloc_2d_output() && !p.has_split_chunks();
    auto &out = direct ? ctx.alloc_2d_output(p.chunkSize, p.numChunks, p.samples)
                       : ctx.ensure_output(p.samples);
    auto submit = [&](auto selector, auto &&...extra) {
        ctx.enqueue(out, selector, cutOff.buffer(), p.start, p.len, p.reset, sf, Q, p.chunkSize,
                    p.divider.magic, p.divider.shift, p.numChunks, static_cast<int32_t>(type),
                    gainDb, extra...);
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
                     Type type, double gainDb, std::optional<Backend> backend) {
    return runtime::run_same_length<S>("biquad", x, dst, backend, true, [&](auto &ctx) {
        run_filter(ctx, ctx.require_host_input(cutOff, "cutOff"), sf, Q, chunkSize, type, gainDb);
    });
}
}  // namespace

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, type, 0.0, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, type, 0.0, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S filter(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
         double gainDb, std::optional<Backend> backend) {
    return apply(x, nullptr, cutOff, sf, Q, chunkSize, type, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &filter_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize, Type type,
           double gainDb, std::optional<Backend> backend) {
    return apply(x, &x, cutOff, sf, Q, chunkSize, type, gainDb, backend);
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

template<Signal S, CompatibleBuffer<S> C>
S bandpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
           std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::BandPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &bandpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
             std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::BandPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S notch(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
        std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::Notch, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &notch_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::Notch, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S allpass(const S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
          std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::AllPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &allpass_(S &x, const C &cutOff, double sf, double Q, std::size_t chunkSize,
            std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::AllPass, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S peaking(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
          std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::Peaking, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &peaking_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
            std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::Peaking, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S lowshelf(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
           std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::LowShelf, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &lowshelf_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
             std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::LowShelf, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S highshelf(const S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
            std::optional<Backend> backend) {
    return filter(x, cutOff, sf, Q, chunkSize, Type::HighShelf, gainDb, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &highshelf_(S &x, const C &cutOff, double sf, double Q, double gainDb, std::size_t chunkSize,
              std::optional<Backend> backend) {
    return filter_(x, cutOff, sf, Q, chunkSize, Type::HighShelf, gainDb, backend);
}

// The overloads share the same template parameters. Specify their full signatures.
#define VDSP_INSTANTIATE_BIQUAD_FILTER(S, C)                                                         \
    template S filter(const S &, const C &, double, double, std::size_t, Type, std::optional<Backend>); \
    template S &filter_(S &, const C &, double, double, std::size_t, Type, std::optional<Backend>);    \
    template S filter(const S &, const C &, double, double, std::size_t, Type, double,                \
                      std::optional<Backend>);                                                        \
    template S &filter_(S &, const C &, double, double, std::size_t, Type, double, std::optional<Backend>)

VDSP_INSTANTIATE_BIQUAD_FILTER(Buffer<float>, Buffer<float>);
VDSP_INSTANTIATE_BIQUAD_FILTER(PackedBuffer<float>, Buffer<float>);
VDSP_INSTANTIATE_BIQUAD_FILTER(PackedBuffer<float>, PackedBuffer<float>);
VDSP_INSTANTIATE_BIQUAD_FILTER(Buffer<double>, Buffer<double>);
VDSP_INSTANTIATE_BIQUAD_FILTER(PackedBuffer<double>, Buffer<double>);
VDSP_INSTANTIATE_BIQUAD_FILTER(PackedBuffer<double>, PackedBuffer<double>);
#undef VDSP_INSTANTIATE_BIQUAD_FILTER

VDSP_INSTANTIATE_CONTROL(lowpass);
VDSP_INSTANTIATE_CONTROL(lowpass_);
VDSP_INSTANTIATE_CONTROL(highpass);
VDSP_INSTANTIATE_CONTROL(highpass_);
VDSP_INSTANTIATE_CONTROL(bandpass);
VDSP_INSTANTIATE_CONTROL(bandpass_);
VDSP_INSTANTIATE_CONTROL(notch);
VDSP_INSTANTIATE_CONTROL(notch_);
VDSP_INSTANTIATE_CONTROL(allpass);
VDSP_INSTANTIATE_CONTROL(allpass_);
VDSP_INSTANTIATE_CONTROL(peaking);
VDSP_INSTANTIATE_CONTROL(peaking_);
VDSP_INSTANTIATE_CONTROL(lowshelf);
VDSP_INSTANTIATE_CONTROL(lowshelf_);
VDSP_INSTANTIATE_CONTROL(highshelf);
VDSP_INSTANTIATE_CONTROL(highshelf_);

}  // namespace vdsp::biquad
