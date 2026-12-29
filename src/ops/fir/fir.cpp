#include "design.hpp"
#include "core/runtime/operator.hpp"
#include "core/utils/divider.hpp"
#include "fir_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace vdsp::fir {
namespace {
using detail::invalid;
constexpr auto op = "fir";
constexpr std::size_t scratchLimit = 4 * 1024 * 1024;

// Halide checks the extent product of the (fields, count) plan.
constexpr int max_wave_samples(bool packed) noexcept {
    return std::numeric_limits<int>::max() / (packed ? 3 : 1);
}

static_assert(max_wave_samples(true) == 715827882);
static_assert(max_wave_samples(false) == std::numeric_limits<int>::max());

// One contiguous output interval sharing a single synthesized tap row and sequence bounds.
struct FilterSegment {
    int waveEnd;
    int sequenceStart;
    int sequenceLength;
    int filterRow;
};

// Reusable host workspace for per-wave segment planning and frequency-row deduplication.
// Uses an epoch-tagged open-addressing hash table so slots reset in O(1) without clearing tags.
struct SegmentScratch {
    std::vector<FilterSegment> segments;
    std::vector<Frequencies> rows;
    std::vector<int> slots;
    std::vector<std::uint32_t> tags;
    std::uint32_t epoch = 0;
};

template<Sample T>
bool validate_parameters(const T *lowData, const T *highData, int total, double sf, std::size_t taps,
                         std::size_t chunkSize, Window window, Boundary boundary, Response response) {
    if (!std::isfinite(sf) || !(sf * 0.5 > 0.0) || taps < 3 || taps > 16384 ||
        ((response == Response::High || response == Response::Stop) && taps % 2 == 0) ||
        chunkSize == 0 ||
        chunkSize > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        window < Window::Kaiser || window > Window::Blackman || boundary < Boundary::Causal ||
        boundary > Boundary::CircularPad) {
        invalid(op, "invalid sample rate, taps, chunk size, window or boundary");
    }
    const T low0 = lowData[0];
    bool constant = true;
    if (!highData) {
        for (std::int32_t i = 0; i < total; ++i) {
            const T lo = lowData[i];
            if (!(lo > T(0)) || !std::isfinite(lo)) {
                invalid(op, "expected finite positive ordered cutoff values");
            }
            constant &= (lo == low0);
        }
    } else {
        const T high0 = highData[0];
        for (std::int32_t i = 0; i < total; ++i) {
            const T lo = lowData[i];
            const T hi = highData[i];
            if (!(lo > T(0)) || !std::isfinite(lo) || !(hi > lo) || !std::isfinite(hi)) {
                invalid(op, "expected finite positive ordered cutoff values");
            }
            constant &= (lo == low0 && hi == high0);
        }
    }
    return constant;
}

template<Sample T>
void run_filter(runtime::CallContext<T> &ctx, const T *lowData, const T *highData, double sf,
                std::size_t tapCount, std::size_t chunkSize, Window window, Boundary boundary,
                Response response) {
    const int total = ctx.input_size();
    const auto indices = ctx.indices();
    const bool constant = validate_parameters(lowData, highData, total, sf, tapCount, chunkSize, window,
                                              boundary, response);
    const int chunk = std::min(static_cast<int>(chunkSize), total);
    const int taps = static_cast<int>(tapCount);
    const int half = (taps + 1) / 2;
    const std::size_t capacity = (16u << 20) / (static_cast<std::size_t>(half) * sizeof(T));
    const bool packed = ctx.is_multi_sequence();

    auto windowData = window_weights(taps, window);
    thread_local Weights scratch;
    scratch.resize(static_cast<std::size_t>(half));

    auto &out = ctx.ensure_output(total);
    auto submit = [&](auto &dst, auto &table, auto &plan, int base, int chunkLength) {
        const auto divider = detail::make_divider(chunkLength);
        ctx.enqueue(dst, packed ? kernels::fir_packed<T> : kernels::fir_single<T>, table, plan, base,
                    taps, static_cast<int>(boundary), divider.magic, divider.shift);
    };
    auto frequencies = [&](int at, int count) -> Frequencies {
        double a = std::clamp(geometric_mean(lowData + at, count) / sf, 1e-9,
                              0.5 * (1.0 - (highData ? 2e-6 : 1e-6)));
        double b = highData ? std::clamp(geometric_mean(highData + at, count) / sf,
                                         std::max(a * (1.0 + 1e-6), 2e-9), 0.5 * (1.0 - 1e-6))
                            : 0.0;
        return {2.0 * a, 2.0 * b};
    };

    std::size_t seq = 0;
    int begin = 0;
    // Fast path: single sequence with constant cutoff (or <= 1 chunk) needs only 1 filter row.
    if (!packed && (constant || total <= chunk)) {
        auto table = ctx.template scratch_buffer<T>(half, 1);
        synthesize_taps(response, taps, frequencies(0, chunk), *windowData, scratch, table.data());
        auto plan = ctx.template scratch_buffer<int>(1);
        plan(0, 0) = 0;
        submit(out, table, plan, 0, total);
        return;
    }

    // General multi-segment wave loop:
    // - Deduplicates identical normalized cutoff rows within a 16 MiB per-wave coefficient cap.
    // - Splits waves at max_wave_samples(packed) to keep Halide plan extents within int32_t.
    // - Drains GPU metadata once retained tables/plans reach 64 MiB.
    Frequencies constantKey{};
    const std::size_t numSeq = packed ? indices.size() : 1;
    std::size_t retainedBytes = 0;
    while (begin < total) {
        if (begin && (ctx.is_cpu() || retainedBytes >= (64u << 20))) {
            ctx.sync_wave();
            retainedBytes = 0;
        }
        const int waveEnd = begin + std::min(total - begin, max_wave_samples(packed));
        const std::size_t maxSegments =
            std::min(static_cast<std::size_t>(total),
                     static_cast<std::size_t>(total - 1) / static_cast<std::size_t>(chunk) + numSeq);
        const std::size_t maxRows = constant ? 1 : std::min(capacity, maxSegments);
        const std::size_t slotCount = std::bit_ceil(2 * maxRows);
        thread_local SegmentScratch cached;
        SegmentScratch local;
        auto &work =
            ctx.is_cpu() && maxSegments <= scratchLimit && slotCount <= scratchLimit ? cached : local;
        auto &[segments, rows, slots, tags, epoch] = work;
        segments.clear();
        rows.clear();
        if (maxSegments <= scratchLimit) segments.reserve(maxSegments);
        rows.reserve(maxRows);
        if (slots.size() < slotCount) slots.resize(slotCount);
        if (tags.size() < slotCount) tags.resize(slotCount);
        if (++epoch == 0) {
            std::fill(tags.begin(), tags.end(), 0);
            ++epoch;
        }

        Frequencies prevKey{};
        int prevRow = -1;
        int at = begin;
        while (at < waveEnd) {
            if (packed && seq + 1 < indices.size() &&
                indices[seq + 1] == static_cast<std::size_t>(at)) {
                ++seq;
            }
            const int start = packed ? static_cast<int>(indices[seq]) : 0;
            const int limit =
                (packed && seq + 1 < indices.size()) ? static_cast<int>(indices[seq + 1]) : total;
            const int inChunk = at % chunk;
            const int segmentEnd = at + std::min(limit - at, chunk - inChunk);
            const int end = std::min(segmentEnd, waveEnd);
            Frequencies key = constantKey;
            if (!constant || at == 0) {
                // A packed wave may split a chunk. Both halves must use
                // the mean of the same complete sequence/chunk intersection.
                const int segmentBegin = std::max(start, at - inChunk);
                key = frequencies(segmentBegin, segmentEnd - segmentBegin);
                constantKey = key;
            }
            if (prevRow < 0 || key != prevKey) {
                const std::size_t mask = slotCount - 1;
                std::size_t slot =
                    (std::hash<double>{}(key.first) ^ std::rotl(std::hash<double>{}(key.second), 1)) &
                    mask;
                while (tags[slot] == epoch && rows[slots[slot]] != key) {
                    slot = (slot + 1) & mask;
                }
                if (tags[slot] != epoch) {
                    if (rows.size() == capacity) break;
                    tags[slot] = epoch;
                    slots[slot] = static_cast<int>(rows.size());
                    rows.push_back(key);
                }
                prevKey = key;
                prevRow = slots[slot];
            }
            segments.push_back({end, start, limit - start, prevRow});
            at = end;
        }

        auto table = ctx.template scratch_buffer<T>(half, static_cast<int>(rows.size()));
        for (std::size_t row = 0; row < rows.size(); ++row) {
            synthesize_taps(response, taps, rows[row], *windowData, scratch, table.data() + row * half);
        }
        const int fields = packed ? 3 : 1;
        const int count = packed ? at - begin : static_cast<int>(segments.size());
        auto plan = ctx.template scratch_buffer<int>(fields, count);
        int j = 0;
        for (auto p : segments) {
            if (packed) {
                for (; j < p.waveEnd - begin; ++j) {
                    plan(0, j) = p.filterRow;
                    plan(1, j) = p.sequenceStart;
                    plan(2, j) = p.sequenceLength;
                }
            } else {
                plan(0, j++) = p.filterRow;
            }
        }

        if (!ctx.is_cpu()) retainedBytes += table.size_in_bytes() + plan.size_in_bytes();
        if (begin == 0 && at == total) {
            submit(out, table, plan, begin, chunk);
        } else {
            auto dst = ctx.crop_output(begin, at - begin);
            submit(dst, table, plan, begin, chunk);
        }
        begin = at;
    }
}

template<Signal S, typename Dst, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2 = C1>
decltype(auto) apply(const S &x, Dst dst, const C1 &low, double sf, std::size_t taps,
                     std::size_t chunkSize, Window window, Boundary boundary,
                     std::optional<Backend> backend, Response response, const C2 *high = nullptr) {
    return runtime::run_same_length<S>(op, x, dst, backend, false, [&](auto &ctx) {
        const auto lowInput = ctx.require_host_input(low, high ? "lowCutOff" : "cutOff");
        const auto *highData = high ? ctx.require_host_input(*high, "highCutOff").data() : nullptr;
        run_filter(ctx, lowInput.data(), highData, sf, taps, chunkSize, window, boundary, response);
    });
}
}  // namespace

template<Signal S, CompatibleBuffer<S> C>
S lowpass(const S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
          Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, nullptr, cutOff, sf, taps, chunkSize, window, boundary, backend, Response::Low);
}

template<Signal S, CompatibleBuffer<S> C>
S &lowpass_(S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize, Window window,
            Boundary boundary, std::optional<Backend> backend) {
    return apply(x, &x, cutOff, sf, taps, chunkSize, window, boundary, backend, Response::Low);
}

template<Signal S, CompatibleBuffer<S> C>
S highpass(const S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize,
           Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, nullptr, cutOff, sf, taps, chunkSize, window, boundary, backend, Response::High);
}

template<Signal S, CompatibleBuffer<S> C>
S &highpass_(S &x, const C &cutOff, double sf, std::size_t taps, std::size_t chunkSize, Window window,
             Boundary boundary, std::optional<Backend> backend) {
    return apply(x, &x, cutOff, sf, taps, chunkSize, window, boundary, backend, Response::High);
}

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S bandpass(const S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
           std::size_t chunkSize, Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, nullptr, lowCutOff, sf, taps, chunkSize, window, boundary, backend, Response::Pass,
                 &highCutOff);
}

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S &bandpass_(S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
             std::size_t chunkSize, Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, &x, lowCutOff, sf, taps, chunkSize, window, boundary, backend, Response::Pass,
                 &highCutOff);
}

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S bandstop(const S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
           std::size_t chunkSize, Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, nullptr, lowCutOff, sf, taps, chunkSize, window, boundary, backend, Response::Stop,
                 &highCutOff);
}

template<Signal S, CompatibleBuffer<S> C1, CompatibleBuffer<S> C2>
S &bandstop_(S &x, const C1 &lowCutOff, const C2 &highCutOff, double sf, std::size_t taps,
             std::size_t chunkSize, Window window, Boundary boundary, std::optional<Backend> backend) {
    return apply(x, &x, lowCutOff, sf, taps, chunkSize, window, boundary, backend, Response::Stop,
                 &highCutOff);
}

VDSP_INSTANTIATE_CONTROL(lowpass);
VDSP_INSTANTIATE_CONTROL(lowpass_);
VDSP_INSTANTIATE_CONTROL(highpass);
VDSP_INSTANTIATE_CONTROL(highpass_);
VDSP_INSTANTIATE_BAND(bandpass);
VDSP_INSTANTIATE_BAND(bandpass_);
VDSP_INSTANTIATE_BAND(bandstop);
VDSP_INSTANTIATE_BAND(bandstop_);

}  // namespace vdsp::fir
