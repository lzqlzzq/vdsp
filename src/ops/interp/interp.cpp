#include "vdsp/interp.hpp"
#include "core/runtime/operator.hpp"
#include "core/utils/divider.hpp"
#include "weights.hpp"
#include "interp_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace vdsp::interp {
namespace {
using detail::invalid;
namespace impl = vdsp::detail::interp;

constexpr int32_t kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr int32_t kMaxRetainedOutputs = 4 * 1024 * 1024;
constexpr const char *kOp = "interp::sinc";
constexpr const char *kOutLenOp = "interp::calc_output_length";
constexpr const char *kInLenOp = "interp::calc_input_length";

int32_t validate_padding(const char *op, int padding) {
    if (padding < 0 || padding > 3) invalid(op, "invalid padding mode");
    return static_cast<int32_t>(padding);
}

int32_t validate_taps(const char *op, std::size_t taps) {
    if (taps < impl::kMinTaps || taps > impl::kMaxTaps) {
        invalid(op, "taps must be in [2, 16384]");
    }
    return static_cast<int32_t>(taps);
}

// Bounded continued-fraction recognition of exact rational resampling rates num/den.
// Recognizes num, den in [1, 4096] only when double(num) / den reproduces ratio bit-for-bit;
// otherwise leaves num = den = 0 and falls back to IEEE-754 FMA floor/ceil arithmetic.
struct RationalRate {
    double ratio;
    int32_t num = 0, den = 0;

    RationalRate(const char *op, double rate) : ratio(rate) {
        if (!(rate > 0 && std::isfinite(rate))) invalid(op, "ratio must be finite and positive");
        int32_t prevNum = 0, prevDen = 1, currentNum = 1, currentDen = 0;
        while (rate < impl::kMaxFactor + 1) {
            const int32_t a = static_cast<int32_t>(rate);
            const int32_t nextNum = a * currentNum + prevNum, nextDen = a * currentDen + prevDen;
            if (nextNum > impl::kMaxFactor || nextDen > impl::kMaxFactor) break;
            if (static_cast<double>(nextNum) / nextDen == ratio) {
                num = nextNum;
                den = nextDen;
                break;
            }
            if (rate == a) break;
            rate = 1.0 / (rate - a);
            prevNum = currentNum;
            prevDen = currentDen;
            currentNum = nextNum;
            currentDen = nextDen;
        }
    }

    int32_t output_count(const char *op, std::size_t n) const {
        if (!n || n > static_cast<std::size_t>(kMaxIndex)) {
            invalid(op, "input length must be in [1, INT32_MAX]");
        }
        if (num) {
            const auto m = (static_cast<int64_t>(n) * num + den - 1) / den;
            if (m > kMaxIndex) invalid(op, "output length exceeds INT32_MAX");
            return static_cast<int32_t>(m);
        }
        const double length = static_cast<double>(n);
        if (std::fma(length, ratio, -double(kMaxIndex)) > 0) {
            invalid(op, "output length exceeds INT32_MAX");
        }
        const double k = std::floor(length * ratio);
        return static_cast<int32_t>(k) + (std::fma(length, ratio, -k) > 0);
    }

    std::size_t required_input_count(std::size_t m) const {
        if (!m || m > static_cast<std::size_t>(kMaxIndex)) {
            invalid(kInLenOp, "outputs must be in [1, INT32_MAX]");
        }
        if (num) {
            const auto n = (static_cast<int64_t>(m) - 1) * den / num + 1;
            if (n > kMaxIndex) invalid(kInLenOp, "input length exceeds INT32_MAX");
            return static_cast<std::size_t>(n);
        }
        const double target = static_cast<double>(m - 1);
        if (std::fma(double(kMaxIndex), ratio, -target) <= 0) {
            invalid(kInLenOp, "input length exceeds INT32_MAX");
        }
        const double k = std::floor(target / ratio);
        return static_cast<std::size_t>(k) + (std::fma(k, ratio, -target) <= 0);
    }

    bool uses_polyphase_table(int32_t taps) const {
        return num && int64_t(num) * taps <= impl::kMaxTableValues;
    }
};

// Monotonic Neumaier compensated double-precision phase accumulator for variable per-sample ratios.
struct PhaseAccumulator {
    double sum = 0.0;
    double comp = 0.0;
    double cur = 0.0;

    double advance(double r) noexcept {
        const double t = sum + r;
        if (sum >= r) {
            comp += (sum - t) + r;
        } else {
            comp += (r - t) + sum;
        }
        sum = t;
        cur = std::max(cur, sum + comp);
        return cur;
    }

    double checked_advance(const char *op, double r) {
        if (!std::isfinite(r) || r <= 0.0 || r > kMaxIndex) {
            invalid(op, "ratios must be finite, positive and at most INT32_MAX");
        }
        return advance(r);
    }

    int32_t output_count(const char *op) const {
        if (!(cur > 0.0 && cur <= kMaxIndex)) {
            invalid(op, "output length exceeds INT32_MAX");
        }
        return static_cast<int32_t>(std::ceil(cur));
    }
};

template<typename T> int32_t variable_output_count(const char *op, const T *ratios, int32_t n) {
    PhaseAccumulator acc;
    for (int32_t i = 0; i < n; ++i) {
        acc.checked_advance(op, ratios[i]);
    }
    return acc.output_count(op);
}

// Reusable host resampling grid:
// - Farrow mode populates centerIndex and fractionalPhase in [0, 1) for every output sample.
// - Packed batches also populate per-output sequenceId and per-sequence starts/lengths.
template<typename T> struct SampleGrid {
    std::vector<int32_t> centerIndex;
    std::vector<T> fractionalPhase;
    std::vector<int32_t> sequenceId;
    std::vector<int32_t> sequenceStart;
    std::vector<int32_t> sequenceLength;
    std::vector<int32_t> outputStart;

    void resize(int32_t outputs, std::size_t blocks, bool table) {
        const auto resize_to = [](auto &buffer, std::size_t size) {
            if (size > buffer.capacity()) buffer.reserve(size);
            buffer.resize(size);
        };
        if (table) {
            resize_to(outputStart, blocks);
        } else {
            resize_to(centerIndex, static_cast<std::size_t>(outputs));
            resize_to(fractionalPhase, static_cast<std::size_t>(outputs));
        }
        if (blocks) {
            resize_to(sequenceId, static_cast<std::size_t>(outputs));
            resize_to(sequenceStart, blocks);
            resize_to(sequenceLength, blocks);
        }
    }
};

template<typename T>
SampleGrid<T> &sample_grid(SampleGrid<T> &local, int32_t outputs, std::size_t blocks, bool table) {
    thread_local SampleGrid<T> reusable;
    auto &scratch = outputs > kMaxRetainedOutputs ? local : reusable;
    scratch.resize(outputs, blocks, table);
    return scratch;
}

template<typename T>
void fill_fixed_grid(SampleGrid<T> &grid, const RationalRate &rate, int32_t start, int32_t len,
                     int32_t offset, int32_t count) {
    const double lastPhase = std::nextafter(T(1), T(0));
    for (int32_t o = 0; o < count; ++o) {
        int32_t center;
        double fractionalPhase;
        if (rate.num) {
            const int64_t pos = int64_t(o) * rate.den;
            center = static_cast<int32_t>(pos / rate.num);
            fractionalPhase = (pos % rate.num) / static_cast<double>(rate.num);
        } else {
            center = std::min(static_cast<int32_t>(o / rate.ratio), len - 1);
            const auto residual = [&](int32_t i) {
                return std::fma(-static_cast<double>(i), rate.ratio, static_cast<double>(o));
            };
            double rem = residual(center);
            if (rem < 0) {
                rem = residual(--center);
            } else if (rem >= rate.ratio && center + 1 < len && residual(center + 1) >= 0) {
                rem = residual(++center);
            }
            fractionalPhase = std::clamp(rem / rate.ratio, 0.0, lastPhase);
        }
        grid.centerIndex[offset + o] = start + center;
        grid.fractionalPhase[offset + o] = static_cast<T>(fractionalPhase);
    }
}

template<bool Varlen, typename T>
void fill_variable_grid(SampleGrid<T> &grid, const T *ratios, int32_t start, int32_t len,
                        int32_t seq = 0, int32_t offset = 0) {
    const double lastPhase = std::nextafter(1.0, 0.0);
    PhaseAccumulator acc;
    int32_t o = 0;
    for (int32_t i = 0; i < len; ++i) {
        const double r = ratios[start + i];
        const double base = acc.cur;
        const double end = acc.advance(r);
        if (o >= end) continue;

        const double invR = 1.0 / r;
        do {
            const double fractionalPhase = o <= base ? 0.0 : (o - base) * invR;
            grid.centerIndex[offset + o] = start + i;
            grid.fractionalPhase[offset + o] = static_cast<T>(std::min(fractionalPhase, lastPhase));
            if constexpr (Varlen) grid.sequenceId[offset + o] = seq;
        } while (++o < end);
    }
}

using OutputLayout = std::pair<std::size_t, std::vector<std::size_t>>;

// Use the same per-sequence clock for planning and execution.
template<typename Count>
OutputLayout output_layout(const char *op, std::size_t length, std::span<const std::size_t> indices,
                           Count count) {
    if (indices.empty()) return {static_cast<std::size_t>(count(0, length)), {}};
    std::vector<std::size_t> starts(indices.size());
    int64_t total = 0;
    for (std::size_t c = 0; c < indices.size(); ++c) {
        const auto end = c + 1 < indices.size() ? indices[c + 1] : length;
        starts[c] = static_cast<std::size_t>(total);
        total += count(indices[c], end - indices[c]);
        if (total > kMaxIndex) invalid(op, "total outputs exceed INT32_MAX");
    }
    return {static_cast<std::size_t>(total), std::move(starts)};
}

template<Sample T>
OutputLayout plan(const char *op, std::size_t length, std::span<const std::size_t> indices,
                  const RationalRate *rate, std::span<const T> ratios) {
    return output_layout(op, length, indices, [&](std::size_t start, std::size_t size) {
        if (rate) return rate->output_count(op, size);
        return variable_output_count(op, ratios.data() + start, static_cast<int32_t>(size));
    });
}

template<Sample T>
void run_sinc(runtime::CallContext<T> &ctx, const RationalRate *rate, std::span<const T> ratios,
              int32_t taps, int32_t padding) {
    const auto indices = ctx.indices();
    const auto n = ctx.input_size();
    auto [size, starts] = plan(kOp, n, indices, rate, ratios);
    const auto count = static_cast<int32_t>(size);
    const auto outputStarts = ctx.set_output_indices(std::move(starts));
    auto &out = ctx.ensure_output(count);

    const bool table = rate && rate->uses_polyphase_table(taps);
    const auto blocks = ctx.is_multi_sequence() ? indices.size() : 0;
    SampleGrid<T> local;
    auto &grid = sample_grid(local, count, blocks, table);
    if (!blocks && !table) {
        if (rate)
            fill_fixed_grid(grid, *rate, 0, n, 0, count);
        else
            fill_variable_grid<false>(grid, ratios.data(), 0, n);
    }
    for (std::size_t c = 0; c < blocks; ++c) {
        const auto start = static_cast<int32_t>(indices[c]);
        const auto end = c + 1 < blocks ? static_cast<int32_t>(indices[c + 1]) : n;
        const auto offset = static_cast<int32_t>(outputStarts[c]);
        const auto limit = c + 1 < blocks ? static_cast<int32_t>(outputStarts[c + 1]) : count;
        grid.sequenceStart[c] = start;
        grid.sequenceLength[c] = end - start;
        if (rate) {
            if (table)
                grid.outputStart[c] = offset;
            else
                fill_fixed_grid(grid, *rate, start, end - start, offset, limit - offset);
            std::fill(grid.sequenceId.begin() + offset, grid.sequenceId.begin() + limit,
                      static_cast<int32_t>(c));
        } else {
            fill_variable_grid<true>(grid, ratios.data(), start, end - start, static_cast<int32_t>(c),
                                     offset);
        }
    }

    if (table) {
        auto weights = impl::cached_polyphase_table<T>(taps, rate->num);
        const auto divider = detail::make_divider(static_cast<std::uint32_t>(rate->num));
        auto submit = [&](auto selector, auto &&...batch) {
            ctx.enqueue(out, selector, weights, padding, count, rate->den, divider.magic, divider.shift,
                        batch...);
        };
        if (blocks)
            submit(kernels::interp_table_varlen<T>, ctx.host_buffer(grid.sequenceStart),
                   ctx.host_buffer(grid.sequenceLength), ctx.host_buffer(grid.sequenceId),
                   ctx.host_buffer(grid.outputStart));
        else
            submit(kernels::interp_table<T>);
    } else {
        auto weights = impl::cached_farrow_weights<T>(taps);
        auto submit = [&](auto selector, auto &&...batch) {
            ctx.enqueue(out, selector, weights.coef, padding, weights.normalization,
                        ctx.host_buffer(grid.centerIndex), ctx.host_buffer(grid.fractionalPhase),
                        batch...);
        };
        if (blocks)
            submit(kernels::interp_farrow_varlen<T>, ctx.host_buffer(grid.sequenceStart),
                   ctx.host_buffer(grid.sequenceLength), ctx.host_buffer(grid.sequenceId));
        else
            submit(kernels::interp_farrow<T>);
    }
}

template<Signal S, typename Dst, typename Rate>
decltype(auto) resample(const S &x, Dst dst, const Rate &rate, std::size_t taps, Padding padding,
                        std::optional<Backend> backend) {
    const Buffer<typename S::value_type> *alias = nullptr;
    if constexpr (Signal<Rate>) alias = &runtime::samples(rate);
    return runtime::run_resizing<S>(kOp, x, dst, backend, alias, [&](auto &ctx) {
        const auto tapCount = validate_taps(kOp, taps);
        const auto mode = validate_padding(kOp, static_cast<int>(padding));
        if constexpr (Signal<Rate>) {
            run_sinc(ctx, nullptr, ctx.require_host_input(rate, "ratios").span(), tapCount, mode);
        } else {
            const RationalRate fixed(kOp, rate);
            run_sinc(ctx, &fixed, {}, tapCount, mode);
        }
    });
}
}  // namespace

std::size_t calc_output_length(std::size_t inputLength, double ratio) {
    return RationalRate(kOutLenOp, ratio).output_count(kOutLenOp, inputLength);
}

std::size_t calc_input_length(std::size_t outputs, double ratio) {
    return RationalRate(kInLenOp, ratio).required_input_count(outputs);
}

template<Sample T> std::size_t calc_output_length(const Buffer<T> &ratios) {
    const auto values = runtime::require_host_span(kOutLenOp, "ratios", ratios);
    return variable_output_count(kOutLenOp, values.data(), static_cast<int32_t>(values.size()));
}

template<Sample T> std::size_t calc_input_length(const Buffer<T> &ratios, std::size_t outputs) {
    const auto values = runtime::require_host_span(kInLenOp, "ratios", ratios);
    if (!outputs || outputs > static_cast<std::size_t>(kMaxIndex))
        invalid(kInLenOp, "outputs must be in [1, INT32_MAX]");
    const double needed = static_cast<double>(outputs - 1);
    PhaseAccumulator acc;
    std::size_t found = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double cur = acc.checked_advance(kInLenOp, values[i]);
        if (!found && cur > needed) found = i + 1;
    }
    acc.output_count(kInLenOp);
    if (!found) invalid(kInLenOp, "ratios do not produce enough outputs");
    return found;
}

OutputLayout calc_output_length(std::size_t inputLength, double ratio,
                                const std::vector<std::size_t> &indices) {
    if (!inputLength || inputLength > static_cast<std::size_t>(kMaxIndex))
        invalid(kOutLenOp, "input length must be in [1, INT32_MAX]");
    detail::require_indices(kOutLenOp, indices, static_cast<int32_t>(inputLength));
    const RationalRate rate(kOutLenOp, ratio);
    return output_layout(kOutLenOp, inputLength, indices,
                         [&](std::size_t, std::size_t n) { return rate.output_count(kOutLenOp, n); });
}

template<Sample T>
OutputLayout calc_output_length(const Buffer<T> &ratios, const std::vector<std::size_t> &indices) {
    const auto values = runtime::require_host_span(kOutLenOp, "ratios", ratios);
    detail::require_indices(kOutLenOp, indices, static_cast<int32_t>(values.size()));
    return plan(kOutLenOp, values.size(), indices, nullptr, values);
}

template<Sample T> OutputLayout calc_output_length(const PackedBuffer<T> &ratios) {
    return calc_output_length(ratios.buffer(), ratios.indices());
}

#define VDSP_INSTANTIATE_INTERP_HELPERS(T)                                                             \
    template std::size_t calc_output_length<T>(const Buffer<T> &);                                     \
    template std::size_t calc_input_length<T>(const Buffer<T> &, std::size_t);                         \
    template std::pair<std::size_t, std::vector<std::size_t>> calc_output_length<T>(                   \
        const Buffer<T> &, const std::vector<std::size_t> &);                                          \
    template std::pair<std::size_t, std::vector<std::size_t>> calc_output_length<T>(                   \
        const PackedBuffer<T> &);

VDSP_INSTANTIATE_INTERP_HELPERS(float)
VDSP_INSTANTIATE_INTERP_HELPERS(double)

#undef VDSP_INSTANTIATE_INTERP_HELPERS

template<Signal S>
S sinc(const S &x, double ratio, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    return resample(x, nullptr, ratio, taps, padding, backend);
}

template<Signal S>
S &sinc_into(S &dst, const S &x, double ratio, std::size_t taps, Padding padding,
             std::optional<Backend> backend) {
    return resample(x, &dst, ratio, taps, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S sinc(const S &x, const C &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    return resample(x, nullptr, ratios, taps, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &sinc_into(S &dst, const S &x, const C &ratios, std::size_t taps, Padding padding,
             std::optional<Backend> backend) {
    return resample(x, &dst, ratios, taps, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(sinc);
VDSP_INSTANTIATE_SIGNAL(sinc_into);
VDSP_INSTANTIATE_CONTROL(sinc);
VDSP_INSTANTIATE_CONTROL(sinc_into);

}  // namespace vdsp::interp
