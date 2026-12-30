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
#include <type_traits>
#include <utility>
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
    if (padding < int(Padding::ZeroPad) || padding > int(Padding::CircularPad))
        invalid(op, "invalid padding mode");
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
// - Grid-based kernels populate centerIndex and fractionalPhase in [0, 1) for every output sample.
// - CPU polynomial batches map each sequence to its output length.
// - Other batches map each output to its sequence.
template<typename T> struct SampleGrid {
    std::vector<int32_t> centerIndex;
    std::vector<T> fractionalPhase;
    std::vector<int32_t> sequenceMap;
    std::vector<int32_t> sequenceStart;
    std::vector<int32_t> sequenceLength;
    std::vector<int32_t> outputStart;

    void resize(int32_t outputs, std::size_t blocks, bool direct, bool poly, bool bySequence) {
        const auto resize_to = [](auto &buffer, std::size_t size) {
            if (size > buffer.capacity()) buffer.reserve(size);
            buffer.resize(size);
        };
        if (direct || poly) resize_to(outputStart, blocks);
        if (!direct) {
            resize_to(centerIndex, static_cast<std::size_t>(outputs));
            resize_to(fractionalPhase, static_cast<std::size_t>(outputs));
        }
        if (blocks) {
            resize_to(sequenceMap, bySequence ? blocks : static_cast<std::size_t>(outputs));
            resize_to(sequenceStart, blocks);
            resize_to(sequenceLength, blocks);
        }
    }
};

template<typename T>
SampleGrid<T> &sample_grid(SampleGrid<T> &local, int32_t outputs, std::size_t blocks,
                           bool direct, bool poly, bool bySequence) {
    thread_local SampleGrid<T> reusable;
    auto &scratch = outputs > kMaxRetainedOutputs ? local : reusable;
    scratch.resize(outputs, blocks, direct, poly, bySequence);
    return scratch;
}

template<typename T>
void fill_padded_row(T *dst, const T *src, int32_t n, int32_t taps, int32_t rowLength,
                     int32_t padding) {
    const int64_t left = (taps - 1) / 2;
    const int64_t right = taps / 2;
    std::copy(src, src + n, dst + left);
    const auto pad_value = [&](int64_t p) -> T {
        switch (static_cast<Padding>(padding)) {
        case Padding::ZeroPad: return T(0);
        case Padding::ClampPad: return src[static_cast<std::size_t>(std::clamp<int64_t>(p, 0, n - 1))];
        case Padding::ReflectPad: {
            const int64_t period = std::max<int64_t>(2 * (int64_t(n) - 1), 1);
            const int64_t dist = p < 0 ? -p : p;
            const int64_t rem = dist % period;
            return src[static_cast<std::size_t>(std::min(rem, period - rem))];
        }
        default: {
            int64_t rem = p % n;
            if (rem < 0) rem += n;
            return src[static_cast<std::size_t>(rem)];
        }
        }
    };
    for (int64_t p = -left; p < 0; ++p)
        dst[static_cast<std::size_t>(p + left)] = pad_value(p);
    for (int64_t p = n; p < int64_t(n) + right; ++p)
        dst[static_cast<std::size_t>(p + left)] = pad_value(p);
    std::fill(dst + (n + taps - 1), dst + rowLength, T(0));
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
            if constexpr (Varlen) grid.sequenceMap[offset + o] = seq;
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

enum class Method { Sinc, Linear, Cubic, Decimate, Upsample };

std::size_t integer_length(const char *op, std::size_t n, std::size_t factor, bool up) {
    if (!n || n > kMaxIndex) invalid(op, "input length must be in [1, INT32_MAX]");
    if (!factor || factor > kMaxIndex) invalid(op, "factor must be in [1, INT32_MAX]");
    if (!up) return 1 + (n - 1) / factor;
    if (n > kMaxIndex / factor) invalid(op, "output length exceeds INT32_MAX");
    return n * factor;
}

OutputLayout integer_layout(const char *op, std::size_t n, std::size_t factor, bool up,
                            std::span<const std::size_t> indices) {
    const auto length = integer_length(op, n, factor, up);
    if (indices.empty()) return {length, {}};
    if (up) {
        std::vector<std::size_t> starts(indices.begin(), indices.end());
        for (auto &start : starts) start *= factor;
        return {length, std::move(starts)};
    }
    return output_layout(op, n, indices,
                         [&](std::size_t, std::size_t size) { return 1 + (size - 1) / factor; });
}

// Use rectangular storage only for balanced batches. Bound both temporaries,
// including the tap halo, before computing the dense output product.
template<Sample T>
bool upsample_cpu(runtime::CallContext<T> &ctx, Halide::Runtime::Buffer<T> &out,
                  std::span<const T> input, int32_t taps, int32_t padding, int32_t factor) {
    const auto n = ctx.input_size();
    const auto starts = ctx.indices();
    if (!ctx.is_multi_sequence()) {
        // factor >= 2 and n * factor <= INT32_MAX, so the halo fits as well.
        const int32_t row = n + taps - 1;
        auto padded = ctx.template scratch_buffer<T>(row);
        fill_padded_row(padded.data(), input.data(), n, taps, row, padding);
        auto weights = impl::cached_filter<T>(impl::Filter::Upsample, taps, factor);
        Halide::Runtime::Buffer<T> view(out.data(), factor, n);
        ctx.enqueue(view, kernels::interp_upsample<T>, weights, padded);
        return true;
    }

    const auto length = [&](std::size_t c) {
        const auto end = c + 1 < starts.size() ? starts[c + 1] : input.size();
        return static_cast<int32_t>(end - starts[c]);
    };
    int32_t longest = 0;
    for (std::size_t c = 0; c < starts.size(); ++c) longest = std::max(longest, length(c));
    constexpr int32_t alignment = impl::kUpsampleVectorBytes / sizeof(T);
    constexpr int64_t maxExpansion = 2;
    constexpr int64_t maxBufferBytes = 64 * 1024 * 1024;
    constexpr int64_t maxBufferSamples = maxBufferBytes / sizeof(T);
    const int32_t width = (longest + alignment - 1) / alignment * alignment;
    const int32_t row = width + taps - 1;
    const auto blocks = static_cast<int32_t>(starts.size());
    const auto denseSamples = int64_t(blocks) * width;
    // Use the packed table kernel if either scratch buffer exceeds its limit.
    if (denseSamples > maxExpansion * n || denseSamples > maxBufferSamples / factor ||
        int64_t(blocks) * row > maxBufferSamples)
        return false;

    auto padded = ctx.template scratch_buffer<T>(row, blocks);
    auto denseOutput = ctx.template scratch_buffer<T>(factor * width, blocks);
    for (std::size_t c = 0; c < starts.size(); ++c)
        fill_padded_row(padded.data() + c * row, input.data() + starts[c], length(c),
                        taps, row, padding);
    auto weights = impl::cached_filter<T>(impl::Filter::Upsample, taps, factor);
    Halide::Runtime::Buffer<T> view(denseOutput.data(), factor, width, blocks);
    ctx.enqueue(view, kernels::interp_upsample_varlen<T>, weights, padded);
    for (std::size_t c = 0; c < starts.size(); ++c)
        std::copy_n(denseOutput.data() + c * width * factor, length(c) * factor,
                    out.data() + starts[c] * factor);
    return true;
}

template<Sample T>
void run_resampler(runtime::CallContext<T> &ctx, Method method, OutputLayout layout,
                   int32_t taps, int32_t padding, const RationalRate *rate = nullptr,
                   std::span<const T> ratios = {}, int32_t factor = 1,
                   std::span<const T> input = {}) {
    const auto indices = ctx.indices();
    const auto n = ctx.input_size();
    auto &[size, starts] = layout;
    const bool polynomial = method == Method::Linear || method == Method::Cubic;
    const bool integer = method == Method::Upsample || method == Method::Decimate;
    const bool direct = integer ||
                        (rate && (polynomial ? rate->num != 0 : rate->uses_polyphase_table(taps)));
    const auto count = static_cast<int32_t>(size);
    const auto outputStarts = ctx.set_output_indices(std::move(starts));
    auto &out = ctx.ensure_output(count);

    if (method == Method::Upsample && factor > 1 && ctx.is_cpu() &&
        upsample_cpu(ctx, out, input, taps, padding, factor))
        return;

    const auto blocks = ctx.is_multi_sequence() ? indices.size() : 0;
    const bool bySequence = polynomial && ctx.is_cpu();
    SampleGrid<T> local;
    auto &grid = direct && !blocks ? local :
                 sample_grid(local, count, blocks, direct, polynomial, bySequence);
    if (!blocks && !direct) {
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
        if (direct || polynomial) grid.outputStart[c] = offset;
        if (bySequence) grid.sequenceMap[c] = limit - offset;
        if (direct || rate) {
            if (!direct) fill_fixed_grid(grid, *rate, start, end - start, offset, limit - offset);
            if (!bySequence)
                std::fill(grid.sequenceMap.begin() + offset, grid.sequenceMap.begin() + limit,
                          static_cast<int32_t>(c));
        } else if (bySequence) {
            fill_variable_grid<false>(grid, ratios.data(), start, end - start, 0, offset);
        } else {
            fill_variable_grid<true>(grid, ratios.data(), start, end - start, static_cast<int32_t>(c),
                                     offset);
        }
    }

    // Only packed calls need sequence metadata. Direct clocks and grid interpolation use output starts.
    const auto submit = [&](auto withStarts, auto single, auto packed, auto &&...args) {
        if (!blocks) {
            ctx.enqueue(out, single, args...);
        } else {
            const auto batch = [&](auto &&...extra) {
                ctx.enqueue(out, packed, args..., ctx.host_buffer(grid.sequenceStart),
                            ctx.host_buffer(grid.sequenceLength), ctx.host_buffer(grid.sequenceMap),
                            extra...);
            };
            if constexpr (decltype(withStarts)::value)
                batch(ctx.host_buffer(grid.outputStart));
            else
                batch();
        }
    };

    if (method == Method::Decimate && factor > 1) {
        auto weights = impl::cached_filter<T>(impl::Filter::Decimate, taps, factor);
        submit(std::true_type{}, kernels::interp_decimate<T>, kernels::interp_decimate_varlen<T>,
               weights, padding, count, factor);
    } else if (direct) {
        const int32_t num = integer ? factor : rate->num;
        const int32_t den = integer ? 1 : rate->den;
        const auto divider = detail::make_divider(static_cast<std::uint32_t>(num));
        if (polynomial) {
            submit(std::true_type{}, kernels::interp_polynomial<T>, kernels::interp_polynomial_varlen<T>,
                   padding, int32_t(method == Method::Cubic), num, count, den, divider.magic,
                   divider.shift);
        } else {
            const auto filter = integer ? impl::Filter::Upsample : impl::Filter::Sinc;
            auto weights = impl::cached_filter<T>(filter, taps, num);
            submit(std::true_type{}, kernels::interp_table<T>, kernels::interp_table_varlen<T>,
                   weights, padding, count, den, divider.magic, divider.shift);
        }
    } else if (polynomial) {
        submit(std::true_type{}, kernels::interp_grid<T>, kernels::interp_grid_varlen<T>, padding,
               int32_t(method == Method::Cubic), ctx.host_buffer(grid.centerIndex),
               ctx.host_buffer(grid.fractionalPhase));
    } else {
        auto weights = impl::cached_farrow_weights<T>(taps);
        submit(std::false_type{}, kernels::interp_farrow<T>, kernels::interp_farrow_varlen<T>,
               weights.coef, padding, weights.normalization, ctx.host_buffer(grid.centerIndex),
               ctx.host_buffer(grid.fractionalPhase));
    }
}

template<Signal S, typename Dst, typename Rate>
decltype(auto) resample(Method method, const S &x, Dst dst, const Rate &rate, std::size_t taps,
                        Padding padding, std::optional<Backend> backend) {
    const auto op = method == Method::Linear ? "interp::linear" :
                    method == Method::Cubic ? "interp::cubic" : kOp;
    const Buffer<typename S::value_type> *alias = nullptr;
    if constexpr (Signal<Rate>) alias = &runtime::samples(rate);
    return runtime::run_resizing<S>(op, x, dst, backend, alias, [&](auto &ctx) {
        const auto tapCount = validate_taps(op, taps);
        const auto mode = validate_padding(op, static_cast<int>(padding));
        const auto run = [&](const RationalRate *fixed, std::span<const typename S::value_type> ratios) {
            auto layout = plan(op, ctx.input_size(), ctx.indices(), fixed, ratios);
            run_resampler(ctx, method, std::move(layout), tapCount, mode, fixed, ratios);
        };
        if constexpr (Signal<Rate>) {
            run(nullptr, ctx.require_host_input(rate, "ratios").span());
        } else {
            const RationalRate fixed(op, rate);
            run(&fixed, {});
        }
    });
}

template<Signal S, typename Dst>
decltype(auto) convert_rate(Method method, const S &x, Dst dst, std::size_t factor,
                            std::size_t taps, Padding padding, std::optional<Backend> backend) {
    const bool up = method == Method::Upsample;
    const auto op = up ? "interp::upsample" : "interp::decimate";
    return runtime::run_resizing<S>(op, x, dst, backend, nullptr, [&](auto &ctx) {
        const auto tapCount = validate_taps(op, taps);
        const auto mode = validate_padding(op, static_cast<int>(padding));
        auto layout = integer_layout(op, ctx.input_size(), factor, up, ctx.indices());
        const auto product = int64_t(tapCount) * static_cast<int64_t>(factor);
        if (up && product > impl::kMaxTableValues) invalid(op, "table exceeds 4000000 values");
        const auto half = product / 2 - (tapCount % 2 == 0);
        if (!up && 2 * half + 1 > impl::kMaxTaps) invalid(op, "FIR exceeds 16384 taps");
        std::span<const typename S::value_type> input;
        if (up && ctx.is_cpu()) input = runtime::samples(x).span();
        run_resampler(ctx, method, std::move(layout), tapCount, mode, nullptr, {},
                      static_cast<int32_t>(factor), input);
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
    return resample(Method::Sinc, x, nullptr, ratio, taps, padding, backend);
}

template<Signal S>
S &sinc_into(S &dst, const S &x, double ratio, std::size_t taps, Padding padding,
             std::optional<Backend> backend) {
    return resample(Method::Sinc, x, &dst, ratio, taps, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S sinc(const S &x, const C &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    return resample(Method::Sinc, x, nullptr, ratios, taps, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &sinc_into(S &dst, const S &x, const C &ratios, std::size_t taps, Padding padding,
             std::optional<Backend> backend) {
    return resample(Method::Sinc, x, &dst, ratios, taps, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(sinc);
VDSP_INSTANTIATE_SIGNAL(sinc_into);
VDSP_INSTANTIATE_CONTROL(sinc);
VDSP_INSTANTIATE_CONTROL(sinc_into);

template<Signal S>
S linear(const S &x, double ratio, Padding padding, std::optional<Backend> backend) {
    return resample(Method::Linear, x, nullptr, ratio, 2, padding, backend);
}

template<Signal S>
S &linear_into(S &dst, const S &x, double ratio, Padding padding,
               std::optional<Backend> backend) {
    return resample(Method::Linear, x, &dst, ratio, 2, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S linear(const S &x, const C &ratios, Padding padding, std::optional<Backend> backend) {
    return resample(Method::Linear, x, nullptr, ratios, 2, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &linear_into(S &dst, const S &x, const C &ratios, Padding padding,
               std::optional<Backend> backend) {
    return resample(Method::Linear, x, &dst, ratios, 2, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(linear);
VDSP_INSTANTIATE_SIGNAL(linear_into);
VDSP_INSTANTIATE_CONTROL(linear);
VDSP_INSTANTIATE_CONTROL(linear_into);

template<Signal S>
S cubic(const S &x, double ratio, Padding padding, std::optional<Backend> backend) {
    return resample(Method::Cubic, x, nullptr, ratio, 4, padding, backend);
}

template<Signal S>
S &cubic_into(S &dst, const S &x, double ratio, Padding padding,
              std::optional<Backend> backend) {
    return resample(Method::Cubic, x, &dst, ratio, 4, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S cubic(const S &x, const C &ratios, Padding padding, std::optional<Backend> backend) {
    return resample(Method::Cubic, x, nullptr, ratios, 4, padding, backend);
}

template<Signal S, CompatibleBuffer<S> C>
S &cubic_into(S &dst, const S &x, const C &ratios, Padding padding,
              std::optional<Backend> backend) {
    return resample(Method::Cubic, x, &dst, ratios, 4, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(cubic);
VDSP_INSTANTIATE_SIGNAL(cubic_into);
VDSP_INSTANTIATE_CONTROL(cubic);
VDSP_INSTANTIATE_CONTROL(cubic_into);

std::size_t calc_decimate_output_length(std::size_t inputLength, std::size_t factor) {
    return integer_length("interp::calc_decimate_output_length", inputLength, factor, false);
}

OutputLayout calc_decimate_output_length(std::size_t inputLength, std::size_t factor,
                                         const std::vector<std::size_t> &indices) {
    constexpr auto op = "interp::calc_decimate_output_length";
    if (inputLength > kMaxIndex) invalid(op, "input length exceeds INT32_MAX");
    detail::require_indices(op, indices, static_cast<int32_t>(inputLength));
    return integer_layout(op, inputLength, factor, false, indices);
}

template<Signal S>
S decimate(const S &x, std::size_t factor, std::size_t taps, Padding padding,
           std::optional<Backend> backend) {
    return convert_rate(Method::Decimate, x, nullptr, factor, taps, padding, backend);
}

template<Signal S>
S &decimate_into(S &dst, const S &x, std::size_t factor, std::size_t taps, Padding padding,
                 std::optional<Backend> backend) {
    return convert_rate(Method::Decimate, x, &dst, factor, taps, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(decimate);
VDSP_INSTANTIATE_SIGNAL(decimate_into);

std::size_t calc_upsample_output_length(std::size_t inputLength, std::size_t factor) {
    return integer_length("interp::calc_upsample_output_length", inputLength, factor, true);
}

OutputLayout calc_upsample_output_length(std::size_t inputLength, std::size_t factor,
                                         const std::vector<std::size_t> &indices) {
    constexpr auto op = "interp::calc_upsample_output_length";
    if (inputLength > kMaxIndex) invalid(op, "input length exceeds INT32_MAX");
    detail::require_indices(op, indices, static_cast<int32_t>(inputLength));
    return integer_layout(op, inputLength, factor, true, indices);
}

template<Signal S>
S upsample(const S &x, std::size_t factor, std::size_t taps, Padding padding,
           std::optional<Backend> backend) {
    return convert_rate(Method::Upsample, x, nullptr, factor, taps, padding, backend);
}

template<Signal S>
S &upsample_into(S &dst, const S &x, std::size_t factor, std::size_t taps, Padding padding,
                 std::optional<Backend> backend) {
    return convert_rate(Method::Upsample, x, &dst, factor, taps, padding, backend);
}

VDSP_INSTANTIATE_SIGNAL(upsample);
VDSP_INSTANTIATE_SIGNAL(upsample_into);

}  // namespace vdsp::interp
