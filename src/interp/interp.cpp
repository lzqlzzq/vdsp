#include "farrow.hpp"
#include "op.hpp"
#include "polyphase.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#include "utils/divider.hpp"
#include "utils/validation.hpp"
#include "vdsp/interp.hpp"
#if VDSP_USE_JIT
#include "pipeline.hpp"
#include "runtime/jit.hpp"
#else
#include "interp_kernels.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp::detail {

namespace {
using Halide::Runtime::Buffer;
namespace impl = vdsp::detail::interp;
using impl::Mode;

constexpr int32_t kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr int32_t kMaxRetainedOutputs = 4 * 1024 * 1024;
constexpr const char *kSingleOp = "interp::sinc";
constexpr const char *kPackedOp = "interp::sinc";
constexpr const char *kOutLenOp = "interp::calc_output_length";
constexpr const char *kInLenOp = "interp::calc_input_length";

int32_t validatePadding(const char *op, std::uint8_t padding) {
    if (padding > 3) invalid(op, "invalid padding mode");
    return static_cast<int32_t>(padding);
}

int32_t validateTaps(const char *op, std::size_t taps) {
    if (taps < impl::kMinTaps || taps > impl::kMaxTaps) {
        invalid(op, "taps must be in [2, 16384]");
    }
    return static_cast<int32_t>(taps);
}

template<typename T>
int32_t requireHostRatios(const char *op, const BufferStorage *ratios) {
    if (!ratios) invalid(op, "missing ratios buffer");
    const int32_t n = require_1d_buffer(op, "ratios", *ratios->halide.raw_buffer(), halide_type_of<T>());
    runtime::require_host(op, "ratios", *ratios->halide.raw_buffer());
    return n;
}

struct FixedClock {
    double ratio;
    int32_t p = 0, q = 0;

    FixedClock(const char *op, double rate) : ratio(rate) {
        if (!(rate > 0 && std::isfinite(rate))) invalid(op, "ratio must be finite and positive");
        int32_t prevP = 0, prevQ = 1, num = 1, den = 0;
        while (rate < impl::kMaxFactor + 1) {
            const int32_t a = static_cast<int32_t>(rate);
            const int32_t nextP = a * num + prevP, nextQ = a * den + prevQ;
            if (nextP > impl::kMaxFactor || nextQ > impl::kMaxFactor) break;
            if (static_cast<double>(nextP) / nextQ == ratio) {
                p = nextP;
                q = nextQ;
                break;
            }
            if (rate == a) break;
            rate = 1.0 / (rate - a);
            prevP = num;
            prevQ = den;
            num = nextP;
            den = nextQ;
        }
    }

    int32_t count(const char *op, std::size_t n) const {
        if (!n || n > static_cast<std::size_t>(kMaxIndex)) {
            invalid(op, "input length must be in [1, INT32_MAX]");
        }
        if (p) {
            const auto m = (static_cast<int64_t>(n) * p + q - 1) / q;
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

    std::size_t prefix(std::size_t m) const {
        if (!m || m > static_cast<std::size_t>(kMaxIndex)) {
            invalid(kInLenOp, "outputs must be in [1, INT32_MAX]");
        }
        if (p) {
            const auto n = (static_cast<int64_t>(m) - 1) * q / p + 1;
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

    bool usesTable(int32_t taps) const {
        return p && int64_t(p) * taps <= impl::kMaxTableValues;
    }
};

struct NeumaierAcc {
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

    double checkedAdvance(const char *op, double r) {
        if (!std::isfinite(r) || r <= 0.0 || r > kMaxIndex) {
            invalid(op, "ratios must be finite, positive and at most INT32_MAX");
        }
        return advance(r);
    }

    int32_t count(const char *op) const {
        if (!(cur > 0.0 && cur <= kMaxIndex)) {
            invalid(op, "output length exceeds INT32_MAX");
        }
        return static_cast<int32_t>(std::ceil(cur));
    }
};

template<typename T>
int32_t outputCount(const char *op, const T *ratios, int32_t n) {
    NeumaierAcc acc;
    for (int32_t i = 0; i < n; ++i) {
        acc.checkedAdvance(op, ratios[i]);
    }
    return acc.count(op);
}

template<typename T>
struct HostScratch {
    std::vector<int32_t> idx;
    std::vector<T> phase;
    std::vector<int32_t> seqId;
    std::vector<int32_t> seqStart;
    std::vector<int32_t> seqLen;
    std::vector<int32_t> outStart;

    void resize(int32_t outputs, std::size_t blocks, bool table) {
        const auto resizeTo = [](auto &buffer, std::size_t size) {
            if (size > buffer.capacity()) buffer.reserve(size);
            buffer.resize(size);
        };
        if (table) {
            resizeTo(outStart, blocks);
        } else {
            resizeTo(idx, static_cast<std::size_t>(outputs));
            resizeTo(phase, static_cast<std::size_t>(outputs));
        }
        if (blocks) {
            resizeTo(seqId, static_cast<std::size_t>(outputs));
            resizeTo(seqStart, blocks);
            resizeTo(seqLen, blocks);
        }
    }
};

template<typename T>
HostScratch<T> &scratchFor(HostScratch<T> &local, int32_t outputs, std::size_t blocks = 0,
                           bool table = false) {
    thread_local HostScratch<T> reusable;
    auto &scratch = outputs > kMaxRetainedOutputs ? local : reusable;
    scratch.resize(outputs, blocks, table);
    return scratch;
}

template<typename T>
void fillFixedGrid(HostScratch<T> &grid, const FixedClock &clock, int32_t start, int32_t len,
                   int32_t offset, int32_t count) {
    const double lastPhase = std::nextafter(T(1), T(0));
    for (int32_t o = 0; o < count; ++o) {
        int32_t center;
        double phase;
        if (clock.p) {
            const int64_t pos = int64_t(o) * clock.q;
            center = static_cast<int32_t>(pos / clock.p);
            phase = (pos % clock.p) / static_cast<double>(clock.p);
        } else {
            center = std::min(static_cast<int32_t>(o / clock.ratio), len - 1);
            const auto residual = [&](int32_t i) {
                return std::fma(-static_cast<double>(i), clock.ratio, static_cast<double>(o));
            };
            double rem = residual(center);
            if (rem < 0) {
                rem = residual(--center);
            } else if (rem >= clock.ratio && center + 1 < len && residual(center + 1) >= 0) {
                rem = residual(++center);
            }
            phase = std::clamp(rem / clock.ratio, 0.0, lastPhase);
        }
        grid.idx[offset + o] = start + center;
        grid.phase[offset + o] = static_cast<T>(phase);
    }
}

template<bool Varlen, typename T>
void fillGrid(HostScratch<T> &grid, const T *ratios, int32_t start, int32_t len, int32_t seq = 0,
              int32_t offset = 0) {
    const double lastPhase = std::nextafter(1.0, 0.0);
    NeumaierAcc acc;
    int32_t o = 0;
    for (int32_t i = 0; i < len; ++i) {
        const double r = ratios[start + i];
        const double base = acc.cur;
        const double end = acc.advance(r);
        if (o >= end) continue;

        const double invR = 1.0 / r;
        do {
            const double phase = o <= base ? 0.0 : (o - base) * invR;
            grid.idx[offset + o] = start + i;
            grid.phase[offset + o] = static_cast<T>(std::min(phase, lastPhase));
            if constexpr (Varlen) grid.seqId[offset + o] = seq;
        } while (++o < end);
    }
}

template<typename T>
Buffer<T> makeArgBuffer(std::vector<T> &data, Backend backend) {
    const auto extent = static_cast<int32_t>(data.size());
    if (backend == Backend::Cpu) {
        Buffer<T> view(data.data(), extent);
        view.set_host_dirty();
        return view;
    }
    Buffer<T> owned(extent);
    std::memcpy(owned.data(), data.data(), data.size() * sizeof(T));
    owned.set_host_dirty();
    return owned;
}

#if VDSP_USE_JIT
runtime::JitCache<std::tuple<Mode, bool, int>> interpCache;
#endif

template<Mode Kind, bool Varlen, typename T>
void enqueue_interp(vdsp::Buffer<T> &out, const vdsp::Buffer<T> &x, int32_t taps, int32_t padMode,
                    int32_t count, HostScratch<T> &grid, Backend backend, ExecutionFrame &frame,
                    const FixedClock *clock = nullptr) {
    constexpr const char *op = Varlen ? kPackedOp : kSingleOp;
    auto xHalide = x.storage()->template to_typed<T>();
#if VDSP_USE_JIT
    const auto fn = interpCache.get(op, backend, {Kind, Varlen, xHalide.type().bits},
                                    [](const auto &target) {
                                        return impl::compilePipeline(target, Halide::type_of<T>(),
                                                                     Kind, Varlen);
                                    });
#else
    const auto fn = [&] {
        if constexpr (Kind == Mode::Table) {
            if constexpr (Varlen)
                return generated::interp_table_varlen(backend, xHalide.type());
            else
                return generated::interp_table(backend, xHalide.type());
        } else {
            if constexpr (Varlen)
                return generated::interp_farrow_varlen(backend, xHalide.type());
            else
                return generated::interp_farrow(backend, xHalide.type());
        }
    }();
#endif

    const bool allocateOut = (out.storage() == nullptr);
    Buffer<T> outHalide = allocateOut ? Buffer<T>(count) : out.storage()->template to_typed<T>();

    const auto invokeKernel = [&](Buffer<T> &weights, auto... args) {
        const auto call = [&](auto... metadata) {
#if VDSP_USE_JIT
            runtime::enqueue(op, backend, outHalide, fn, xHalide, weights, padMode, args...,
                             metadata...);
#else
            runtime::enqueue(op, backend, outHalide, fn, runtime::raw(xHalide),
                             runtime::raw(weights), padMode, args..., metadata...);
#endif
        };
        if constexpr (Varlen) {
            auto starts = makeArgBuffer(grid.seqStart, backend);
            auto lengths = makeArgBuffer(grid.seqLen, backend);
            auto ids = makeArgBuffer(grid.seqId, backend);
            if constexpr (Kind == Mode::Farrow) {
#if VDSP_USE_JIT
                call(starts, lengths, ids);
#else
                call(runtime::raw(starts), runtime::raw(lengths), runtime::raw(ids));
#endif
            } else {
                auto offsets = makeArgBuffer(grid.outStart, backend);
#if VDSP_USE_JIT
                call(starts, lengths, ids, offsets);
#else
                call(runtime::raw(starts), runtime::raw(lengths), runtime::raw(ids),
                     runtime::raw(offsets));
#endif
                frame.retain(offsets);
            }
            frame.retain(starts);
            frame.retain(lengths);
            frame.retain(ids);
        } else {
            call();
        }
    };

    if constexpr (Kind == Mode::Table) {
        auto table = impl::cachedTable<T>(taps, clock->p);
        const auto divider = makeDivider(static_cast<std::uint32_t>(clock->p));
        invokeKernel(table, count, clock->q, divider.magic, divider.shift);
        frame.retain(table);
    } else {
        auto farrow = impl::cachedFarrowBuffers<T>(taps);
        auto idx = makeArgBuffer(grid.idx, backend);
        auto phase = makeArgBuffer(grid.phase, backend);
#if VDSP_USE_JIT
        invokeKernel(farrow.coef, farrow.den, idx, phase);
#else
        invokeKernel(farrow.coef, runtime::raw(farrow.den), runtime::raw(idx), runtime::raw(phase));
#endif
        frame.retain(farrow.coef);
        frame.retain(farrow.den);
        frame.retain(idx);
        frame.retain(phase);
    }

    if (backend == Backend::Cpu) {
        outHalide.set_device_dirty(false);
        outHalide.set_host_dirty(true);
    } else {
        outHalide.set_host_dirty(false);
        outHalide.set_device_dirty(true);
        frame.record_output(outHalide);
    }
    if (allocateOut) {
        out = BufferStorage::adopt_halide(std::move(outHalide));
    } else {
        out.storage()->update_from(outHalide);
    }
}

}  // namespace

template<Sample T>
std::int32_t InterpSincOp::plan_single(Backend backend, std::int32_t inLen,
                                       const InterpSincParams &params) {
    if (!backend_enabled(backend) || (backend != Backend::Cpu && !std::is_same_v<T, float>)) {
        invalid(kSingleOp, "GPU supports float only; select CPU for double");
    }
    validateTaps(kSingleOp, params.taps);
    validatePadding(kSingleOp, params.padding);
    if (!params.hasRatioBuffer) {
        return FixedClock(kSingleOp, params.ratio).count(kSingleOp, static_cast<std::size_t>(inLen));
    }
    if (requireHostRatios<T>(kSingleOp, params.ratios) != inLen) {
        invalid(kSingleOp, "x and ratios must have the same length");
    }
    const auto *r = reinterpret_cast<const T *>(params.ratios->halide.data());
    return outputCount(kSingleOp, r, inLen);
}

template<Sample T>
std::int32_t InterpSincOp::plan_packed(Backend backend, std::int32_t inLen,
                                       std::span<const std::size_t> inIndices,
                                       const InterpSincParams &params,
                                       std::vector<std::size_t> &outIndices) {
    if (!backend_enabled(backend) || (backend != Backend::Cpu && !std::is_same_v<T, float>)) {
        invalid(kPackedOp, "GPU supports float only; select CPU for double");
    }
    validateTaps(kPackedOp, params.taps);
    validatePadding(kPackedOp, params.padding);
    require_indices(kPackedOp, inIndices, inLen);

    const std::size_t blocks = inIndices.size();
    outIndices.resize(blocks);
    int64_t total = 0;

    if (!params.hasRatioBuffer) {
        const FixedClock clock(kPackedOp, params.ratio);
        for (std::size_t c = 0; c < blocks; ++c) {
            const std::size_t end = c + 1 < blocks ? inIndices[c + 1] : static_cast<std::size_t>(inLen);
            outIndices[c] = static_cast<std::size_t>(total);
            total += clock.count(kPackedOp, end - inIndices[c]);
            if (total > kMaxIndex) invalid(kPackedOp, "total outputs exceed INT32_MAX");
        }
    } else {
        if (requireHostRatios<T>(kPackedOp, params.ratios) != inLen) {
            invalid(kPackedOp, "x and ratios must have the same length");
        }
        const auto *r = reinterpret_cast<const T *>(params.ratios->halide.data());
        for (std::size_t c = 0; c < blocks; ++c) {
            const std::size_t end = c + 1 < blocks ? inIndices[c + 1] : static_cast<std::size_t>(inLen);
            const auto len = static_cast<int32_t>(end - inIndices[c]);
            outIndices[c] = static_cast<std::size_t>(total);
            total += outputCount(kPackedOp, r + inIndices[c], len);
            if (total > kMaxIndex) invalid(kPackedOp, "total outputs exceed INT32_MAX");
        }
    }
    return static_cast<int32_t>(total);
}

template<Sample T>
void InterpSincOp::run_single(Backend backend, vdsp::Buffer<T> &out, const vdsp::Buffer<T> &in,
                              const InterpSincParams &params, ExecutionFrame &frame) const {
    const int32_t n = static_cast<int32_t>(in.size());
    const int32_t taps = static_cast<int32_t>(params.taps);
    const int32_t padMode = static_cast<int32_t>(params.padding);
    HostScratch<T> local;
    if (!params.hasRatioBuffer) {
        const FixedClock clock(kSingleOp, params.ratio);
        const int32_t count = params.outLen;
        if (clock.usesTable(taps)) {
            enqueue_interp<Mode::Table, false>(out, in, taps, padMode, count, local, backend, frame,
                                               &clock);
            return;
        }
        auto &grid = scratchFor(local, count);
        fillFixedGrid(grid, clock, 0, n, 0, count);
        enqueue_interp<Mode::Farrow, false>(out, in, taps, padMode, count, grid, backend, frame);
    } else {
        const auto *r = reinterpret_cast<const T *>(params.ratios->halide.data());
        const int32_t count = params.outLen;
        auto &grid = scratchFor(local, count);
        fillGrid<false>(grid, r, 0, n);
        enqueue_interp<Mode::Farrow, false>(out, in, taps, padMode, count, grid, backend, frame);
    }
}

template<Sample T>
void InterpSincOp::run_packed(Backend backend, vdsp::Buffer<T> &out, const vdsp::Buffer<T> &in,
                              std::span<const std::size_t> inIndices,
                              const InterpSincParams &params, ExecutionFrame &frame) const {
    const auto outIndices = params.outIndices;
    const int32_t n = static_cast<int32_t>(in.size());
    const int32_t taps = static_cast<int32_t>(params.taps);
    const int32_t padMode = static_cast<int32_t>(params.padding);
    const std::size_t blocks = inIndices.size();

    HostScratch<T> local;
    if (!params.hasRatioBuffer) {
        const FixedClock clock(kPackedOp, params.ratio);
        const int32_t count = params.outLen;
        const bool table = clock.usesTable(taps);
        auto &grid = scratchFor(local, count, blocks, table);
        for (std::size_t c = 0; c < blocks; ++c) {
            const std::size_t end = c + 1 < blocks ? inIndices[c + 1] : static_cast<std::size_t>(n);
            grid.seqStart[c] = static_cast<int32_t>(inIndices[c]);
            grid.seqLen[c] = static_cast<int32_t>(end - inIndices[c]);
            const auto offset = static_cast<int32_t>(outIndices[c]);
            const auto outEnd = c + 1 < blocks ? static_cast<int32_t>(outIndices[c + 1]) : count;
            if (table) {
                grid.outStart[c] = offset;
            } else {
                fillFixedGrid(grid, clock, grid.seqStart[c], grid.seqLen[c], offset, outEnd - offset);
            }
            std::fill(grid.seqId.begin() + offset, grid.seqId.begin() + outEnd,
                      static_cast<int32_t>(c));
        }
        if (table) {
            enqueue_interp<Mode::Table, true>(out, in, taps, padMode, count, grid, backend, frame,
                                              &clock);
        } else {
            enqueue_interp<Mode::Farrow, true>(out, in, taps, padMode, count, grid, backend, frame);
        }
    } else {
        const auto *r = reinterpret_cast<const T *>(params.ratios->halide.data());
        const int32_t count = params.outLen;
        auto &grid = scratchFor(local, count, blocks, false);
        for (std::size_t c = 0; c < blocks; ++c) {
            const std::size_t end = c + 1 < blocks ? inIndices[c + 1] : static_cast<std::size_t>(n);
            grid.seqStart[c] = static_cast<int32_t>(inIndices[c]);
            grid.seqLen[c] = static_cast<int32_t>(end - inIndices[c]);
            fillGrid<true>(grid, r, grid.seqStart[c], grid.seqLen[c], static_cast<int32_t>(c),
                           static_cast<int32_t>(outIndices[c]));
        }
        enqueue_interp<Mode::Farrow, true>(out, in, taps, padMode, count, grid, backend, frame);
    }
}

namespace {

template<Sample T>
class SincInterpPrimitive final : public Primitive<T> {
public:
    SincInterpPrimitive(std::optional<ControlRef<T>> ratios, double fixedRatio,
                        std::size_t taps, vdsp::interp::Padding padding)
        : ratios_(std::move(ratios)), fixedRatio_(fixedRatio), taps_(taps), padding_(padding) {}

    bool aliases_control(const BufferStorage *dst) const noexcept override {
        return ratios_ && buffers_alias(ratios_->storage(), dst);
    }

    NodePlan plan(Backend backend, std::span<const ClockDomain> inputs) const override {
        const auto &in = inputs.front();
        if (ratios_) {
            const auto *idx = ratios_->indices();
            if (idx && !std::ranges::equal(*idx, in.indices)) {
                invalid("interp", "packed ratios indices must match signal indices");
            }
        }
        NodePlan result;
        if (in.packed && in.indices.size() > 1) {
            result.outLen = InterpSincOp::plan_packed<T>(backend, in.length, in.indices,
                                                         params(), result.outIndices);
        } else {
            result.outLen = InterpSincOp::plan_single<T>(backend, in.length, params());
            if (in.packed) result.borrowedIndices = in.indices;
        }
        return result;
    }

private:
    const std::optional<ControlRef<T>> ratios_;
    const double fixedRatio_;
    const std::size_t taps_;
    const vdsp::interp::Padding padding_;

    InterpSincParams params() const noexcept {
        return {fixedRatio_, ratios_ ? ratios_->storage() : nullptr, taps_,
                static_cast<std::uint8_t>(padding_), ratios_.has_value()};
    }

    InterpSincParams planned_params(const NodePlan &plan) const noexcept {
        auto p = params();
        p.outLen = plan.outLen;
        p.outIndices = plan.indices();
        return p;
    }

    void eval_single(Backend backend, SignalBuffers<T> inputs, const NodePlan &plan,
                     vdsp::Buffer<T> &out, ExecutionFrame &frame) const override {
        InterpSincOp{}.run_single(backend, out, *inputs[0], planned_params(plan), frame);
    }

    void eval_packed(Backend backend, SignalBuffers<T> inputs, std::span<const ClockDomain> domains,
                     const NodePlan &plan, vdsp::Buffer<T> &out, ExecutionFrame &frame) const override {
        InterpSincOp{}.run_packed(backend, out, *inputs[0], domains[0].indices,
                                  planned_params(plan), frame);
    }
};

}  // namespace
}  // namespace vdsp::detail

namespace vdsp::interp::detail {

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_sinc_fixed_expr(BasicExpr<T, Packed> in, double ratio,
                                         std::size_t taps, Padding padding) {
    return vdsp::detail::make_prim_node<T, Packed>(
        vdsp::detail::SincInterpPrimitive<T>(std::nullopt, ratio, taps, padding), in);
}

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_sinc_var_expr(BasicExpr<T, Packed> in, ControlRef<T> ratios,
                                       std::size_t taps, Padding padding) {
    return vdsp::detail::make_prim_node<T, Packed>(
        vdsp::detail::SincInterpPrimitive<T>(std::move(ratios), 0.0, taps, padding), in);
}

#define VDSP_INSTANTIATE_SINC(T, P)                                                          \
    template BasicExpr<T, P> make_sinc_fixed_expr(BasicExpr<T, P>, double, std::size_t, Padding); \
    template BasicExpr<T, P> make_sinc_var_expr(BasicExpr<T, P>, ControlRef<T>, std::size_t, Padding);

VDSP_INSTANTIATE_SINC(float, false)
VDSP_INSTANTIATE_SINC(float, true)
VDSP_INSTANTIATE_SINC(double, false)
VDSP_INSTANTIATE_SINC(double, true)

#undef VDSP_INSTANTIATE_SINC

}  // namespace vdsp::interp::detail

namespace vdsp::interp {

std::size_t calc_output_length(std::size_t inputLength, double ratio) {
    return static_cast<std::size_t>(
        vdsp::detail::FixedClock(vdsp::detail::kOutLenOp, ratio)
            .count(vdsp::detail::kOutLenOp, inputLength));
}

std::size_t calc_input_length(std::size_t outputs, double ratio) {
    return vdsp::detail::FixedClock(vdsp::detail::kInLenOp, ratio).prefix(outputs);
}

template<Sample T>
std::size_t calc_output_length(const Buffer<T> &ratios) {
    const auto n = vdsp::detail::requireHostRatios<T>(vdsp::detail::kOutLenOp, ratios.storage());
    return static_cast<std::size_t>(
        vdsp::detail::outputCount(vdsp::detail::kOutLenOp, ratios.data(), n));
}

template<Sample T>
std::size_t calc_input_length(const Buffer<T> &ratios, std::size_t outputs) {
    const auto n = vdsp::detail::requireHostRatios<T>(vdsp::detail::kInLenOp, ratios.storage());
    if (outputs == 0 || outputs > static_cast<std::size_t>(vdsp::detail::kMaxIndex)) {
        vdsp::detail::invalid(vdsp::detail::kInLenOp, "outputs must be in [1, INT32_MAX]");
    }
    const double needed = static_cast<double>(outputs - 1);
    vdsp::detail::NeumaierAcc acc;
    std::size_t found = 0;
    for (int32_t i = 0; i < n; ++i) {
        const double cur = acc.checkedAdvance(vdsp::detail::kInLenOp, ratios.data()[i]);
        if (!found && cur > needed) found = static_cast<std::size_t>(i) + 1;
    }
    acc.count(vdsp::detail::kInLenOp);
    if (!found) vdsp::detail::invalid(vdsp::detail::kInLenOp, "ratios do not produce enough outputs");
    return found;
}

std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    std::size_t inputLength, double ratio, const std::vector<std::size_t> &indices) {
    if (inputLength == 0 || inputLength > static_cast<std::size_t>(vdsp::detail::kMaxIndex)) {
        vdsp::detail::invalid(vdsp::detail::kOutLenOp, "input length must be in [1, INT32_MAX]");
    }
    vdsp::detail::require_indices(vdsp::detail::kOutLenOp, indices, static_cast<int32_t>(inputLength));
    const vdsp::detail::FixedClock clock(vdsp::detail::kOutLenOp, ratio);
    std::vector<std::size_t> outIndices(indices.size());
    int64_t total = 0;
    for (std::size_t c = 0; c < indices.size(); ++c) {
        const std::size_t end = c + 1 < indices.size() ? indices[c + 1] : inputLength;
        outIndices[c] = static_cast<std::size_t>(total);
        total += clock.count(vdsp::detail::kOutLenOp, end - indices[c]);
        if (total > vdsp::detail::kMaxIndex) {
            vdsp::detail::invalid(vdsp::detail::kOutLenOp, "total outputs exceed INT32_MAX");
        }
    }
    return {static_cast<std::size_t>(total), std::move(outIndices)};
}

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    const Buffer<T> &ratios, const std::vector<std::size_t> &indices) {
    const auto n = vdsp::detail::requireHostRatios<T>(vdsp::detail::kOutLenOp, ratios.storage());
    vdsp::detail::require_indices(vdsp::detail::kOutLenOp, indices, n);
    std::vector<std::size_t> outIndices(indices.size());
    int64_t total = 0;
    for (std::size_t c = 0; c < indices.size(); ++c) {
        const std::size_t end = c + 1 < indices.size() ? indices[c + 1] : static_cast<std::size_t>(n);
        outIndices[c] = static_cast<std::size_t>(total);
        total += vdsp::detail::outputCount(vdsp::detail::kOutLenOp, ratios.data() + indices[c],
                                           static_cast<int32_t>(end - indices[c]));
        if (total > vdsp::detail::kMaxIndex) {
            vdsp::detail::invalid(vdsp::detail::kOutLenOp, "total outputs exceed INT32_MAX");
        }
    }
    return {static_cast<std::size_t>(total), std::move(outIndices)};
}

template<Sample T>
std::pair<std::size_t, std::vector<std::size_t>> calc_output_length(
    const PackedBuffer<T> &ratios) {
    return calc_output_length(ratios.buffer(), ratios.indices());
}

#define VDSP_INSTANTIATE_INTERP_HELPERS(T)                                                              \
    template std::size_t calc_output_length<T>(const Buffer<T> &);                                      \
    template std::size_t calc_input_length<T>(const Buffer<T> &, std::size_t);                          \
    template std::pair<std::size_t, std::vector<std::size_t>> calc_output_length<T>(                    \
        const Buffer<T> &, const std::vector<std::size_t> &);                                           \
    template std::pair<std::size_t, std::vector<std::size_t>> calc_output_length<T>(                    \
        const PackedBuffer<T> &);

VDSP_INSTANTIATE_INTERP_HELPERS(float)
VDSP_INSTANTIATE_INTERP_HELPERS(double)

#undef VDSP_INSTANTIATE_INTERP_HELPERS

}  // namespace vdsp::interp
