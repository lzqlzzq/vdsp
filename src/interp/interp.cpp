#include "farrow.hpp"
#include "runtime/operator.hpp"
#include "polyphase.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#include "utils/divider.hpp"
#include "utils/validation.hpp"
#include "vdsp/interp.hpp"
#include "interp_kernels.hpp"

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

struct InterpSincParams {
    double ratio = 0.0;
    const BufferStorage *ratios = nullptr;
    std::size_t taps = 0;
    int padding = 0;
    bool hasRatioBuffer = false;
    std::span<const std::size_t> outIndices{};
    std::int32_t outLen = 0;
};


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

int32_t validatePadding(const char *op, int padding) {
    if (padding < 0 || padding > 3) invalid(op, "invalid padding mode");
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
    const auto raw = ratios->descriptor();
    const int32_t n = require_1d_buffer(op, "ratios", raw, halide_type_of<T>());
    runtime::require_host(op, "ratios", raw);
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

template<Mode Kind, bool Varlen, typename T>
void enqueue_interp(vdsp::Buffer<T> &out, const vdsp::Buffer<T> &x, int32_t taps, int32_t padMode,
                    int32_t count, HostScratch<T> &grid, Backend backend, runtime::ExecutionScope &frame,
                    const FixedClock *clock = nullptr) {
    constexpr const char *op = Varlen ? kPackedOp : kSingleOp;
    auto xHalide = x.storage()->template to_typed<T>();
    const auto fn = [&] {
        if constexpr (Kind == Mode::Table) {
            if constexpr (Varlen)
                return generated::interp_table_varlen<T>(backend);
            else
                return generated::interp_table<T>(backend);
        } else {
            if constexpr (Varlen)
                return generated::interp_farrow_varlen<T>(backend);
            else
                return generated::interp_farrow<T>(backend);
        }
    }();

    const bool allocateOut = (out.storage() == nullptr);
    Buffer<T> outHalide = allocateOut ? Buffer<T>(count) : out.storage()->template to_typed<T>();

    const auto invokeKernel = [&](Buffer<T> &weights, auto &&...args) {
        const auto call = [&](auto &&...metadata) {
            frame.enqueue(op, outHalide, fn, xHalide, frame.metadata(weights), padMode,
                          std::forward<decltype(args)>(args)...,
                          std::forward<decltype(metadata)>(metadata)...);
        };
        if constexpr (Varlen) {
            auto starts = makeArgBuffer(grid.seqStart, backend);
            auto lengths = makeArgBuffer(grid.seqLen, backend);
            auto ids = makeArgBuffer(grid.seqId, backend);
            if constexpr (Kind == Mode::Farrow) {
                call(frame.metadata(starts), frame.metadata(lengths), frame.metadata(ids));
            } else {
                auto offsets = makeArgBuffer(grid.outStart, backend);
                call(frame.metadata(starts), frame.metadata(lengths), frame.metadata(ids),
                     frame.metadata(offsets));
            }
        } else {
            call();
        }
    };

    if constexpr (Kind == Mode::Table) {
        auto table = impl::cachedTable<T>(taps, clock->p);
        const auto divider = makeDivider(static_cast<std::uint32_t>(clock->p));
        invokeKernel(table, count, clock->q, divider.magic, divider.shift);
    } else {
        auto farrow = impl::cachedFarrowBuffers<T>(taps);
        auto idx = makeArgBuffer(grid.idx, backend);
        auto phase = makeArgBuffer(grid.phase, backend);
        invokeKernel(farrow.coef, frame.metadata(farrow.den), frame.metadata(idx), frame.metadata(phase));
    }

    if (backend == Backend::Cpu) {
        outHalide.set_device_dirty(false);
        outHalide.set_host_dirty(true);
    } else {
        outHalide.set_host_dirty(false);
        outHalide.set_device_dirty(true);
    }
    if (allocateOut) {
        out = BufferStorage::adopt_halide(std::move(outHalide));
    } else {
        out.storage()->update_from(outHalide);
    }
}

}  // namespace

template<Sample T>
std::int32_t plan_single(Backend backend, std::int32_t inLen,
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
std::int32_t plan_packed(Backend backend, std::int32_t inLen,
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
void run_single(Backend backend, vdsp::Buffer<T> &out, const vdsp::Buffer<T> &in,
                              const InterpSincParams &params, runtime::ExecutionScope &frame) {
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
void run_packed(Backend backend, vdsp::Buffer<T> &out, const vdsp::Buffer<T> &in,
                              std::span<const std::size_t> inIndices,
                              const InterpSincParams &params, runtime::ExecutionScope &frame) {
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


template<Sample T>
vdsp::Buffer<T> resample(const vdsp::Buffer<T> &x, std::span<const std::size_t> indices,
                         InterpSincParams params, std::optional<Backend> backend,
                         std::vector<std::size_t> &outIndices, vdsp::Buffer<T> *dst,
                         std::span<const std::size_t> dstIndices) {
    const auto active = runtime::resolve(kSingleOp, x, backend);
    const auto length = static_cast<int32_t>(x.size());
    if (indices.size() > 1) {
        params.outLen = plan_packed<T>(active, length, indices, params, outIndices);
    } else {
        params.outLen = plan_single<T>(active, length, params);
        if (!indices.empty()) outIndices.push_back(0);
    }
    params.outIndices = outIndices;
    if (dst) {
        if (dst->size() != static_cast<std::size_t>(params.outLen) ||
            !std::ranges::equal(dstIndices, outIndices))
            invalid(kSingleOp, "destination size or indices do not match the output clock");
        runtime::require_destination(kSingleOp, active, dst->storage());
    }
    const bool reuse = dst && !buffers_alias(dst->storage(), x.storage()) &&
                       !buffers_alias(dst->storage(), params.ratios);
    auto out = BufferStorage::make_empty<T>();
    auto &target = reuse ? *dst : out;
    runtime::ExecutionScope scope(active);
    if (indices.size() > 1) run_packed(active, target, x, indices, params, scope);
    else run_single(active, target, x, params, scope);
    scope.sync(kSingleOp, target.storage()->halide.raw_buffer());
    if (dst && !reuse) runtime::copy_back(kSingleOp, active, *dst, out);
    return out;
}
}  // namespace vdsp::detail

namespace vdsp::interp {
template<Sample T>
Buffer<T> sinc(const Buffer<T> &x, double ratio, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    return vdsp::detail::resample<T>(x, {}, {ratio, nullptr, taps, static_cast<int>(padding), false}, backend, indices, nullptr, {});
}

template<Sample T>
Buffer<T> sinc(const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    return vdsp::detail::resample<T>(x, {}, {0.0, ratios.storage(), taps, static_cast<int>(padding), true}, backend, indices, nullptr, {});
}

template<Sample T>
Buffer<T> &sinc_into(Buffer<T> &dst, const Buffer<T> &x, double ratio, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    vdsp::detail::resample<T>(x, {}, {ratio, nullptr, taps, static_cast<int>(padding), false}, backend, indices, &dst, {});
    return dst;
}

template<Sample T>
Buffer<T> &sinc_into(Buffer<T> &dst, const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    vdsp::detail::resample<T>(x, {}, {0.0, ratios.storage(), taps, static_cast<int>(padding), true}, backend, indices, &dst, {});
    return dst;
}

template<Sample T>
PackedBuffer<T> sinc(const PackedBuffer<T> &x, double ratio, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    auto samples = vdsp::detail::resample<T>(x.buffer(), x.indices(), {ratio, nullptr, taps, static_cast<int>(padding), false}, backend, indices, nullptr, {});
    return PackedBuffer<T>(std::move(samples), std::move(indices));
}

template<Sample T>
PackedBuffer<T> sinc(const PackedBuffer<T> &x, const Buffer<T> &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    auto samples = vdsp::detail::resample<T>(x.buffer(), x.indices(), {0.0, ratios.storage(), taps, static_cast<int>(padding), true}, backend, indices, nullptr, {});
    return PackedBuffer<T>(std::move(samples), std::move(indices));
}

template<Sample T>
PackedBuffer<T> &sinc_into(PackedBuffer<T> &dst, const PackedBuffer<T> &x, double ratio, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    vdsp::detail::resample<T>(x.buffer(), x.indices(), {ratio, nullptr, taps, static_cast<int>(padding), false}, backend, indices, &dst.buffer(), dst.indices());
    return dst;
}

template<Sample T>
PackedBuffer<T> &sinc_into(PackedBuffer<T> &dst, const PackedBuffer<T> &x, const Buffer<T> &ratios, std::size_t taps, Padding padding, std::optional<Backend> backend) {
    std::vector<std::size_t> indices;
    vdsp::detail::resample<T>(x.buffer(), x.indices(), {0.0, ratios.storage(), taps, static_cast<int>(padding), true}, backend, indices, &dst.buffer(), dst.indices());
    return dst;
}

template Buffer<float> sinc(const Buffer<float> &, double, std::size_t, Padding, std::optional<Backend>);
template Buffer<double> sinc(const Buffer<double> &, double, std::size_t, Padding, std::optional<Backend>);
template Buffer<float> sinc(const Buffer<float> &, const Buffer<float> &, std::size_t, Padding, std::optional<Backend>);
template Buffer<double> sinc(const Buffer<double> &, const Buffer<double> &, std::size_t, Padding, std::optional<Backend>);
template Buffer<float> &sinc_into(Buffer<float> &, const Buffer<float> &, double, std::size_t, Padding, std::optional<Backend>);
template Buffer<double> &sinc_into(Buffer<double> &, const Buffer<double> &, double, std::size_t, Padding, std::optional<Backend>);
template Buffer<float> &sinc_into(Buffer<float> &, const Buffer<float> &, const Buffer<float> &, std::size_t, Padding, std::optional<Backend>);
template Buffer<double> &sinc_into(Buffer<double> &, const Buffer<double> &, const Buffer<double> &, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<float> sinc(const PackedBuffer<float> &, double, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<double> sinc(const PackedBuffer<double> &, double, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<float> sinc(const PackedBuffer<float> &, const Buffer<float> &, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<double> sinc(const PackedBuffer<double> &, const Buffer<double> &, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<float> &sinc_into(PackedBuffer<float> &, const PackedBuffer<float> &, double, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<double> &sinc_into(PackedBuffer<double> &, const PackedBuffer<double> &, double, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<float> &sinc_into(PackedBuffer<float> &, const PackedBuffer<float> &, const Buffer<float> &, std::size_t, Padding, std::optional<Backend>);
template PackedBuffer<double> &sinc_into(PackedBuffer<double> &, const PackedBuffer<double> &, const Buffer<double> &, std::size_t, Padding, std::optional<Backend>);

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
