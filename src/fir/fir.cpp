#include "design.hpp"
#include "op.hpp"
#include "wave.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#include "utils/divider.hpp"
#include "utils/validation.hpp"
#if VDSP_USE_JIT
#include "pipeline.hpp"
#include "runtime/jit.hpp"
#else
#include "fir_kernels.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace vdsp::detail {

namespace {
constexpr auto op = "fir";
constexpr std::size_t scratchLimit = 4 * 1024 * 1024;
using vdsp::fir::Boundary;
using vdsp::fir::Frequencies;
using vdsp::fir::Response;
using vdsp::fir::Weights;
using vdsp::fir::Window;

struct Piece {
    int end, start, length, row;
};

struct PlanningScratch {
    std::vector<Piece> pieces;
    std::vector<Frequencies> rows;
    std::vector<int> slots;
    std::vector<std::uint32_t> tags;
    std::uint32_t epoch = 0;
};

template<typename T>
Halide::Runtime::Buffer<T> workspace(Backend backend, int width, int height) {
    const std::size_t count = static_cast<std::size_t>(width) * height;
    if (backend != Backend::Cpu || count > scratchLimit) {
        return Halide::Runtime::Buffer<T>(width, height);
    }
    thread_local std::vector<T> data;
    if (data.size() < count) {
        std::vector<T>(count).swap(data);
    }
    return Halide::Runtime::Buffer<T>(data.data(), width, height);
}

template<Sample T>
void enqueue_fir(Backend backend, Halide::Runtime::Buffer<T> &out,
                 const Halide::Runtime::Buffer<T> &x, Halide::Runtime::Buffer<T> &h,
                 Halide::Runtime::Buffer<int> &plan, int base, int taps, Boundary mode, int chunk,
                 bool packed, ExecutionFrame &frame) {
#if VDSP_USE_JIT
    static runtime::JitCache<bool> cache;
    auto fn = cache.get(op, backend, packed, [&](const Halide::Target &target) {
        auto t = Halide::type_of<T>();
        Halide::ImageParam input(t, 1), filter(t, 2), metadata(Halide::Int(32), 2);
        Halide::Param<int32_t> b, n, m, s;
        Halide::Param<uint32_t> magic;
        return fir::pipeline(packed, target, t, input, filter, metadata, b, n, m, magic, s)
            .compile_to_callable({input, filter, metadata, b, n, m, magic, s}, target);
    });
#else
    auto fn =
        packed ? generated::fir_packed(backend, x.type()) : generated::fir_single(backend, x.type());
#endif
    auto divider = makeDivider(chunk);
    h.set_host_dirty();
    plan.set_host_dirty();
    frame.enqueue(op, out, fn, x, frame.metadata(h), frame.metadata(plan),
                     base, taps, static_cast<int>(mode), divider.magic, divider.shift);
}

template<Sample T>
void execute_fir(Backend backend, Buffer<T> &out, const Buffer<T> &x,
                 std::span<const std::size_t> indices, const FirParams &params,
                 ExecutionFrame &frame) {
    const auto response = static_cast<Response>(params.response);
    const auto window = static_cast<Window>(params.window);
    const auto mode = static_cast<Boundary>(params.boundary);
    const int total = static_cast<int>(x.size());
    const auto *lowData = reinterpret_cast<const T *>(params.lowCutOff->halide.data());
    const auto *highData =
        params.highCutOff ? reinterpret_cast<const T *>(params.highCutOff->halide.data()) : nullptr;

    const bool constant = params.constantCutOff != 0;

    const int chunk = std::min(static_cast<int>(params.chunkSize), total);
    const int taps = static_cast<int>(params.taps);
    const int half = (taps + 1) / 2;
    const std::size_t capacity = (16u << 20) / (static_cast<std::size_t>(half) * sizeof(T));
    const bool packed = indices.size() > 1;

    auto windowData = vdsp::fir::weights(taps, window);
    thread_local Weights scratch;
    scratch.resize(static_cast<std::size_t>(half));

    const bool allocateOut = (out.storage() == nullptr);
    auto xHalide = x.storage()->template to_typed<T>();
    Halide::Runtime::Buffer<T> outHalide =
        allocateOut ? Halide::Runtime::Buffer<T>(total) : out.storage()->template to_typed<T>();
    if (backend != Backend::Cpu && !outHalide.has_device_allocation()) {
        runtime::invoke_device(op, backend, [&](void *ctx) {
            return outHalide.device_malloc(device_interface(backend), ctx);
        });
    }

    auto frequencies = [&](int at, int count) -> Frequencies {
        double a = std::clamp(vdsp::fir::mean(lowData + at, count) / params.sf, 1e-9,
                              0.5 * (1.0 - (highData ? 2e-6 : 1e-6)));
        double b = highData ? std::clamp(vdsp::fir::mean(highData + at, count) / params.sf,
                                         std::max(a * (1.0 + 1e-6), 2e-9), 0.5 * (1.0 - 1e-6))
                            : 0.0;
        return {2.0 * a, 2.0 * b};
    };

    std::size_t seq = 0;
    int begin = 0;
    if (!packed && (constant || total <= chunk)) {
        auto table = workspace<T>(backend, half, 1);
        vdsp::fir::synthesize(response, taps, frequencies(0, chunk), *windowData, scratch, table.data());
        int planVal = 0;
        Halide::Runtime::Buffer<int> plan =
            backend == Backend::Cpu ? Halide::Runtime::Buffer<int>(&planVal, 1, 1)
                                    : Halide::Runtime::Buffer<int>(1, 1);
        plan(0, 0) = 0;
        enqueue_fir(backend, outHalide, xHalide, table, plan, 0, taps, mode, total, false, frame);
        begin = total;
    }

    Frequencies constantKey{};
    const std::size_t numSeq = packed ? indices.size() : 1;
    std::size_t retainedBytes = 0;
    while (begin < total) {
        if (retainedBytes >= (64u << 20)) {
            frame.sync(op, outHalide.raw_buffer());
            retainedBytes = 0;
        }
        const int waveEnd = begin + std::min(total - begin, max_wave_samples(packed));
        const std::size_t maxPieces =
            std::min(static_cast<std::size_t>(total),
                     static_cast<std::size_t>(total - 1) / static_cast<std::size_t>(chunk) + numSeq);
        const std::size_t maxRows = constant ? 1 : std::min(capacity, maxPieces);
        const std::size_t slotCount = std::bit_ceil(2 * maxRows);
        thread_local PlanningScratch cached;
        PlanningScratch local;
        auto &work = backend == Backend::Cpu && maxPieces <= scratchLimit &&
                             slotCount <= scratchLimit
                         ? cached
                         : local;
        auto &[pieces, rows, slots, tags, epoch] = work;
        pieces.clear();
        rows.clear();
        if (maxPieces <= scratchLimit) pieces.reserve(maxPieces);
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
            if (packed && seq + 1 < indices.size() && indices[seq + 1] == static_cast<std::size_t>(at)) {
                ++seq;
            }
            const int start = packed ? static_cast<int>(indices[seq]) : 0;
            const int limit =
                (packed && seq + 1 < indices.size()) ? static_cast<int>(indices[seq + 1]) : total;
            const int inChunk = at % chunk;
            const int pieceEnd = at + std::min(limit - at, chunk - inChunk);
            const int end = std::min(pieceEnd, waveEnd);
            Frequencies key = constantKey;
            if (!constant || at == 0) {
                // A packed wave may split a chunk. Both halves must use
                // the mean of the same complete sequence/chunk intersection.
                const int pieceBegin = std::max(start, at - inChunk);
                key = frequencies(pieceBegin, pieceEnd - pieceBegin);
                constantKey = key;
            }
            if (prevRow < 0 || key != prevKey) {
                const std::size_t mask = slotCount - 1;
                std::size_t slot = (std::hash<double>{}(key.first) ^
                                    std::rotl(std::hash<double>{}(key.second), 1)) &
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
            pieces.push_back({end, start, limit - start, prevRow});
            at = end;
        }

        auto table = workspace<T>(backend, half, static_cast<int>(rows.size()));
        for (std::size_t row = 0; row < rows.size(); ++row) {
            vdsp::fir::synthesize(response, taps, rows[row], *windowData, scratch,
                                  table.data() + row * half);
        }
        const int fields = packed ? 3 : 1;
        const int count = packed ? at - begin : static_cast<int>(pieces.size());
        auto plan = workspace<int>(backend, fields, count);
        int j = 0;
        for (auto p : pieces) {
            if (packed) {
                for (; j < p.end - begin; ++j) {
                    plan(0, j) = p.row;
                    plan(1, j) = p.start;
                    plan(2, j) = p.length;
                }
            } else {
                plan(0, j++) = p.row;
            }
        }

        if (backend != Backend::Cpu) retainedBytes += table.size_in_bytes() + plan.size_in_bytes();
        if (begin == 0 && at == total) {
            enqueue_fir(backend, outHalide, xHalide, table, plan, begin, taps, mode, chunk, packed,
                        frame);
        } else {
            Halide::Runtime::Buffer<T> dst(crop_varlen_buffer(outHalide, backend, begin, at - begin));
            frame.retain(dst);
            enqueue_fir(backend, dst, xHalide, table, plan, begin, taps, mode, chunk, packed, frame);
        }
        begin = at;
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
bool FirOp::validate(Backend backend, std::int32_t total,
                     std::span<const std::size_t> indices, const FirParams &params) {
    if (!backend_enabled(backend) || (backend != Backend::Cpu && sizeof(T) != 4)) {
        invalid(op, "unsupported backend or type");
    }
    if (!indices.empty()) {
        require_indices(op, indices, total);
    }
    const auto response = static_cast<Response>(params.response);
    if (!std::isfinite(params.sf) || !(params.sf * 0.5 > 0.0) || params.taps < 3 ||
        params.taps > 16384 ||
        ((response == Response::High || response == Response::Stop) && params.taps % 2 == 0) ||
        params.chunkSize == 0 ||
        params.chunkSize > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        params.window < 0 || params.window > 3 || params.boundary < 0 || params.boundary > 4) {
        invalid(op, "invalid sample rate, taps, chunk size, window or boundary");
    }
    if (!params.lowCutOff) invalid(op, "missing cutoff buffer");
    if ((response == Response::Pass || response == Response::Stop) && !params.highCutOff) {
        invalid(op, "missing high cutoff buffer");
    }
    for (const BufferStorage *cut : {params.lowCutOff, params.highCutOff}) {
        if (!cut) continue;
        const auto raw = cut->descriptor();
        if (require_1d_buffer(op, "cutoff", raw, halide_type_of<T>()) != total) {
            invalid(op, "cutoff length mismatch");
        }
        runtime::require_host(op, "cutoff", raw);
    }
    const auto *lowData = reinterpret_cast<const T *>(params.lowCutOff->halide.data());
    const auto *highData =
        params.highCutOff ? reinterpret_cast<const T *>(params.highCutOff->halide.data()) : nullptr;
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

namespace {

template<Sample T>
class FirPrimitive final : public Primitive<T> {
public:
    FirPrimitive(ControlRef<T> low, std::optional<ControlRef<T>> high, double sf,
                 std::size_t taps, std::size_t chunkSize, std::uint8_t response,
                 Window window, Boundary boundary)
        : lowCutOff_(std::move(low)), highCutOff_(std::move(high)), sf_(sf),
          taps_(taps), chunkSize_(chunkSize), response_(response), window_(window),
          boundary_(boundary) {}

    bool aliases_control(const BufferStorage *dst) const noexcept override {
        return buffers_alias(lowCutOff_.storage(), dst) ||
               (highCutOff_ && buffers_alias(highCutOff_->storage(), dst));
    }

    NodePlan plan(Backend backend, std::span<const ClockDomain> inputs) const override {
        const auto &in = inputs.front();
        if (const auto *idx = lowCutOff_.indices(); idx && !std::ranges::equal(*idx, in.indices)) {
            invalid(op, "packed cutoff indices must match signal indices");
        }
        if (highCutOff_) {
            const auto *idx = highCutOff_->indices();
            if (idx && !std::ranges::equal(*idx, in.indices)) {
                invalid(op, "packed high cutoff indices must match signal indices");
            }
        }
        const bool constant = FirOp::validate<T>(backend, in.length, in.indices, params());
        auto result = preserve_domain(in);
        result.aux = constant ? 1 : 0;
        return result;
    }

private:
    const ControlRef<T> lowCutOff_;
    const std::optional<ControlRef<T>> highCutOff_;
    const double sf_;
    const std::size_t taps_, chunkSize_;
    const std::uint8_t response_;
    const Window window_;
    const Boundary boundary_;

    FirParams params(std::int8_t constantCutOff = 0) const noexcept {
        return {lowCutOff_.storage(), highCutOff_ ? highCutOff_->storage() : nullptr,
                sf_, taps_, chunkSize_, response_, static_cast<int>(window_),
                static_cast<int>(boundary_), constantCutOff};
    }

    void eval_single(Backend backend, SignalBuffers<T> inputs, const NodePlan &plan,
                     Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_fir(backend, out, *inputs[0], {}, params(static_cast<std::int8_t>(plan.aux)), frame);
    }

    void eval_packed(Backend backend, SignalBuffers<T> inputs, std::span<const ClockDomain> domains,
                     const NodePlan &plan, Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_fir(backend, out, *inputs[0], domains[0].indices,
                    params(static_cast<std::int8_t>(plan.aux)), frame);
    }
};

}  // namespace
}  // namespace vdsp::detail

namespace vdsp::fir::detail {

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_fir_expr(BasicExpr<T, Packed> in, ControlRef<T> lowCutOff,
                                  std::optional<ControlRef<T>> highCutOff, double sf,
                                  std::size_t taps, std::size_t chunkSize, std::uint8_t response,
                                  Window window, Boundary boundary) {
    return vdsp::detail::make_prim_node<T, Packed>(
        vdsp::detail::FirPrimitive<T>(std::move(lowCutOff), std::move(highCutOff), sf, taps,
                                      chunkSize, response, window, boundary), in);
}

#define VDSP_INSTANTIATE_FIR(T, P)                                                           \
    template BasicExpr<T, P> make_fir_expr(BasicExpr<T, P>, ControlRef<T>,                    \
        std::optional<ControlRef<T>>, double, std::size_t, std::size_t, std::uint8_t,         \
        Window, Boundary);

VDSP_INSTANTIATE_FIR(float, false)
VDSP_INSTANTIATE_FIR(float, true)
VDSP_INSTANTIATE_FIR(double, false)
VDSP_INSTANTIATE_FIR(double, true)

#undef VDSP_INSTANTIATE_FIR

}  // namespace vdsp::fir::detail
