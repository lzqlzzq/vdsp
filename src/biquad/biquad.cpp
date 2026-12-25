#include "op.hpp"
#include "parameters.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#include "utils/divider.hpp"
#include "utils/validation.hpp"
#include "vdsp/biquad.hpp"
#if VDSP_USE_JIT
#include "pipeline.hpp"
#include "runtime/jit.hpp"
#include <utility>
#else
#include "biquad_kernels.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace vdsp::detail {

namespace {
using Halide::Runtime::Buffer;
using vdsp::biquad::Type;

struct Prepared {
    Buffer<int32_t> start, len;
    Buffer<uint8_t> reset;
    Buffer<int32_t> crossIndex, pieceStart, pieceLen, crossChunk, crossLastPiece, crossPiece;
    Divider divider;
    double sf, Q;
    int32_t samples, chunkSize, numChunks, numCross = 0, numPieces = 0;
    Type type;
};

void preparePieces(Prepared &p, std::span<const std::size_t> indices) {
    std::vector<int32_t> starts, lengths, chunks, last;
    for (std::size_t i = 0; i < indices.size();) {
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
        std::fill(row + p.len(chunks[k]), row + p.chunkSize, last[k]);
    }
    p.crossPiece.set_host_dirty();
}

void validateDesign(double sf, double Q, std::size_t chunkSize, std::uint8_t typeRaw) {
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
    if (typeRaw > 1) {
        throw std::invalid_argument("vdsp::biquad: unknown biquad::Type");
    }
}

Prepared prepare(int32_t samples, double sf, double Q, std::size_t chunkSize, Type type,
                 std::span<const std::size_t> indices) {
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(chunkSize), samples);
    const int32_t chunks = 1 + (samples - 1) / length;
    if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
    }
    Prepared p;
    p.sf = sf;
    p.Q = Q;
    p.samples = samples;
    p.chunkSize = length;
    p.numChunks = chunks;
    p.type = type;
    p.divider = makeDivider(static_cast<std::uint32_t>(length));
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
    if (!indices.empty()) preparePieces(p, indices);
    p.reset.set_host_dirty();
    return p;
}

#if VDSP_USE_JIT
template<typename T, typename AccT>
Halide::Callable compile(bool varlen, bool gather, const Halide::Target &target) {
    if (varlen) return compilePipeline<T, AccT, true, true>(target);
    if (gather) return compilePipeline<T, AccT, false, true>(target);
    return compilePipeline<T, AccT, false, false>(target);
}
#endif

template<Sample T>
void enqueue_biquad(Prepared &p, const Buffer<T> &x, const Buffer<T> &cutOff, Buffer<T> &out,
                    bool varlen, bool gather, Backend backend, ExecutionFrame &frame) {
#if VDSP_USE_JIT
    static runtime::JitCache<std::pair<bool, bool>> cache;
    auto fn = cache.get("biquad", backend, std::pair{varlen, gather},
                        [&](const Halide::Target &target) {
                            if constexpr (std::is_same_v<T, double>)
                                return compile<double, double>(varlen, gather, target);
                            else
                                return backend == Backend::Cpu ? compile<float, double>(varlen, gather, target)
                                                               : compile<float, float>(varlen, gather, target);
                        });
    if (!varlen) {
        runtime::enqueue("biquad", backend, out, fn, x, cutOff, p.start, p.len, p.reset, p.sf, p.Q,
                         p.chunkSize, p.divider.magic, p.divider.shift, p.numChunks,
                         static_cast<int32_t>(p.type));
    } else {
        runtime::enqueue("biquad", backend, out, fn, x, cutOff, p.start, p.len, p.reset,
                         p.crossIndex, p.pieceStart, p.pieceLen, p.crossChunk, p.crossLastPiece,
                         p.crossPiece, p.sf, p.Q, p.chunkSize, p.divider.magic, p.divider.shift,
                         p.numChunks, p.numCross, p.numPieces, static_cast<int32_t>(p.type));
    }
#else
    auto fn = varlen ? generated::biquad_varlen(backend, x.type())
                     : (gather ? generated::biquad_gather(backend, x.type())
                               : generated::biquad_direct(backend, x.type()));
    using runtime::raw;
    runtime::enqueue("biquad", backend, out, fn, raw(x), raw(cutOff), raw(p.start), raw(p.len),
                     raw(p.reset), raw(p.crossIndex), raw(p.pieceStart), raw(p.pieceLen),
                     raw(p.crossChunk), raw(p.crossLastPiece), raw(p.crossPiece), p.sf, p.Q,
                     p.chunkSize, p.divider.magic, p.divider.shift, p.numChunks, p.numCross,
                     p.numPieces, static_cast<int32_t>(p.type));
#endif
    frame.retain(p.start);
    frame.retain(p.len);
    frame.retain(p.reset);
    if (varlen) {
        frame.retain(p.crossIndex);
        frame.retain(p.pieceStart);
        frame.retain(p.pieceLen);
        frame.retain(p.crossChunk);
        frame.retain(p.crossLastPiece);
        frame.retain(p.crossPiece);
    }
    frame.record_output(out);
}

template<Sample T>
void execute_biquad(Backend backend, vdsp::Buffer<T> &out, const vdsp::Buffer<T> &in,
                    std::span<const std::size_t> indices, const BiquadParams &params,
                    ExecutionFrame &frame) {
    const int32_t n = static_cast<int32_t>(in.size());
    auto p = prepare(n, params.sf, params.Q, params.chunkSize, static_cast<Type>(params.type),
                     indices);
    auto xHalide = in.storage()->template to_typed<T>();
    auto cutHalide = params.cutOff->template to_typed<T>();

    if (out.storage() == nullptr) {
        if (p.numCross == 0) {
            Buffer<T> outHalide(p.chunkSize, p.numChunks);
            enqueue_biquad(p, xHalide, cutHalide, outHalide, false, false, backend, frame);
            // Flatten the descriptor without changing allocation ownership or dirty flags.
            outHalide.raw_buffer()->dimensions = 1;
            outHalide.raw_buffer()->dim[0].extent = p.samples;
            if (backend == Backend::Cpu) {
                outHalide.set_device_dirty(false);
                outHalide.set_host_dirty(true);
            } else {
                outHalide.set_host_dirty(false);
                outHalide.set_device_dirty(true);
                frame.record_output(outHalide);
            }
            out = BufferStorage::adopt_halide(std::move(outHalide));
        } else {
            Buffer<T> outHalide(p.samples);
            enqueue_biquad(p, xHalide, cutHalide, outHalide, true, true, backend, frame);
            if (backend == Backend::Cpu) {
                outHalide.set_device_dirty(false);
                outHalide.set_host_dirty(true);
            } else {
                outHalide.set_host_dirty(false);
                outHalide.set_device_dirty(true);
                frame.record_output(outHalide);
            }
            out = BufferStorage::adopt_halide(std::move(outHalide));
        }
    } else {
        auto outHalide = out.storage()->template to_typed<T>();
        enqueue_biquad(p, xHalide, cutHalide, outHalide, p.numCross != 0, true, backend, frame);
        if (backend == Backend::Cpu) {
            outHalide.set_device_dirty(false);
            outHalide.set_host_dirty(true);
        } else {
            outHalide.set_host_dirty(false);
            outHalide.set_device_dirty(true);
            frame.record_output(outHalide);
        }
        out.storage()->update_from(outHalide);
    }
}

}  // namespace

template<Sample T>
void BiquadOp::validate(Backend backend, std::int32_t total,
                        std::span<const std::size_t> indices, const BiquadParams &params) {
    if (!backend_enabled(backend) || (backend != Backend::Cpu && !std::is_same_v<T, float>)) {
        invalid("biquad", "GPU supports float only; select CPU for double");
    }
    validateDesign(params.sf, params.Q, params.chunkSize, params.type);
    if (!indices.empty()) {
        require_indices("biquad", indices, total);
    }
    const int32_t length = std::min<int32_t>(static_cast<int32_t>(params.chunkSize), total);
    const int32_t chunks = 1 + (total - 1) / length;
    if (static_cast<int64_t>(chunks) * length > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vdsp::biquad: padded output exceeds int32 index space");
    }
    if (!params.cutOff) invalid("biquad", "missing cutOff buffer");
    if (require_1d_buffer("biquad", "cutOff", *params.cutOff->halide.raw_buffer(),
                          halide_type_of<T>()) != total) {
        throw std::invalid_argument("vdsp::biquad: cutOff must have the same length as x");
    }
    runtime::require_host("biquad", "cutOff (FP64 island)", *params.cutOff->halide.raw_buffer());
    const auto *cutData = reinterpret_cast<const T *>(params.cutOff->halide.data());
    if (invalidCutOffCount(cutData, total) != 0) {
        throw std::invalid_argument(
            "vdsp::biquad: cutOff values must be finite and positive (frequencies in Hz)");
    }
}

namespace {

template<Sample T>
class BiquadPrimitive final : public Primitive<T> {
public:
    BiquadPrimitive(ControlRef<T> cutOff, double sf, double Q, std::size_t chunkSize, Type type)
        : cutOff_(std::move(cutOff)), sf_(sf), Q_(Q), chunkSize_(chunkSize), type_(type) {}

    bool can_alias_io() const noexcept override { return true; }
    bool prefers_own_allocation() const noexcept override { return true; }

    bool aliases_control(const BufferStorage *dst) const noexcept override {
        return buffers_alias(cutOff_.storage(), dst);
    }

    NodePlan plan(Backend backend, std::span<const ClockDomain> inputs) const override {
        const auto &in = inputs.front();
        if (const auto *idx = cutOff_.indices(); idx && !std::ranges::equal(*idx, in.indices)) {
            invalid("biquad", "packed cutoff indices must match signal indices");
        }
        BiquadOp::validate<T>(backend, in.length, in.indices, params());
        return preserve_domain(in);
    }

private:
    const ControlRef<T> cutOff_;
    const double sf_, Q_;
    const std::size_t chunkSize_;
    const Type type_;

    BiquadParams params() const noexcept {
        return {cutOff_.storage(), sf_, Q_, chunkSize_, static_cast<std::uint8_t>(type_)};
    }

    void eval_single(Backend backend, SignalBuffers<T> inputs, const NodePlan &,
                     vdsp::Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_biquad(backend, out, *inputs[0], {}, params(), frame);
    }

    void eval_packed(Backend backend, SignalBuffers<T> inputs, std::span<const ClockDomain> domains,
                     const NodePlan &, vdsp::Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_biquad(backend, out, *inputs[0], domains[0].indices, params(), frame);
    }
};

}  // namespace
}  // namespace vdsp::detail

namespace vdsp::biquad::detail {

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_biquad_expr(BasicExpr<T, Packed> in, ControlRef<T> cutOff,
                                     double sf, double Q, std::size_t chunkSize, Type type) {
    return vdsp::detail::make_prim_node<T, Packed>(
        vdsp::detail::BiquadPrimitive<T>(std::move(cutOff), sf, Q, chunkSize, type), in);
}

#define VDSP_INSTANTIATE_BIQUAD(T, P)                                                        \
    template BasicExpr<T, P> make_biquad_expr(BasicExpr<T, P>, ControlRef<T>, double, double, \
                                              std::size_t, Type);

VDSP_INSTANTIATE_BIQUAD(float, false)
VDSP_INSTANTIATE_BIQUAD(float, true)
VDSP_INSTANTIATE_BIQUAD(double, false)
VDSP_INSTANTIATE_BIQUAD(double, true)

#undef VDSP_INSTANTIATE_BIQUAD

}  // namespace vdsp::biquad::detail
