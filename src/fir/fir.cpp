#include "vdsp/fir.hpp"
#include "runtime/runtime.hpp"
#include "utils/validation.hpp"
#include "utils/varlen.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "pipeline.hpp"
#else
#include "fir_kernels.hpp"
#endif
#include "design.hpp"
#include "utils/divider.hpp"
#include <bit>
#include <functional>

namespace vdsp::fir {
namespace {
using detail::invalid;
using Halide::Runtime::Buffer;
constexpr auto op = "fir";
constexpr size_t scratchLimit = 4 * 1024 * 1024;
const std::vector<size_t> &singleStart() {
    static const std::vector<size_t> start{0};
    return start;
}

struct Piece {
    int end, start, length, row;
};

struct PlanningScratch {
    std::vector<Piece> pieces;
    std::vector<Frequencies> rows;
    std::vector<int> slots;
    std::vector<uint32_t> tags;
    uint32_t epoch = 0;
};

template <typename T>
Buffer<T> workspace(Backend backend, int width, int height) {
    const size_t count = size_t(width) * height;
    if (backend != Backend::Cpu || count > scratchLimit)
        return Buffer<T>(width, height);
    thread_local std::vector<T> data;
    if (data.size() < count)
        std::vector<T>(count).swap(data);
    return Buffer<T>(data.data(), width, height);
}

template <Sample T>
void run(Backend backend, Buffer<T> &out, const Buffer<T> &x, Buffer<T> &h, Buffer<int> &plan, int base,
         int taps, Boundary mode, int chunk, bool packed) {
#if VDSP_USE_JIT
    static runtime::JitCache<bool> cache;
    auto fn = cache.get(op, backend, packed, [&](const Halide::Target &target) {
        auto t = Halide::type_of<T>();
        Halide::ImageParam input(t, 1), filter(t, 2), metadata(Halide::Int(32), 2);
        Halide::Param<int32_t> b, n, m, s;
        Halide::Param<uint32_t> magic;
        return detail::fir::pipeline(packed, target, t, input, filter, metadata, b, n, m, magic, s)
            .compile_to_callable({input, filter, metadata, b, n, m, magic, s}, target);
    });
#else
    auto fn =
        packed ? generated::fir_packed(backend, x.type()) : generated::fir_single(backend, x.type());
#endif
    auto divider = detail::makeDivider(chunk);
    h.set_host_dirty();
    plan.set_host_dirty();
    runtime::invoke(op, backend, out, fn, runtime::raw(x), runtime::raw(h), runtime::raw(plan), base,
                    taps, int(mode), divider.magic, divider.shift);
}

template <Sample T>
Buffer<T> filter(Response response, const Buffer<T> &x, const Buffer<T> &low, const Buffer<T> *high,
                 double sf, size_t taps, size_t chunkSize, Window window, Boundary mode,
                 const std::vector<size_t> &indices, Backend backend) {
    if (!backend_enabled(backend) || (backend != Backend::Cpu && sizeof(T) != 4))
        invalid(op, "unsupported backend or type");
    int total = detail::require_1d_buffer(op, "x", x);
    runtime::require_input(op, backend, *x.raw_buffer());
    detail::require_indices(op, indices, total);
    if (!std::isfinite(sf) || !(sf * .5 > 0) || taps < 3 || taps > 16384 ||
        ((response == Response::High || response == Response::Stop) && taps % 2 == 0) || !chunkSize ||
        chunkSize > INT32_MAX || unsigned(window) > 3 || unsigned(mode) > 4)
        invalid(op, "invalid sample rate, taps, chunk size, window or boundary");
    for (auto cut : {&low, high}) {
        if (!cut)
            continue;
        if (detail::require_1d_buffer(op, "cutoff", *cut) != total)
            invalid(op, "cutoff length mismatch");
        runtime::require_host(op, "cutoff", *cut->raw_buffer());
    }
    bool constant = true;
    for (int i = 0; i < total; ++i) {
        constant &= low(i) == low(0) && (!high || (*high)(i) == (*high)(0));
        if (!(low(i) > 0) || !std::isfinite(low(i)) ||
            (high && (!((*high)(i) > low(i)) || !std::isfinite((*high)(i)))))
            invalid(op, "expected finite positive ordered cutoff values");
    }
    int chunk = std::min(int(chunkSize), total), half = (taps + 1) / 2;
    const size_t capacity = (16 << 20) / (half * sizeof(T));
    bool packed = indices.size() > 1;
    auto windowData = weights(taps, window);
    thread_local Weights scratch;
    scratch.resize(half);
    Buffer<T> out(total);
    if (backend != Backend::Cpu)
        runtime::invoke_device(
            op, backend, [&](void *ctx) { return out.device_malloc(device_interface(backend), ctx); });
    auto frequencies = [&](int at, int count) -> Frequencies {
        // Normalize before clamping to keep tiny positive sample rates representable.
        double a = std::clamp(mean(low.data() + at, count) / sf, 1e-9,
                              .5 * (1 - (high ? 2e-6 : 1e-6)));
        double b = high ? std::clamp(mean(high->data() + at, count) / sf,
                                     std::max(a * (1 + 1e-6), 2e-9), .5 * (1 - 1e-6))
                        : 0;
        return {2 * a, 2 * b};
    };
    size_t seq = 0;
    int begin = 0;
    if (!packed && (constant || total <= chunk)) {
        auto table = workspace<T>(backend, half, 1);
        synthesize(response, taps, frequencies(0, chunk), *windowData, scratch, table.data());
        int planVal = 0;
        Buffer<int> plan = backend == Backend::Cpu ? Buffer<int>(&planVal, 1, 1)
                                                   : Buffer<int>(1, 1);
        plan(0, 0) = 0;
        run(backend, out, x, table, plan, 0, taps, mode, total, false);
        begin = total;
    }
    // Reuse the first piece when all controls are constant.
    Frequencies constantKey{};
    while (begin < total) {
        // Each grid boundary or sequence start adds at most one piece.
        const size_t maxPieces = std::min(size_t(total), (total - 1) / chunk + indices.size());
        const size_t maxRows = constant ? 1 : std::min(capacity, maxPieces);
        const size_t slotCount = std::bit_ceil(2 * maxRows);
        thread_local PlanningScratch cached;
        PlanningScratch local;
        auto &work = backend == Backend::Cpu && maxPieces <= scratchLimit &&
                             slotCount <= scratchLimit
                         ? cached
                         : local;
        auto &[pieces, rows, slots, tags, epoch] = work;
        pieces.clear();
        rows.clear();
        if (maxPieces <= scratchLimit)
            pieces.reserve(maxPieces);
        rows.reserve(maxRows);
        if (slots.size() < slotCount)
            slots.resize(slotCount);
        if (tags.size() < slotCount)
            tags.resize(slotCount);
        if (++epoch == 0) {
            std::fill(tags.begin(), tags.end(), 0);
            ++epoch;
        }
        Frequencies prevKey{};
        int prevRow = -1;
        int at = begin;
        while (at < total) {
            if (seq + 1 < indices.size() && indices[seq + 1] == size_t(at))
                ++seq;
            int start = indices[seq], limit = seq + 1 < indices.size() ? int(indices[seq + 1]) : total;
            int end = at + std::min(limit - at, chunk - at % chunk);
            Frequencies key = constantKey;
            if (!constant || at == 0) {
                key = frequencies(at, end - at);
                constantKey = key;
            }
            if (prevRow < 0 || key != prevKey) {
                const size_t mask = slotCount - 1;
                size_t slot = (std::hash<double>{}(key.first) ^
                               std::rotl(std::hash<double>{}(key.second), 1)) & mask;
                while (tags[slot] == epoch && rows[slots[slot]] != key)
                    slot = (slot + 1) & mask;
                if (tags[slot] != epoch) {
                    if (rows.size() == capacity)
                        break;
                    tags[slot] = epoch;
                    slots[slot] = int(rows.size());
                    rows.push_back(key);
                }
                prevKey = key;
                prevRow = slots[slot];
            }
            pieces.push_back({end, start, limit - start, prevRow});
            at = end;
        }
        auto table = workspace<T>(backend, half, int(rows.size()));
        for (size_t row = 0; row < rows.size(); ++row)
            synthesize(response, taps, rows[row], *windowData, scratch, table.data() + row * half);
        const int fields = packed ? 3 : 1, count = packed ? at - begin : int(pieces.size());
        auto plan = workspace<int>(backend, fields, count);
        int j = 0;
        for (auto p : pieces) {
            if (packed) {
                for (; j < p.end - begin; ++j) {
                    plan(0, j) = p.row;
                    plan(1, j) = p.start;
                    plan(2, j) = p.length;
                }
            } else
                plan(0, j++) = p.row;
        }
        Buffer<T> dst = begin == 0 && at == total
                            ? out
                            : Buffer<T>(detail::crop_varlen_buffer(out, backend, begin, at - begin));
        run(backend, dst, x, table, plan, begin, taps, mode, chunk, packed);
        begin = at;
    }
    if (backend == Backend::Cpu)
        out.set_host_dirty();
    else
        out.set_device_dirty();
    return out;
}

template <Sample T>
Buffer<T> &store(Buffer<T> &x, Buffer<T> result, Backend backend) {
    if (backend == Backend::Cpu) {
        x.copy_from(result);
        x.set_host_dirty();
    } else {
        auto device = device_interface(backend);
        runtime::invoke_device(op, backend, [&](void *ctx) {
            return device->buffer_copy(ctx, result.raw_buffer(), device, x.raw_buffer());
        });
        x.set_device_dirty();
        runtime::finish(op, backend, x.raw_buffer());
    }
    return x;
}
} // namespace
template <Sample T>
Buffer<T> lowpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                  std::size_t chunkSize, Window window, Boundary boundary, Backend backend) {
    return filter(Response::Low, x, cutOff, static_cast<const Buffer<T> *>(nullptr), sf, taps,
                  chunkSize, window, boundary, singleStart(), backend);
}
template <Sample T>
Buffer<T> &lowpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                    std::size_t chunkSize, Window window, Boundary boundary, Backend backend) {
    return store(x, lowpass(x, cutOff, sf, taps, chunkSize, window, boundary, backend), backend);
}
template <Sample T>
Buffer<T> lowpass_varlen(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                         std::size_t chunkSize, Window window, Boundary boundary,
                         const std::vector<std::size_t> &indices, Backend backend) {
    return filter(Response::Low, x, cutOff, static_cast<const Buffer<T> *>(nullptr), sf, taps,
                  chunkSize, window, boundary, indices, backend);
}
template <Sample T>
Buffer<T> lowpass_varlen(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                         std::size_t chunkSize, const std::vector<std::size_t> &indices,
                         Backend backend) {
    return lowpass_varlen(x, cutOff, sf, taps, chunkSize, Window::Kaiser, Boundary::Causal, indices,
                          backend);
}
template <Sample T>
Buffer<T> &lowpass_varlen_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                           std::size_t chunkSize, Window window, Boundary boundary,
                           const std::vector<std::size_t> &indices, Backend backend) {
    return store(x, lowpass_varlen(x, cutOff, sf, taps, chunkSize, window, boundary, indices, backend),
                 backend);
}
template <Sample T>
Buffer<T> &lowpass_varlen_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                           std::size_t chunkSize, const std::vector<std::size_t> &indices,
                           Backend backend) {
    return lowpass_varlen_(x, cutOff, sf, taps, chunkSize, Window::Kaiser, Boundary::Causal, indices,
                           backend);
}
template Buffer<float> lowpass(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                               std::size_t taps, std::size_t chunkSize, Window window,
                               Boundary boundary, Backend backend);
template Buffer<double> lowpass(const Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                std::size_t taps, std::size_t chunkSize, Window window,
                                Boundary boundary, Backend backend);
template Buffer<float> &lowpass_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                 std::size_t taps, std::size_t chunkSize, Window window,
                                 Boundary boundary, Backend backend);
template Buffer<double> &lowpass_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                  std::size_t taps, std::size_t chunkSize, Window window,
                                  Boundary boundary, Backend backend);
template Buffer<float> lowpass_varlen(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                      std::size_t taps, std::size_t chunkSize, Window window,
                                      Boundary boundary, const std::vector<std::size_t> &indices,
                                      Backend backend);
template Buffer<double> lowpass_varlen(const Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                       std::size_t taps, std::size_t chunkSize, Window window,
                                       Boundary boundary, const std::vector<std::size_t> &indices,
                                       Backend backend);
template Buffer<float> lowpass_varlen(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                      std::size_t taps, std::size_t chunkSize,
                                      const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> lowpass_varlen(const Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                       std::size_t taps, std::size_t chunkSize,
                                       const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> &lowpass_varlen_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                        std::size_t taps, std::size_t chunkSize, Window window,
                                        Boundary boundary, const std::vector<std::size_t> &indices,
                                        Backend backend);
template Buffer<double> &lowpass_varlen_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                         std::size_t taps, std::size_t chunkSize, Window window,
                                         Boundary boundary, const std::vector<std::size_t> &indices,
                                         Backend backend);
template Buffer<float> &lowpass_varlen_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                        std::size_t taps, std::size_t chunkSize,
                                        const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> &lowpass_varlen_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                         std::size_t taps, std::size_t chunkSize,
                                         const std::vector<std::size_t> &indices, Backend backend);
template <Sample T>
Buffer<T> highpass(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                   std::size_t chunkSize, Window window, Boundary boundary, Backend backend) {
    return filter(Response::High, x, cutOff, static_cast<const Buffer<T> *>(nullptr), sf, taps,
                  chunkSize, window, boundary, singleStart(), backend);
}
template <Sample T>
Buffer<T> &highpass_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                     std::size_t chunkSize, Window window, Boundary boundary, Backend backend) {
    return store(x, highpass(x, cutOff, sf, taps, chunkSize, window, boundary, backend), backend);
}
template <Sample T>
Buffer<T> highpass_varlen(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                          std::size_t chunkSize, Window window, Boundary boundary,
                          const std::vector<std::size_t> &indices, Backend backend) {
    return filter(Response::High, x, cutOff, static_cast<const Buffer<T> *>(nullptr), sf, taps,
                  chunkSize, window, boundary, indices, backend);
}
template <Sample T>
Buffer<T> highpass_varlen(const Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                          std::size_t chunkSize, const std::vector<std::size_t> &indices,
                          Backend backend) {
    return highpass_varlen(x, cutOff, sf, taps, chunkSize, Window::Kaiser, Boundary::Causal, indices,
                           backend);
}
template <Sample T>
Buffer<T> &highpass_varlen_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                            std::size_t chunkSize, Window window, Boundary boundary,
                            const std::vector<std::size_t> &indices, Backend backend) {
    return store(x, highpass_varlen(x, cutOff, sf, taps, chunkSize, window, boundary, indices, backend),
                 backend);
}
template <Sample T>
Buffer<T> &highpass_varlen_(Buffer<T> &x, const Buffer<T> &cutOff, double sf, std::size_t taps,
                            std::size_t chunkSize, const std::vector<std::size_t> &indices,
                            Backend backend) {
    return highpass_varlen_(x, cutOff, sf, taps, chunkSize, Window::Kaiser, Boundary::Causal, indices,
                            backend);
}
template Buffer<float> highpass(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                std::size_t taps, std::size_t chunkSize, Window window,
                                Boundary boundary, Backend backend);
template Buffer<double> highpass(const Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                 std::size_t taps, std::size_t chunkSize, Window window,
                                 Boundary boundary, Backend backend);
template Buffer<float> &highpass_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                  std::size_t taps, std::size_t chunkSize, Window window,
                                  Boundary boundary, Backend backend);
template Buffer<double> &highpass_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                   std::size_t taps, std::size_t chunkSize, Window window,
                                   Boundary boundary, Backend backend);
template Buffer<float> highpass_varlen(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                       std::size_t taps, std::size_t chunkSize, Window window,
                                       Boundary boundary, const std::vector<std::size_t> &indices,
                                       Backend backend);
template Buffer<double> highpass_varlen(const Buffer<double> &x, const Buffer<double> &cutOff,
                                        double sf, std::size_t taps, std::size_t chunkSize,
                                        Window window, Boundary boundary,
                                        const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> highpass_varlen(const Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                       std::size_t taps, std::size_t chunkSize,
                                       const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> highpass_varlen(const Buffer<double> &x, const Buffer<double> &cutOff,
                                        double sf, std::size_t taps, std::size_t chunkSize,
                                        const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> &highpass_varlen_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                         std::size_t taps, std::size_t chunkSize, Window window,
                                         Boundary boundary, const std::vector<std::size_t> &indices,
                                         Backend backend);
template Buffer<double> &highpass_varlen_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                          std::size_t taps, std::size_t chunkSize, Window window,
                                          Boundary boundary, const std::vector<std::size_t> &indices,
                                          Backend backend);
template Buffer<float> &highpass_varlen_(Buffer<float> &x, const Buffer<float> &cutOff, double sf,
                                         std::size_t taps, std::size_t chunkSize,
                                         const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> &highpass_varlen_(Buffer<double> &x, const Buffer<double> &cutOff, double sf,
                                          std::size_t taps, std::size_t chunkSize,
                                          const std::vector<std::size_t> &indices, Backend backend);
template <Sample T>
Buffer<T> bandpass(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                   double sf, std::size_t taps, std::size_t chunkSize, Window window, Boundary boundary,
                   Backend backend) {
    return filter(Response::Pass, x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, singleStart(),
                  backend);
}
template <Sample T>
Buffer<T> &bandpass_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
                     std::size_t taps, std::size_t chunkSize, Window window, Boundary boundary,
                     Backend backend) {
    return store(x, bandpass(x, lowCutOff, highCutOff, sf, taps, chunkSize, window, boundary, backend),
                 backend);
}
template <Sample T>
Buffer<T> bandpass_varlen(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                          double sf, std::size_t taps, std::size_t chunkSize, Window window,
                          Boundary boundary, const std::vector<std::size_t> &indices, Backend backend) {
    return filter(Response::Pass, x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary,
                  indices, backend);
}
template <Sample T>
Buffer<T> bandpass_varlen(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                          double sf, std::size_t taps, std::size_t chunkSize,
                          const std::vector<std::size_t> &indices, Backend backend) {
    return bandpass_varlen(x, lowCutOff, highCutOff, sf, taps, chunkSize, Window::Kaiser,
                           Boundary::Causal, indices, backend);
}
template <Sample T>
Buffer<T> &bandpass_varlen_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                            double sf, std::size_t taps, std::size_t chunkSize, Window window,
                            Boundary boundary, const std::vector<std::size_t> &indices,
                            Backend backend) {
    return store(x,
                 bandpass_varlen(x, lowCutOff, highCutOff, sf, taps, chunkSize, window, boundary,
                                 indices, backend),
                 backend);
}
template <Sample T>
Buffer<T> &bandpass_varlen_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                            double sf, std::size_t taps, std::size_t chunkSize,
                            const std::vector<std::size_t> &indices, Backend backend) {
    return bandpass_varlen_(x, lowCutOff, highCutOff, sf, taps, chunkSize, Window::Kaiser,
                            Boundary::Causal, indices, backend);
}
template Buffer<float> bandpass(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                std::size_t chunkSize, Window window, Boundary boundary,
                                Backend backend);
template Buffer<double> bandpass(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                 const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                 std::size_t chunkSize, Window window, Boundary boundary,
                                 Backend backend);
template Buffer<float> &bandpass_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                  const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                  std::size_t chunkSize, Window window, Boundary boundary,
                                  Backend backend);
template Buffer<double> &bandpass_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                   const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                   std::size_t chunkSize, Window window, Boundary boundary,
                                   Backend backend);
template Buffer<float> bandpass_varlen(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                       const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                       std::size_t chunkSize, Window window, Boundary boundary,
                                       const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> bandpass_varlen(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                        const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                        std::size_t chunkSize, Window window, Boundary boundary,
                                        const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> bandpass_varlen(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                       const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                       std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                       Backend backend);
template Buffer<double> bandpass_varlen(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                        const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                        std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                        Backend backend);
template Buffer<float> &bandpass_varlen_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                         const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                         std::size_t chunkSize, Window window, Boundary boundary,
                                         const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> &bandpass_varlen_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                          const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                          std::size_t chunkSize, Window window, Boundary boundary,
                                          const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> &bandpass_varlen_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                         const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                         std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                         Backend backend);
template Buffer<double> &bandpass_varlen_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                          const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                          std::size_t chunkSize,
                                          const std::vector<std::size_t> &indices, Backend backend);
template <Sample T>
Buffer<T> bandstop(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                   double sf, std::size_t taps, std::size_t chunkSize, Window window, Boundary boundary,
                   Backend backend) {
    return filter(Response::Stop, x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary, singleStart(),
                  backend);
}
template <Sample T>
Buffer<T> &bandstop_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff, double sf,
                     std::size_t taps, std::size_t chunkSize, Window window, Boundary boundary,
                     Backend backend) {
    return store(x, bandstop(x, lowCutOff, highCutOff, sf, taps, chunkSize, window, boundary, backend),
                 backend);
}
template <Sample T>
Buffer<T> bandstop_varlen(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                          double sf, std::size_t taps, std::size_t chunkSize, Window window,
                          Boundary boundary, const std::vector<std::size_t> &indices, Backend backend) {
    return filter(Response::Stop, x, lowCutOff, &highCutOff, sf, taps, chunkSize, window, boundary,
                  indices, backend);
}
template <Sample T>
Buffer<T> bandstop_varlen(const Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                          double sf, std::size_t taps, std::size_t chunkSize,
                          const std::vector<std::size_t> &indices, Backend backend) {
    return bandstop_varlen(x, lowCutOff, highCutOff, sf, taps, chunkSize, Window::Kaiser,
                           Boundary::Causal, indices, backend);
}
template <Sample T>
Buffer<T> &bandstop_varlen_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                            double sf, std::size_t taps, std::size_t chunkSize, Window window,
                            Boundary boundary, const std::vector<std::size_t> &indices,
                            Backend backend) {
    return store(x,
                 bandstop_varlen(x, lowCutOff, highCutOff, sf, taps, chunkSize, window, boundary,
                                 indices, backend),
                 backend);
}
template <Sample T>
Buffer<T> &bandstop_varlen_(Buffer<T> &x, const Buffer<T> &lowCutOff, const Buffer<T> &highCutOff,
                            double sf, std::size_t taps, std::size_t chunkSize,
                            const std::vector<std::size_t> &indices, Backend backend) {
    return bandstop_varlen_(x, lowCutOff, highCutOff, sf, taps, chunkSize, Window::Kaiser,
                            Boundary::Causal, indices, backend);
}
template Buffer<float> bandstop(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                std::size_t chunkSize, Window window, Boundary boundary,
                                Backend backend);
template Buffer<double> bandstop(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                 const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                 std::size_t chunkSize, Window window, Boundary boundary,
                                 Backend backend);
template Buffer<float> &bandstop_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                  const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                  std::size_t chunkSize, Window window, Boundary boundary,
                                  Backend backend);
template Buffer<double> &bandstop_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                   const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                   std::size_t chunkSize, Window window, Boundary boundary,
                                   Backend backend);
template Buffer<float> bandstop_varlen(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                       const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                       std::size_t chunkSize, Window window, Boundary boundary,
                                       const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> bandstop_varlen(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                        const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                        std::size_t chunkSize, Window window, Boundary boundary,
                                        const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> bandstop_varlen(const Buffer<float> &x, const Buffer<float> &lowCutOff,
                                       const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                       std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                       Backend backend);
template Buffer<double> bandstop_varlen(const Buffer<double> &x, const Buffer<double> &lowCutOff,
                                        const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                        std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                        Backend backend);
template Buffer<float> &bandstop_varlen_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                         const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                         std::size_t chunkSize, Window window, Boundary boundary,
                                         const std::vector<std::size_t> &indices, Backend backend);
template Buffer<double> &bandstop_varlen_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                          const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                          std::size_t chunkSize, Window window, Boundary boundary,
                                          const std::vector<std::size_t> &indices, Backend backend);
template Buffer<float> &bandstop_varlen_(Buffer<float> &x, const Buffer<float> &lowCutOff,
                                         const Buffer<float> &highCutOff, double sf, std::size_t taps,
                                         std::size_t chunkSize, const std::vector<std::size_t> &indices,
                                         Backend backend);
template Buffer<double> &bandstop_varlen_(Buffer<double> &x, const Buffer<double> &lowCutOff,
                                          const Buffer<double> &highCutOff, double sf, std::size_t taps,
                                          std::size_t chunkSize,
                                          const std::vector<std::size_t> &indices, Backend backend);
} // namespace vdsp::fir
