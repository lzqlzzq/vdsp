#include "op.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#if VDSP_USE_JIT
#include "pipeline.hpp"
#include "runtime/jit.hpp"
#else
#include "pointwise_kernels.hpp"
#endif

namespace vdsp::detail {

template<Sample T>
void PointwiseOp::run_single(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                             const PointwiseUnaryParams &params, ExecutionFrame &frame) const {
    const auto n = static_cast<std::int32_t>(in.size());
    const bool allocateOut = (out.storage() == nullptr);
    auto inHalide = in.storage()->template to_typed<T>();
    Halide::Runtime::Buffer<T> outHalide =
        allocateOut ? Halide::Runtime::Buffer<T>(n) : out.storage()->template to_typed<T>();
    const T alpha = static_cast<T>(params.alpha);
    const T gamma = static_cast<T>(params.gamma);

#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    const auto fn = cache.get("pointwise", backend, 0, [](const Halide::Target &target) {
        return pointwise::compileUnary<T>(target);
    });
    auto runSlice = [&](Halide::Runtime::Buffer<T> &xBuf, Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, xBuf, alpha, gamma, params.op);
    };
#else
    const auto fn = generated::pointwise_unary<T>(backend);
    auto runSlice = [&](Halide::Runtime::Buffer<T> &xBuf, Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, runtime::raw(xBuf), alpha, gamma,
                         params.op);
    };
#endif

    if (backend == Backend::Cpu && n > 4096 && (n % 4096) != 0) {
        const std::int32_t full = (n / 4096) * 4096;
        const std::int32_t rem = n - full;
        Halide::Runtime::Buffer<T> xFull(inHalide.data(), full);
        Halide::Runtime::Buffer<T> yFull(outHalide.data(), full);
        xFull.set_host_dirty(true);
        runSlice(xFull, yFull);
        Halide::Runtime::Buffer<T> xRem(inHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> yRem(outHalide.data() + full, rem);
        xRem.set_host_dirty(true);
        runSlice(xRem, yRem);
    } else {
        runSlice(inHalide, outHalide);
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

template<Sample T>
void PointwiseOp::run_single(Backend backend, Buffer<T> &out, const Buffer<T> &a,
                             const Buffer<T> &b, const PointwiseBinaryParams &params,
                             ExecutionFrame &frame) const {
    const auto n = static_cast<std::int32_t>(a.size());
    const bool allocateOut = (out.storage() == nullptr);
    auto aHalide = a.storage()->template to_typed<T>();
    auto bHalide = b.storage()->template to_typed<T>();
    Halide::Runtime::Buffer<T> outHalide =
        allocateOut ? Halide::Runtime::Buffer<T>(n) : out.storage()->template to_typed<T>();
    const T alpha = static_cast<T>(params.alpha);
    const T beta = static_cast<T>(params.beta);
    const T gamma = static_cast<T>(params.gamma);

#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    const auto fn = cache.get("pointwise", backend, 1, [](const Halide::Target &target) {
        return pointwise::compileBinary<T>(target);
    });
    auto runSlice = [&](Halide::Runtime::Buffer<T> &aBuf, Halide::Runtime::Buffer<T> &bBuf,
                        Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, aBuf, bBuf, alpha, beta, gamma, params.op);
    };
#else
    const auto fn = generated::pointwise_binary<T>(backend);
    auto runSlice = [&](Halide::Runtime::Buffer<T> &aBuf, Halide::Runtime::Buffer<T> &bBuf,
                        Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, runtime::raw(aBuf), runtime::raw(bBuf),
                         alpha, beta, gamma, params.op);
    };
#endif

    if (backend == Backend::Cpu && n > 4096 && (n % 4096) != 0) {
        const std::int32_t full = (n / 4096) * 4096;
        const std::int32_t rem = n - full;
        Halide::Runtime::Buffer<T> aFull(aHalide.data(), full);
        Halide::Runtime::Buffer<T> bFull(bHalide.data(), full);
        Halide::Runtime::Buffer<T> yFull(outHalide.data(), full);
        aFull.set_host_dirty(true);
        bFull.set_host_dirty(true);
        runSlice(aFull, bFull, yFull);
        Halide::Runtime::Buffer<T> aRem(aHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> bRem(bHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> yRem(outHalide.data() + full, rem);
        aRem.set_host_dirty(true);
        bRem.set_host_dirty(true);
        runSlice(aRem, bRem, yRem);
    } else {
        runSlice(aHalide, bHalide, outHalide);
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

template void PointwiseOp::run_single<float>(Backend, Buffer<float> &, const Buffer<float> &,
                                             const PointwiseUnaryParams &, ExecutionFrame &) const;
template void PointwiseOp::run_single<double>(Backend, Buffer<double> &, const Buffer<double> &,
                                              const PointwiseUnaryParams &, ExecutionFrame &) const;
template void PointwiseOp::run_single<float>(Backend, Buffer<float> &, const Buffer<float> &,
                                             const Buffer<float> &, const PointwiseBinaryParams &,
                                             ExecutionFrame &) const;
template void PointwiseOp::run_single<double>(Backend, Buffer<double> &, const Buffer<double> &,
                                              const Buffer<double> &, const PointwiseBinaryParams &,
                                              ExecutionFrame &) const;

}  // namespace vdsp::detail
