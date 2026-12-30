#pragma once

#include "core/runtime/runtime.hpp"
#if VDSP_USE_JIT
#include "core/runtime/jit.hpp"
#endif

#include <deque>
#include <optional>
#include <utility>

namespace vdsp::runtime {

class ExecutionScope {
#if VDSP_USE_JIT
    using Context = runtime::JitContextSlot;
#else
    using Context = runtime::ErrorContext;
#endif
    struct DeviceWork {
        std::deque<Context> contexts;
        std::deque<Halide::Runtime::Buffer<void>> retained;
        Halide::Runtime::Buffer<void> anchor;
        bool pending = false;
    };

public:
    explicit ExecutionScope(Backend backend) : backend_(backend) {
        if (backend != Backend::Cpu) work_.emplace();
    }

    ExecutionScope(const ExecutionScope &) = delete;
    ExecutionScope &operator=(const ExecutionScope &) = delete;
    ~ExecutionScope() noexcept { drain(); }

    Backend backend() const noexcept { return backend_; }

    // Pass the retained descriptor itself. A kernel can attach its first
    // device allocation to a host-only argument during invocation.
    template<typename T>
    halide_buffer_t *metadata(Halide::Runtime::Buffer<T> &buf) {
        if (!work_) return buf.raw_buffer();
        return work_->retained.emplace_back(std::move(buf)).raw_buffer();
    }

    template<typename T, typename Submit>
    void submit(Halide::Runtime::Buffer<T> &out, const Halide::Runtime::Buffer<T> &input,
                Submit &&call) {
        auto &work = *work_;
        auto &context = work.contexts.emplace_back();
        work.anchor = out.has_device_allocation() ? out : input;
        work.pending = true;
        try {
            call(context);
            // Hold newly allocated local outputs until adoption succeeds.
            if (out.has_device_allocation()) work.anchor = out;
        } catch (...) {
            drain();  // The caller still owns out, including partial allocations.
            throw;
        }
    }

    template<typename T, typename U, typename Kernel, typename... Args>
    void enqueue(const char *op, Halide::Runtime::Buffer<T> &out, const Kernel &kernel,
                 const Halide::Runtime::Buffer<U> &input, Args &&...args) {
        if (!work_) {
            Context context;
            runtime::enqueue_with_context(context, op, backend_, out, kernel, runtime::raw(input),
                                          std::forward<Args>(args)...);
            return;
        }
        auto &src = work_->retained.emplace_back(input);
        auto &dst = work_->retained.emplace_back(out);
        dst.set_host_dirty(false);
        submit(dst, src, [&](Context &context) {
            runtime::enqueue_with_context(context, op, backend_, dst, kernel, src.raw_buffer(),
                                          std::forward<Args>(args)...);
        });
        out = dst;
    }

    void sync(const char *op, halide_buffer_t *finalOutput) {
        if (!work_) return;
        runtime::finish(op, backend_, finalOutput);
        work_->pending = false;
        for (auto &slot : work_->contexts) {
#if VDSP_USE_JIT
            auto &error = slot.error;
#else
            auto &error = slot;
#endif
            const auto message = error.description();
            if (!message.empty()) runtime::fail(op, backend_, "device execution", message);
        }
        work_->retained.clear();
        work_->contexts.clear();
        work_->anchor = Halide::Runtime::Buffer<void>();
    }

private:
    void drain() noexcept {
        if (!work_ || !work_->pending) return;
        auto *raw = work_->anchor.raw_buffer();
        if (raw->device && raw->device_interface) {
            raw->device_interface->device_sync(nullptr, raw);
        }
        work_->pending = false;
    }

    Backend backend_;
    // An empty optional does not construct deques on the CPU path.
    std::optional<DeviceWork> work_;
};

}  // namespace vdsp::runtime
