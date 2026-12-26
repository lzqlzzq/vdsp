#pragma once

#include "runtime/runtime.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#endif

#include <deque>
#include <optional>
#include <utility>

namespace vdsp::detail {

class ExecutionFrame {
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
    explicit ExecutionFrame(Backend backend) : backend_(backend) {
        if (backend != Backend::Cpu) work_.emplace();
    }

    ExecutionFrame(const ExecutionFrame &) = delete;
    ExecutionFrame &operator=(const ExecutionFrame &) = delete;
    ~ExecutionFrame() noexcept { drain(); }

    Backend backend() const noexcept { return backend_; }

    // Pass the retained descriptor itself. A kernel can attach its first
    // device allocation to a host-only argument during invocation.
    template<typename T>
    halide_buffer_t *metadata(Halide::Runtime::Buffer<T> &buf) {
        if (!work_) return buf.raw_buffer();
        return work_->retained.emplace_back(std::move(buf)).raw_buffer();
    }

    template<typename T>
    void retain(const Halide::Runtime::Buffer<T> &buf) {
        if (work_) work_->retained.emplace_back(buf);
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

    template<typename T, typename Kernel, typename... Args>
    void enqueue(const char *op, Halide::Runtime::Buffer<T> &out, const Kernel &kernel,
                 const Halide::Runtime::Buffer<T> &input, Args &&...args) {
        if (!work_) {
            runtime::enqueue(op, backend_, out, kernel, runtime::raw(input),
                             std::forward<Args>(args)...);
            return;
        }
        out.set_host_dirty(false);
        submit(out, input, [&](Context &context) {
            runtime::enqueue_with_context(context, op, backend_, out, kernel, runtime::raw(input),
                                          std::forward<Args>(args)...);
        });
    }

    void copy(const char *op, Halide::Runtime::Buffer<void> &out,
              const Halide::Runtime::Buffer<void> &input, halide_buffer_t src) {
        retain(input);
        submit(out, input, [&](Context &context) {
#if VDSP_USE_JIT
            auto *ctx = static_cast<Halide::JITUserContext *>(&context);
            auto &error = context.error;
#else
            auto *ctx = &context;
            auto &error = context;
#endif
            const auto *device = src.device_interface;
            src.host = nullptr;
            const int status = device->buffer_copy(ctx, &src, device, out.raw_buffer());
            if (status) runtime::fail(op, backend_, "device copy",
                                      std::to_string(status) + ": " + error.description());
        });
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

}  // namespace vdsp::detail
