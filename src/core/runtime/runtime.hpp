#pragma once
#include "vdsp/backend.hpp"
#include <HalideBuffer.h>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

namespace vdsp::runtime {
[[noreturn]] void fail(const char *op, Backend backend, const char *stage, const std::string &message);
void require_host(const char *op, const char *input, const halide_buffer_t &buffer);
void require_input(const char *op, Backend backend, const halide_buffer_t &buffer);
Backend buffer_backend(const char *op, const halide_buffer_t &buffer);
void finish(const char *op, Backend backend, halide_buffer_t *output);
// Execute runtime device operations with a per-call error handler.
void invoke_device(const char *op, Backend backend, const std::function<int(void *)> &call);

template<typename T>
halide_buffer_t *raw(const Halide::Runtime::Buffer<T> &buffer) {
    return const_cast<halide_buffer_t *>(buffer.raw_buffer());
}

struct ErrorContext {
    std::mutex mutex;
    char message[2048]{};
    void record(const char *text);
    std::string description() {
        std::lock_guard lock(mutex);
        return message;
    }
};

#if !VDSP_USE_JIT
extern "C" decltype(halide_do_par_for) vdsp_rt_do_par_for;
#endif

// Run synchronous, non-throwing host tasks on the same pool as the AOT kernels.
// JIT libraries do not link the prefixed AOT runtime.
template<typename Task>
void for_each_host_task(const char *op, int count, Task task) {
    static_assert(noexcept(task(0)));
#if VDSP_USE_JIT
    (void)op;
    for (int i = 0; i < count; ++i) task(i);
#else
    auto invoke = [](void *, int i, uint8_t *closure) {
        (*reinterpret_cast<Task *>(closure))(i);
        return 0;
    };
    ErrorContext error;
    const int status =
        vdsp_rt_do_par_for(&error, invoke, 0, count, reinterpret_cast<uint8_t *>(&task));
    if (status) fail(op, Backend::Cpu, "host tasks", std::to_string(status) + ": " + error.description());
#endif
}

#if !VDSP_USE_JIT
// Enqueue one AOT kernel without synchronizing the device stream.
template<typename T, typename Kernel, typename... Args>
void enqueue_with_context(ErrorContext &error, const char *op, Backend backend,
                          Halide::Runtime::Buffer<T> &out, const Kernel &kernel, Args &&...args) {
    const int status = kernel(&error, std::forward<Args>(args)..., out.raw_buffer());
    if (status) fail(op, backend, "AOT execution", std::to_string(status) + ": " + error.description());
}

#endif
}  // namespace vdsp::runtime
