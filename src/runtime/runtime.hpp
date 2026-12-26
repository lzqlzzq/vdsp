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
// Enqueue one AOT kernel without synchronizing the device stream.
template<typename T, typename Kernel, typename... Args>
void enqueue_with_context(ErrorContext &error, const char *op, Backend backend,
                          Halide::Runtime::Buffer<T> &out, Kernel kernel, Args &&...args) {
    const int status = kernel(&error, std::forward<Args>(args)..., out.raw_buffer());
    if (status) fail(op, backend, "AOT execution", std::to_string(status) + ": " + error.description());
}

template<typename T, typename Kernel, typename... Args>
void enqueue(const char *op, Backend backend, Halide::Runtime::Buffer<T> &out,
             Kernel kernel, Args &&...args) {
    ErrorContext error;
    enqueue_with_context(error, op, backend, out, kernel, std::forward<Args>(args)...);
}

// One output, appended to the typed generated signature; inputs stay owned by the caller.
template<typename T, typename Kernel, typename... Args>
void invoke(const char *op, Backend backend, Halide::Runtime::Buffer<T> &out,
            Kernel kernel, Args &&...args) {
    enqueue(op, backend, out, kernel, std::forward<Args>(args)...);
    finish(op, backend, out.raw_buffer());
}
#endif
}  // namespace vdsp::runtime
