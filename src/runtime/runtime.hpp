#pragma once
#include "vdsp/backend.hpp"
#include <HalideBuffer.h>
#include <mutex>
#include <string>
#include <utility>

namespace vdsp::runtime {
[[noreturn]] void fail(const char *op, Backend backend, const char *stage, const std::string &message);
void require_host(const char *op, const char *input, const halide_buffer_t &buffer);
void require_input(const char *op, Backend backend, const halide_buffer_t &buffer);
void finish(const char *op, Backend backend, halide_buffer_t *output);

template<typename T>
halide_buffer_t *raw(const Halide::Runtime::Buffer<T> &buffer) {
    return const_cast<halide_buffer_t *>(buffer.raw_buffer());
}

#if !VDSP_USE_JIT
struct ErrorContext {
    std::mutex mutex;
    char message[2048]{};
};

// One output, appended to the typed generated signature; inputs stay owned by the caller.
template<typename T, typename Kernel, typename... Args>
void invoke(const char *op, Backend backend, Halide::Runtime::Buffer<T> &out,
            Kernel kernel, Args &&...args) {
    ErrorContext error;
    const int status = kernel(&error, std::forward<Args>(args)..., out.raw_buffer());
    if (status) fail(op, backend, "AOT execution", std::to_string(status) + ": " + error.message);
    finish(op, backend, out.raw_buffer());
}
#endif
}  // namespace vdsp::runtime
