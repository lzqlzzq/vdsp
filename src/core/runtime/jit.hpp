#pragma once
#include "core/runtime/runtime.hpp"
#include <Halide.h>

namespace vdsp::runtime {

struct JitContextSlot : Halide::JITUserContext {
    ErrorContext error;

    JitContextSlot() {
        handlers.custom_error = [](Halide::JITUserContext *ctx, const char *message) {
            static_cast<JitContextSlot *>(ctx)->error.record(message);
        };
    }
};

template<typename T, typename Kernel, typename... Args>
void enqueue_with_context(JitContextSlot &slot, const char *op, Backend backend,
                          Halide::Runtime::Buffer<T> &out, const Kernel &fn, Args &&...args) {
    try {
        const int status = fn(static_cast<Halide::JITUserContext *>(&slot), std::forward<Args>(args)...,
                              out.raw_buffer());
        if (status)
            fail(op, backend, "JIT execution",
                 std::to_string(status) + ": " + slot.error.description());
    } catch (const Halide::Error &error) {
        fail(op, backend, "JIT execution", error.what());
    }
}

}  // namespace vdsp::runtime
