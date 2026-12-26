#pragma once
#include "runtime.hpp"
#include <Halide.h>
#include <map>

namespace vdsp::runtime {
Halide::Target target_for(Backend backend);

struct JitContextSlot : Halide::JITUserContext {
    ErrorContext error;

    JitContextSlot() {
        handlers.custom_error = [](Halide::JITUserContext *ctx, const char *message) {
            static_cast<JitContextSlot *>(ctx)->error.record(message);
        };
    }
};

template<typename T, typename... Args>
void enqueue_with_context(JitContextSlot &slot, const char *op, Backend backend,
                          Halide::Runtime::Buffer<T> &out, const Halide::Callable &fn,
                          Args &&...args) {
    try {
        const int status = fn(static_cast<Halide::JITUserContext *>(&slot),
                              std::forward<Args>(args)..., out.raw_buffer());
        if (status) fail(op, backend, "JIT execution", std::to_string(status) + ": " + slot.error.description());
    } catch (const Halide::Error &error) {
        fail(op, backend, "JIT execution", error.what());
    }
}

// Each operator owns a cache. Backend is always part of the key, not caller convention.
template<typename Key>
class JitCache {
    std::mutex mutex_;
    std::map<std::pair<Backend, Key>, Halide::Callable> entries_;
public:
    template<typename Build>
    Halide::Callable get(const char *op, Backend backend, const Key &key, Build &&build) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto fullKey = std::make_pair(backend, key);
        if (const auto it = entries_.find(fullKey); it != entries_.end()) return it->second;
        try {
            auto fn = build(target_for(backend));
            entries_.emplace(fullKey, fn);
            return fn;
        } catch (const Halide::Error &error) {
            fail(op, backend, "JIT compilation", error.what());
        }
    }
};

template<typename T, typename... Args>
void enqueue(const char *op, Backend backend, Halide::Runtime::Buffer<T> &out,
             const Halide::Callable &fn, Args &&...args) {
    try {
        const int status = fn(std::forward<Args>(args)..., out.raw_buffer());
        if (status) fail(op, backend, "JIT execution", std::to_string(status));
    } catch (const Halide::Error &error) {
        fail(op, backend, "JIT execution", error.what());
    }
}

template<typename T, typename... Args>
void invoke(const char *op, Backend backend, Halide::Runtime::Buffer<T> &out,
            const Halide::Callable &fn, Args &&...args) {
    enqueue(op, backend, out, fn, std::forward<Args>(args)...);
    finish(op, backend, out.raw_buffer());
}
}  // namespace vdsp::runtime
