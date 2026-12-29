#pragma once

#include "vdsp/backend.hpp"
#include <Halide.h>
#include <map>
#include <mutex>
#include <stdexcept>

namespace vdsp::runtime {
inline Halide::Target generator_target(Backend backend) {
    if (!backend_enabled(backend)) throw std::invalid_argument("vdsp: backend not built");
    auto target = Halide::get_host_target();
    switch (backend) {
    case Backend::Cpu:
        break;
    case Backend::Metal:
        target.set_feature(Halide::Target::Metal);
        break;
    case Backend::Cuda:
        target.set_feature(Halide::Target::CUDA);
        break;
    case Backend::OpenCL:
        target.set_feature(Halide::Target::OpenCL);
        break;
    }
    return target;
}

// Keep a separate slot for each generated variant and C++ sample type.
class JitGeneratorSlot {
    std::mutex mutex_;
    std::map<Backend, Halide::Callable> entries_;

public:
    const Halide::Callable &get(Backend backend, const char *name,
                                const Halide::GeneratorParamsMap &params) {
        std::lock_guard lock(mutex_);
        if (auto it = entries_.find(backend); it != entries_.end()) return it->second;
        try {
            Halide::GeneratorContext context(generator_target(backend));
            auto gen = Halide::Internal::GeneratorRegistry::create(name, context);
            if (!gen) throw std::runtime_error(std::string("vdsp: unknown generator ") + name);
            gen->set_generatorparam_values(params);
            auto fn = gen->compile_to_callable();
            return entries_.emplace(backend, std::move(fn)).first->second;
        } catch (const Halide::Error &e) {
            throw std::runtime_error(std::string("vdsp: JIT compilation failed for ") + name + ": " +
                                     e.what());
        }
    }
};

// Adapt the opaque invocation context to the Halide callable ABI.
struct JitKernel {
    const Halide::Callable &fn;

    template<typename... Args> int operator()(void *context, Args... args) const {
        try {
#ifdef VDSP_EXTERNAL_JIT
            // The installed AOT library uses a different runtime and context ABI.
            (void)context;
            return fn(args...);
#else
            return fn(static_cast<Halide::JITUserContext *>(context), args...);
#endif
        } catch (const Halide::Error &e) {
            throw std::runtime_error(std::string("vdsp: JIT execution failed: ") + e.what());
        }
    }
};
}  // namespace vdsp::runtime
