#include "runtime.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {
void record_error(vdsp::runtime::ErrorContext &error, const char *message) {
    std::lock_guard<std::mutex> lock(error.mutex);
    if (!error.message[0]) {
        const auto n = std::min(std::strlen(message), sizeof(error.message) - 1);
        std::memcpy(error.message, message, n);
    }
}
}  // namespace

#if VDSP_USE_JIT
#include "jit.hpp"
#else
// Halide multi-target wrappers call the unprefixed feature probe. Route it
// to the package runtime without exporting a second Halide entry point.
extern "C" int vdsp_rt_can_use_target_features(int count, const uint64_t *features);
extern "C"
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("hidden")))
#endif
int halide_can_use_target_features(int count, const uint64_t *features) {
    return vdsp_rt_can_use_target_features(count, features);
}

extern "C" void vdsp_rt_error(void *context, const char *message) {
    if (!context) return;
    record_error(*static_cast<vdsp::runtime::ErrorContext *>(context), message);
}
#if VDSP_WITH_METAL
extern "C" const halide_device_interface_t *vdsp_rt_metal_device_interface();
#endif
#if VDSP_WITH_CUDA
extern "C" const halide_device_interface_t *vdsp_rt_cuda_device_interface();
#endif
#if VDSP_WITH_OPENCL
extern "C" const halide_device_interface_t *vdsp_rt_opencl_device_interface();
#endif

#endif

namespace vdsp {
bool backend_enabled(Backend backend) noexcept {
    switch (backend) {
    case Backend::Cpu: return true;
    case Backend::Metal: return VDSP_WITH_METAL;
    case Backend::Cuda: return VDSP_WITH_CUDA;
    case Backend::OpenCL: return VDSP_WITH_OPENCL;
    }
    return false;
}
#if VDSP_USE_JIT
const halide_device_interface_t *device_interface(Backend backend) {
    const auto target = runtime::target_for(backend);
    if (backend == Backend::Cpu) return nullptr;
    return Halide::get_device_interface_for_device_api(
        Halide::get_default_device_api_for_target(target), target, "vdsp::device_interface");
}
#else
const halide_device_interface_t *device_interface(Backend backend) {
    if (!backend_enabled(backend)) throw std::invalid_argument("vdsp: backend not built");
    switch (backend) {
    case Backend::Cpu: return nullptr;
#if VDSP_WITH_METAL
    case Backend::Metal: return vdsp_rt_metal_device_interface();
#endif
#if VDSP_WITH_CUDA
    case Backend::Cuda: return vdsp_rt_cuda_device_interface();
#endif
#if VDSP_WITH_OPENCL
    case Backend::OpenCL: return vdsp_rt_opencl_device_interface();
#endif
    default: throw std::invalid_argument("vdsp: backend not built");
    }
}
#endif
}  // namespace vdsp

namespace vdsp::runtime {
#if VDSP_USE_JIT
Halide::Target target_for(Backend backend) {
    if (!backend_enabled(backend)) throw std::invalid_argument("vdsp: backend not built");
    auto target = Halide::get_host_target();
    switch (backend) {
    case Backend::Cpu: break;
    case Backend::Metal: target.set_feature(Halide::Target::Metal); break;
    case Backend::Cuda: target.set_feature(Halide::Target::CUDA); break;
    case Backend::OpenCL: target.set_feature(Halide::Target::OpenCL); break;
    }
    return target;
}
#endif

[[noreturn]] void fail(const char *op, Backend backend, const char *stage, const std::string &message) {
    const char *name = backend == Backend::Cpu ? "CPU" : backend == Backend::Metal ? "Metal" :
                       backend == Backend::Cuda ? "CUDA" : "OpenCL";
    throw std::runtime_error(std::string("vdsp::") + op + ": " + name + " " + stage + " failed: " + message);
}

void require_host(const char *op, const char *input, const halide_buffer_t &buffer) {
    if (!buffer.host || buffer.device_dirty())
        throw std::invalid_argument(std::string("vdsp::") + op + ": " + input + " requires a current host copy");
}

void invoke_device(const char *op, Backend backend, const std::function<int(void *)> &call) {
    ErrorContext error;
#if VDSP_USE_JIT
    struct Context : Halide::JITUserContext { ErrorContext *error; } context;
    context.error = &error;
    context.handlers.custom_error = [](Halide::JITUserContext *ctx, const char *message) {
        record_error(*static_cast<Context *>(ctx)->error, message);
    };
    int status;
    try {
        status = call(static_cast<Halide::JITUserContext *>(&context));
    } catch (const Halide::Error &e) {
        fail(op, backend, "device operation", e.what());
    }
#else
    const int status = call(&error);
#endif
    if (status) fail(op, backend, "device operation", std::to_string(status) + ": " + error.message);
}

void require_input(const char *op, Backend backend, const halide_buffer_t &buffer) {
    if (!backend_enabled(backend))
        throw std::invalid_argument(std::string("vdsp::") + op + ": backend not included in this build");
    if (backend == Backend::Cpu) require_host(op, "input", buffer);
    else if (!buffer.device || buffer.host_dirty() || buffer.device_interface != device_interface(backend))
        throw std::invalid_argument(std::string("vdsp::") + op + ": explicitly upload input to the selected GPU first");
}

Backend buffer_backend(const char *op, const halide_buffer_t &buffer) {
    if (!buffer.device) {
        require_input(op, Backend::Cpu, buffer);
        return Backend::Cpu;
    }
    for (const auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (backend_enabled(backend) && buffer.device_interface == device_interface(backend)) {
            require_input(op, backend, buffer);
            return backend;
        }
    }
    throw std::invalid_argument(std::string("vdsp::") + op + ": unknown input device interface");
}

void finish(const char *op, Backend backend, halide_buffer_t *output) {
    // Complete uses of inputs/metadata before their owners can release them; no download.
    if (backend != Backend::Cpu) {
        if (!output->device || !output->device_interface)
            fail(op, backend, "synchronization", "missing output device allocation");
        const int status = output->device_interface->device_sync(nullptr, output);
        if (status) fail(op, backend, "synchronization", std::to_string(status));
    }
}
}  // namespace vdsp::runtime
