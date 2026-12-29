#pragma once

struct halide_device_interface_t;

namespace vdsp {

enum class Backend { Cpu, Metal, Cuda, OpenCL };

// Report whether this build includes support for backend (not a hardware or driver probe).
// Backend::Cpu is always enabled.
bool backend_enabled(Backend backend) noexcept;

// Return the internal Halide device interface for explicit caller-managed transfers.
// Return nullptr for Backend::Cpu; throw std::invalid_argument if backend was not built.
const halide_device_interface_t *device_interface(Backend backend);

}  // namespace vdsp
