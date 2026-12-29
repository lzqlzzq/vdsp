#pragma once

struct halide_device_interface_t;

namespace vdsp {
enum class Backend { Cpu, Metal, Cuda, OpenCL };
// Build-time availability, not a hardware/driver probe. CPU is always enabled.
bool backend_enabled(Backend backend) noexcept;
// For explicit caller-owned Buffer::copy_to_device/device_malloc operations.
// CPU returns nullptr; a backend excluded from this build throws invalid_argument.
const halide_device_interface_t *device_interface(Backend backend);
}  // namespace vdsp
