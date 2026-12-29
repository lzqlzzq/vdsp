#include <cstdint>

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
