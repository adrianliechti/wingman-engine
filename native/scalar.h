// Test-only scalar definitions for validating the shared device source.
#include <cmath>
#include <cstring>
#include <cstdint>

typedef unsigned int uint;
#define WM_DEVICE
#define WM_INLINE inline
#define WM_LANES 1
#define WM_KERNEL(name) static void name(float *out, const float *x, const float *y, const uint *w, wm_params p, uint row)
static const uint lane = 0;
static float wm_sum(float v) { return v; }
static float wm_max(float v) { return v; }
static uint wm_bits(float v) {
    uint b;
    std::memcpy(&b, &v, sizeof b);
    return b;
}
static float wm_float(uint bits) {
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}
static float wm_half(uint bits) {
    uint exp = (bits >> 10) & 31;
    float value = float(bits & 1023);
    value = exp ? std::ldexp(1024.0f+value, int(exp)-25) : std::ldexp(value,-24);
    return (bits & 32768) ? -value : value;
}
