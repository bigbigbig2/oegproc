#ifndef OEGPROC_MATERIAL_SUPPORT_H
#define OEGPROC_MATERIAL_SUPPORT_H

#include <stdint.h>

#if defined(_WIN32)
  #if defined(oegproc_material_offline_EXPORTS)
    #define OEGPROC_OFFLINE_API __declspec(dllexport)
  #else
    #define OEGPROC_OFFLINE_API __declspec(dllimport)
  #endif
#else
  #define OEGPROC_OFFLINE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    OEGPROC_SUPPORT_OFFLINE_MAX_BYTES = 320,
    OEGPROC_SUPPORT_OFFLINE_MAX_RINGS = 12,
    OEGPROC_SUPPORT_OFFLINE_MAX_SEGS = 38
};

/* Offline OpenCV 4.6.0 + msdfgen v1.13 chained quadratic support initializer.
 * Input values are row-major linear [0, 1] on up to 288x288 texels.
 * Micro-noise contours with area < max(min_ring_area, 1.0) are pruned cleanly;
 * surviving macro contours are ranked by boundary-contrast-weighted area in
 * topological parent-before-hole order and packed up to min(out_cap, 320) bytes.
 * Returns encoded byte length (0 for empty/pure-speckle fields),
 * -1 for invalid input, -2 if out_cap < 28 when a valid ring exists, -3 on exception.
 */
OEGPROC_OFFLINE_API int32_t oegproc_fit_support_s0(
    const float* values,
    int32_t width,
    int32_t height,
    float iso,
    float max_fit_error,
    float min_ring_area,
    uint8_t* out_stream,
    int32_t out_cap
);

/* Unmodified upstream msdfgen v1.13 double-precision oracle on the S0 stream.
 * Used by Gate 1 native parity tests to verify client oegproc_eval_support_s0.
 */
OEGPROC_OFFLINE_API int32_t oegproc_support_s0_eval_msdfgen(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
);

#ifdef __cplusplus
}
#endif

#endif /* OEGPROC_MATERIAL_SUPPORT_H */
