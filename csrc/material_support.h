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

enum { OEGPROC_CURVE20_BYTES = 20, OEGPROC_CURVE20_LIMIT = 16 };

/* Offline initializer for one source-derived support field. Input is row-major
 * linear [0,1], with texel centers at integer coordinates. Return record count,
 * -1 for invalid input, -2 for capacity/topology failure, or -3 on library error.
 * records_cap is in bytes. No output is published on failure.
 */
OEGPROC_OFFLINE_API int32_t oegproc_fit_support20(
    const float* values, int32_t width, int32_t height,
    float iso, float max_fit_error, uint8_t* records, int32_t records_cap
);

/* Offline double-precision reference. Positive distance inside (even-odd fill).
 * A zero record count is empty. Distance is clipped to [-8,8]. Saturated
 * gradients are zero; at a boundary or feature tie the normal is undefined.
 */
OEGPROC_OFFLINE_API int32_t oegproc_support_distance20(
    const uint8_t* records, int32_t records_bytes, float x, float y,
    float out_distance_gradient[3]
);

#ifdef __cplusplus
}
#endif

#endif
