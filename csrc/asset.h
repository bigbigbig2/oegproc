#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
# if defined(oegproc_asset_EXPORTS)
#  define OEG_ASSET __declspec(dllexport)
# else
#  define OEG_ASSET __declspec(dllimport)
# endif
#else
# define OEG_ASSET __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* Indexed float3 positions/normals and float2 UVs. Each triangle produces
   three float4 tangents, in input corner order. Capacities count elements,
   not bytes. Returns 0 on success, 1 on invalid input, 2 on Mikk failure. */
OEG_ASSET int oeg_mikk_v1(size_t vertices, const float *positions,
    const float *normals, const float *uv, size_t triangles,
    const uint32_t *indices, float *output, size_t output_floats);
#ifdef __cplusplus
}
#endif
