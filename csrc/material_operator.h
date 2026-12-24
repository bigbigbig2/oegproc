#ifndef OEGPROC_MATERIAL_OPERATOR_H
#define OEGPROC_MATERIAL_OPERATOR_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(oegproc_asset_EXPORTS)
    #define OEGPROC_MATERIAL_API __declspec(dllexport)
  #else
    #define OEGPROC_MATERIAL_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define OEGPROC_MATERIAL_API __attribute__((visibility("default")))
#else
  #define OEGPROC_MATERIAL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    OEGPROC_BAND32_BYTES = 32,
    OEGPROC_BAND32_MAX_GROUPS = 4,
    OEGPROC_MATERIAL_CHANNELS = 9,
    OEGPROC_SUPPORT_S0_MAX_BYTES = 320,
    OEGPROC_SUPPORT_S0_MAX_RINGS = 12,
    OEGPROC_SUPPORT_S0_MAX_SEGS = 38,
    OEGPROC_MICRO_PRIOR_V2_BYTES = 429248,
    OEGPROC_MICRO_PRIOR_V2_ARCHETYPES = 32,
    OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES = 64
};

/* Zero-OpenCV client S0 chained quadratic curve support evaluator. */
OEGPROC_MATERIAL_API int32_t oegproc_eval_support_s0(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
);

/* Packed LE band records, exact count in 0..4. */
OEGPROC_MATERIAL_API int32_t oegproc_eval_bands32(
    const uint8_t* records, int32_t records_bytes, int32_t count,
    int32_t origin_x, int32_t origin_y, int32_t local_x, int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
);

/* Gate 1 v1 baseline: sample one frozen 7-D Haar coefficient from the 1,432 B v1 micro prior. */
OEGPROC_MATERIAL_API int32_t oegproc_sample_micro_prior(
    const uint8_t* bundle, int32_t bundle_bytes, int32_t bin,
    float uniform_draw, const float standard_normal[7], float out_coefficient[7]
);

/* Gate 1B v2: validate the 429,248 B directional multi-scale OEGPRIOR v2 bundle. */
OEGPROC_MATERIAL_API int32_t oegproc_validate_micro_prior_v2(
    const uint8_t* bundle,
    int32_t bundle_bytes
);

/* Gate 1B v2: evaluate deterministic cycle-spun (<= 8 px support) 9-channel S2 microstructure
 * conditioned on the 64-byte int8 macroblock latent and global integer texel coordinates.
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_micro_prior_v2(
    const uint8_t* bundle,
    int32_t bundle_bytes,
    const int8_t latent_i8[OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES],
    uint32_t seed,
    int32_t rough_bin,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x,
    int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
);

/* Fixed client subset of the shared FastNoiseLite basis. */
OEGPROC_MATERIAL_API int32_t oegproc_material_noise2d(
    int32_t mode,
    int32_t seed,
    float frequency,
    float x,
    float y,
    float* out_value
);

/* Packed 16-byte phasor record used by the local coherent basis. */
typedef struct oegproc_phasor16 {
    uint64_t geometry_packed;
    int8_t amplitude[6];
    uint8_t group;
    uint8_t flags;
} oegproc_phasor16;

OEGPROC_MATERIAL_API int32_t oegproc_eval_phasor16(
    const oegproc_phasor16* record,
    float x,
    float y,
    float* out_value
);

/* Gate 1 four-lane byte rANS probe with a fixed 10-bit model over symbols 0..3. */
enum {
    OEGPROC_RANS4_MAX_BYTES = 2048,
    OEGPROC_RANS4_MAX_SYMBOLS = 8 * (OEGPROC_RANS4_MAX_BYTES - 16) + 32
};
OEGPROC_MATERIAL_API int32_t oegproc_rans4_encode_u2(
    const uint8_t* symbols,
    int32_t count,
    uint8_t* out_buf,
    int32_t out_cap
);

OEGPROC_MATERIAL_API int32_t oegproc_rans4_decode_u2(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_count,
    uint8_t* out_symbols
);

#ifdef __cplusplus
}
#endif

#endif /* OEGPROC_MATERIAL_OPERATOR_H */
