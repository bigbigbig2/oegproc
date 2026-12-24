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
    OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES = 64,
    OEGPROC_PHASOR16_BYTES = 16,
    OEGPROC_PHASOR16_MAX_RECORDS = 16,
    OEGPROC_SLOPE_MOMENT16_BYTES = 16,
    OEGPROC_SLOPE_MOMENT16_MAX_RECORDS = 8,
    OEGPROC_CANONICAL_EDGE32_BYTES = 32,
    OEGPROC_CANONICAL_EDGE_COUNT = 4,
    OEGPROC_CANONICAL_EDGES_S3_BYTES = 128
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

/* Gate 1C upstream MIT webgl-gabor-noise single-impulse kernel reference
 * (gnoise.glsl eval_cell + 2x2 Jacobian covariance prefiltering).
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_upstream_gabor_impulse(
    float a_bandwidth,
    float filter_sigma,
    const float jacob_col_major[4],
    float base_freq,
    float mfreq,
    float orientation_rad,
    float phase_turns,
    float delta_x,
    float delta_y,
    float* out_value
);

/* Gate 1C single 16-byte local Gabor/phasor kernel value and analytic gradient
 * (psi, dpsi/dx, dpsi/dy) anchored to global coordinates.
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_phasor16_kernel_grad(
    const uint8_t record16[OEGPROC_PHASOR16_BYTES],
    int32_t anchor_x,
    int32_t anchor_y,
    int32_t global_x,
    int32_t global_y,
    float subpixel_x,
    float subpixel_y,
    float out_val_grad[3]
);

/* Gate 1C S1 local 16x16 B multi-record Gabor/phasor 9-channel evaluator. */
OEGPROC_MATERIAL_API int32_t oegproc_eval_phasors16(
    const uint8_t* records,
    int32_t records_bytes,
    int32_t count,
    int32_t anchor_x,
    int32_t anchor_y,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x,
    int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
);

/* Gate 1C S3 8x16 B raw slope-moment evaluator with O(2) common-tangent-frame
 * transport, M - mu * mu^T PSD covariance recovery, and roughness^4 coupling.
 * Outputs [mean_sx, mean_sy, cov_xx, cov_xy, cov_yy].
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_slope_moments16(
    const uint8_t* records,
    int32_t records_bytes,
    int32_t count,
    float local_x,
    float local_y,
    float s0_sdf,
    float base_roughness,
    const float frame_2x2[4],
    float out_moments[5]
);

/* Deterministic global keys for S3 canonical edges (orient 0=vertical, 1=horizontal) and corners. */
OEGPROC_MATERIAL_API uint32_t oegproc_canonical_edge_key(
    int32_t orient,
    int32_t edge_x,
    int32_t edge_y
);

OEGPROC_MATERIAL_API uint32_t oegproc_canonical_corner_key(
    int32_t corner_x,
    int32_t corner_y
);

/* Validate 4x32 B (West, East, North, South) S3 canonical edge & duplicated corner records. */
OEGPROC_MATERIAL_API int32_t oegproc_validate_canonical_edges_s3(
    const uint8_t* edges128,
    int32_t edges_bytes,
    int32_t origin_x,
    int32_t origin_y
);

/* Evaluate 32 px shared Halo & outside-Halo C1 collar synthesis over 4x32 B canonical edges/corners. */
OEGPROC_MATERIAL_API int32_t oegproc_eval_canonical_halo_s3(
    const uint8_t* edges128,
    int32_t edges_bytes,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x,
    int32_t local_y,
    const float interior_channels[OEGPROC_MATERIAL_CHANNELS],
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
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
