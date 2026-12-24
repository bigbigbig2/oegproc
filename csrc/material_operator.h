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
    OEGPROC_SUPPORT_S0_MAX_SEGS = 38
};

/* Zero-OpenCV client S0 chained quadratic curve support evaluator.
 * Empty stream (stream_bytes == 0) outputs (-8, 0, 0) and returns 0.
 * Non-empty stream layout (little-endian, 4-byte aligned, <= 320 bytes):
 *   Header (4 B): u8 ring_count (1..12), u8 total_segs (2..38), u8 flags (0), u8 reserved (0)
 *   Rings (8 B * ring_count): i16 start_x_q6, i16 start_y_q6, u8 first_seg, u8 seg_count (>=2), u8 flags (0), u8 reserved (0)
 *   Segs  (8 B * total_segs): i16 ctrl_x_q6, i16 ctrl_y_q6, i16 end_x_q6, i16 end_y_q6 (unit 1/64 px)
 * Positive distance inside (even-odd fill), clipped to [-8, 8].
 * out_distance_gradient = {signed_distance, grad_x, grad_y}; gradient is zero when clipped or on boundary.
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_support_s0(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
);

/* Packed LE band records, exact count in 0..4. The origin is the global
 * integer texel address of the macro core. Local addresses include its Halo.
 * Output is a nine-channel signed contribution, not a complete material.
 */
OEGPROC_MATERIAL_API int32_t oegproc_eval_bands32(
    const uint8_t* records, int32_t records_bytes, int32_t count,
    int32_t origin_x, int32_t origin_y, int32_t local_x, int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
);

/* Sample one frozen joint Haar coefficient from the MatSynth micro prior.
 * The caller verifies the bundle SHA-256 at load, supplies a uniform draw
 * and seven finite standard normal draws, and selects one of six bins.
 * Output order is linear RGB, tangent slopes XY, AO and roughness.
 */
OEGPROC_MATERIAL_API int32_t oegproc_sample_micro_prior(
    const uint8_t* bundle, int32_t bundle_bytes, int32_t bin,
    float uniform_draw, const float standard_normal[7], float out_coefficient[7]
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

/* Gate 1 four-lane byte rANS probe with a fixed 10-bit model over symbols 0..3.
 * Streams occupy at most 2048 bytes. Counts are positive multiples of four.
 * Decode output must have expected_count bytes and must be discarded on error.
 */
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
