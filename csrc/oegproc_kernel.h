#ifndef OEGPROC_KERNEL_H
#define OEGPROC_KERNEL_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #define OEGPROC_API __declspec(dllexport)
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define OEGPROC_API __attribute__((visibility("default")))
#else
  #define OEGPROC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Strip-84 Half-Edge DFS Topology Reordering & Causal Parallelogram Schedule */
OEGPROC_API void oegproc_encode_strip84(
    int32_t Vs, int32_t T, const int32_t* in_tris,
    int32_t* out_v_order, int32_t* out_tris_new,
    uint8_t* out_opcodes, uint8_t* out_idx_tags, int32_t* out_idx_esc,
    int32_t* out_n_tags, int32_t* out_n_esc
);

OEGPROC_API int32_t oegproc_decode_strip84(
    int32_t T, int32_t n_tags, int32_t n_esc, int32_t max_vs,
    const uint8_t* opcodes, const uint8_t* idx_tags, const int32_t* idx_esc,
    int32_t* inout_tp, int32_t* inout_ep, int32_t* out_tris
);

OEGPROC_API void oegproc_build_para_schedule(
    int32_t V, int32_t T, const int32_t* tris,
    uint8_t* out_mode, int32_t* out_pa, int32_t* out_pb, int32_t* out_pc
);

OEGPROC_API void oegproc_encode_para_nd(
    int32_t V, int32_t D, const int32_t* q,
    const uint8_t* mode, const int32_t* pa, const int32_t* pb, const int32_t* pc,
    int32_t* out_dq
);

OEGPROC_API void oegproc_decode_para_nd(
    int32_t V, int32_t D, const int32_t* dq,
    const uint8_t* mode, const int32_t* pa, const int32_t* pb, const int32_t* pc,
    int32_t* out_q
);

OEGPROC_API void oegproc_encode_uv_jacobian3d(
    int32_t V, const float* pos_f32, const int32_t* uvq,
    const uint8_t* mode, const int32_t* pa, const int32_t* pb, const int32_t* pc,
    int32_t* out_duv
);

OEGPROC_API void oegproc_decode_uv_jacobian3d(
    int32_t V, const float* pos_f32, const int32_t* duv,
    const uint8_t* mode, const int32_t* pa, const int32_t* pb, const int32_t* pc,
    int32_t* out_uvq
);

/* 2. Perspective Z-Buffer + Alpha-Cutout VisBuffer Rasterizer */
OEGPROC_API void oegproc_rasterize_visbuf(
    int32_t part_id, int32_t V, int32_t T,
    const float* sx, const float* sy, const float* cz, const float* uv, const int32_t* tris,
    const uint8_t* alpha_tex, int32_t Ha, int32_t Wa, uint8_t alpha_cutoff_u8,
    int32_t Hr, int32_t Wr,
    float* zbuf, int32_t* p_buf, int32_t* t_buf, float* b1_buf, float* b2_buf
);

/* 3. General Integer Causal ARM rANS, Sparse Bitplane Unpackers & Bilinear Resampler */
OEGPROC_API int32_t oegproc_rans_arm_encode(
    int32_t C, int32_t H, int32_t W, const int16_t* q_chw,
    int32_t C_coarse, const int16_t* coarse_chw, const int16_t* weights_q8,
    uint8_t* out_buf, int32_t out_cap
);

OEGPROC_API int32_t oegproc_rans_arm_decode(
    const uint8_t* in_buf, int32_t in_len,
    int32_t C_coarse, const int16_t* coarse_chw,
    int32_t expected_C, int32_t expected_H, int32_t expected_W,
    int16_t* out_q_chw
);

OEGPROC_API int32_t oegproc_rans_arm_decode_batch(
    int32_t n_streams, const uint8_t* all_in_buf,
    const int32_t* stream_meta, int16_t* all_out_i16
);

OEGPROC_API int32_t oegproc_unpack_sparse_int_grid_i16(
    const uint8_t* in_buf, int32_t in_len,
    int32_t expected_C, int32_t expected_H, int32_t expected_W,
    int32_t spatial_pred_mode, int16_t* out_q_chw
);

OEGPROC_API int32_t oegproc_unpack_coo_delta_i16(
    const uint8_t* raw_coo, int32_t raw_len,
    int32_t C, int32_t H, int32_t W, int16_t* out_q_chw
);

OEGPROC_API void oegproc_bilerp_2d_f32(
    const float* src, int32_t src_H, int32_t src_W,
    int32_t dst_H, int32_t dst_W, int32_t wrap_tiling, float* dst
);

/* 4. Real-Time Engine Hardware Block Codecs (BC7 Mode 6, BC5 UNORM, BC1 ORM) */
OEGPROC_API void oegproc_encode_bc7_mode6_rgba(
    const float* img_hwc, int32_t W, int32_t H, int32_t channels, uint8_t* out_bc7
);

OEGPROC_API void oegproc_decode_bc7_mode6_rgba(
    const uint8_t* bc7_bytes, int32_t W, int32_t H, int32_t channels, float* out_hwc
);

OEGPROC_API void oegproc_encode_bc5_rg(
    const float* rg_hwc, int32_t W, int32_t H, uint8_t* out_bc5
);

OEGPROC_API void oegproc_decode_bc5_rg(
    const uint8_t* bc5_bytes, int32_t W, int32_t H, float* out_rg_hwc
);

OEGPROC_API void oegproc_encode_bc1_orm(
    const float* orm_hwc, int32_t W, int32_t H, uint8_t* out_bc1
);

OEGPROC_API void oegproc_decode_bc1_rgb(
    const uint8_t* bc1_bytes, int32_t W, int32_t H, float* out_rgb_hwc
);

/* 5. GEOM554 Order-1 Exp-Golomb 32-bit rANS & Multi-Parallelogram Predictors */
OEGPROC_API int32_t oegproc_geom554_rans_encode_i32(
    const int32_t* in_arr, int32_t count, uint8_t* out_buf, int32_t out_cap
);

OEGPROC_API int32_t oegproc_geom554_rans_decode_i32(
    const uint8_t* in_buf, int32_t in_len, int32_t expected_count, int32_t* out_arr
);

OEGPROC_API void oegproc_encode_multipara_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* q, int32_t* out_dq
);

OEGPROC_API void oegproc_decode_multipara_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* dq, int32_t* out_q
);

OEGPROC_API int32_t oegproc_encode_multipara_masked_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* same_ref,
    const int32_t* q, int32_t* out_dq
);

OEGPROC_API int32_t oegproc_decode_multipara_masked_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* same_ref,
    const int32_t* dq, int32_t* out_q
);

OEGPROC_API int32_t oegproc_encode_para_masked_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* same_ref,
    const int32_t* q, int32_t* out_dq
);

OEGPROC_API int32_t oegproc_decode_para_masked_nd(
    int32_t V, int32_t T, int32_t D, const int32_t* tris, const int32_t* same_ref,
    const int32_t* dq, int32_t* out_q
);

#ifdef __cplusplus
}
#endif

#endif /* OEGPROC_KERNEL_H */
