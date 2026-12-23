#include "oegproc_kernel.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#elif defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_MSC_VER)
#define __restrict__ __restrict
#define OEG_ALIGN32 __declspec(align(32))
#else
#define OEG_ALIGN32 __attribute__((aligned(32)))
#endif

static inline int32_t oeg_atomic_fetch_add(volatile int32_t* ptr, int32_t value) {
#if defined(_MSC_VER)
    return (int32_t)_InterlockedExchangeAdd((volatile long*)ptr, value);
#else
    return __sync_fetch_and_add(ptr, value);
#endif
}

#if defined(_MSC_VER)
#define __sync_fetch_and_add(ptr, value) oeg_atomic_fetch_add((ptr), (value))
#endif

OEGPROC_API void oegproc_encode_strip84(
    int32_t Vs,
    int32_t T,
    const int32_t* in_tris,
    int32_t* out_v_order,
    int32_t* out_tris_new,
    uint8_t* out_opcodes,
    uint8_t* out_idx_tags,
    int32_t* out_idx_esc,
    int32_t* out_n_tags,
    int32_t* out_n_esc
) {
    if (T <= 0) {
        for (int32_t v = 0; v < Vs; ++v) out_v_order[v] = v;
        *out_n_tags = 0;
        *out_n_esc = 0;
        return;
    }
    uint32_t cap = 16;
    while (cap < (uint32_t)(T * 6 + 16)) cap <<= 1;
    uint32_t mask = cap - 1;
    uint64_t* h_key = (uint64_t*)malloc(sizeof(uint64_t) * cap);
    int32_t* h_head = (int32_t*)malloc(sizeof(int32_t) * cap);
    int32_t* he_next = (int32_t*)malloc(sizeof(int32_t) * (size_t)(T * 3));
    for (uint32_t i = 0; i < cap; ++i) {
        h_key[i] = ~0ULL;
        h_head[i] = -1;
    }

    for (int32_t t = 0; t < T; ++t) {
        int32_t v0 = in_tris[t * 3], v1 = in_tris[t * 3 + 1], v2 = in_tris[t * 3 + 2];
        int32_t eu[3] = {v0, v1, v2};
        int32_t ew[3] = {v1, v2, v0};
        for (int e = 0; e < 3; ++e) {
            int32_t he = t * 3 + e;
            if (eu[e] == ew[e]) {
                he_next[he] = -1;
                continue;
            }
            uint64_t k = ((uint64_t)(uint32_t)eu[e] << 32) | (uint32_t)ew[e];
            uint32_t s = (uint32_t)((k * 11400714819323198485ULL) >> 32) & mask;
            while (h_key[s] != ~0ULL && h_key[s] != k) s = (s + 1) & mask;
            if (h_key[s] == ~0ULL) h_key[s] = k;
            he_next[he] = h_head[s];
            h_head[s] = he;
        }
    }

    uint8_t* vis_t = (uint8_t*)calloc((size_t)T, 1);
    int32_t* old2new = (int32_t*)malloc(sizeof(int32_t) * (size_t)(Vs > 0 ? Vs : 1));
    for (int32_t v = 0; v < Vs; ++v) old2new[v] = -1;
    int32_t hwm = 0;
    int32_t* stack_t = (int32_t*)malloc(sizeof(int32_t) * (size_t)(T + 4));
    int32_t sp = 0;
    int32_t out_t = 0, n_tags = 0, n_esc = 0;
    int32_t* emitted_old = (int32_t*)malloc(sizeof(int32_t) * (size_t)(T * 3));

    #define OEG_EMIT_V(old_v, new_v_out) do { \
        int32_t nv = old2new[old_v]; \
        if (nv < 0) { \
            nv = hwm++; \
            old2new[old_v] = nv; \
            out_v_order[nv] = (old_v); \
            out_idx_tags[n_tags++] = 0; \
        } else { \
            int32_t d = hwm - nv; \
            if (d < 254) { \
                out_idx_tags[n_tags++] = (uint8_t)d; \
            } else { \
                out_idx_tags[n_tags++] = 254; \
                out_idx_esc[n_esc++] = d; \
            } \
        } \
        (new_v_out) = nv; \
    } while(0)

    for (int32_t seed = 0; seed < T; ++seed) {
        if (vis_t[seed]) continue;
        vis_t[seed] = 1;
        int32_t a0 = in_tris[seed * 3], a1 = in_tris[seed * 3 + 1], a2 = in_tris[seed * 3 + 2];
        int32_t n0, n1, n2;
        OEG_EMIT_V(a0, n0);
        OEG_EMIT_V(a1, n1);
        OEG_EMIT_V(a2, n2);
        out_opcodes[out_t] = 0;
        out_tris_new[out_t * 3] = n0;
        out_tris_new[out_t * 3 + 1] = n1;
        out_tris_new[out_t * 3 + 2] = n2;
        emitted_old[out_t * 3] = a0;
        emitted_old[out_t * 3 + 1] = a1;
        emitted_old[out_t * 3 + 2] = a2;
        stack_t[sp++] = out_t;
        out_t++;

        while (sp > 0) {
            int32_t pt = stack_t[sp - 1];
            int32_t pv[3] = {emitted_old[pt * 3], emitted_old[pt * 3 + 1], emitted_old[pt * 3 + 2]};
            int32_t pnv[3] = {out_tris_new[pt * 3], out_tris_new[pt * 3 + 1], out_tris_new[pt * 3 + 2]};
            int e_ord[3] = {1, 2, 0};
            int found = 0;
            for (int ei = 0; ei < 3; ++ei) {
                int e = e_ord[ei];
                int32_t u = pv[e], w = pv[(e + 1) % 3];
                uint64_t k_rev = ((uint64_t)(uint32_t)w << 32) | (uint32_t)u;
                uint32_t s = (uint32_t)((k_rev * 11400714819323198485ULL) >> 32) & mask;
                int32_t cand_he = -1;
                while (h_key[s] != ~0ULL) {
                    if (h_key[s] == k_rev) {
                        cand_he = h_head[s];
                        break;
                    }
                    s = (s + 1) & mask;
                }
                int32_t nt = -1, ne = -1;
                while (cand_he >= 0) {
                    int32_t ct = cand_he / 3;
                    if (!vis_t[ct]) {
                        nt = ct;
                        ne = cand_he % 3;
                        break;
                    }
                    cand_he = he_next[cand_he];
                }
                if (nt >= 0) {
                    vis_t[nt] = 1;
                    int32_t tip_old = in_tris[nt * 3 + ((ne + 2) % 3)];
                    int32_t look = out_t - 1 - pt;
                    if (look >= 0 && look < 84) {
                        int32_t tip_new;
                        OEG_EMIT_V(tip_old, tip_new);
                        out_opcodes[out_t] = (uint8_t)(1 + look * 3 + e);
                        out_tris_new[out_t * 3] = pnv[(e + 1) % 3];
                        out_tris_new[out_t * 3 + 1] = pnv[e];
                        out_tris_new[out_t * 3 + 2] = tip_new;
                    } else {
                        int32_t m0, m1, m2;
                        OEG_EMIT_V(w, m0);
                        OEG_EMIT_V(u, m1);
                        OEG_EMIT_V(tip_old, m2);
                        out_opcodes[out_t] = 0;
                        out_tris_new[out_t * 3] = m0;
                        out_tris_new[out_t * 3 + 1] = m1;
                        out_tris_new[out_t * 3 + 2] = m2;
                    }
                    emitted_old[out_t * 3] = w;
                    emitted_old[out_t * 3 + 1] = u;
                    emitted_old[out_t * 3 + 2] = tip_old;
                    stack_t[sp++] = out_t;
                    out_t++;
                    found = 1;
                    break;
                }
            }
            if (!found) sp--;
        }
    }
    for (int32_t v = 0; v < Vs; ++v) {
        if (old2new[v] < 0) out_v_order[hwm++] = v;
    }
    #undef OEG_EMIT_V

    *out_n_tags = n_tags;
    *out_n_esc = n_esc;
    free(h_key);
    free(h_head);
    free(he_next);
    free(vis_t);
    free(old2new);
    free(stack_t);
    free(emitted_old);
}

OEGPROC_API int32_t oegproc_decode_strip84(
    int32_t T,
    int32_t n_tags,
    int32_t n_esc,
    int32_t max_vs,
    const uint8_t* opcodes,
    const uint8_t* idx_tags,
    const int32_t* idx_esc,
    int32_t* inout_tp,
    int32_t* inout_ep,
    int32_t* out_tris
) {
    if (T < 0 || !inout_tp || !inout_ep) return -1;
    if (T == 0) return 0;
    if (!opcodes || !idx_tags || !out_tris || n_tags < 0 || n_esc < 0) return -1;

    int32_t hwm = 0;
    int32_t tp = *inout_tp;
    int32_t ep = *inout_ep;
    if (tp < 0 || ep < 0) return -1;

    #define OEG_READ_V(dst) do { \
        if (tp >= n_tags) return -2; \
        uint8_t tag = idx_tags[tp++]; \
        int32_t v_val; \
        if (tag == 0) { v_val = hwm++; } \
        else if (tag < 254) { v_val = hwm - (int32_t)tag; } \
        else { \
            if (!idx_esc || ep >= n_esc) return -3; \
            int32_t esc_d = idx_esc[ep++]; \
            if (esc_d <= 0 || esc_d > hwm) return -4; \
            v_val = hwm - esc_d; \
        } \
        if (v_val < 0 || v_val >= hwm || (max_vs > 0 && v_val >= max_vs)) return -4; \
        (dst) = v_val; \
    } while(0)

    for (int32_t t = 0; t < T; ++t) {
        uint8_t op = opcodes[t];
        if (op == 0) {
            int32_t a, b, c;
            OEG_READ_V(a);
            OEG_READ_V(b);
            OEG_READ_V(c);
            out_tris[t * 3] = a;
            out_tris[t * 3 + 1] = b;
            out_tris[t * 3 + 2] = c;
        } else {
            int32_t look = ((int32_t)op - 1) / 3;
            int32_t e = ((int32_t)op - 1) % 3;
            int32_t pt = t - 1 - look;
            if (pt < 0 || pt >= t) return -5;
            int32_t tip;
            OEG_READ_V(tip);
            out_tris[t * 3] = out_tris[pt * 3 + ((e + 1) % 3)];
            out_tris[t * 3 + 1] = out_tris[pt * 3 + e];
            out_tris[t * 3 + 2] = tip;
        }
    }
    #undef OEG_READ_V

    *inout_tp = tp;
    *inout_ep = ep;
    return 0;
}

OEGPROC_API void oegproc_build_para_schedule(
    int32_t V,
    int32_t T,
    const int32_t* tris,
    uint8_t* out_mode,
    int32_t* out_pa,
    int32_t* out_pb,
    int32_t* out_pc
) {
    for (int32_t v = 0; v < V; ++v) {
        out_mode[v] = 1;
        out_pa[v] = (v > 0) ? (v - 1) : 0;
        out_pb[v] = 0;
        out_pc[v] = 0;
    }
    if (V <= 1 || T <= 0) return;

    uint8_t* assigned = (uint8_t*)calloc((size_t)V, 1);
    assigned[0] = 1;

    uint32_t cap = 16;
    while (cap < (uint32_t)(T * 6 + 16)) cap <<= 1;
    uint32_t mask = cap - 1;
    uint64_t* keys = (uint64_t*)malloc(sizeof(uint64_t) * cap);
    int32_t* vals = (int32_t*)malloc(sizeof(int32_t) * cap);
    for (uint32_t i = 0; i < cap; ++i) keys[i] = ~0ULL;

    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
        int32_t vs[3] = {i0, i1, i2};
        for (int c = 0; c < 3; ++c) {
            int32_t v = vs[c];
            if (v >= 0 && v < V && !assigned[v]) {
                int32_t a = vs[(c + 1) % 3];
                int32_t b = vs[(c + 2) % 3];
                if (a >= 0 && a < v && b >= 0 && b < v && a != b) {
                    uint64_t k_rev = ((uint64_t)(uint32_t)b << 32) | (uint32_t)a;
                    uint32_t slot = (uint32_t)((k_rev * 11400714819323198485ULL) >> 32) & mask;
                    int32_t found_opp = -1;
                    while (keys[slot] != ~0ULL) {
                        if (keys[slot] == k_rev) {
                            if (vals[slot] >= 0 && vals[slot] < v) found_opp = vals[slot];
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    if (found_opp >= 0) {
                        out_mode[v] = 3;
                        out_pa[v] = a;
                        out_pb[v] = b;
                        out_pc[v] = found_opp;
                    } else {
                        out_mode[v] = 2;
                        out_pa[v] = a;
                        out_pb[v] = b;
                    }
                } else if (a >= 0 && a < v) {
                    out_mode[v] = 1;
                    out_pa[v] = a;
                } else if (b >= 0 && b < v) {
                    out_mode[v] = 1;
                    out_pa[v] = b;
                }
                assigned[v] = 1;
            }
        }
        int32_t eu[3] = {i0, i1, i2};
        int32_t ew[3] = {i1, i2, i0};
        int32_t eo[3] = {i2, i0, i1};
        for (int e = 0; e < 3; ++e) {
            if (eu[e] == ew[e] || eu[e] < 0 || ew[e] < 0 || eo[e] < 0) continue;
            uint64_t k = ((uint64_t)(uint32_t)eu[e] << 32) | (uint32_t)ew[e];
            uint32_t slot = (uint32_t)((k * 11400714819323198485ULL) >> 32) & mask;
            while (keys[slot] != ~0ULL && keys[slot] != k) slot = (slot + 1) & mask;
            if (keys[slot] == ~0ULL) {
                keys[slot] = k;
                vals[slot] = eo[e];
            }
        }
    }
    free(assigned);
    free(keys);
    free(vals);
}

OEGPROC_API void oegproc_encode_para_nd(
    int32_t V,
    int32_t D,
    const int32_t* q,
    const uint8_t* mode,
    const int32_t* pa,
    const int32_t* pb,
    const int32_t* pc,
    int32_t* out_dq
) {
    if (V <= 0) return;
    for (int d = 0; d < D; ++d) out_dq[d] = q[d];
    for (int32_t v = 1; v < V; ++v) {
        uint8_t m = mode[v];
        int32_t a = pa[v] * D, b = pb[v] * D, c = pc[v] * D;
        for (int d = 0; d < D; ++d) {
            int32_t pred;
            if (m == 3) pred = q[a + d] + q[b + d] - q[c + d];
            else if (m == 2) pred = (q[a + d] + q[b + d]) >> 1;
            else pred = q[a + d];
            out_dq[v * D + d] = q[v * D + d] - pred;
        }
    }
}

OEGPROC_API void oegproc_decode_para_nd(
    int32_t V,
    int32_t D,
    const int32_t* dq,
    const uint8_t* mode,
    const int32_t* pa,
    const int32_t* pb,
    const int32_t* pc,
    int32_t* out_q
) {
    if (V <= 0) return;
    for (int d = 0; d < D; ++d) out_q[d] = dq[d];
    for (int32_t v = 1; v < V; ++v) {
        uint8_t m = mode[v];
        int32_t a = pa[v] * D, b = pb[v] * D, c = pc[v] * D;
        for (int d = 0; d < D; ++d) {
            int32_t pred;
            if (m == 3) pred = out_q[a + d] + out_q[b + d] - out_q[c + d];
            else if (m == 2) pred = (out_q[a + d] + out_q[b + d]) >> 1;
            else pred = out_q[a + d];
            out_q[v * D + d] = dq[v * D + d] + pred;
        }
    }
}

OEGPROC_API void oegproc_rasterize_visbuf(
    int32_t part_id,
    int32_t V,
    int32_t T,
    const float* sx,
    const float* sy,
    const float* cz,
    const float* uv,
    const int32_t* tris,
    const uint8_t* alpha_tex,
    int32_t Ha,
    int32_t Wa,
    uint8_t alpha_cutoff_u8,
    int32_t Hr,
    int32_t Wr,
    float* zbuf,
    int32_t* p_buf,
    int32_t* t_buf,
    float* b1_buf,
    float* b2_buf
) {
    (void)V;
    for (int32_t ti = 0; ti < T; ++ti) {
        int32_t i0 = tris[ti * 3], i1 = tris[ti * 3 + 1], i2 = tris[ti * 3 + 2];
        float d0 = cz[i0], d1 = cz[i1], d2 = cz[i2];
        if (d0 <= 0.12f || d1 <= 0.12f || d2 <= 0.12f) continue;

        float x0 = sx[i0], y0 = sy[i0];
        float x1 = sx[i1], y1 = sy[i1];
        float x2 = sx[i2], y2 = sy[i2];

        float min_xf = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
        float max_xf = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
        float min_yf = y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2);
        float max_yf = y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2);

        if (max_xf < 0.0f || min_xf >= (float)Wr || max_yf < 0.0f || min_yf >= (float)Hr) continue;

        float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (fabsf(area) < 1e-4f) continue;
        float inv_a = 1.0f / area;

        int32_t min_x = (int32_t)floorf(min_xf);
        int32_t max_x = (int32_t)ceilf(max_xf);
        int32_t min_y = (int32_t)floorf(min_yf);
        int32_t max_y = (int32_t)ceilf(max_yf);
        if (min_x < 0) min_x = 0;
        if (max_x >= Wr) max_x = Wr - 1;
        if (min_y < 0) min_y = 0;
        if (max_y >= Hr) max_y = Hr - 1;
        if (min_x > max_x || min_y > max_y) continue;

        float inv_d0 = 1.0f / d0, inv_d1 = 1.0f / d1, inv_d2 = 1.0f / d2;
        float u0 = uv[i0 * 2], v0 = uv[i0 * 2 + 1];
        float u1 = uv[i1 * 2], v1 = uv[i1 * 2 + 1];
        float u2 = uv[i2 * 2], v2 = uv[i2 * 2 + 1];

        for (int32_t py_i = min_y; py_i <= max_y; ++py_i) {
            float py = (float)py_i + 0.5f;
            int32_t row_off = py_i * Wr;
            for (int32_t px_i = min_x; px_i <= max_x; ++px_i) {
                float px = (float)px_i + 0.5f;
                float w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a;
                float w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;

                float iw0 = w0 * inv_d0, iw1 = w1 * inv_d1, iw2 = w2 * inv_d2;
                float iw_sum = iw0 + iw1 + iw2;
                if (iw_sum <= 1e-7f) continue;
                float z = 1.0f / iw_sum;
                int32_t idx_px = row_off + px_i;
                if (z >= zbuf[idx_px]) continue;

                float b1 = iw1 * z;
                float b2 = iw2 * z;
                float b0 = 1.0f - b1 - b2;

                if (alpha_tex != NULL) {
                    float uu = b0 * u0 + b1 * u1 + b2 * u2;
                    float vv = b0 * v0 + b1 * v1 + b2 * v2;
                    uu = uu - floorf(uu);
                    vv = vv - floorf(vv);
                    int32_t tx = (int32_t)(uu * (float)(Wa - 1) + 0.5f);
                    int32_t ty = (int32_t)(vv * (float)(Ha - 1) + 0.5f);
                    if (tx < 0) tx = 0; else if (tx >= Wa) tx = Wa - 1;
                    if (ty < 0) ty = 0; else if (ty >= Ha) ty = Ha - 1;
                    if (alpha_tex[ty * Wa + tx] < alpha_cutoff_u8) continue;
                }

                zbuf[idx_px] = z;
                p_buf[idx_px] = part_id;
                t_buf[idx_px] = ti;
                b1_buf[idx_px] = b1;
                b2_buf[idx_px] = b2;
            }
        }
    }
}


/* ============================================================================
 * General Integer ARM rANS: Cool-chic 5.0 Discardable 8x8 Hyperlatent + 6-Tap Integer Causal
 * ARM / IFCE Predictor + 16-Context Discrete Laplace 32-bit rANS Codec
 * ============================================================================ */
#define OEG_RANS_MAGIC 0xA3u
#define OEG_RANS_L     (1u << 23)
#define OEG_RANS_NSYM  63
#define OEG_RANS_ESC   62

static int g_rans_tables_ready = 0;
static uint16_t g_cdf_freq[16][OEG_RANS_NSYM];
static uint16_t g_cdf_start[16][OEG_RANS_NSYM];
static uint8_t  g_sym_lut[16][4096];

static void oeg_init_rans_tables(void) {
    if (g_rans_tables_ready) return;
    static const uint32_t DECAY_NUM[16] = {
        36, 85, 165, 270, 395, 530, 670, 805,
        930, 1040, 1140, 1230, 1310, 1380, 1445, 1505
    };
    for (int ctx = 0; ctx < 16; ++ctx) {
        uint32_t raw[OEG_RANS_NSYM];
        uint64_t w = 1000000ULL;
        uint64_t r_num = (uint64_t)DECAY_NUM[ctx];
        raw[0] = (uint32_t)w;
        for (int k = 1; k <= 31; ++k) {
            w = (w * r_num) >> 11;
            if (w < 1ULL) w = 1ULL;
            raw[2 * k - 1] = (uint32_t)w;
            if (2 * k < OEG_RANS_ESC) {
                raw[2 * k] = (uint32_t)w;
            }
        }
        raw[OEG_RANS_ESC] = (ctx < 6) ? 1u : (uint32_t)(w + 2ULL);

        uint64_t tot = 0;
        for (int s = 0; s < OEG_RANS_NSYM; ++s) tot += (uint64_t)raw[s];

        uint32_t sum_f = 0;
        for (int s = 0; s < OEG_RANS_NSYM; ++s) {
            uint32_t f = (uint32_t)(((uint64_t)raw[s] * 4096ULL) / tot);
            if (f < 1u) f = 1u;
            g_cdf_freq[ctx][s] = (uint16_t)f;
            sum_f += f;
        }
        if (sum_f < 4096u) {
            g_cdf_freq[ctx][0] = (uint16_t)(g_cdf_freq[ctx][0] + (uint16_t)(4096u - sum_f));
        } else if (sum_f > 4096u) {
            uint32_t excess = sum_f - 4096u;
            for (int s = 0; s < OEG_RANS_NSYM && excess > 0u; ++s) {
                uint32_t avail = (g_cdf_freq[ctx][s] > 1u) ? (uint32_t)(g_cdf_freq[ctx][s] - 1u) : 0u;
                uint32_t d = (avail < excess) ? avail : excess;
                g_cdf_freq[ctx][s] = (uint16_t)(g_cdf_freq[ctx][s] - (uint16_t)d);
                excess -= d;
            }
        }
        uint16_t acc = 0;
        for (int s = 0; s < OEG_RANS_NSYM; ++s) {
            g_cdf_start[ctx][s] = acc;
            uint16_t f = g_cdf_freq[ctx][s];
            for (uint16_t j = 0; j < f; ++j) {
                g_sym_lut[ctx][acc + j] = (uint8_t)s;
            }
            acc = (uint16_t)(acc + f);
        }
    }
    g_rans_tables_ready = 1;
}

static inline int32_t oeg_asr8_exact(int32_t n) {
    return (n >= 0) ? (n >> 8) : -(((-n) + 255) >> 8);
}

static void oeg_norm_freq8_4096(const uint32_t cnt[8], uint16_t out_freq[8]) {
    uint64_t tot = 0;
    for (int i = 0; i < 8; ++i) tot += (uint64_t)cnt[i];
    if (tot == 0ULL) {
        out_freq[0] = 4089u;
        for (int i = 1; i < 8; ++i) out_freq[i] = 1u;
        return;
    }
    uint32_t sum_f = 0;
    int best_i = 0;
    uint32_t best_c = 0;
    for (int i = 0; i < 8; ++i) {
        if (cnt[i] >= best_c) { best_c = cnt[i]; best_i = i; }
        uint32_t f = (uint32_t)(((uint64_t)cnt[i] * 4096ULL) / tot);
        if (f < 1u) f = 1u;
        out_freq[i] = (uint16_t)f;
        sum_f += f;
    }
    if (sum_f < 4096u) {
        out_freq[best_i] = (uint16_t)(out_freq[best_i] + (uint16_t)(4096u - sum_f));
    } else if (sum_f > 4096u) {
        uint32_t excess = sum_f - 4096u;
        for (int step = 0; step < 8 && excess > 0u; ++step) {
            int idx = (best_i + step) & 7;
            uint32_t avail = (out_freq[idx] > 1u) ? (uint32_t)(out_freq[idx] - 1u) : 0u;
            uint32_t d = (avail < excess) ? avail : excess;
            out_freq[idx] = (uint16_t)(out_freq[idx] - (uint16_t)d);
            excess -= d;
        }
    }
}

static inline void oeg_put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static inline void oeg_put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static inline uint16_t oeg_get_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t oeg_get_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

OEGPROC_API int32_t oegproc_rans_arm_encode(
    int32_t C,
    int32_t H,
    int32_t W,
    const int16_t* q_chw,
    int32_t C_coarse,
    const int16_t* coarse_chw,
    const int16_t* weights_q8,
    uint8_t* out_buf,
    int32_t out_cap
) {
    if (C <= 0 || C > 255 || H <= 0 || H > 65535 || W <= 0 || W > 65535 || out_cap < 64) return -1;
    oeg_init_rans_tables();

    const int32_t BH = (H + 7) >> 3;
    const int32_t BW = (W + 7) >> 3;
    const int32_t n_blk = C * BH * BW;
    const int32_t hw = H * W;
    const int32_t total_px = C * hw;
    const int has_coarse = (coarse_chw != NULL && C_coarse > 0) ? 1 : 0;

    uint8_t* h_blk = (uint8_t*)calloc((size_t)n_blk, sizeof(uint8_t));
    int16_t* res_buf = (int16_t*)calloc((size_t)total_px, sizeof(int16_t));
    if (!h_blk || !res_buf) {
        free(h_blk); free(res_buf);
        return -1;
    }

    const int32_t w0 = weights_q8[0], w1 = weights_q8[1], w2 = weights_q8[2];
    const int32_t w3 = weights_q8[3], w4 = weights_q8[4], w5 = weights_q8[5];
    const int all_w_zero = (w0 == 0 && w1 == 0 && w2 == 0 && w3 == 0 && w4 == 0 && w5 == 0);

    /* Pass 1: Compute causal integer ARM residuals & assign `h_blk = 0` whenever ALL residuals in 8x8 block are 0! */
    int32_t active_px_count = 0;
    for (int32_t c = 0; c < C; ++c) {
        const int16_t* qc = q_chw + c * hw;
        const int16_t* q_prev_c = (c > 0) ? (q_chw + (c - 1) * hw) : NULL;
        const int16_t* q_cf = has_coarse ? (coarse_chw + ((c < C_coarse ? c : (C_coarse - 1)) * hw)) : NULL;
        int16_t* rc = res_buf + c * hw;

        if (all_w_zero) {
            memcpy(rc, qc, (size_t)hw * sizeof(int16_t));
        } else {
            #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(H >= 64)
        #endif
        for (int32_t y = 0; y < H; ++y) {
                const int32_t row_off = y * W;
                for (int32_t x = 0; x < W; ++x) {
                    int32_t qL  = (x > 0) ? qc[row_off + x - 1] : 0;
                    int32_t qU  = (y > 0) ? qc[row_off - W + x] : 0;
                    int32_t qUL = (y > 0 && x > 0) ? qc[row_off - W + x - 1] : 0;
                    int32_t qUR = (y > 0) ? ((x + 1 < W) ? qc[row_off - W + x + 1] : qc[row_off - W + x]) : 0;
                    int32_t qC0 = (q_prev_c != NULL) ? q_prev_c[row_off + x] : 0;
                    int32_t qCF = (q_cf != NULL) ? q_cf[row_off + x] : 0;

                    int32_t acc = w0 * qL + w1 * qU + w2 * qUL + w3 * qUR + w4 * qC0 + w5 * qCF;
                    int32_t pred = oeg_asr8_exact(acc + 128);
                    if (pred < -255) pred = -255;
                    else if (pred > 255) pred = 255;
                    rc[row_off + x] = (int16_t)((int32_t)qc[row_off + x] - pred);
                }
            }
        }

        for (int32_t by = 0; by < BH; ++by) {
            int32_t y0 = by << 3;
            int32_t y1 = (y0 + 8 < H) ? (y0 + 8) : H;
            for (int32_t bx = 0; bx < BW; ++bx) {
                int32_t b_idx = (c * BH + by) * BW + bx;
                int32_t x0 = bx << 3;
                int32_t x1 = (x0 + 8 < W) ? (x0 + 8) : W;
                int32_t sum_abs = 0;
                int32_t cnt = (y1 - y0) * (x1 - x0);
                for (int32_t y = y0; y < y1; ++y) {
                    const int16_t* rrow = rc + y * W;
                    for (int32_t x = x0; x < x1; ++x) {
                        int32_t v = rrow[x];
                        sum_abs += (v >= 0) ? v : -v;
                    }
                }
                if (sum_abs == 0) {
                    h_blk[b_idx] = 0u; /* Exact zero-residual block -> 0 rANS symbols! */
                    continue;
                }
                active_px_count += cnt;
                int32_t m_q8 = (sum_abs << 8) / (cnt > 0 ? cnt : 1);
                uint8_t h_val;
                if (m_q8 < 20) h_val = 1;
                else if (m_q8 < 56) h_val = 2;
                else if (m_q8 < 136) h_val = 3;
                else if (m_q8 < 300) h_val = 4;
                else if (m_q8 < 680) h_val = 5;
                else if (m_q8 < 1500) h_val = 6;
                else h_val = 7;
                h_blk[b_idx] = h_val;
            }
        }
    }

    /* Pass 2: Build unified causal symbol stream (`n_blk` hyperlatent deltas + `active_px_count` residuals) */
    const int32_t max_syms = n_blk + active_px_count;
    uint8_t* sym_arr = (uint8_t*)malloc((size_t)(max_syms > 0 ? max_syms : 1));
    uint8_t* ctx_arr = (uint8_t*)malloc((size_t)(max_syms > 0 ? max_syms : 1));
    uint16_t* esc_arr = (uint16_t*)malloc((size_t)((active_px_count > 0 ? active_px_count : 1) * sizeof(uint16_t)));
    if (!sym_arr || !ctx_arr || !esc_arr) {
        free(h_blk); free(res_buf); free(sym_arr); free(ctx_arr); free(esc_arr);
        return -1;
    }

    uint32_t cnt_h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t n_syms = 0;
    for (int32_t i = 0; i < n_blk; ++i) {
        uint8_t prev_h = (i > 0) ? h_blk[i - 1] : 0u;
        uint8_t dh = (uint8_t)((h_blk[i] - prev_h) & 7u);
        cnt_h[dh]++;
        ctx_arr[n_syms] = 16u;
        sym_arr[n_syms] = dh;
        n_syms++;
    }

    uint16_t freq_h[8], start_h[8];
    oeg_norm_freq8_4096(cnt_h, freq_h);
    uint16_t acc_h = 0;
    for (int i = 0; i < 8; ++i) {
        start_h[i] = acc_h;
        acc_h = (uint16_t)(acc_h + freq_h[i]);
    }

    int32_t n_esc = 0;
    for (int32_t c = 0; c < C; ++c) {
        const int16_t* rc = res_buf + c * hw;
        for (int32_t y = 0; y < H; ++y) {
            const int32_t by = y >> 3;
            const int32_t row_off = y * W;
            for (int32_t x = 0; x < W; ++x) {
                uint8_t h = h_blk[(c * BH + by) * BW + (x >> 3)];
                if (h == 0u) continue;
                int32_t rL = (x > 0) ? rc[row_off + x - 1] : 0;
                int32_t rU = (y > 0) ? rc[row_off - W + x] : 0;
                if (rL < 0) rL = -rL;
                if (rU < 0) rU = -rU;
                int32_t act_nb = rL + rU;
                int32_t nb_off = (act_nb == 0) ? 0 : ((act_nb <= 2) ? 1 : ((act_nb <= 6) ? 2 : 3));
                int32_t ctx = ((int32_t)h - 1) * 2 + nb_off;
                if (ctx > 15) ctx = 15;

                int32_t r = rc[row_off + x];
                uint32_t zz = (r >= 0) ? (uint32_t)(2 * r) : (uint32_t)(-2 * r - 1);
                ctx_arr[n_syms] = (uint8_t)ctx;
                if (zz < (uint32_t)OEG_RANS_ESC) {
                    sym_arr[n_syms] = (uint8_t)zz;
                } else {
                    sym_arr[n_syms] = (uint8_t)OEG_RANS_ESC;
                    esc_arr[n_esc++] = (uint16_t)(zz > 65535u ? 65535u : zz);
                }
                n_syms++;
            }
        }
    }

    /* Pass 3: Backward 32-bit byte-renormalized rANS encoding (`M = 4096`) */
    const size_t tmp_cap = (size_t)n_syms * 2u + 32u;
    uint8_t* rbuf = (uint8_t*)malloc(tmp_cap);
    if (!rbuf) {
        free(h_blk); free(res_buf); free(sym_arr); free(ctx_arr); free(esc_arr);
        return -1;
    }
    uint8_t* ptr = rbuf + tmp_cap;
    uint32_t state = OEG_RANS_L;

    for (int32_t i = n_syms - 1; i >= 0; --i) {
        uint8_t ctx = ctx_arr[i];
        uint8_t s = sym_arr[i];
        uint32_t freq, start;
        if (ctx == 16u) {
            freq = freq_h[s];
            start = start_h[s];
        } else {
            freq = g_cdf_freq[ctx][s];
            start = g_cdf_start[ctx][s];
        }
        uint32_t x_max = ((OEG_RANS_L >> 12) << 8) * freq;
        while (state >= x_max) {
            *(--ptr) = (uint8_t)(state & 0xFFu);
            state >>= 8;
        }
        state = ((state / freq) << 12) + (state % freq) + start;
    }
    ptr -= 4;
    oeg_put_u32_le(ptr, state);

    const uint32_t rans_bytes = (uint32_t)((rbuf + tmp_cap) - ptr);
    const int64_t total_out = 43LL + (int64_t)rans_bytes + (int64_t)n_esc * 2LL;
    if (total_out > (int64_t)out_cap) {
        free(rbuf); free(h_blk); free(res_buf); free(sym_arr); free(ctx_arr); free(esc_arr);
        return -2;
    }

    out_buf[0] = (uint8_t)OEG_RANS_MAGIC;
    out_buf[1] = (uint8_t)C;
    oeg_put_u16_le(out_buf + 2, (uint16_t)H);
    oeg_put_u16_le(out_buf + 4, (uint16_t)W);
    out_buf[6] = (uint8_t)(has_coarse ? 1u : 0u);
    for (int k = 0; k < 6; ++k) {
        oeg_put_u16_le(out_buf + 7 + k * 2, (uint16_t)weights_q8[k]);
    }
    for (int k = 0; k < 8; ++k) {
        oeg_put_u16_le(out_buf + 19 + k * 2, freq_h[k]);
    }
    oeg_put_u32_le(out_buf + 35, rans_bytes);
    oeg_put_u32_le(out_buf + 39, (uint32_t)n_esc);

    memcpy(out_buf + 43, ptr, (size_t)rans_bytes);
    uint8_t* esc_dst = out_buf + 43 + rans_bytes;
    for (int32_t e = 0; e < n_esc; ++e) {
        oeg_put_u16_le(esc_dst + e * 2, esc_arr[e]);
    }

    free(rbuf); free(h_blk); free(res_buf); free(sym_arr); free(ctx_arr); free(esc_arr);
    return (int32_t)total_out;
}

OEGPROC_API int32_t oegproc_rans_arm_decode(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t C_coarse,
    const int16_t* coarse_chw,
    int32_t expected_C,
    int32_t expected_H,
    int32_t expected_W,
    int16_t* out_q_chw
) {
    if (!in_buf || !out_q_chw || in_len < 47 || in_buf[0] != (uint8_t)OEG_RANS_MAGIC) return -1;
    if (expected_C <= 0 || expected_H <= 0 || expected_W <= 0) return -1;
    oeg_init_rans_tables();

    const int32_t C = (int32_t)in_buf[1];
    const int32_t H = (int32_t)oeg_get_u16_le(in_buf + 2);
    const int32_t W = (int32_t)oeg_get_u16_le(in_buf + 4);
    const uint8_t flags = in_buf[6];
    if (C <= 0 || H <= 0 || W <= 0 || C != expected_C || H != expected_H || W != expected_W) return -2;

    int32_t w_q8[6];
    for (int k = 0; k < 6; ++k) {
        w_q8[k] = (int32_t)((int16_t)oeg_get_u16_le(in_buf + 7 + k * 2));
    }
    uint16_t freq_h[8], start_h[8];
    uint8_t lut_h[4096];
    uint32_t acc_h = 0;
    for (int k = 0; k < 8; ++k) {
        uint16_t f = oeg_get_u16_le(in_buf + 19 + k * 2);
        if (f == 0u || acc_h + f > 4096u) return -3;
        freq_h[k] = f;
        start_h[k] = (uint16_t)acc_h;
        for (uint16_t j = 0; j < f; ++j) lut_h[acc_h + j] = (uint8_t)k;
        acc_h += f;
    }
    if (acc_h != 4096u) return -3;

    const uint32_t rans_bytes = oeg_get_u32_le(in_buf + 35);
    const uint32_t n_esc = oeg_get_u32_le(in_buf + 39);
    if (rans_bytes < 4u || 43LL + (int64_t)rans_bytes + (int64_t)n_esc * 2LL > (int64_t)in_len) return -4;

    const uint8_t* ptr = in_buf + 43;
    const uint8_t* ptr_end = ptr + rans_bytes;
    const uint8_t* esc_ptr = ptr_end;
    uint32_t esc_idx = 0;

    uint32_t state = oeg_get_u32_le(ptr);
    ptr += 4;

    const int32_t BH = (H + 7) >> 3;
    const int32_t BW = (W + 7) >> 3;
    const int32_t n_blk = C * BH * BW;
    const int32_t hw = H * W;
    const int32_t total_px = C * hw;
    const int has_coarse = ((flags & 1u) != 0 && coarse_chw != NULL && C_coarse > 0) ? 1 : 0;

    memset(out_q_chw, 0, (size_t)total_px * sizeof(int16_t));
    uint8_t* h_blk = (uint8_t*)malloc((size_t)(n_blk > 0 ? n_blk : 1));
    int16_t* res_buf = (int16_t*)calloc((size_t)(total_px > 0 ? total_px : 1), sizeof(int16_t));
    if (!h_blk || !res_buf) {
        free(h_blk); free(res_buf);
        return -5;
    }

    uint8_t prev_h = 0u;
    for (int32_t i = 0; i < n_blk; ++i) {
        uint32_t slot = state & 0xFFFu;
        uint8_t dh = lut_h[slot];
        state = (uint32_t)freq_h[dh] * (state >> 12) + slot - (uint32_t)start_h[dh];
        while (state < OEG_RANS_L && ptr < ptr_end) {
            state = (state << 8) | (uint32_t)(*ptr++);
        }
        prev_h = (uint8_t)((prev_h + dh) & 7u);
        h_blk[i] = prev_h;
    }

    const int32_t w0 = w_q8[0], w1 = w_q8[1], w2 = w_q8[2];
    const int32_t w3 = w_q8[3], w4 = w_q8[4], w5 = w_q8[5];
    const int all_w_zero = (w0 == 0 && w1 == 0 && w2 == 0 && w3 == 0 && w4 == 0 && w5 == 0);

    for (int32_t c = 0; c < C; ++c) {
        int16_t* qc = out_q_chw + c * hw;
        const int16_t* q_prev_c = (c > 0) ? (out_q_chw + (c - 1) * hw) : NULL;
        const int16_t* q_cf = has_coarse ? (coarse_chw + ((c < C_coarse ? c : (C_coarse - 1)) * hw)) : NULL;
        int16_t* rc = res_buf + c * hw;

        for (int32_t y = 0; y < H; ++y) {
            const int32_t by = y >> 3;
            const int32_t row_off = y * W;
            for (int32_t x = 0; x < W; ++x) {
                uint8_t h = h_blk[(c * BH + by) * BW + (x >> 3)];
                int32_t r = 0;
                if (h != 0u) {
                    int32_t rL = (x > 0) ? rc[row_off + x - 1] : 0;
                    int32_t rU = (y > 0) ? rc[row_off - W + x] : 0;
                    if (rL < 0) rL = -rL;
                    if (rU < 0) rU = -rU;
                    int32_t act_nb = rL + rU;
                    int32_t nb_off = (act_nb == 0) ? 0 : ((act_nb <= 2) ? 1 : ((act_nb <= 6) ? 2 : 3));
                    int32_t ctx = ((int32_t)h - 1) * 2 + nb_off;
                    if (ctx > 15) ctx = 15;

                    uint32_t slot = state & 0xFFFu;
                    uint8_t s = g_sym_lut[ctx][slot];
                    state = (uint32_t)g_cdf_freq[ctx][s] * (state >> 12) + slot - (uint32_t)g_cdf_start[ctx][s];
                    while (state < OEG_RANS_L && ptr < ptr_end) {
                        state = (state << 8) | (uint32_t)(*ptr++);
                    }

                    uint32_t zz;
                    if (s < (uint8_t)OEG_RANS_ESC) {
                        zz = (uint32_t)s;
                    } else {
                        if (esc_idx >= n_esc) { free(h_blk); free(res_buf); return -6; }
                        zz = (uint32_t)oeg_get_u16_le(esc_ptr + esc_idx * 2u);
                        esc_idx++;
                    }
                    r = ((zz & 1u) == 0u) ? (int32_t)(zz >> 1) : -(int32_t)((zz + 1u) >> 1);
                    rc[row_off + x] = (int16_t)r;
                } else if (all_w_zero) {
                    continue; /* Fast path: `pred == 0` and `r == 0` -> already zeroed! */
                }

                if (all_w_zero) {
                    qc[row_off + x] = (int16_t)r;
                } else {
                    int32_t qL  = (x > 0) ? qc[row_off + x - 1] : 0;
                    int32_t qU  = (y > 0) ? qc[row_off - W + x] : 0;
                    int32_t qUL = (y > 0 && x > 0) ? qc[row_off - W + x - 1] : 0;
                    int32_t qUR = (y > 0) ? ((x + 1 < W) ? qc[row_off - W + x + 1] : qc[row_off - W + x]) : 0;
                    int32_t qC0 = (q_prev_c != NULL) ? q_prev_c[row_off + x] : 0;
                    int32_t qCF = (q_cf != NULL) ? q_cf[row_off + x] : 0;

                    int32_t acc = w0 * qL + w1 * qU + w2 * qUL + w3 * qUR + w4 * qC0 + w5 * qCF;
                    int32_t pred = oeg_asr8_exact(acc + 128);
                    if (pred < -255) pred = -255;
                    else if (pred > 255) pred = 255;
                    qc[row_off + x] = (int16_t)(pred + r);
                }
            }
        }
    }

    free(h_blk);
    free(res_buf);
    return (int32_t)(43u + rans_bytes + n_esc * 2u);
}


/* Shared scalar & bilinear coordinate helpers */
static inline float oeg_clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

static inline float oeg_clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int32_t oeg_iclamp(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int32_t oeg_imod(int32_t a, int32_t m) {
    int32_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

static inline int32_t oeg_fdiv_pow2(int32_t a, int32_t shift) {
    return a >> shift;
}

static inline int32_t oeg_num_threads(int32_t work_units) {
#if !defined(_WIN32)
    long n_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int32_t nt = (n_cpus > 1) ? ((n_cpus > 8) ? 8 : (int32_t)n_cpus) : 1;
    if (work_units < 2) return 1;
    if (nt > work_units) nt = work_units;
    return nt;
#else
    (void)work_units;
    return 1;
#endif
}

static inline void oeg_compute_bilerp_coord(
    int32_t coord,
    int32_t full_dim,
    int32_t grid_dim,
    int32_t wrap_tiling,
    int32_t* out_i0,
    int32_t* out_i1,
    float* out_w
) {
    const float scale = (float)((double)grid_dim / (double)full_dim);
    float s = ((float)coord + 0.5f) * scale - 0.5f;
    if (wrap_tiling) {
        float sf = floorf(s);
        *out_w = s - sf;
        int32_t i0 = oeg_imod((int32_t)sf, grid_dim);
        *out_i0 = i0;
        *out_i1 = (i0 + 1 < grid_dim) ? (i0 + 1) : 0;
    } else {
        const float max_g = (float)(grid_dim - 1);
        if (s < 0.0f) s = 0.0f;
        else if (s > max_g) s = max_g;
        int32_t i0 = (int32_t)floorf(s);
        *out_i0 = i0;
        *out_i1 = (i0 + 1 < grid_dim) ? (i0 + 1) : (grid_dim - 1);
        *out_w = s - (float)i0;
    }
}


/* ============================================================================
 * Bit-Exact C99 Sparse 8x8 Bitplane & COO-Delta Unpackers (`1.1-A`)
 * ============================================================================ */

typedef struct {
    int32_t n_streams;
    const uint8_t* all_in;
    const int32_t* meta;
    int16_t* all_out;
    volatile int32_t next_s;
    volatile int32_t err_code;
} oeg_rans_batch_job_t;

static void* oeg_rans_batch_worker(void* arg) {
    oeg_rans_batch_job_t* job = (oeg_rans_batch_job_t*)arg;
    while (1) {
        int32_t s = __sync_fetch_and_add(&job->next_s, 1);
        if (s >= job->n_streams) break;
        const int32_t* m = job->meta + s * 6;
        int32_t rc = oegproc_rans_arm_decode(
            job->all_in + (size_t)m[0],
            m[1],
            0,
            NULL,
            m[2],
            m[3],
            m[4],
            job->all_out + (size_t)m[5]
        );
        if (rc <= 0) job->err_code = rc;
    }
    return NULL;
}

OEGPROC_API int32_t oegproc_rans_arm_decode_batch(
    int32_t n_streams,
    const uint8_t* all_in_buf,
    const int32_t* stream_meta,
    int16_t* all_out_i16
) {
    if (n_streams <= 0) return 0;
    if (!all_in_buf || !stream_meta || !all_out_i16) return -1;
    /* Ensure static rANS lookup tables are initialized once before spawning threads! */
    {
        const int32_t* m0 = stream_meta;
        int32_t rc0 = oegproc_rans_arm_decode(all_in_buf + (size_t)m0[0], m0[1], 0, NULL, m0[2], m0[3], m0[4], all_out_i16 + (size_t)m0[5]);
        if (rc0 <= 0) return rc0;
        if (n_streams == 1) return 0;
    }
    oeg_rans_batch_job_t job = {n_streams, all_in_buf, stream_meta, all_out_i16, 1, 0};
#if !defined(_WIN32)
    int32_t nt = oeg_num_threads(n_streams - 1);
    if (nt > 1) {
        pthread_t tids[8];
        int32_t spawned = 0;
        for (int32_t t = 0; t < nt - 1; ++t) {
            if (pthread_create(&tids[spawned], NULL, oeg_rans_batch_worker, &job) == 0) spawned++;
        }
        oeg_rans_batch_worker(&job);
        for (int32_t t = 0; t < spawned; ++t) pthread_join(tids[t], NULL);
    } else {
        oeg_rans_batch_worker(&job);
    }
#else
    oeg_rans_batch_worker(&job);
#endif
    return (job.err_code != 0) ? job.err_code : 0;
}

typedef struct {
    const float* src;
    float* dst;
    int32_t src_H, src_W, dst_H, dst_W, wrap_tiling;
    int32_t* x0_lut;
    int32_t* x1_lut;
    float* wx_lut;
    int32_t total_blks;
    volatile int32_t next_blk;
} oeg_bilerp2d_job_t;

static void* oeg_bilerp2d_worker(void* arg) {
    oeg_bilerp2d_job_t* j = (oeg_bilerp2d_job_t*)arg;
    while (1) {
        int32_t b = __sync_fetch_and_add(&j->next_blk, 1);
        if (b >= j->total_blks) break;
        const int32_t y0 = b * 32;
        const int32_t y1 = (y0 + 32 < j->dst_H) ? (y0 + 32) : j->dst_H;
        for (int32_t y = y0; y < y1; ++y) {
            int32_t iy0, iy1;
            float wy;
            oeg_compute_bilerp_coord(y, j->dst_H, j->src_H, j->wrap_tiling, &iy0, &iy1, &wy);
            const float wy0 = 1.0f - wy;
            const float* r0 = j->src + (size_t)iy0 * (size_t)j->src_W;
            const float* r1 = j->src + (size_t)iy1 * (size_t)j->src_W;
            float* dr = j->dst + (size_t)y * (size_t)j->dst_W;
            for (int32_t x = 0; x < j->dst_W; ++x) {
                const int32_t ix0 = j->x0_lut[x];
                const int32_t ix1 = j->x1_lut[x];
                const float wx = j->wx_lut[x];
                const float wx0 = 1.0f - wx;
                dr[x] = (r0[ix0] * wx0 + r0[ix1] * wx) * wy0 + (r1[ix0] * wx0 + r1[ix1] * wx) * wy;
            }
        }
    }
    return NULL;
}

OEGPROC_API void oegproc_bilerp_2d_f32(
    const float* src,
    int32_t src_H,
    int32_t src_W,
    int32_t dst_H,
    int32_t dst_W,
    int32_t wrap_tiling,
    float* dst
) {
    if (!src || !dst || src_H <= 0 || src_W <= 0 || dst_H <= 0 || dst_W <= 0) return;
    oeg_bilerp2d_job_t j;
    j.src = src; j.dst = dst;
    j.src_H = src_H; j.src_W = src_W; j.dst_H = dst_H; j.dst_W = dst_W;
    j.wrap_tiling = wrap_tiling;
    j.x0_lut = (int32_t*)malloc((size_t)dst_W * sizeof(int32_t));
    j.x1_lut = (int32_t*)malloc((size_t)dst_W * sizeof(int32_t));
    j.wx_lut = (float*)malloc((size_t)dst_W * sizeof(float));
    if (!j.x0_lut || !j.x1_lut || !j.wx_lut) {
        free(j.x0_lut); free(j.x1_lut); free(j.wx_lut);
        return;
    }
    for (int32_t x = 0; x < dst_W; ++x) {
        oeg_compute_bilerp_coord(x, dst_W, src_W, wrap_tiling, &j.x0_lut[x], &j.x1_lut[x], &j.wx_lut[x]);
    }
    j.total_blks = (dst_H + 31) / 32;
    j.next_blk = 0;
#if !defined(_WIN32)
    int32_t nt = oeg_num_threads(j.total_blks);
    if (nt > 1) {
        pthread_t tids[8];
        int32_t spawned = 0;
        for (int32_t t = 0; t < nt - 1; ++t) {
            if (pthread_create(&tids[spawned], NULL, oeg_bilerp2d_worker, &j) == 0) spawned++;
        }
        oeg_bilerp2d_worker(&j);
        for (int32_t t = 0; t < spawned; ++t) pthread_join(tids[t], NULL);
    } else {
        oeg_bilerp2d_worker(&j);
    }
#else
    oeg_bilerp2d_worker(&j);
#endif
    free(j.x0_lut); free(j.x1_lut); free(j.wx_lut);
}

static inline uint16_t oeg_rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t oeg_rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

OEGPROC_API int32_t oegproc_unpack_sparse_int_grid_i16(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_C,
    int32_t expected_H,
    int32_t expected_W,
    int32_t spatial_pred_mode,
    int16_t* out_q_chw
) {
    if (!in_buf || !out_q_chw || in_len < 6) return -1;
    const int32_t C = (int32_t)oeg_rd_u16(in_buf + 0);
    const int32_t H = (int32_t)oeg_rd_u16(in_buf + 2);
    const int32_t W = (int32_t)oeg_rd_u16(in_buf + 4);
    if (C <= 0 || H <= 0 || W <= 0 || (H & 7) != 0 || (W & 7) != 0) return -2;
    if ((expected_C > 0 && C != expected_C) || (expected_H > 0 && H != expected_H) || (expected_W > 0 && W != expected_W)) {
        return -2;
    }
    const size_t plane_sz = (size_t)H * (size_t)W;
    memset(out_q_chw, 0, (size_t)C * plane_sz * sizeof(int16_t));

    const int32_t bh = H / 8;
    const int32_t bw = W / 8;
    const int32_t n_blks = bh * bw;
    const uint32_t min_act_bytes = (uint32_t)((n_blks + 7) / 8);
    int32_t pos = 6;

    for (int32_t c = 0; c < C; ++c) {
        if (pos + 4 > in_len) return -3;
        const uint32_t act_len = oeg_rd_u32(in_buf + pos);
        pos += 4;
        if (act_len < min_act_bytes || pos + (int64_t)act_len + 4 > in_len) return -3;
        const uint8_t* act_bits = in_buf + pos;
        pos += (int32_t)act_len;
        const uint32_t n_act = oeg_rd_u32(in_buf + pos);
        pos += 4;
        if (n_act > (uint32_t)n_blks) return -3;
        if (n_act == 0) continue;

        if (pos + 17 > in_len) return -3;
        const uint32_t n_nz = oeg_rd_u32(in_buf + pos + 0);
        const uint32_t l_nz = oeg_rd_u32(in_buf + pos + 4);
        const uint32_t l_sg = oeg_rd_u32(in_buf + pos + 8);
        const uint32_t l_gt = oeg_rd_u32(in_buf + pos + 12);
        const uint8_t is_u16 = in_buf[pos + 16];
        pos += 17;

        if ((uint64_t)n_act * 8ULL > (uint64_t)l_nz) return -3;
        if (((uint64_t)n_nz + 7ULL) / 8ULL > (uint64_t)l_sg) return -3;
        if (((uint64_t)n_nz + 7ULL) / 8ULL > (uint64_t)l_gt) return -3;
        if (pos + (int64_t)l_nz + (int64_t)l_sg + (int64_t)l_gt + 4 > in_len) return -3;
        const uint8_t* nz_bits = in_buf + pos; pos += (int32_t)l_nz;
        const uint8_t* sg_bits = in_buf + pos; pos += (int32_t)l_sg;
        const uint8_t* gt_bits = in_buf + pos; pos += (int32_t)l_gt;
        const uint32_t l_rem = oeg_rd_u32(in_buf + pos); pos += 4;
        if (pos + (int64_t)l_rem > in_len) return -3;
        const uint8_t* rem_p = in_buf + pos;
        pos += (int32_t)l_rem;

        int16_t* out_c = out_q_chw + (size_t)c * plane_sz;
        uint32_t act_idx = 0;
        uint32_t nz_cur = 0;
        uint32_t rem_cur = 0;

        for (int32_t b = 0; b < n_blks; ++b) {
            if (((act_bits[b >> 3] >> (7 - (b & 7))) & 1U) == 0) continue;
            if (act_idx >= n_act) return -4;
            const int32_t by8 = (b / bw) * 8;
            const int32_t bx8 = (b % bw) * 8;
            const uint32_t nz_base = act_idx * 64U;
            const uint8_t* nz_blk_bytes = nz_bits + (nz_base >> 3);

            for (uint32_t byte_i = 0; byte_i < 8U; ++byte_i) {
                uint8_t nb = nz_blk_bytes[byte_i];
                if (nb == 0) continue;
                for (uint32_t bit_i = 0; bit_i < 8U; ++bit_i) {
                    if (((nb >> (7U - bit_i)) & 1U) == 0) continue;
                    if (nz_cur >= n_nz) break;
                    const uint32_t j = (byte_i << 3) | bit_i;
                    const uint32_t sg = (sg_bits[nz_cur >> 3] >> (7U - (nz_cur & 7U))) & 1U;
                    const uint32_t gt = (gt_bits[nz_cur >> 3] >> (7U - (nz_cur & 7U))) & 1U;
                    nz_cur++;
                    int32_t ab = 1;
                    if (gt) {
                        const uint64_t rem_step = is_u16 ? 2ULL : 1ULL;
                        if (((uint64_t)rem_cur + 1ULL) * rem_step > (uint64_t)l_rem) return -5;
                        uint32_t rv = is_u16 ? (uint32_t)oeg_rd_u16(rem_p + rem_cur * 2U) : (uint32_t)rem_p[rem_cur];
                        rem_cur++;
                        ab = (int32_t)rv + 2;
                    }
                    out_c[(size_t)(by8 + (int32_t)(j >> 3)) * (size_t)W + (size_t)(bx8 + (int32_t)(j & 7U))] =
                        (int16_t)(sg ? -ab : ab);
                }
            }
            act_idx++;
        }

        if (spatial_pred_mode == 1) {
            for (int32_t y = 0; y < H; ++y) {
                int16_t* row = out_c + (size_t)y * (size_t)W;
                int32_t acc = 0;
                for (int32_t x = 0; x < W; ++x) {
                    acc += (int32_t)row[x];
                    row[x] = (int16_t)acc;
                }
            }
        } else if (spatial_pred_mode == 2) {
            for (int32_t y = 1; y < H; ++y) {
                int16_t* cur = out_c + (size_t)y * (size_t)W;
                const int16_t* prv = cur - W;
                for (int32_t x = 0; x < W; ++x) {
                    cur[x] = (int16_t)((int32_t)cur[x] + (int32_t)prv[x]);
                }
            }
            for (int32_t y = 0; y < H; ++y) {
                int16_t* row = out_c + (size_t)y * (size_t)W;
                int32_t acc = 0;
                for (int32_t x = 0; x < W; ++x) {
                    acc += (int32_t)row[x];
                    row[x] = (int16_t)acc;
                }
            }
        }
    }
    return pos;
}

OEGPROC_API int32_t oegproc_unpack_coo_delta_i16(
    const uint8_t* raw_coo,
    int32_t raw_len,
    int32_t C,
    int32_t H,
    int32_t W,
    int16_t* out_q_chw
) {
    if (!raw_coo || !out_q_chw || raw_len < 4 || C <= 0 || H <= 0 || W <= 0) return -1;
    const size_t plane = (size_t)H * (size_t)W;
    memset(out_q_chw, 0, (size_t)C * plane * sizeof(int16_t));
    const uint32_t n_pts = oeg_rd_u32(raw_coo);
    if (n_pts == 0) return 0;
    if ((int64_t)4 + (int64_t)n_pts * (4 + C) > (int64_t)raw_len) return -2;

    const uint8_t* b0 = raw_coo + 4;
    const uint8_t* b1 = b0 + n_pts;
    const uint8_t* b2 = b1 + n_pts;
    const uint8_t* b3 = b2 + n_pts;
    const int8_t* vals = (const int8_t*)(b3 + n_pts);

    uint64_t lin = 0;
    for (uint32_t i = 0; i < n_pts; ++i) {
        uint32_t d = (uint32_t)b0[i] | ((uint32_t)b1[i] << 8) | ((uint32_t)b2[i] << 16) | ((uint32_t)b3[i] << 24);
        lin += (uint64_t)d;
        if (lin < plane) {
            for (int32_t c = 0; c < C; ++c) {
                out_q_chw[(size_t)c * plane + (size_t)lin] = (int16_t)vals[(size_t)c * (size_t)n_pts + (size_t)i];
            }
        }
    }
    return 0;
}


/* ============================================================================
 * Real-Time Engine Hardware Block Codecs (`BC7 Mode 6`, `BC5 UNORM`, `BC1 ORM`)
 *   - Spec-compliant D3D12 / Vulkan / WebGPU (`texture-compression-bc`) layouts
 *   - Analytical principal-axis + least-squares refinement + P-bit optimization
 *   - Physical zero-leak clamp on BC1 dielectric metallic & clear-glass roughness
 * ============================================================================ */
static const int32_t OEG_BC7_W4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

static inline uint8_t oeg_expand5(uint16_t v5) {
    return (uint8_t)((v5 << 3) | (v5 >> 2));
}
static inline uint8_t oeg_expand6(uint16_t v6) {
    return (uint8_t)((v6 << 2) | (v6 >> 4));
}

static inline void oeg_encode_bc7_mode6_block4x4(const float px[16][4], int32_t has_alpha, uint8_t dst16[16]) {
    const int32_t nc = has_alpha ? 4 : 3;
    float mean[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (has_alpha) mean[3] = 0.0f;
    float cmin[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float cmax[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t i = 0; i < 16; ++i) {
        for (int32_t c = 0; c < nc; ++c) {
            const float v = px[i][c];
            mean[c] += v;
            if (v < cmin[c]) cmin[c] = v;
            if (v > cmax[c]) cmax[c] = v;
        }
    }
    for (int32_t c = 0; c < nc; ++c) mean[c] *= (1.0f / 16.0f);

    /* Fast degenerate constant-block check (< 0.5/255 span) */
    float max_span = 0.0f;
    for (int32_t c = 0; c < nc; ++c) {
        float sp = cmax[c] - cmin[c];
        if (sp > max_span) max_span = sp;
    }

    float e0f[4] = {mean[0], mean[1], mean[2], has_alpha ? mean[3] : 1.0f};
    float e1f[4] = {mean[0], mean[1], mean[2], has_alpha ? mean[3] : 1.0f};

    if (max_span > (0.45f / 255.0f)) {
        float dir[4] = {cmax[0] - cmin[0] + 1e-4f, cmax[1] - cmin[1] + 1e-4f, cmax[2] - cmin[2] + 1e-4f, has_alpha ? (cmax[3] - cmin[3] + 1e-4f) : 0.0f};
        for (int32_t it = 0; it < 3; ++it) {
            float nd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int32_t i = 0; i < 16; ++i) {
                float p = 0.0f;
                float d[4];
                for (int32_t c = 0; c < nc; ++c) {
                    d[c] = px[i][c] - mean[c];
                    p += d[c] * dir[c];
                }
                for (int32_t c = 0; c < nc; ++c) nd[c] += p * d[c];
            }
            float n2 = 0.0f;
            for (int32_t c = 0; c < nc; ++c) n2 += nd[c] * nd[c];
            if (n2 > 1e-12f) {
                float inv_n = 1.0f / sqrtf(n2);
                for (int32_t c = 0; c < nc; ++c) dir[c] = nd[c] * inv_n;
            }
        }
        float tmin = 1e9f, tmax = -1e9f;
        for (int32_t i = 0; i < 16; ++i) {
            float t = 0.0f;
            for (int32_t c = 0; c < nc; ++c) t += (px[i][c] - mean[c]) * dir[c];
            if (t < tmin) tmin = t;
            if (t > tmax) tmax = t;
        }
        for (int32_t c = 0; c < nc; ++c) {
            e0f[c] = oeg_clamp01(mean[c] + tmin * dir[c]);
            e1f[c] = oeg_clamp01(mean[c] + tmax * dir[c]);
        }
        /* Closed-form 2x2 Least-Squares Endpoint Refit over quantized 4-bit BC7 weights */
        float d_init[4];
        float dl2_init = 0.0f;
        for (int32_t c = 0; c < nc; ++c) {
            d_init[c] = e1f[c] - e0f[c];
            dl2_init += d_init[c] * d_init[c];
        }
        if (dl2_init > 1e-6f) {
            const float inv_dl2 = 1.0f / dl2_init;
            float s00 = 0.0f, s01 = 0.0f, s11 = 0.0f;
            float b0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float b1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int32_t i = 0; i < 16; ++i) {
                float num = 0.0f;
                for (int32_t c = 0; c < nc; ++c) num += (px[i][c] - e0f[c]) * d_init[c];
                int32_t ki = oeg_iclamp((int32_t)(oeg_clamp01(num * inv_dl2) * 15.0f + 0.5f), 0, 15);
                const float a1 = (float)OEG_BC7_W4[ki] * (1.0f / 64.0f);
                const float a0 = 1.0f - a1;
                s00 += a0 * a0;
                s01 += a0 * a1;
                s11 += a1 * a1;
                for (int32_t c = 0; c < nc; ++c) {
                    b0[c] += a0 * px[i][c];
                    b1[c] += a1 * px[i][c];
                }
            }
            const float det = s00 * s11 - s01 * s01;
            if (det > 1e-4f) {
                const float inv_det = 1.0f / det;
                for (int32_t c = 0; c < nc; ++c) {
                    e0f[c] = oeg_clamp01((s11 * b0[c] - s01 * b1[c]) * inv_det);
                    e1f[c] = oeg_clamp01((s00 * b1[c] - s01 * b0[c]) * inv_det);
                }
            }
        }
    }

    float px255[16][4];
    for (int32_t i = 0; i < 16; ++i) {
        px255[i][0] = px[i][0] * 255.0f;
        px255[i][1] = px[i][1] * 255.0f;
        px255[i][2] = px[i][2] * 255.0f;
        px255[i][3] = has_alpha ? (px[i][3] * 255.0f) : 255.0f;
    }

    float best_err = 1e30f;
    uint8_t best_q0[4] = {0, 0, 0, 127}, best_q1[4] = {0, 0, 0, 127};
    uint8_t best_idx[16];
    memset(best_idx, 0, 16);
    uint8_t best_p0 = 1, best_p1 = 1;

    int32_t p0_pref = (((int32_t)(e0f[0] * 255.0f + 0.5f) & 1) + ((int32_t)(e0f[1] * 255.0f + 0.5f) & 1) + ((int32_t)(e0f[2] * 255.0f + 0.5f) & 1)) >= 2 ? 1 : 0;
    int32_t p1_pref = (((int32_t)(e1f[0] * 255.0f + 0.5f) & 1) + ((int32_t)(e1f[1] * 255.0f + 0.5f) & 1) + ((int32_t)(e1f[2] * 255.0f + 0.5f) & 1)) >= 2 ? 1 : 0;
    const int32_t p_pairs[4][2] = {{p0_pref, p1_pref}, {1 - p0_pref, 1 - p1_pref}, {p0_pref, 1 - p1_pref}, {1 - p0_pref, p1_pref}};
    const int32_t n_p_try = (max_span > (2.5f / 255.0f)) ? 4 : 2;

    for (int32_t pi = 0; pi < n_p_try; ++pi) {
        const int32_t p0 = p_pairs[pi][0];
        const int32_t p1 = p_pairs[pi][1];
        uint8_t q0[4], q1[4];
        int32_t e0_8[4], e1_8[4];
        for (int32_t c = 0; c < 3; ++c) {
            int32_t v0 = oeg_iclamp((int32_t)floorf((e0f[c] * 255.0f - (float)p0) * 0.5f + 0.5f), 0, 127);
            int32_t v1 = oeg_iclamp((int32_t)floorf((e1f[c] * 255.0f - (float)p1) * 0.5f + 0.5f), 0, 127);
            q0[c] = (uint8_t)v0; q1[c] = (uint8_t)v1;
            e0_8[c] = (v0 << 1) | p0;
            e1_8[c] = (v1 << 1) | p1;
        }
        if (has_alpha) {
            int32_t a0 = oeg_iclamp((int32_t)floorf((e0f[3] * 255.0f - (float)p0) * 0.5f + 0.5f), 0, 127);
            int32_t a1 = oeg_iclamp((int32_t)floorf((e1f[3] * 255.0f - (float)p1) * 0.5f + 0.5f), 0, 127);
            q0[3] = (uint8_t)a0; q1[3] = (uint8_t)a1;
            e0_8[3] = (a0 << 1) | p0;
            e1_8[3] = (a1 << 1) | p1;
        } else {
            q0[3] = 127; q1[3] = 127;
            e0_8[3] = 255; e1_8[3] = 255;
        }

        /* Precompute 16-entry BC7 palette once per P-bit pair instead of recomputing per pixel! */
        float pal16[16][4];
        for (int32_t k = 0; k < 16; ++k) {
            const int32_t w = OEG_BC7_W4[k];
            for (int32_t c = 0; c < nc; ++c) {
                pal16[k][c] = (float)(((64 - w) * e0_8[c] + w * e1_8[c] + 32) >> 6);
            }
        }

        float df[4];
        float dl2 = 0.0f;
        for (int32_t c = 0; c < nc; ++c) {
            df[c] = (float)(e1_8[c] - e0_8[c]);
            dl2 += df[c] * df[c];
        }
        const float inv_dl2_15 = (dl2 > 1e-4f) ? (15.0f / dl2) : 0.0f;

        float err_sum = 0.0f;
        uint8_t cur_idx[16];
        if (inv_dl2_15 == 0.0f) {
            memset(cur_idx, 0, 16);
        } else if (nc == 3) {
            const float e0r = (float)e0_8[0], e0g = (float)e0_8[1], e0b = (float)e0_8[2];
            const float dfr = df[0], dfg = df[1], dfb = df[2];
            for (int32_t i = 0; i < 16; ++i) {
                const float pr = px255[i][0], pg = px255[i][1], pb = px255[i][2];
                float t15 = ((pr - e0r) * dfr + (pg - e0g) * dfg + (pb - e0b) * dfb) * inv_dl2_15;
                int32_t k_est = (t15 <= 0.0f) ? 0 : ((t15 >= 15.0f) ? 15 : (int32_t)(t15 + 0.5f));
                int32_t bk = k_est;
                const float dr0 = pr - pal16[bk][0], dg0 = pg - pal16[bk][1], db0 = pb - pal16[bk][2];
                float bd = dr0 * dr0 + dg0 * dg0 + db0 * db0;
                if (k_est > 0) {
                    const int32_t km = k_est - 1;
                    const float dr = pr - pal16[km][0], dg = pg - pal16[km][1], db = pb - pal16[km][2];
                    const float dm = dr * dr + dg * dg + db * db;
                    if (dm < bd) { bd = dm; bk = km; }
                }
                if (k_est < 15) {
                    const int32_t kp = k_est + 1;
                    const float dr = pr - pal16[kp][0], dg = pg - pal16[kp][1], db = pb - pal16[kp][2];
                    const float dp = dr * dr + dg * dg + db * db;
                    if (dp < bd) { bd = dp; bk = kp; }
                }
                cur_idx[i] = (uint8_t)bk;
                err_sum += bd;
            }
        } else {
            for (int32_t i = 0; i < 16; ++i) {
                float num_t = 0.0f;
                for (int32_t c = 0; c < 4; ++c) num_t += (px255[i][c] - (float)e0_8[c]) * df[c];
                float t15 = num_t * inv_dl2_15;
                int32_t k_est = (t15 <= 0.0f) ? 0 : ((t15 >= 15.0f) ? 15 : (int32_t)(t15 + 0.5f));
                const int32_t klo = (k_est > 0) ? (k_est - 1) : 0;
                const int32_t khi = (k_est < 15) ? (k_est + 1) : 15;
                int32_t bk = k_est;
                float bd = 1e30f;
                for (int32_t k = klo; k <= khi; ++k) {
                    float d = 0.0f;
                    for (int32_t c = 0; c < 4; ++c) {
                        const float dc = px255[i][c] - pal16[k][c];
                        d += dc * dc;
                    }
                    if (d < bd) { bd = d; bk = k; }
                }
                cur_idx[i] = (uint8_t)bk;
                err_sum += bd;
            }
        }
        if (err_sum < best_err) {
            best_err = err_sum;
            memcpy(best_q0, q0, 4);
            memcpy(best_q1, q1, 4);
            memcpy(best_idx, cur_idx, 16);
            best_p0 = (uint8_t)p0;
            best_p1 = (uint8_t)p1;
        }
    }

    /* Anchor index 0 MSB must be 0 in BC7 Mode 6 */
    if (best_idx[0] & 8U) {
        for (int32_t c = 0; c < 4; ++c) {
            uint8_t t = best_q0[c]; best_q0[c] = best_q1[c]; best_q1[c] = t;
        }
        uint8_t tp = best_p0; best_p0 = best_p1; best_p1 = tp;
        for (int32_t i = 0; i < 16; ++i) best_idx[i] = (uint8_t)(15U - best_idx[i]);
    }

    /* Exact 128-bit BC7 Mode 6 Bit Packing:
     *   [0..6]   : 0x40 (7 bits)
     *   [7..13]  : R0 (7), [14..20]: R1 (7), [21..27]: G0 (7), [28..34]: G1 (7)
     *   [35..41] : B0 (7), [42..48]: B1 (7), [49..55]: A0 (7), [56..62]: A1 (7)
     *   [63]     : P0 (1) -> completes lo 64 bits!
     *   [64]     : P1 (1) -> bit 0 of hi 64 bits!
     *   [65..67] : idx[0] (3 bits) -> bits 1..3 of hi!
     *   [68..127]: idx[1..15] (15 * 4 = 60 bits) -> bits 4..63 of hi!
     */
    uint64_t lo = 0x40ULL
        | ((uint64_t)(best_q0[0] & 0x7FU) << 7)
        | ((uint64_t)(best_q1[0] & 0x7FU) << 14)
        | ((uint64_t)(best_q0[1] & 0x7FU) << 21)
        | ((uint64_t)(best_q1[1] & 0x7FU) << 28)
        | ((uint64_t)(best_q0[2] & 0x7FU) << 35)
        | ((uint64_t)(best_q1[2] & 0x7FU) << 42)
        | ((uint64_t)(best_q0[3] & 0x7FU) << 49)
        | ((uint64_t)(best_q1[3] & 0x7FU) << 56)
        | ((uint64_t)(best_p0 & 1U) << 63);

    uint64_t hi = (uint64_t)(best_p1 & 1U)
        | ((uint64_t)(best_idx[0] & 7U) << 1);
    for (int32_t i = 1; i < 16; ++i) {
        hi |= ((uint64_t)(best_idx[i] & 15U) << (4 * i));
    }

    memcpy(dst16, &lo, 8);
    memcpy(dst16 + 8, &hi, 8);
}

static inline void oeg_decode_bc7_mode6_block4x4(const uint8_t src16[16], float out_px[16][4]) {
    uint64_t lo, hi;
    memcpy(&lo, src16, 8);
    memcpy(&hi, src16 + 8, 8);

    const uint8_t p0 = (uint8_t)((lo >> 63) & 1ULL);
    const uint8_t p1 = (uint8_t)(hi & 1ULL);
    int32_t e0_8[4], e1_8[4];
    e0_8[0] = (int32_t)(((lo >> 7) & 0x7FULL) << 1) | p0;
    e1_8[0] = (int32_t)(((lo >> 14) & 0x7FULL) << 1) | p1;
    e0_8[1] = (int32_t)(((lo >> 21) & 0x7FULL) << 1) | p0;
    e1_8[1] = (int32_t)(((lo >> 28) & 0x7FULL) << 1) | p1;
    e0_8[2] = (int32_t)(((lo >> 35) & 0x7FULL) << 1) | p0;
    e1_8[2] = (int32_t)(((lo >> 42) & 0x7FULL) << 1) | p1;
    e0_8[3] = (int32_t)(((lo >> 49) & 0x7FULL) << 1) | p0;
    e1_8[3] = (int32_t)(((lo >> 56) & 0x7FULL) << 1) | p1;

    const float inv255 = 1.0f / 255.0f;
    for (int32_t i = 0; i < 16; ++i) {
        const uint32_t idx = (i == 0) ? (uint32_t)((hi >> 1) & 7ULL) : (uint32_t)((hi >> (4 * i)) & 15ULL);
        const int32_t w = OEG_BC7_W4[idx];
        for (int32_t c = 0; c < 4; ++c) {
            out_px[i][c] = (float)(((64 - w) * e0_8[c] + w * e1_8[c] + 32) >> 6) * inv255;
        }
    }
}

static inline void oeg_encode_bc4_channel(const float vals[16], uint8_t out8[8]) {
    float vmin = 1.0f, vmax = 0.0f;
    for (int32_t i = 0; i < 16; ++i) {
        const float v = oeg_clamp01(vals[i]);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    uint8_t e0 = (uint8_t)oeg_iclamp((int32_t)floorf(vmax * 255.0f + 0.5f), 0, 255);
    uint8_t e1 = (uint8_t)oeg_iclamp((int32_t)floorf(vmin * 255.0f + 0.5f), 0, 255);
    if (e0 == e1) {
        out8[0] = e0;
        out8[1] = e1;
        memset(out8 + 2, 0, 6);
        return;
    }
    if (e0 < e1) { uint8_t t = e0; e0 = e1; e1 = t; }

    /* Integer D3D12 8-level BC4 UNORM palette in [0..255]: ((7-k)*e0 + k*e1) / 7 */
    float pal[8];
    const float inv255 = 1.0f / 255.0f;
    pal[0] = (float)e0 * inv255;
    pal[1] = (float)e1 * inv255;
    for (int32_t k = 1; k <= 6; ++k) {
        pal[k + 1] = (float)(((7 - k) * (int32_t)e0 + k * (int32_t)e1) / 7) * inv255;
    }
    static const uint8_t lin_to_bc4[8] = {0, 2, 3, 4, 5, 6, 7, 1};
    const float span = (float)(e0 - e1) * inv255;
    const float inv_span = 1.0f / span;
    const float f_e0 = pal[0];

    uint64_t bits = 0;
    for (int32_t i = 0; i < 16; ++i) {
        const float v = oeg_clamp01(vals[i]);
        int32_t lk_est = oeg_iclamp((int32_t)(oeg_clamp01((f_e0 - v) * inv_span) * 7.0f + 0.5f), 0, 7);
        int32_t klo = (lk_est > 0) ? (lk_est - 1) : 0;
        int32_t khi = (lk_est < 7) ? (lk_est + 1) : 7;
        uint8_t best_w = lin_to_bc4[lk_est];
        float best_d = 1e9f;
        for (int32_t lk = klo; lk <= khi; ++lk) {
            uint8_t wk = lin_to_bc4[lk];
            float d = fabsf(v - pal[wk]);
            if (d < best_d) { best_d = d; best_w = wk; }
        }
        bits |= ((uint64_t)best_w << (3 * i));
    }
    out8[0] = e0;
    out8[1] = e1;
    for (int32_t b = 0; b < 6; ++b) out8[2 + b] = (uint8_t)((bits >> (8 * b)) & 0xFFULL);
}

static inline void oeg_decode_bc4_channel(const uint8_t in8[8], float out_vals[16]) {
    const uint8_t e0 = in8[0], e1 = in8[1];
    float pal[8];
    const float inv255 = 1.0f / 255.0f;
    pal[0] = (float)e0 * inv255;
    pal[1] = (float)e1 * inv255;
    if (e0 > e1) {
        for (int32_t k = 1; k <= 6; ++k) {
            pal[k + 1] = (float)(((7 - k) * (int32_t)e0 + k * (int32_t)e1) / 7) * inv255;
        }
    } else {
        for (int32_t k = 1; k <= 4; ++k) {
            pal[k + 1] = (float)(((5 - k) * (int32_t)e0 + k * (int32_t)e1) / 5) * inv255;
        }
        pal[6] = 0.0f;
        pal[7] = 1.0f;
    }
    uint64_t bits = 0;
    for (int32_t b = 0; b < 6; ++b) bits |= ((uint64_t)in8[2 + b] << (8 * b));
    for (int32_t i = 0; i < 16; ++i) out_vals[i] = pal[(bits >> (3 * i)) & 7ULL];
}

static inline void oeg_encode_bc1_orm_block4x4(const float px[16][3], uint8_t dst8[8]) {
    float mean[3] = {0.0f, 0.0f, 0.0f};
    float cmin[3] = {1.0f, 1.0f, 1.0f};
    float cmax[3] = {0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < 16; ++i) {
        for (int32_t c = 0; c < 3; ++c) {
            const float v = oeg_clamp01(px[i][c]);
            mean[c] += v;
            if (v < cmin[c]) cmin[c] = v;
            if (v > cmax[c]) cmax[c] = v;
        }
    }
    mean[0] *= 0.0625f; mean[1] *= 0.0625f; mean[2] *= 0.0625f;

    float e0[3] = {cmin[0], cmin[1], cmin[2]};
    float e1[3] = {cmax[0], cmax[1], cmax[2]};
    const float max_sp = fmaxf(cmax[0] - cmin[0], fmaxf(cmax[1] - cmin[1], cmax[2] - cmin[2]));

    if (max_sp > (1.0f / 255.0f)) {
        /* Weight Roughness (G=4.0x) and Metallic (B=3.0x) over AO (R=1.0x) so 82-deg GGX specular is preserved! */
        const float cw[3] = {1.0f, 4.0f, 3.0f};
        float dir[3] = {(cmax[0] - cmin[0]) + 1e-4f, (cmax[1] - cmin[1]) * 2.0f + 1e-4f, (cmax[2] - cmin[2]) * 1.7f + 1e-4f};
        for (int32_t it = 0; it < 3; ++it) {
            float nd[3] = {0.0f, 0.0f, 0.0f};
            for (int32_t i = 0; i < 16; ++i) {
                const float d0 = px[i][0] - mean[0];
                const float d1 = px[i][1] - mean[1];
                const float d2 = px[i][2] - mean[2];
                const float p = cw[0] * d0 * dir[0] + cw[1] * d1 * dir[1] + cw[2] * d2 * dir[2];
                nd[0] += p * d0; nd[1] += p * d1; nd[2] += p * d2;
            }
            const float n2 = cw[0] * nd[0] * nd[0] + cw[1] * nd[1] * nd[1] + cw[2] * nd[2] * nd[2];
            if (n2 > 1e-12f) {
                const float inv_n = 1.0f / sqrtf(n2);
                dir[0] = nd[0] * inv_n; dir[1] = nd[1] * inv_n; dir[2] = nd[2] * inv_n;
            }
        }
        float tmin = 1e9f, tmax = -1e9f;
        for (int32_t i = 0; i < 16; ++i) {
            const float t = cw[0] * (px[i][0] - mean[0]) * dir[0] + cw[1] * (px[i][1] - mean[1]) * dir[1] + cw[2] * (px[i][2] - mean[2]) * dir[2];
            if (t < tmin) tmin = t;
            if (t > tmax) tmax = t;
        }
        for (int32_t c = 0; c < 3; ++c) {
            e0[c] = oeg_clamp01(mean[c] + tmin * dir[c]);
            e1[c] = oeg_clamp01(mean[c] + tmax * dir[c]);
        }
        /* Closed-form 2x2 Least-Squares Endpoint Refit over 4-level BC1 weights {0, 1/3, 2/3, 1} */
        float dv[3] = {e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]};
        const float dl2 = cw[0] * dv[0] * dv[0] + cw[1] * dv[1] * dv[1] + cw[2] * dv[2] * dv[2];
        if (dl2 > 1e-6f) {
            const float inv_dl2 = 1.0f / dl2;
            float s00 = 0.0f, s01 = 0.0f, s11 = 0.0f;
            float b0[3] = {0.0f, 0.0f, 0.0f}, b1[3] = {0.0f, 0.0f, 0.0f};
            for (int32_t i = 0; i < 16; ++i) {
                float num = cw[0] * (px[i][0] - e0[0]) * dv[0] + cw[1] * (px[i][1] - e0[1]) * dv[1] + cw[2] * (px[i][2] - e0[2]) * dv[2];
                int32_t ki = oeg_iclamp((int32_t)(oeg_clamp01(num * inv_dl2) * 3.0f + 0.5f), 0, 3);
                const float a1 = (float)ki * (1.0f / 3.0f);
                const float a0 = 1.0f - a1;
                s00 += a0 * a0; s01 += a0 * a1; s11 += a1 * a1;
                for (int32_t c = 0; c < 3; ++c) {
                    b0[c] += a0 * px[i][c];
                    b1[c] += a1 * px[i][c];
                }
            }
            const float det = s00 * s11 - s01 * s01;
            if (det > 1e-4f) {
                const float inv_det = 1.0f / det;
                for (int32_t c = 0; c < 3; ++c) {
                    e0[c] = oeg_clamp01((s11 * b0[c] - s01 * b1[c]) * inv_det);
                    e1[c] = oeg_clamp01((s00 * b1[c] - s01 * b0[c]) * inv_det);
                }
            }
        }
    }

    /* Physical Dielectric Metallic & Clear-Glass Roughness Zero-Leak Clamp! */
    if (cmax[2] <= 0.008f) {
        e0[2] = 0.0f; e1[2] = 0.0f;
    } else if (cmin[2] <= 0.008f) {
        if (e0[2] <= e1[2]) e0[2] = 0.0f;
        else e1[2] = 0.0f;
    }
    if (cmax[1] <= 0.006f) {
        e0[1] = 0.0f; e1[1] = 0.0f;
    } else if (cmin[1] <= 0.006f) {
        if (e0[1] <= e1[1]) e0[1] = 0.0f;
        else e1[1] = 0.0f;
    }

    uint16_t r0_5 = (uint16_t)oeg_iclamp((int32_t)floorf(e0[0] * 31.0f + 0.5f), 0, 31);
    uint16_t g0_6 = (uint16_t)oeg_iclamp((int32_t)floorf(e0[1] * 63.0f + 0.5f), 0, 63);
    uint16_t b0_5 = (uint16_t)oeg_iclamp((int32_t)floorf(e0[2] * 31.0f + 0.5f), 0, 31);
    uint16_t c0 = (uint16_t)((r0_5 << 11) | (g0_6 << 5) | b0_5);

    uint16_t r1_5 = (uint16_t)oeg_iclamp((int32_t)floorf(e1[0] * 31.0f + 0.5f), 0, 31);
    uint16_t g1_6 = (uint16_t)oeg_iclamp((int32_t)floorf(e1[1] * 63.0f + 0.5f), 0, 63);
    uint16_t b1_5 = (uint16_t)oeg_iclamp((int32_t)floorf(e1[2] * 31.0f + 0.5f), 0, 31);
    uint16_t c1 = (uint16_t)((r1_5 << 11) | (g1_6 << 5) | b1_5);

    if (c0 < c1) { uint16_t t = c0; c0 = c1; c1 = t; }
    if (c0 == c1) {
        dst8[0] = (uint8_t)(c0 & 0xFFU); dst8[1] = (uint8_t)(c0 >> 8);
        dst8[2] = (uint8_t)(c1 & 0xFFU); dst8[3] = (uint8_t)(c1 >> 8);
        dst8[4] = dst8[5] = dst8[6] = dst8[7] = 0;
        return;
    }

    const uint8_t r0 = oeg_expand5((c0 >> 11) & 31U), g0 = oeg_expand6((c0 >> 5) & 63U), b0 = oeg_expand5(c0 & 31U);
    const uint8_t r1 = oeg_expand5((c1 >> 11) & 31U), g1 = oeg_expand6((c1 >> 5) & 63U), b1 = oeg_expand5(c1 & 31U);
    const float inv255 = 1.0f / 255.0f;
    float pal[4][3];
    pal[0][0] = r0 * inv255; pal[0][1] = g0 * inv255; pal[0][2] = b0 * inv255;
    pal[1][0] = r1 * inv255; pal[1][1] = g1 * inv255; pal[1][2] = b1 * inv255;
    pal[2][0] = ((2 * (int32_t)r0 + (int32_t)r1) / 3) * inv255;
    pal[2][1] = ((2 * (int32_t)g0 + (int32_t)g1) / 3) * inv255;
    pal[2][2] = ((2 * (int32_t)b0 + (int32_t)b1) / 3) * inv255;
    pal[3][0] = (((int32_t)r0 + 2 * (int32_t)r1) / 3) * inv255;
    pal[3][1] = (((int32_t)g0 + 2 * (int32_t)g1) / 3) * inv255;
    pal[3][2] = (((int32_t)b0 + 2 * (int32_t)b1) / 3) * inv255;

    uint32_t idx32 = 0;
    for (int32_t i = 0; i < 16; ++i) {
        uint32_t bk = 0;
        float bd = 1e9f;
        for (uint32_t k = 0; k < 4U; ++k) {
            const float d0 = px[i][0] - pal[k][0];
            const float d1 = px[i][1] - pal[k][1];
            const float d2 = px[i][2] - pal[k][2];
            /* Weight Roughness (G=1.5x) & Metallic (B=2.0x) slightly higher to preserve PBR grazing specular & 0 leak */
            const float err = d0 * d0 + 4.0f * d1 * d1 + 3.0f * d2 * d2;
            if (err < bd) { bd = err; bk = k; }
        }
        idx32 |= (bk << (2 * i));
    }
    dst8[0] = (uint8_t)(c0 & 0xFFU); dst8[1] = (uint8_t)(c0 >> 8);
    dst8[2] = (uint8_t)(c1 & 0xFFU); dst8[3] = (uint8_t)(c1 >> 8);
    dst8[4] = (uint8_t)(idx32 & 0xFFU);
    dst8[5] = (uint8_t)((idx32 >> 8) & 0xFFU);
    dst8[6] = (uint8_t)((idx32 >> 16) & 0xFFU);
    dst8[7] = (uint8_t)((idx32 >> 24) & 0xFFU);
}

static inline void oeg_decode_bc1_block4x4(const uint8_t blk[8], float out_rgb[16][3]) {
    const uint16_t c0 = oeg_rd_u16(blk);
    const uint16_t c1 = oeg_rd_u16(blk + 2);
    const uint32_t idx = oeg_rd_u32(blk + 4);
    const uint8_t r0 = oeg_expand5((c0 >> 11) & 31U), g0 = oeg_expand6((c0 >> 5) & 63U), b0 = oeg_expand5(c0 & 31U);
    const uint8_t r1 = oeg_expand5((c1 >> 11) & 31U), g1 = oeg_expand6((c1 >> 5) & 63U), b1 = oeg_expand5(c1 & 31U);
    const float inv255 = 1.0f / 255.0f;
    float pal[4][3];
    pal[0][0] = r0 * inv255; pal[0][1] = g0 * inv255; pal[0][2] = b0 * inv255;
    pal[1][0] = r1 * inv255; pal[1][1] = g1 * inv255; pal[1][2] = b1 * inv255;
    if (c0 > c1) {
        pal[2][0] = ((2 * (int32_t)r0 + (int32_t)r1) / 3) * inv255;
        pal[2][1] = ((2 * (int32_t)g0 + (int32_t)g1) / 3) * inv255;
        pal[2][2] = ((2 * (int32_t)b0 + (int32_t)b1) / 3) * inv255;
        pal[3][0] = (((int32_t)r0 + 2 * (int32_t)r1) / 3) * inv255;
        pal[3][1] = (((int32_t)g0 + 2 * (int32_t)g1) / 3) * inv255;
        pal[3][2] = (((int32_t)b0 + 2 * (int32_t)b1) / 3) * inv255;
    } else {
        pal[2][0] = (((int32_t)r0 + (int32_t)r1) / 2) * inv255;
        pal[2][1] = (((int32_t)g0 + (int32_t)g1) / 2) * inv255;
        pal[2][2] = (((int32_t)b0 + (int32_t)b1) / 2) * inv255;
        pal[3][0] = 0.0f; pal[3][1] = 0.0f; pal[3][2] = 0.0f;
    }
    for (int32_t i = 0; i < 16; ++i) {
        const uint32_t code = (idx >> (2 * i)) & 3U;
        out_rgb[i][0] = pal[code][0];
        out_rgb[i][1] = pal[code][1];
        out_rgb[i][2] = pal[code][2];
    }
}

typedef struct {
    int32_t kind; /* 0=enc_bc7, 1=dec_bc7, 2=enc_bc5, 3=dec_bc5, 4=enc_bc1, 5=dec_bc1 */
    int32_t W, H, channels, bx_cnt, by_cnt;
    const float* in_f32;
    float* out_f32;
    const uint8_t* in_u8;
    uint8_t* out_u8;
    volatile int32_t next_by;
} oeg_bcn_surface_job_t;

static void* oeg_bcn_surface_worker(void* arg) {
    oeg_bcn_surface_job_t* job = (oeg_bcn_surface_job_t*)arg;
    const int32_t W = job->W, H = job->H, bx_cnt = job->bx_cnt, ch = job->channels;
    while (1) {
        int32_t by = __sync_fetch_and_add(&job->next_by, 1);
        if (by >= job->by_cnt) break;
        for (int32_t bx = 0; bx < bx_cnt; ++bx) {
            const size_t blk_i = (size_t)by * (size_t)bx_cnt + (size_t)bx;
            if (job->kind == 0) {
                float px[16][4];
                int32_t has_a = 0;
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = (by * 4 + ly < H) ? (by * 4 + ly) : (H - 1);
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = (bx * 4 + lx < W) ? (bx * 4 + lx) : (W - 1);
                        const float* s = job->in_f32 + ((size_t)y * (size_t)W + (size_t)x) * (size_t)ch;
                        px[ly * 4 + lx][0] = oeg_clamp01(s[0]);
                        px[ly * 4 + lx][1] = oeg_clamp01(s[1]);
                        px[ly * 4 + lx][2] = oeg_clamp01(s[2]);
                        float a = (ch >= 4) ? oeg_clamp01(s[3]) : 1.0f;
                        px[ly * 4 + lx][3] = a;
                        if (a < 0.998f) has_a = 1;
                    }
                }
                oeg_encode_bc7_mode6_block4x4(px, has_a, job->out_u8 + blk_i * 16U);
            } else if (job->kind == 1) {
                float px[16][4];
                oeg_decode_bc7_mode6_block4x4(job->in_u8 + blk_i * 16U, px);
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = by * 4 + ly;
                    if (y >= H) continue;
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = bx * 4 + lx;
                        if (x >= W) continue;
                        float* d = job->out_f32 + ((size_t)y * (size_t)W + (size_t)x) * (size_t)ch;
                        for (int32_t c = 0; c < ch; ++c) d[c] = px[ly * 4 + lx][c];
                    }
                }
            } else if (job->kind == 2) {
                float vx[16], vy[16];
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = (by * 4 + ly < H) ? (by * 4 + ly) : (H - 1);
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = (bx * 4 + lx < W) ? (bx * 4 + lx) : (W - 1);
                        const float* s = job->in_f32 + ((size_t)y * (size_t)W + (size_t)x) * 2U;
                        vx[ly * 4 + lx] = s[0];
                        vy[ly * 4 + lx] = s[1];
                    }
                }
                oeg_encode_bc4_channel(vx, job->out_u8 + blk_i * 16U);
                oeg_encode_bc4_channel(vy, job->out_u8 + blk_i * 16U + 8U);
            } else if (job->kind == 3) {
                float vx[16], vy[16];
                oeg_decode_bc4_channel(job->in_u8 + blk_i * 16U, vx);
                oeg_decode_bc4_channel(job->in_u8 + blk_i * 16U + 8U, vy);
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = by * 4 + ly;
                    if (y >= H) continue;
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = bx * 4 + lx;
                        if (x >= W) continue;
                        float* d = job->out_f32 + ((size_t)y * (size_t)W + (size_t)x) * 2U;
                        d[0] = vx[ly * 4 + lx];
                        d[1] = vy[ly * 4 + lx];
                    }
                }
            } else if (job->kind == 4) {
                float px[16][3];
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = (by * 4 + ly < H) ? (by * 4 + ly) : (H - 1);
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = (bx * 4 + lx < W) ? (bx * 4 + lx) : (W - 1);
                        const float* s = job->in_f32 + ((size_t)y * (size_t)W + (size_t)x) * 3U;
                        px[ly * 4 + lx][0] = s[0];
                        px[ly * 4 + lx][1] = s[1];
                        px[ly * 4 + lx][2] = s[2];
                    }
                }
                oeg_encode_bc1_orm_block4x4(px, job->out_u8 + blk_i * 8U);
            } else if (job->kind == 5) {
                float px[16][3];
                oeg_decode_bc1_block4x4(job->in_u8 + blk_i * 8U, px);
                for (int32_t ly = 0; ly < 4; ++ly) {
                    const int32_t y = by * 4 + ly;
                    if (y >= H) continue;
                    for (int32_t lx = 0; lx < 4; ++lx) {
                        const int32_t x = bx * 4 + lx;
                        if (x >= W) continue;
                        float* d = job->out_f32 + ((size_t)y * (size_t)W + (size_t)x) * 3U;
                        d[0] = px[ly * 4 + lx][0];
                        d[1] = px[ly * 4 + lx][1];
                        d[2] = px[ly * 4 + lx][2];
                    }
                }
            }
        }
    }
    return NULL;
}

static void oeg_run_bcn_surface_job(oeg_bcn_surface_job_t* job) {
    job->bx_cnt = (job->W + 3) / 4;
    job->by_cnt = (job->H + 3) / 4;
    job->next_by = 0;
    if (job->W <= 0 || job->H <= 0) return;
#if !defined(_WIN32)
    int32_t nt = oeg_num_threads(job->by_cnt >= 16 ? job->by_cnt / 8 : 1);
    if (nt > 1) {
        pthread_t tids[8];
        int32_t spawned = 0;
        for (int32_t t = 0; t < nt - 1; ++t) {
            if (pthread_create(&tids[spawned], NULL, oeg_bcn_surface_worker, job) == 0) spawned++;
        }
        oeg_bcn_surface_worker(job);
        for (int32_t t = 0; t < spawned; ++t) pthread_join(tids[t], NULL);
    } else {
        oeg_bcn_surface_worker(job);
    }
#else
    oeg_bcn_surface_worker(job);
#endif
}

OEGPROC_API void oegproc_encode_bc7_mode6_rgba(const float* img_hwc, int32_t W, int32_t H, int32_t channels, uint8_t* out_bc7) {
    oeg_bcn_surface_job_t j = {0, W, H, channels, 0, 0, img_hwc, NULL, NULL, out_bc7, 0};
    oeg_run_bcn_surface_job(&j);
}

OEGPROC_API void oegproc_decode_bc7_mode6_rgba(const uint8_t* bc7_bytes, int32_t W, int32_t H, int32_t channels, float* out_hwc) {
    oeg_bcn_surface_job_t j = {1, W, H, channels, 0, 0, NULL, out_hwc, bc7_bytes, NULL, 0};
    oeg_run_bcn_surface_job(&j);
}

OEGPROC_API void oegproc_encode_bc5_rg(const float* rg_hwc, int32_t W, int32_t H, uint8_t* out_bc5) {
    oeg_bcn_surface_job_t j = {2, W, H, 2, 0, 0, rg_hwc, NULL, NULL, out_bc5, 0};
    oeg_run_bcn_surface_job(&j);
}

OEGPROC_API void oegproc_decode_bc5_rg(const uint8_t* bc5_bytes, int32_t W, int32_t H, float* out_rg_hwc) {
    oeg_bcn_surface_job_t j = {3, W, H, 2, 0, 0, NULL, out_rg_hwc, bc5_bytes, NULL, 0};
    oeg_run_bcn_surface_job(&j);
}

OEGPROC_API void oegproc_encode_bc1_orm(const float* orm_hwc, int32_t W, int32_t H, uint8_t* out_bc1) {
    oeg_bcn_surface_job_t j = {4, W, H, 3, 0, 0, orm_hwc, NULL, NULL, out_bc1, 0};
    oeg_run_bcn_surface_job(&j);
}

OEGPROC_API void oegproc_decode_bc1_rgb(const uint8_t* bc1_bytes, int32_t W, int32_t H, float* out_rgb_hwc) {
    oeg_bcn_surface_job_t j = {5, W, H, 3, 0, 0, NULL, out_rgb_hwc, bc1_bytes, NULL, 0};
    oeg_run_bcn_surface_job(&j);
}


/* ============================================================================
 * `GEOM552` Geodesic Hinge-Unfolded 3D->UV Local Affine Jacobian Predictor
 *   - IEEE-754 fp-contract(off) + Q14 integer fixed-point UV prediction
 *   - 100% bit-exact parity with pure-Python fallback across all CPU ISAs!
 * ============================================================================ */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static inline int32_t oeg_compute_jacobian3d_weights_q14(
    const float* pos_f32,
    int32_t ia,
    int32_t ib,
    int32_t ic,
    int32_t iv,
    int64_t* out_wab_q14,
    int64_t* out_wac_q14
) {
    const double Pax = (double)pos_f32[ia * 3 + 0], Pay = (double)pos_f32[ia * 3 + 1], Paz = (double)pos_f32[ia * 3 + 2];
    const double Pbx = (double)pos_f32[ib * 3 + 0], Pby = (double)pos_f32[ib * 3 + 1], Pbz = (double)pos_f32[ib * 3 + 2];
    const double Pcx = (double)pos_f32[ic * 3 + 0], Pcy = (double)pos_f32[ic * 3 + 1], Pcz = (double)pos_f32[ic * 3 + 2];
    const double Pvx = (double)pos_f32[iv * 3 + 0], Pvy = (double)pos_f32[iv * 3 + 1], Pvz = (double)pos_f32[iv * 3 + 2];

    const double eabx = Pbx - Pax, eaby = Pby - Pay, eabz = Pbz - Paz;
    const double eacx = Pcx - Pax, eacy = Pcy - Pay, eacz = Pcz - Paz;
    const double eavx = Pvx - Pax, eavy = Pvy - Pay, eavz = Pvz - Paz;

    const double L2 = eabx * eabx + eaby * eaby + eabz * eabz;
    if (L2 <= 1.0e-12) return 0;

    const double alpha0 = (eacx * eabx + eacy * eaby + eacz * eabz) / L2;
    const double p0x = eacx - alpha0 * eabx;
    const double p0y = eacy - alpha0 * eaby;
    const double p0z = eacz - alpha0 * eabz;
    const double p0_n2 = p0x * p0x + p0y * p0y + p0z * p0z;
    if (p0_n2 <= 1.0e-14) return 0;

    const double p0_n = sqrt(p0_n2);
    const double beta0 = p0_n / sqrt(L2);
    if (beta0 <= 0.04) return 0;

    const double alpha1 = (eavx * eabx + eavy * eaby + eavz * eabz) / L2;
    if (fabs(alpha1) > 4.0) return 0;

    const double p1x = eavx - alpha1 * eabx;
    const double p1y = eavy - alpha1 * eaby;
    const double p1z = eavz - alpha1 * eabz;
    const double p1_n = sqrt(p1x * p1x + p1y * p1y + p1z * p1z);

    const double dot01 = p1x * p0x + p1y * p0y + p1z * p0z;
    const double ratio = p1_n / p0_n;
    if (ratio > 4.0) return 0;

    const double r_perp = (dot01 > (0.35 * p1_n * p0_n)) ? ratio : (-ratio);
    const double w_ab = alpha1 - r_perp * alpha0;
    const double w_ac = r_perp;

    *out_wab_q14 = (int64_t)floor(w_ab * 16384.0 + 0.5);
    *out_wac_q14 = (int64_t)floor(w_ac * 16384.0 + 0.5);
    return 1;
}

static inline int32_t oeg_iabs32(int32_t x) { return (x < 0) ? -x : x; }

OEGPROC_API void oegproc_encode_uv_jacobian3d(
    int32_t V,
    const float* pos_f32,
    const int32_t* uvq,
    const uint8_t* mode,
    const int32_t* pa,
    const int32_t* pb,
    const int32_t* pc,
    int32_t* out_duv
) {
    if (V <= 0) return;
    out_duv[0] = uvq[0];
    out_duv[1] = uvq[1];
    for (int32_t v = 1; v < V; ++v) {
        const uint8_t m = mode[v];
        int32_t pr0, pr1;
        if (m == 1) {
            const int32_t a = pa[v];
            pr0 = uvq[a * 2 + 0];
            pr1 = uvq[a * 2 + 1];
        } else if (m == 2) {
            const int32_t a = pa[v], b = pb[v];
            pr0 = (uvq[a * 2 + 0] + uvq[b * 2 + 0]) >> 1;
            pr1 = (uvq[a * 2 + 1] + uvq[b * 2 + 1]) >> 1;
        } else {
            const int32_t a = pa[v], b = pb[v], c = pc[v];
            const int32_t ua0 = uvq[a * 2 + 0], ua1 = uvq[a * 2 + 1];
            const int32_t ub0 = uvq[b * 2 + 0], ub1 = uvq[b * 2 + 1];
            const int32_t uc0 = uvq[c * 2 + 0], uc1 = uvq[c * 2 + 1];
            const int32_t du_ab0 = ub0 - ua0, du_ab1 = ub1 - ua1;
            const int32_t du_ac0 = uc0 - ua0, du_ac1 = uc1 - ua1;
            int64_t wab_q14 = 16384, wac_q14 = -16384;
            if (oeg_iabs32(du_ab0) < 6000 && oeg_iabs32(du_ab1) < 6000 &&
                oeg_iabs32(du_ac0) < 6000 && oeg_iabs32(du_ac1) < 6000 &&
                oeg_compute_jacobian3d_weights_q14(pos_f32, a, b, c, v, &wab_q14, &wac_q14)) {
                pr0 = ua0 + (int32_t)((wab_q14 * (int64_t)du_ab0 + wac_q14 * (int64_t)du_ac0 + 8192LL) >> 14);
                pr1 = ua1 + (int32_t)((wab_q14 * (int64_t)du_ab1 + wac_q14 * (int64_t)du_ac1 + 8192LL) >> 14);
            } else {
                pr0 = ua0 + ub0 - uc0;
                pr1 = ua1 + ub1 - uc1;
            }
        }
        out_duv[v * 2 + 0] = uvq[v * 2 + 0] - pr0;
        out_duv[v * 2 + 1] = uvq[v * 2 + 1] - pr1;
    }
}

OEGPROC_API void oegproc_decode_uv_jacobian3d(
    int32_t V,
    const float* pos_f32,
    const int32_t* duv,
    const uint8_t* mode,
    const int32_t* pa,
    const int32_t* pb,
    const int32_t* pc,
    int32_t* out_uvq
) {
    if (V <= 0) return;
    out_uvq[0] = duv[0];
    out_uvq[1] = duv[1];
    for (int32_t v = 1; v < V; ++v) {
        const uint8_t m = mode[v];
        int32_t pr0, pr1;
        if (m == 1) {
            const int32_t a = pa[v];
            pr0 = out_uvq[a * 2 + 0];
            pr1 = out_uvq[a * 2 + 1];
        } else if (m == 2) {
            const int32_t a = pa[v], b = pb[v];
            pr0 = (out_uvq[a * 2 + 0] + out_uvq[b * 2 + 0]) >> 1;
            pr1 = (out_uvq[a * 2 + 1] + out_uvq[b * 2 + 1]) >> 1;
        } else {
            const int32_t a = pa[v], b = pb[v], c = pc[v];
            const int32_t ua0 = out_uvq[a * 2 + 0], ua1 = out_uvq[a * 2 + 1];
            const int32_t ub0 = out_uvq[b * 2 + 0], ub1 = out_uvq[b * 2 + 1];
            const int32_t uc0 = out_uvq[c * 2 + 0], uc1 = out_uvq[c * 2 + 1];
            const int32_t du_ab0 = ub0 - ua0, du_ab1 = ub1 - ua1;
            const int32_t du_ac0 = uc0 - ua0, du_ac1 = uc1 - ua1;
            int64_t wab_q14 = 16384, wac_q14 = -16384;
            if (oeg_iabs32(du_ab0) < 6000 && oeg_iabs32(du_ab1) < 6000 &&
                oeg_iabs32(du_ac0) < 6000 && oeg_iabs32(du_ac1) < 6000 &&
                oeg_compute_jacobian3d_weights_q14(pos_f32, a, b, c, v, &wab_q14, &wac_q14)) {
                pr0 = ua0 + (int32_t)((wab_q14 * (int64_t)du_ab0 + wac_q14 * (int64_t)du_ac0 + 8192LL) >> 14);
                pr1 = ua1 + (int32_t)((wab_q14 * (int64_t)du_ab1 + wac_q14 * (int64_t)du_ac1 + 8192LL) >> 14);
            } else {
                pr0 = ua0 + ub0 - uc0;
                pr1 = ua1 + ub1 - uc1;
            }
        }
        out_uvq[v * 2 + 0] = duv[v * 2 + 0] + pr0;
        out_uvq[v * 2 + 1] = duv[v * 2 + 1] + pr1;
    }
}


/* ============================================================================
 * GEOM554 Pure-Integer 8-Context Order-1 Exp-Golomb 4-Way Interleaved rANS
 * & Multi-Parallelogram Clamped Causal Predictor (1.1-A / 1.1-B)
 * ============================================================================ */
#define OEG_G554_MAGIC 0x34353547U /* "G554" */
#define OEG_G554_CTX 8
#define OEG_G554_SYMS 32
#define OEG_G554_SCALE_BITS 12
#define OEG_G554_TOT (1U << OEG_G554_SCALE_BITS)
#define OEG_G554_RANS_L (1U << 23)

static inline int oeg_clz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return x ? __builtin_clz(x) : 32;
#else
    int n = 0;
    if (x == 0) return 32;
    while ((x & 0x80000000U) == 0) { n++; x <<= 1; }
    return n;
#endif
}

static inline void oeg_g554_tokenize(int32_t v, uint8_t* out_tok, uint32_t* out_ebits, uint8_t* out_nbits) {
    if (v == 0) {
        *out_tok = 0;
        *out_ebits = 0;
        *out_nbits = 0;
        return;
    }
    uint32_t sgn = (v < 0) ? 1U : 0U;
    uint32_t ab = (v < 0) ? (uint32_t)(-(int64_t)v) : (uint32_t)v;
    if (ab <= 3U) {
        *out_tok = (uint8_t)ab;
        *out_ebits = sgn;
        *out_nbits = 1;
        return;
    }
    int k = 31 - oeg_clz32(ab);
    if (k > 29) k = 29;
    *out_tok = (uint8_t)(2 + k);
    uint32_t rem = ab - (1U << k);
    *out_ebits = (rem << 1) | sgn;
    *out_nbits = (uint8_t)(k + 1);
}

static void oeg_g554_normalize_counts(const uint32_t counts[OEG_G554_SYMS], uint16_t freq[OEG_G554_SYMS]) {
    uint64_t sum = 0;
    int n_act = 0;
    int max_s = -1;
    uint32_t max_c = 0;
    for (int s = 0; s < OEG_G554_SYMS; ++s) {
        freq[s] = 0;
        if (counts[s] > 0) {
            sum += counts[s];
            n_act++;
            if (counts[s] > max_c) {
                max_c = counts[s];
                max_s = s;
            }
        }
    }
    if (n_act == 0) {
        freq[0] = (uint16_t)OEG_G554_TOT;
        return;
    }
    if (n_act == 1) {
        freq[max_s] = (uint16_t)OEG_G554_TOT;
        return;
    }
    int32_t assigned = 0;
    for (int s = 0; s < OEG_G554_SYMS; ++s) {
        if (counts[s] > 0) {
            uint32_t f = (uint32_t)((counts[s] * (uint64_t)OEG_G554_TOT + (sum >> 1)) / sum);
            if (f < 1U) f = 1U;
            if (f > OEG_G554_TOT - (uint32_t)n_act + 1U) f = OEG_G554_TOT - (uint32_t)n_act + 1U;
            freq[s] = (uint16_t)f;
            assigned += (int32_t)f;
        }
    }
    int32_t diff = (int32_t)OEG_G554_TOT - assigned;
    while (diff != 0) {
        if (diff > 0) {
            freq[max_s] = (uint16_t)(freq[max_s] + diff);
            diff = 0;
        } else {
            int best = -1;
            uint16_t best_f = 1;
            for (int s = 0; s < OEG_G554_SYMS; ++s) {
                if (freq[s] > best_f) {
                    best_f = freq[s];
                    best = s;
                }
            }
            if (best < 0) break;
            int32_t take = -diff;
            if (take > (int32_t)freq[best] - 1) take = (int32_t)freq[best] - 1;
            freq[best] = (uint16_t)(freq[best] - take);
            diff += take;
        }
    }
}

OEGPROC_API int32_t oegproc_geom554_rans_encode_i32(
    const int32_t* in_arr,
    int32_t count,
    uint8_t* out_buf,
    int32_t out_cap
) {
    if (count < 0 || !out_buf || out_cap < 32) return -1;
    if (count == 0) {
        uint32_t hdr[4] = { OEG_G554_MAGIC, 0U, 0U, 0U };
        memcpy(out_buf, hdr, 16);
        return 16;
    }

    uint8_t* toks = (uint8_t*)malloc((size_t)count);
    uint8_t* ctxs = (uint8_t*)malloc((size_t)count);
    size_t ebuf_cap = (size_t)count * 4 + 16;
    uint8_t* ebuf = (uint8_t*)malloc(ebuf_cap);
    if (!toks || !ctxs || !ebuf) {
        free(toks); free(ctxs); free(ebuf);
        return -2;
    }

    uint32_t counts[OEG_G554_CTX][OEG_G554_SYMS];
    memset(counts, 0, sizeof(counts));

    uint64_t bit_acc = 0;
    int bit_cnt = 0;
    size_t ebytes = 0;
    uint8_t p1 = 0, p2 = 0;

    for (int32_t i = 0; i < count; ++i) {
        int32_t v = in_arr[i];
        if (v > 1073741823 || v < -1073741823) {
            free(toks); free(ctxs); free(ebuf);
            return -3;
        }
        uint8_t tok, nbits;
        uint32_t ebits;
        oeg_g554_tokenize(v, &tok, &ebits, &nbits);
        uint8_t ctx = (uint8_t)(((int)p1 * 2 + (int)p2 + 1) / 3);
        if (ctx >= OEG_G554_CTX) ctx = OEG_G554_CTX - 1;
        toks[i] = tok;
        ctxs[i] = ctx;
        counts[ctx][tok]++;
        p2 = p1;
        p1 = tok;

        if (nbits > 0) {
            bit_acc |= ((uint64_t)ebits) << bit_cnt;
            bit_cnt += (int)nbits;
            while (bit_cnt >= 8) {
                ebuf[ebytes++] = (uint8_t)(bit_acc & 0xFFU);
                bit_acc >>= 8;
                bit_cnt -= 8;
            }
        }
    }
    if (bit_cnt > 0) {
        ebuf[ebytes++] = (uint8_t)(bit_acc & 0xFFU);
    }

    uint16_t freq[OEG_G554_CTX][OEG_G554_SYMS];
    uint16_t cdf[OEG_G554_CTX][OEG_G554_SYMS];
    uint8_t active_ctx_mask = 0;
    for (int c = 0; c < OEG_G554_CTX; ++c) {
        uint64_t csum = 0;
        for (int s = 0; s < OEG_G554_SYMS; ++s) csum += counts[c][s];
        if (csum > 0) {
            active_ctx_mask |= (uint8_t)(1U << c);
            oeg_g554_normalize_counts(counts[c], freq[c]);
            uint16_t acc = 0;
            for (int s = 0; s < OEG_G554_SYMS; ++s) {
                cdf[c][s] = acc;
                acc = (uint16_t)(acc + freq[c][s]);
            }
        }
    }

    size_t pos = 16;
    if ((int32_t)(pos + 1 + OEG_G554_CTX * (4 + OEG_G554_SYMS * 2)) >= out_cap) {
        free(toks); free(ctxs); free(ebuf);
        return -4;
    }
    out_buf[pos++] = active_ctx_mask;
    for (int c = 0; c < OEG_G554_CTX; ++c) {
        if (!(active_ctx_mask & (1U << c))) continue;
        uint32_t smask = 0;
        int last_s = -1;
        for (int s = 0; s < OEG_G554_SYMS; ++s) {
            if (freq[c][s] > 0) {
                smask |= (1U << s);
                last_s = s;
            }
        }
        memcpy(out_buf + pos, &smask, 4);
        pos += 4;
        for (int s = 0; s < last_s; ++s) {
            if (freq[c][s] > 0) {
                uint16_t fv = freq[c][s];
                if (fv < 128U) {
                    out_buf[pos++] = (uint8_t)fv;
                } else {
                    out_buf[pos++] = (uint8_t)(0x80U | (fv & 0x7FU));
                    out_buf[pos++] = (uint8_t)(fv >> 7);
                }
            }
        }
    }

    size_t rcap = (size_t)count * 2 + 64;
    uint8_t* rbuf = (uint8_t*)malloc(rcap);
    if (!rbuf) {
        free(toks); free(ctxs); free(ebuf);
        return -5;
    }
    uint8_t* rptr = rbuf + rcap;
    uint32_t st[4] = { OEG_G554_RANS_L, OEG_G554_RANS_L, OEG_G554_RANS_L, OEG_G554_RANS_L };

    for (int32_t i = count - 1; i >= 0; --i) {
        int lane = i & 3;
        uint8_t c = ctxs[i];
        uint8_t s = toks[i];
        uint32_t f = (uint32_t)freq[c][s];
        uint32_t clo = (uint32_t)cdf[c][s];
        uint32_t x = st[lane];
        uint32_t xmax = ((OEG_G554_RANS_L >> OEG_G554_SCALE_BITS) << 8) * f;
        while (x >= xmax) {
            *(--rptr) = (uint8_t)(x & 0xFFU);
            x >>= 8;
        }
        st[lane] = ((x / f) << OEG_G554_SCALE_BITS) + (x % f) + clo;
    }
    rptr -= 16;
    memcpy(rptr, st, 16);
    size_t rlen = (size_t)(rbuf + rcap - rptr);

    if (pos + rlen + ebytes > (size_t)out_cap) {
        free(toks); free(ctxs); free(ebuf); free(rbuf);
        return -6;
    }
    memcpy(out_buf + pos, rptr, rlen);
    pos += rlen;
    memcpy(out_buf + pos, ebuf, ebytes);
    pos += ebytes;

    uint32_t hdr[4] = { OEG_G554_MAGIC, (uint32_t)count, (uint32_t)rlen, (uint32_t)ebytes };
    memcpy(out_buf, hdr, 16);

    free(toks); free(ctxs); free(ebuf); free(rbuf);
    return (int32_t)pos;
}

OEGPROC_API int32_t oegproc_geom554_rans_decode_i32(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_count,
    int32_t* out_arr
) {
    if (!in_buf || in_len < 16 || !out_arr) return -1;
    uint32_t hdr[4];
    memcpy(hdr, in_buf, 16);
    if (hdr[0] != OEG_G554_MAGIC) return -2;
    int32_t count = (int32_t)hdr[1];
    if (count < 0 || count > 67108864) return -3;
    if (expected_count >= 0 && count != expected_count) return -3;
    if (count == 0) return 16;

    uint32_t rlen = hdr[2];
    uint32_t elen = hdr[3];
    size_t pos = 16;
    if (pos >= (size_t)in_len) return -4;

    uint8_t active_ctx_mask = in_buf[pos++];
    if (active_ctx_mask == 0) return -6;
    uint16_t freq[OEG_G554_CTX][OEG_G554_SYMS];
    uint16_t cdf[OEG_G554_CTX][OEG_G554_SYMS];
    uint8_t sym_lut[OEG_G554_CTX][OEG_G554_TOT];
    memset(freq, 0, sizeof(freq));
    memset(cdf, 0, sizeof(cdf));
    memset(sym_lut, 0, sizeof(sym_lut));

    for (int c = 0; c < OEG_G554_CTX; ++c) {
        if (!(active_ctx_mask & (1U << c))) continue;
        if (pos + 4 > (size_t)in_len) return -5;
        uint32_t smask;
        memcpy(&smask, in_buf + pos, 4);
        pos += 4;
        int last_s = -1;
        for (int s = 0; s < OEG_G554_SYMS; ++s) {
            if (smask & (1U << s)) last_s = s;
        }
        if (last_s < 0) return -6;
        uint32_t sum_f = 0;
        for (int s = 0; s < last_s; ++s) {
            if (smask & (1U << s)) {
                if (pos >= (size_t)in_len) return -7;
                uint8_t b0 = in_buf[pos++];
                uint16_t fv = (uint16_t)(b0 & 0x7FU);
                if (b0 & 0x80U) {
                    if (pos >= (size_t)in_len) return -7;
                    fv = (uint16_t)(fv | ((uint16_t)in_buf[pos++] << 7));
                }
                freq[c][s] = fv;
                sum_f += fv;
            }
        }
        if (sum_f >= OEG_G554_TOT) return -8;
        freq[c][last_s] = (uint16_t)(OEG_G554_TOT - sum_f);

        uint16_t acc = 0;
        for (int s = 0; s < OEG_G554_SYMS; ++s) {
            uint16_t f = freq[c][s];
            cdf[c][s] = acc;
            if (f > 0) {
                memset(&sym_lut[c][acc], s, f);
                acc = (uint16_t)(acc + f);
            }
        }
    }

    if (pos + rlen + elen > (size_t)in_len || rlen < 16) return -9;
    const uint8_t* rptr = in_buf + pos;
    const uint8_t* rend = rptr + rlen;
    const uint8_t* eptr = rend;
    const uint8_t* eend = eptr + elen;

    uint32_t st[4];
    memcpy(st, rptr, 16);
    rptr += 16;

    uint64_t bit_acc = 0;
    int bit_cnt = 0;
    uint8_t p1 = 0, p2 = 0;

    for (int32_t i = 0; i < count; ++i) {
        int lane = i & 3;
        uint8_t c = (uint8_t)(((int)p1 * 2 + (int)p2 + 1) / 3);
        if (c >= OEG_G554_CTX) c = OEG_G554_CTX - 1;
        if (!(active_ctx_mask & (1U << c))) return -11;

        uint32_t x = st[lane];
        uint32_t slot = x & (OEG_G554_TOT - 1U);
        uint8_t tok = sym_lut[c][slot];
        uint32_t f = (uint32_t)freq[c][tok];
        if (f == 0U) return -11;
        uint32_t clo = (uint32_t)cdf[c][tok];
        x = f * (x >> OEG_G554_SCALE_BITS) + slot - clo;
        while (x < OEG_G554_RANS_L && rptr < rend) {
            x = (x << 8) | (uint32_t)(*rptr++);
        }
        st[lane] = x;
        p2 = p1;
        p1 = tok;

        if (tok == 0) {
            out_arr[i] = 0;
        } else if (tok <= 3) {
            while (bit_cnt < 1 && eptr < eend) {
                bit_acc |= ((uint64_t)(*eptr++)) << bit_cnt;
                bit_cnt += 8;
            }
            if (bit_cnt < 1) return -10;
            uint32_t sgn = (uint32_t)(bit_acc & 1ULL);
            bit_acc >>= 1;
            bit_cnt -= 1;
            out_arr[i] = sgn ? -(int32_t)tok : (int32_t)tok;
        } else {
            int k = (int)tok - 2;
            int nb = k + 1;
            while (bit_cnt < nb && eptr < eend) {
                bit_acc |= ((uint64_t)(*eptr++)) << bit_cnt;
                bit_cnt += 8;
            }
            if (bit_cnt < nb) return -10;
            uint32_t eb = (uint32_t)(bit_acc & ((1ULL << nb) - 1ULL));
            bit_acc >>= nb;
            bit_cnt -= nb;
            uint32_t sgn = eb & 1U;
            uint32_t ab = (1U << k) + (eb >> 1);
            out_arr[i] = sgn ? -(int32_t)ab : (int32_t)ab;
        }
    }
    return (int32_t)(pos + rlen + elen);
}

typedef struct {
    int32_t a;
    int32_t b;
    int32_t c;
} OegCausalFan;

static void oeg_build_multipara_fans(
    int32_t V,
    int32_t T,
    const int32_t* tris,
    OegCausalFan* fans,
    uint8_t* fan_cnts,
    int32_t* fallback_pa
) {
    memset(fan_cnts, 0, (size_t)V);
    for (int32_t v = 0; v < V; ++v) fallback_pa[v] = (v > 0) ? (v - 1) : 0;
    if (V <= 1 || T <= 0) return;

    uint32_t cap = 16;
    while (cap < (uint32_t)(T * 6 + 16)) cap <<= 1;
    uint32_t mask = cap - 1;
    uint64_t* keys = (uint64_t*)malloc(sizeof(uint64_t) * cap);
    int32_t* vals = (int32_t*)malloc(sizeof(int32_t) * cap);
    for (uint32_t i = 0; i < cap; ++i) keys[i] = ~0ULL;

    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
        int32_t eu[3] = { i0, i1, i2 };
        int32_t ew[3] = { i1, i2, i0 };
        int32_t eo[3] = { i2, i0, i1 };
        for (int e = 0; e < 3; ++e) {
            if (eu[e] == ew[e] || eu[e] < 0 || ew[e] < 0) continue;
            uint64_t k = ((uint64_t)(uint32_t)eu[e] << 32) | (uint32_t)ew[e];
            uint32_t slot = (uint32_t)((k * 11400714819323198485ULL) >> 32) & mask;
            while (keys[slot] != ~0ULL && keys[slot] != k) slot = (slot + 1) & mask;
            if (keys[slot] == ~0ULL) {
                keys[slot] = k;
                vals[slot] = eo[e];
            } else if (eo[e] < vals[slot]) {
                vals[slot] = eo[e];
            }
        }
    }

    uint8_t* has_edge_pa = (uint8_t*)calloc((size_t)V, 1);
    for (int32_t t = 0; t < T; ++t) {
        int32_t vs[3] = { tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2] };
        for (int c = 0; c < 3; ++c) {
            int32_t v = vs[c];
            if (v <= 0 || v >= V) continue;
            int32_t a = vs[(c + 1) % 3];
            int32_t b = vs[(c + 2) % 3];
            if (a >= 0 && a < v && (!has_edge_pa[v] || a > fallback_pa[v])) {
                fallback_pa[v] = a;
                has_edge_pa[v] = 1;
            }
            if (b >= 0 && b < v && (!has_edge_pa[v] || b > fallback_pa[v])) {
                fallback_pa[v] = b;
                has_edge_pa[v] = 1;
            }
            if (a >= 0 && b >= 0 && a < v && b < v && a != b && fan_cnts[v] < 4) {
                uint64_t k_rev = ((uint64_t)(uint32_t)b << 32) | (uint32_t)a;
                uint32_t slot = (uint32_t)((k_rev * 11400714819323198485ULL) >> 32) & mask;
                int32_t opp = -1;
                while (keys[slot] != ~0ULL) {
                    if (keys[slot] == k_rev) {
                        if (vals[slot] >= 0 && vals[slot] < v && vals[slot] != a && vals[slot] != b) {
                            opp = vals[slot];
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
                OegCausalFan* dst = &fans[v * 4 + fan_cnts[v]];
                dst->a = a;
                dst->b = b;
                dst->c = opp;
                fan_cnts[v]++;
            }
        }
    }
    free(has_edge_pa);
    free(keys);
    free(vals);
}

static inline void oeg_eval_multipara_vertex(
    int32_t v,
    int32_t D,
    const int32_t* q_known,
    const OegCausalFan* fans_v,
    uint8_t n_fans,
    int32_t fb_pa,
    int32_t* out_pred
) {
    (void)v;
    if (n_fans == 0) {
        for (int d = 0; d < D; ++d) out_pred[d] = q_known[fb_pa * D + d];
        return;
    }
    int64_t acc[4] = { 0, 0, 0, 0 };
    int64_t wsum = 0;
    for (uint8_t k = 0; k < n_fans; ++k) {
        int32_t a = fans_v[k].a;
        int32_t b = fans_v[k].b;
        int32_t c = fans_v[k].c;
        if (c >= 0) {
            int64_t dab2 = 0, dac2 = 0;
            for (int d = 0; d < D; ++d) {
                int64_t qa = q_known[a * D + d];
                int64_t qb = q_known[b * D + d];
                int64_t qc = q_known[c * D + d];
                int64_t eab = qa - qb;
                int64_t eac = qa - qc;
                int64_t ebc = qb - qc;
                dab2 += eab * eab;
                dac2 += eac * eac + ebc * ebc;
            }
            if (dac2 <= 14LL * (dab2 + 4LL)) {
                for (int d = 0; d < D; ++d) {
                    acc[d] += 2LL * ((int64_t)q_known[a * D + d] + q_known[b * D + d] - q_known[c * D + d]);
                }
                wsum += 2LL;
                continue;
            }
        }
        for (int d = 0; d < D; ++d) {
            int64_t s_ab = (int64_t)q_known[a * D + d] + q_known[b * D + d];
            acc[d] += (s_ab < 0) ? ((s_ab - 1LL) / 2LL) : (s_ab / 2LL);
        }
        wsum += 1LL;
    }
    for (int d = 0; d < D; ++d) {
        int64_t num = acc[d];
        out_pred[d] = (int32_t)((num >= 0) ? ((num + (wsum >> 1)) / wsum) : -((-num + (wsum >> 1)) / wsum));
    }
}

OEGPROC_API void oegproc_encode_multipara_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* q,
    int32_t* out_dq
) {
    if (V <= 0 || D <= 0 || D > 4) return;
    for (int d = 0; d < D; ++d) out_dq[d] = q[d];
    if (V == 1) return;

    OegCausalFan* fans = (OegCausalFan*)malloc(sizeof(OegCausalFan) * (size_t)V * 4);
    uint8_t* fan_cnts = (uint8_t*)malloc((size_t)V);
    int32_t* fb_pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oeg_build_multipara_fans(V, T, tris, fans, fan_cnts, fb_pa);

    int32_t pred[4];
    for (int32_t v = 1; v < V; ++v) {
        oeg_eval_multipara_vertex(v, D, q, &fans[v * 4], fan_cnts[v], fb_pa[v], pred);
        for (int d = 0; d < D; ++d) {
            out_dq[v * D + d] = q[v * D + d] - pred[d];
        }
    }
    free(fans); free(fan_cnts); free(fb_pa);
}

OEGPROC_API void oegproc_decode_multipara_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* dq,
    int32_t* out_q
) {
    if (V <= 0 || D <= 0 || D > 4) return;
    for (int d = 0; d < D; ++d) out_q[d] = dq[d];
    if (V == 1) return;

    OegCausalFan* fans = (OegCausalFan*)malloc(sizeof(OegCausalFan) * (size_t)V * 4);
    uint8_t* fan_cnts = (uint8_t*)malloc((size_t)V);
    int32_t* fb_pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oeg_build_multipara_fans(V, T, tris, fans, fan_cnts, fb_pa);

    int32_t pred[4];
    for (int32_t v = 1; v < V; ++v) {
        oeg_eval_multipara_vertex(v, D, out_q, &fans[v * 4], fan_cnts[v], fb_pa[v], pred);
        for (int d = 0; d < D; ++d) {
            out_q[v * D + d] = dq[v * D + d] + pred[d];
        }
    }
    free(fans); free(fan_cnts); free(fb_pa);
}

OEGPROC_API int32_t oegproc_encode_multipara_masked_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* same_ref,
    const int32_t* q,
    int32_t* out_dq
) {
    if (V <= 0 || D <= 0 || D > 4) return 0;
    for (int d = 0; d < D; ++d) out_dq[d] = q[d];
    int32_t emit = 1;
    if (V == 1) return emit;

    OegCausalFan* fans = (OegCausalFan*)malloc(sizeof(OegCausalFan) * (size_t)V * 4);
    uint8_t* fan_cnts = (uint8_t*)malloc((size_t)V);
    int32_t* fb_pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oeg_build_multipara_fans(V, T, tris, fans, fan_cnts, fb_pa);

    int32_t pred[4];
    for (int32_t v = 1; v < V; ++v) {
        if (same_ref && same_ref[v] >= 0 && same_ref[v] < v) continue;
        oeg_eval_multipara_vertex(v, D, q, &fans[v * 4], fan_cnts[v], fb_pa[v], pred);
        for (int d = 0; d < D; ++d) {
            out_dq[emit * D + d] = q[v * D + d] - pred[d];
        }
        emit++;
    }
    free(fans); free(fan_cnts); free(fb_pa);
    return emit;
}

OEGPROC_API int32_t oegproc_decode_multipara_masked_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* same_ref,
    const int32_t* dq,
    int32_t* out_q
) {
    if (V <= 0 || D <= 0 || D > 4) return 0;
    for (int d = 0; d < D; ++d) out_q[d] = dq[d];
    int32_t p = 1;
    if (V == 1) return p;

    OegCausalFan* fans = (OegCausalFan*)malloc(sizeof(OegCausalFan) * (size_t)V * 4);
    uint8_t* fan_cnts = (uint8_t*)malloc((size_t)V);
    int32_t* fb_pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oeg_build_multipara_fans(V, T, tris, fans, fan_cnts, fb_pa);

    int32_t pred[4];
    for (int32_t v = 1; v < V; ++v) {
        if (same_ref && same_ref[v] >= 0 && same_ref[v] < v) {
            int32_t rf = same_ref[v];
            for (int d = 0; d < D; ++d) out_q[v * D + d] = out_q[rf * D + d];
            continue;
        }
        oeg_eval_multipara_vertex(v, D, out_q, &fans[v * 4], fan_cnts[v], fb_pa[v], pred);
        for (int d = 0; d < D; ++d) {
            out_q[v * D + d] = dq[p * D + d] + pred[d];
        }
        p++;
    }
    free(fans); free(fan_cnts); free(fb_pa);
    return p;
}

OEGPROC_API int32_t oegproc_encode_para_masked_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* same_ref,
    const int32_t* q,
    int32_t* out_dq
) {
    if (V <= 0 || D <= 0) return 0;
    for (int d = 0; d < D; ++d) out_dq[d] = q[d];
    int32_t emit = 1;
    if (V == 1) return emit;

    uint8_t* mode = (uint8_t*)malloc((size_t)V);
    int32_t* pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    int32_t* pb = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    int32_t* pc = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oegproc_build_para_schedule(V, T, tris, mode, pa, pb, pc);

    for (int32_t v = 1; v < V; ++v) {
        if (same_ref && same_ref[v] >= 0 && same_ref[v] < v) continue;
        uint8_t m = mode[v];
        int32_t a = pa[v], b = pb[v], c = pc[v];
        for (int d = 0; d < D; ++d) {
            int32_t pr;
            if (m == 3) pr = q[a * D + d] + q[b * D + d] - q[c * D + d];
            else if (m == 2) pr = (q[a * D + d] + q[b * D + d]) >> 1;
            else pr = q[a * D + d];
            out_dq[emit * D + d] = q[v * D + d] - pr;
        }
        emit++;
    }
    free(mode); free(pa); free(pb); free(pc);
    return emit;
}

OEGPROC_API int32_t oegproc_decode_para_masked_nd(
    int32_t V,
    int32_t T,
    int32_t D,
    const int32_t* tris,
    const int32_t* same_ref,
    const int32_t* dq,
    int32_t* out_q
) {
    if (V <= 0 || D <= 0) return 0;
    for (int d = 0; d < D; ++d) out_q[d] = dq[d];
    int32_t p = 1;
    if (V == 1) return p;

    uint8_t* mode = (uint8_t*)malloc((size_t)V);
    int32_t* pa = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    int32_t* pb = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    int32_t* pc = (int32_t*)malloc(sizeof(int32_t) * (size_t)V);
    oegproc_build_para_schedule(V, T, tris, mode, pa, pb, pc);

    for (int32_t v = 1; v < V; ++v) {
        if (same_ref && same_ref[v] >= 0 && same_ref[v] < v) {
            int32_t rf = same_ref[v];
            for (int d = 0; d < D; ++d) out_q[v * D + d] = out_q[rf * D + d];
            continue;
        }
        uint8_t m = mode[v];
        int32_t a = pa[v], b = pb[v], c = pc[v];
        for (int d = 0; d < D; ++d) {
            int32_t pr;
            if (m == 3) pr = out_q[a * D + d] + out_q[b * D + d] - out_q[c * D + d];
            else if (m == 2) pr = (out_q[a * D + d] + out_q[b * D + d]) >> 1;
            else pr = out_q[a * D + d];
            out_q[v * D + d] = dq[p * D + d] + pr;
        }
        p++;
    }
    free(mode); free(pa); free(pb); free(pc);
    return p;
}
