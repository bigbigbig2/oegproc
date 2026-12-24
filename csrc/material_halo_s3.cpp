#include "material_operator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kTurnsPerUnit = 0x1p-16f;

// Exact 16-angle unit vectors and sub-Nyquist base wavevectors (radius 512 in 1/65536 turns/px = 1/128 turn/px).
constexpr std::array<float, 16> kDirCos16 = {{
    1.0f, 0.92387953f, 0.70710678f, 0.38268343f,
    0.0f, -0.38268343f, -0.70710678f, -0.92387953f,
    -1.0f, -0.92387953f, -0.70710678f, -0.38268343f,
    0.0f, 0.38268343f, 0.70710678f, 0.92387953f
}};
constexpr std::array<float, 16> kDirSin16 = {{
    0.0f, 0.38268343f, 0.70710678f, 0.92387953f,
    1.0f, 0.92387953f, 0.70710678f, 0.38268343f,
    0.0f, -0.38268343f, -0.70710678f, -0.92387953f,
    -1.0f, -0.92387953f, -0.70710678f, -0.38268343f
}};
constexpr std::array<int32_t, 16> kBaseKx16 = {{
    512, 473, 362, 196, 0, -196, -362, -473,
    -512, -473, -362, -196, 0, 196, 362, 473
}};
constexpr std::array<int32_t, 16> kBaseKy16 = {{
    0, 196, 362, 473, 512, 473, 362, 196,
    0, -196, -362, -473, -512, -473, -362, -196
}};

uint32_t read_u16_le(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8u);
}

uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8u) |
           (uint32_t{p[2]} << 16u) | (uint32_t{p[3]} << 24u);
}

int32_t to_signed16(uint32_t u) {
    return static_cast<int32_t>(u ^ 32768u) - 32768;
}

int32_t nibble_signed4(uint32_t nib) {
    return static_cast<int32_t>((nib & 0xFu) ^ 8u) - 8;
}

uint32_t mix_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hermite01(float t) {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return (c * c) * (3.0f - 2.0f * c);
}

// FastNoiseLite v1.1.1 integer-lattice Value perturbation (matching material_band.cpp).
float lattice_val(uint32_t seed, int32_t x, int32_t y) {
    uint32_t hash = (seed ^ (uint32_t(x) * 501125321u) ^ (uint32_t(y) * 1136930381u)) * 0x27d4eb2du;
    hash *= hash;
    hash ^= hash << 19u;
    return static_cast<float>(static_cast<int32_t>(hash)) * 0x1p-31f;
}

float phase_perturbation(uint32_t seed, int32_t x, int32_t y, uint32_t log_cell) {
    const uint32_t cell = 1u << log_cell;
    const int32_t rx = static_cast<int32_t>(uint32_t(x) & (cell - 1u));
    const int32_t ry = static_cast<int32_t>(uint32_t(y) & (cell - 1u));
    const int32_t ix = (x - rx) / static_cast<int32_t>(cell);
    const int32_t iy = (y - ry) / static_cast<int32_t>(cell);
    const float sx = hermite01(static_cast<float>(rx) / static_cast<float>(cell));
    const float sy = hermite01(static_cast<float>(ry) / static_cast<float>(cell));
    const float row0 = lattice_val(seed, ix, iy) + (lattice_val(seed, ix + 1, iy) - lattice_val(seed, ix, iy)) * sx;
    const float row1 = lattice_val(seed, ix, iy + 1) + (lattice_val(seed, ix + 1, iy + 1) - lattice_val(seed, ix, iy + 1)) * sx;
    return row0 + (row1 - row0) * sy;
}

bool valid_orthogonal_frame(const float q[4]) {
    if (q == nullptr) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(q[i])) {
            return false;
        }
    }
    // Q^T Q == I_2 within 1e-3f (supports both SO(2) rotations and O(2) mirror UV reflections).
    const float g00 = q[0] * q[0] + q[2] * q[2];
    const float g01 = q[0] * q[1] + q[2] * q[3];
    const float g11 = q[1] * q[1] + q[3] * q[3];
    return std::abs(g00 - 1.0f) <= 1.0e-3f &&
           std::abs(g11 - 1.0f) <= 1.0e-3f &&
           std::abs(g01) <= 1.0e-3f;
}

float eval_lobe_weight(
    uint8_t cx_q8,
    uint8_t cy_q8,
    uint8_t region_spec,
    uint8_t weight_q8,
    float local_x,
    float local_y,
    float s0_sdf
) {
    const float base_w = static_cast<float>(weight_q8) * (1.0f / 255.0f);
    const uint32_t mode = region_spec & 0x3u;
    if (mode == 0u) {
        const uint32_t atten = (region_spec >> 2u) & 0x3Fu;
        return base_w / (1.0f + 0.125f * static_cast<float>(atten));
    }
    if (mode == 1u) {
        // S0 SDF bevel-band window centered at d0 in [-4, +4] px.
        const float d0 = -4.0f + static_cast<float>((region_spec >> 2u) & 0x1Fu) * (8.0f / 31.0f);
        const float half_w = ((region_spec & 0x80u) != 0u) ? 2.0f : 1.0f;
        const float t = std::abs(s0_sdf - d0) / half_w;
        if (t >= 1.0f) {
            return 0.0f;
        }
        return base_w * (0.5f + 0.5f * std::cos(kPi * t));
    }
    if (mode == 2u) {
        // S0 interior (bit 7 == 0) vs exterior (bit 7 == 1) smooth transition.
        const float width = 1.0f + 0.25f * static_cast<float>((region_spec >> 2u) & 0x1Fu);
        const float signed_d = ((region_spec & 0x80u) != 0u) ? -s0_sdf : s0_sdf;
        return base_w * hermite01(0.5f + 0.5f * (signed_d / width));
    }
    // mode == 3: radial spatial Hann lobe around (cx, cy).
    const float cx = -16.0f + static_cast<float>(cx_q8) * (288.0f / 255.0f);
    const float cy = -16.0f + static_cast<float>(cy_q8) * (288.0f / 255.0f);
    const float rad = 4.0f + 2.0f * static_cast<float>((region_spec >> 2u) & 0x3Fu);
    const float dx = local_x - cx;
    const float dy = local_y - cy;
    const float q = (dx * dx + dy * dy) / (rad * rad);
    if (q >= 1.0f) {
        return 0.0f;
    }
    return base_w * (0.5f + 0.5f * std::cos(kPi * q));
}

void project_psd_2x2(float s_xx, float s_xy, float s_yy, float& out_xx, float& out_xy, float& out_yy) {
    const float tr = 0.5f * (s_xx + s_yy);
    const float diff = 0.5f * (s_xx - s_yy);
    const float radius = std::sqrt(diff * diff + s_xy * s_xy);
    const float l_max = std::max(tr + radius, 0.0f);
    const float l_min = std::max(tr - radius, 0.0f);
    if (radius <= 1.0e-12f) {
        out_xx = std::max(tr, 0.0f);
        out_yy = std::max(tr, 0.0f);
        out_xy = 0.0f;
        return;
    }
    const float avg_new = 0.5f * (l_max + l_min);
    const float scale = (0.5f * (l_max - l_min)) / radius;
    out_xx = avg_new + scale * diff;
    out_yy = avg_new - scale * diff;
    out_xy = scale * s_xy;
}

bool valid_corner8(const uint8_t* c8, uint32_t expected_key) {
    if (read_u32_le(c8) != expected_key) {
        return false;
    }
    if (static_cast<int8_t>(c8[6]) == -128) {
        return false;
    }
    if (nibble_signed4(c8[7] & 0xFu) == -8 || nibble_signed4(c8[7] >> 4u) == -8) {
        return false;
    }
    return true;
}

bool valid_edge32(const uint8_t* e32, uint32_t expected_edge_key, uint32_t expected_c0_key, uint32_t expected_c1_key) {
    if (read_u32_le(e32) != expected_edge_key) {
        return false;
    }
    const int32_t kx = to_signed16(read_u16_le(e32 + 4));
    const int32_t ky = to_signed16(read_u16_le(e32 + 6));
    if (std::abs(kx) > 16384 || std::abs(ky) > 16384) {
        return false;
    }
    if (e32[10] < 4u || e32[10] > 8u) {
        return false;
    }
    if (static_cast<int8_t>(e32[12]) == -128 || static_cast<int8_t>(e32[13]) == -128) {
        return false;
    }
    if (nibble_signed4(e32[14] & 0xFu) == -8 || nibble_signed4(e32[14] >> 4u) == -8 ||
        nibble_signed4(e32[15] & 0xFu) == -8 || nibble_signed4(e32[15] >> 4u) == -8) {
        return false;
    }
    return valid_corner8(e32 + 16, expected_c0_key) && valid_corner8(e32 + 24, expected_c1_key);
}

void eval_edge_interior16(const uint8_t* e16, int32_t gx, int32_t gy, float out_ch[9]) {
    const uint32_t seed = read_u32_le(e16);
    const uint32_t kx_u16 = read_u16_le(e16 + 4);
    const uint32_t ky_u16 = read_u16_le(e16 + 6);
    const uint32_t ph_u16 = read_u16_le(e16 + 8);
    const uint32_t log_cell = e16[10];
    const uint32_t warp = uint32_t{e16[11]} * 64u;

    const uint32_t mod_phase = (uint32_t(gx) * kx_u16 + uint32_t(gy) * ky_u16 + ph_u16) & 65535u;
    const float pert = warp == 0u ? 0.0f : phase_perturbation(seed, gx, gy, log_cell);
    const float ang = kTwoPi * ((static_cast<float>(mod_phase) + static_cast<float>(warp) * pert) * kTurnsPerUnit);
    const float carrier = std::cos(ang);
    const float quad = -std::sin(ang);

    const float kxf = static_cast<float>(to_signed16(kx_u16));
    const float kyf = static_cast<float>(to_signed16(ky_u16));
    const float klen = std::sqrt(kxf * kxf + kyf * kyf);
    const float ux = klen > 0.0f ? (kxf / klen) : 1.0f;
    const float uy = klen > 0.0f ? (kyf / klen) : 0.0f;

    const float luma = static_cast<float>(static_cast<int8_t>(e16[12])) * (1.0f / 127.0f);
    const float nrm = static_cast<float>(static_cast<int8_t>(e16[13])) * (1.0f / 127.0f);
    const float ao = static_cast<float>(nibble_signed4(e16[14] & 0xFu)) * (1.0f / 7.0f);
    const float rough = static_cast<float>(nibble_signed4(e16[14] >> 4u)) * (1.0f / 7.0f);
    const float metal = static_cast<float>(nibble_signed4(e16[15] & 0xFu)) * (1.0f / 7.0f);
    const float aux = static_cast<float>(nibble_signed4(e16[15] >> 4u)) * (1.0f / 7.0f);

    out_ch[0] = luma * carrier;
    out_ch[1] = luma * carrier;
    out_ch[2] = luma * carrier;
    out_ch[3] = (nrm * ux) * quad;
    out_ch[4] = (nrm * uy) * quad;
    out_ch[5] = ao * carrier;
    out_ch[6] = rough * carrier;
    out_ch[7] = metal * carrier;
    out_ch[8] = aux * carrier;
}

void eval_corner8(const uint8_t* c8, int32_t gx, int32_t gy, float out_ch[9]) {
    const uint32_t seed = read_u32_le(c8);
    const uint32_t dir_idx = c8[4] & 0xFu;
    const int32_t freq_step = static_cast<int32_t>((c8[4] >> 4u) & 0xFu) + 1;
    const uint32_t kx_u16 = static_cast<uint32_t>(kBaseKx16[dir_idx] * freq_step) & 65535u;
    const uint32_t ky_u16 = static_cast<uint32_t>(kBaseKy16[dir_idx] * freq_step) & 65535u;
    const uint32_t ph_u16 = (uint32_t{c8[5]} & 0xFu) * 4096u;
    const uint32_t warp = ((uint32_t{c8[5]} >> 4u) & 0xFu) * 512u;

    const uint32_t mod_phase = (uint32_t(gx) * kx_u16 + uint32_t(gy) * ky_u16 + ph_u16) & 65535u;
    const float pert = warp == 0u ? 0.0f : phase_perturbation(seed, gx, gy, 4u);
    const float ang = kTwoPi * ((static_cast<float>(mod_phase) + static_cast<float>(warp) * pert) * kTurnsPerUnit);
    const float carrier = std::cos(ang);
    const float quad = -std::sin(ang);

    const float luma = static_cast<float>(static_cast<int8_t>(c8[6])) * (1.0f / 127.0f);
    const float pbr = static_cast<float>(nibble_signed4(c8[7] & 0xFu)) * (1.0f / 7.0f);
    const float metal = static_cast<float>(nibble_signed4(c8[7] >> 4u)) * (1.0f / 7.0f);

    out_ch[0] = luma * carrier;
    out_ch[1] = luma * carrier;
    out_ch[2] = luma * carrier;
    out_ch[3] = (pbr * kDirCos16[dir_idx]) * quad;
    out_ch[4] = (pbr * kDirSin16[dir_idx]) * quad;
    out_ch[5] = (0.5f * pbr) * carrier;
    out_ch[6] = (-0.5f * pbr) * carrier;
    out_ch[7] = metal * carrier;
    out_ch[8] = 0.0f;
}

float halo_weight_from_offset(int32_t offset_from_boundary) {
    // Half-open shared Halo strip [-16, +16) has center -0.5f and half-width 15.5f <= 16.0f.
    // All 32 integers in [-16, +15] receive exact weight 1.0f; transition collar [16.0, 32.0] sits strictly outside.
    const float rad = std::abs(static_cast<float>(offset_from_boundary) + 0.5f);
    if (rad <= 16.0f) {
        return 1.0f;
    }
    if (rad >= 32.0f) {
        return 0.0f;
    }
    return hermite01((32.0f - rad) * (1.0f / 16.0f));
}

}  // namespace

extern "C" int32_t oegproc_eval_slope_moments16(
    const uint8_t* records,
    int32_t records_bytes,
    int32_t count,
    float local_x,
    float local_y,
    float s0_sdf,
    float base_roughness,
    const float frame_2x2[4],
    float out_moments[5]
) {
    if (out_moments == nullptr || count < 0 || count > OEGPROC_SLOPE_MOMENT16_MAX_RECORDS ||
        records_bytes != count * OEGPROC_SLOPE_MOMENT16_BYTES || (count != 0 && records == nullptr) ||
        !std::isfinite(local_x) || !std::isfinite(local_y) ||
        local_x < -16.0f || local_x > 272.0f || local_y < -16.0f || local_y > 272.0f ||
        !std::isfinite(s0_sdf) || !std::isfinite(base_roughness) ||
        base_roughness < 0.0f || base_roughness > 1.0f ||
        !valid_orthogonal_frame(frame_2x2)) {
        return -1;
    }

    float w_sum = 0.0f;
    float mu_x = 0.0f;
    float mu_y = 0.0f;
    float m_xx = 0.0f;
    float m_xy = 0.0f;
    float m_yy = 0.0f;
    float k_rough = 0.0f;

    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* rec = records + i * OEGPROC_SLOPE_MOMENT16_BYTES;
        const int32_t ex_i = to_signed16(read_u16_le(rec + 0));
        const int32_t ey_i = to_signed16(read_u16_le(rec + 2));
        const uint32_t exx_u = read_u16_le(rec + 4);
        const int32_t exy_i = to_signed16(read_u16_le(rec + 6));
        const uint32_t eyy_u = read_u16_le(rec + 8);
        if (ex_i == -32768 || ey_i == -32768 || exy_i == -32768 || rec[14] == 0u || rec[15] != 0u) {
            return -2;
        }

        const float ex = static_cast<float>(ex_i) * (1.0f / 4096.0f);
        const float ey = static_cast<float>(ey_i) * (1.0f / 4096.0f);
        const float exx = static_cast<float>(exx_u) * (1.0f / 1024.0f);
        const float exy = static_cast<float>(exy_i) * (1.0f / 1024.0f);
        const float eyy = static_cast<float>(eyy_u) * (1.0f / 1024.0f);

        // Reject unphysical raw second-moment matrices beyond fixed-point quantization tolerance.
        if (exx + 0.02f < ex * ex || eyy + 0.02f < ey * ey ||
            exy * exy > (exx + 0.02f) * (eyy + 0.02f)) {
            return -2;
        }

        const float w = eval_lobe_weight(rec[10], rec[11], rec[12], rec[14], local_x, local_y, s0_sdf);
        if (w > 0.0f) {
            w_sum += w;
            mu_x += w * ex;
            mu_y += w * ey;
            m_xx += w * exx;
            m_xy += w * exy;
            m_yy += w * eyy;
            k_rough += w * (static_cast<float>(rec[13]) * (1.0f / 255.0f));
        }
    }

    if (w_sum > 1.0e-7f) {
        const float inv_w = 1.0f / w_sum;
        mu_x *= inv_w;
        mu_y *= inv_w;
        m_xx *= inv_w;
        m_xy *= inv_w;
        m_yy *= inv_w;
        k_rough *= inv_w;
    } else {
        k_rough = 1.0f;
    }

    // Transform raw first and second moments to target common tangent frame Q in O(2) BEFORE M - mu * mu^T.
    const float q00 = frame_2x2[0];
    const float q01 = frame_2x2[1];
    const float q10 = frame_2x2[2];
    const float q11 = frame_2x2[3];

    const float t_mu_x = q00 * mu_x + q01 * mu_y;
    const float t_mu_y = q10 * mu_x + q11 * mu_y;

    const float mq00 = m_xx * q00 + m_xy * q01;
    const float mq01 = m_xx * q10 + m_xy * q11;
    const float mq10 = m_xy * q00 + m_yy * q01;
    const float mq11 = m_xy * q10 + m_yy * q11;

    const float t_m_xx = q00 * mq00 + q01 * mq10;
    const float t_m_xy = q00 * mq01 + q01 * mq11;
    const float t_m_yy = q10 * mq01 + q11 * mq11;

    const float raw_cov_xx = t_m_xx - t_mu_x * t_mu_x;
    const float raw_cov_xy = t_m_xy - t_mu_x * t_mu_y;
    const float raw_cov_yy = t_m_yy - t_mu_y * t_mu_y;

    float psd_xx = 0.0f;
    float psd_xy = 0.0f;
    float psd_yy = 0.0f;
    project_psd_2x2(raw_cov_xx, raw_cov_xy, raw_cov_yy, psd_xx, psd_xy, psd_yy);

    const float r2 = base_roughness * base_roughness;
    const float rough_var = k_rough * (r2 * r2);

    out_moments[0] = t_mu_x;
    out_moments[1] = t_mu_y;
    out_moments[2] = psd_xx + rough_var;
    out_moments[3] = psd_xy;
    out_moments[4] = psd_yy + rough_var;
    return 0;
}

extern "C" uint32_t oegproc_canonical_edge_key(int32_t orient, int32_t edge_x, int32_t edge_y) {
    uint32_t h = 0x9E3779B9u ^ (uint32_t(orient) * 0x85EBCA6Bu);
    h = mix_u32(h ^ uint32_t(edge_x));
    h = mix_u32(h ^ uint32_t(edge_y));
    return h == 0u ? 1u : h;
}

extern "C" uint32_t oegproc_canonical_corner_key(int32_t corner_x, int32_t corner_y) {
    uint32_t h = 0xC2B2AE35u;
    h = mix_u32(h ^ uint32_t(corner_x));
    h = mix_u32(h ^ uint32_t(corner_y));
    return h == 0u ? 1u : h;
}

extern "C" int32_t oegproc_validate_canonical_edges_s3(
    const uint8_t* edges128,
    int32_t edges_bytes,
    int32_t origin_x,
    int32_t origin_y
) {
    if (edges128 == nullptr || edges_bytes != OEGPROC_CANONICAL_EDGES_S3_BYTES) {
        return -1;
    }
    const int64_t east_x64 = int64_t{origin_x} + 256;
    const int64_t south_y64 = int64_t{origin_y} + 256;
    if (east_x64 > std::numeric_limits<int32_t>::max() ||
        south_y64 > std::numeric_limits<int32_t>::max()) {
        return -1;
    }
    const auto east_x = static_cast<int32_t>(east_x64);
    const auto south_y = static_cast<int32_t>(south_y64);

    const uint32_t k_nw = oegproc_canonical_corner_key(origin_x, origin_y);
    const uint32_t k_ne = oegproc_canonical_corner_key(east_x, origin_y);
    const uint32_t k_sw = oegproc_canonical_corner_key(origin_x, south_y);
    const uint32_t k_se = oegproc_canonical_corner_key(east_x, south_y);

    const uint8_t* west = edges128 + 0 * 32;
    const uint8_t* east = edges128 + 1 * 32;
    const uint8_t* north = edges128 + 2 * 32;
    const uint8_t* south = edges128 + 3 * 32;

    if (!valid_edge32(west, oegproc_canonical_edge_key(0, origin_x, origin_y), k_nw, k_sw) ||
        !valid_edge32(east, oegproc_canonical_edge_key(0, east_x, origin_y), k_ne, k_se) ||
        !valid_edge32(north, oegproc_canonical_edge_key(1, origin_x, origin_y), k_nw, k_ne) ||
        !valid_edge32(south, oegproc_canonical_edge_key(1, origin_x, south_y), k_sw, k_se)) {
        return -2;
    }

    // Enforce byte-for-byte consistency across duplicated 8-byte endpoint corner records.
    if (std::memcmp(west + 16, north + 16, 8) != 0 ||
        std::memcmp(east + 16, north + 24, 8) != 0 ||
        std::memcmp(west + 24, south + 16, 8) != 0 ||
        std::memcmp(east + 24, south + 24, 8) != 0) {
        return -2;
    }
    return 0;
}

extern "C" int32_t oegproc_eval_canonical_halo_s3(
    const uint8_t* edges128,
    int32_t edges_bytes,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x,
    int32_t local_y,
    const float interior_channels[OEGPROC_MATERIAL_CHANNELS],
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
) {
    if (interior_channels == nullptr || out_channels == nullptr ||
        local_x < -16 || local_x >= 272 || local_y < -16 || local_y >= 272) {
        return -1;
    }
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        if (!std::isfinite(interior_channels[c])) {
            return -1;
        }
    }
    const int32_t val_st = oegproc_validate_canonical_edges_s3(edges128, edges_bytes, origin_x, origin_y);
    if (val_st != 0) {
        return val_st;
    }

    const int64_t gx64 = int64_t{origin_x} + int64_t{local_x};
    const int64_t gy64 = int64_t{origin_y} + int64_t{local_y};
    if (gx64 < std::numeric_limits<int32_t>::min() || gx64 > std::numeric_limits<int32_t>::max() ||
        gy64 < std::numeric_limits<int32_t>::min() || gy64 > std::numeric_limits<int32_t>::max()) {
        return -1;
    }
    const auto gx = static_cast<int32_t>(gx64);
    const auto gy = static_cast<int32_t>(gy64);

    const bool use_east = (local_x >= 128);
    const bool use_south = (local_y >= 128);
    const int32_t off_x = use_east ? (local_x - 256) : local_x;
    const int32_t off_y = use_south ? (local_y - 256) : local_y;
    const float wx = halo_weight_from_offset(off_x);
    const float wy = halo_weight_from_offset(off_y);

    if (wx == 0.0f && wy == 0.0f) {
        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
            out_channels[c] = interior_channels[c];
        }
        return 0;
    }

    const uint8_t* edge_v = edges128 + (use_east ? 1 : 0) * 32;
    const uint8_t* edge_h = edges128 + (use_south ? 3 : 2) * 32;
    const uint8_t* corner = edge_v + (use_south ? 24 : 16);

    float f_corner[9]{};
    if (wx > 0.0f && wy > 0.0f) {
        eval_corner8(corner, gx, gy, f_corner);
        if (wx == 1.0f && wy == 1.0f) {
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                out_channels[c] = f_corner[c];
            }
            return 0;
        }
    }

    float f_ev[9]{};
    if (wx > 0.0f && wy < 1.0f) {
        eval_edge_interior16(edge_v, gx, gy, f_ev);
        if (wx == 1.0f) {
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                out_channels[c] = (1.0f - wy) * f_ev[c] + wy * f_corner[c];
            }
            return 0;
        }
    }

    float f_eh[9]{};
    if (wy > 0.0f && wx < 1.0f) {
        eval_edge_interior16(edge_h, gx, gy, f_eh);
        if (wy == 1.0f) {
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                out_channels[c] = (1.0f - wx) * f_eh[c] + wx * f_corner[c];
            }
            return 0;
        }
    }

    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        out_channels[c] = w00 * interior_channels[c] + w10 * f_ev[c] + w01 * f_eh[c] + w11 * f_corner[c];
    }
    return 0;
}
