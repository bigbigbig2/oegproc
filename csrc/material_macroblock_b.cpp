#include "material_operator.h"
#include "material_physical_units.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "FastNoiseLite.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kQuarterPi = 0.78539816339744830962f;
constexpr float kTurnsPerUnit = 0x1p-16f;

constexpr std::array<float, 4> kOctaveScale = {{1.0f, 0.5f, 0.25f, 0.125f}};
constexpr std::array<float, 8> kChromaR = {{1.0f, 1.15f, 0.85f, 1.10f, 0.90f, 1.12f, 0.88f, 1.05f}};
constexpr std::array<float, 8> kChromaG = {{1.0f, 1.00f, 1.00f, 1.05f, 0.95f, 0.94f, 1.06f, 0.98f}};
constexpr std::array<float, 8> kChromaB = {{1.0f, 0.85f, 1.15f, 0.85f, 1.15f, 0.94f, 1.06f, 0.97f}};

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

// Vendor-independent octant-folded polynomial sin/cos(2*pi*turns) & exp(-y) (matching material_phasor.cpp).
void sincos_turns(float turns, float& out_sin, float& out_cos) {
    const float u = turns - std::floor(turns);
    const float u8 = u * 8.0f;
    const uint32_t oct = static_cast<uint32_t>(std::floor(u8)) & 7u;
    float frac = u8 - static_cast<float>(oct);
    if ((oct & 1u) != 0u) {
        frac = 1.0f - frac;
    }
    const float x = kQuarterPi * frac;
    const float x2 = x * x;
    const float s = x * (1.0f + x2 * (-1.66666667e-1f + x2 * (8.33333333e-3f + x2 * (-1.98412698e-4f + x2 * 2.75573192e-6f))));
    const float c = 1.0f + x2 * (-0.5f + x2 * (4.16666667e-2f + x2 * (-1.38888889e-3f + x2 * 2.48015873e-5f)));

    const bool swap_sc = ((oct + 1u) & 2u) != 0u;
    float cs = swap_sc ? s : c;
    float sn = swap_sc ? c : s;
    if (((oct + 2u) & 4u) != 0u) {
        cs = -cs;
    }
    if ((oct & 4u) != 0u) {
        sn = -sn;
    }
    out_sin = sn;
    out_cos = cs;
}

float exp_neg(float y) {
    const float yc = std::clamp(y, 0.0f, 80.0f);
    const uint32_t k = static_cast<uint32_t>(std::floor(yc * 1.44269504f));
    if (k >= 126u) {
        return 0.0f;
    }
    const float r = yc - static_cast<float>(k) * 0.69314718f;
    const float p = 1.0f + r * (-1.0f + r * (0.5f + r * (-1.66666667e-1f + r * (4.16666667e-2f +
                    r * (-8.33333333e-3f + r * (1.38888889e-3f + r * (-1.98412698e-4f + r * 2.48015873e-5f)))))));
    const uint32_t pow2_bits = (127u - k) << 23u;
    float scale = 0.0f;
    std::memcpy(&scale, &pow2_bits, sizeof(float));
    return p * scale;
}

float hermite01(float t) {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return (c * c) * (3.0f - 2.0f * c);
}

float softsign(float u) {
    return u / (1.0f + std::abs(u));
}

// FastNoiseLite v1.1.1 integer-lattice Value perturbation (matching material_band.cpp & material_halo_s3.cpp).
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

// Exact S3 lobe weight & PSD projection from material_halo_s3.cpp (using deterministic sincos_turns).
float eval_lobe_weight_det(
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
        const float d0 = -4.0f + static_cast<float>((region_spec >> 2u) & 0x1Fu) * (8.0f / 31.0f);
        const float half_w = ((region_spec & 0x80u) != 0u) ? 2.0f : 1.0f;
        const float t = std::abs(s0_sdf - d0) / half_w;
        if (t >= 1.0f) {
            return 0.0f;
        }
        float s_t = 0.0f;
        float c_t = 1.0f;
        sincos_turns(0.5f * t, s_t, c_t);
        return base_w * (0.5f + 0.5f * c_t);
    }
    if (mode == 2u) {
        const float width = 1.0f + 0.25f * static_cast<float>((region_spec >> 2u) & 0x1Fu);
        const float signed_d = ((region_spec & 0x80u) != 0u) ? -s0_sdf : s0_sdf;
        return base_w * hermite01(0.5f + 0.5f * (signed_d / width));
    }
    const float cx = -16.0f + static_cast<float>(cx_q8) * (288.0f / 255.0f);
    const float cy = -16.0f + static_cast<float>(cy_q8) * (288.0f / 255.0f);
    const float rad = 4.0f + 2.0f * static_cast<float>((region_spec >> 2u) & 0x3Fu);
    const float dx = local_x - cx;
    const float dy = local_y - cy;
    const float q = (dx * dx + dy * dy) / (rad * rad);
    if (q >= 1.0f) {
        return 0.0f;
    }
    float s_q = 0.0f;
    float c_q = 1.0f;
    sincos_turns(0.5f * q, s_q, c_q);
    return base_w * (0.5f + 0.5f * c_q);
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

float halo_weight_from_offset(int32_t offset_from_boundary) {
    const float rad = std::abs(static_cast<float>(offset_from_boundary) + 0.5f);
    if (rad <= 16.0f) {
        return 1.0f;
    }
    if (rad >= 32.0f) {
        return 0.0f;
    }
    return hermite01((32.0f - rad) * (1.0f / 16.0f));
}

void eval_edge_f32(
    uint32_t seed,
    int32_t log_cell,
    float kx_turns,
    float ky_turns,
    float phase_turns,
    float warp_turns,
    const float amp[6],
    bool is_dielectric,
    int32_t gx,
    int32_t gy,
    float out_ch[9]
) {
    const float pert = warp_turns == 0.0f ? 0.0f : phase_perturbation(seed, gx, gy, static_cast<uint32_t>(log_cell));
    const float turns = kx_turns * static_cast<float>(gx) + ky_turns * static_cast<float>(gy) + phase_turns + warp_turns * pert;
    float s_ang = 0.0f;
    float c_ang = 1.0f;
    sincos_turns(turns, s_ang, c_ang);
    const float carrier = c_ang;
    const float quad = -s_ang;

    const float klen = std::sqrt(kx_turns * kx_turns + ky_turns * ky_turns);
    const float ux = klen > 1.0e-7f ? (kx_turns / klen) : 1.0f;
    const float uy = klen > 1.0e-7f ? (ky_turns / klen) : 0.0f;

    const float luma = amp[0];
    const float nrm = amp[1];
    const float ao = amp[2];
    const float rough = amp[3];
    const float metal = is_dielectric ? 0.0f : amp[4];
    const float aux = amp[5];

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

void eval_corner_f32(
    uint32_t seed,
    int32_t dir_idx,
    int32_t freq_idx,
    float phase_turns,
    float warp_turns,
    const float amp[3],
    bool is_dielectric,
    int32_t gx,
    int32_t gy,
    float out_ch[9]
) {
    const int32_t f_step = freq_idx + 1;
    const float kx_turns = static_cast<float>(kBaseKx16[static_cast<std::size_t>(dir_idx)] * f_step) * kTurnsPerUnit;
    const float ky_turns = static_cast<float>(kBaseKy16[static_cast<std::size_t>(dir_idx)] * f_step) * kTurnsPerUnit;
    const float pert = warp_turns == 0.0f ? 0.0f : phase_perturbation(seed, gx, gy, 4u);
    const float turns = kx_turns * static_cast<float>(gx) + ky_turns * static_cast<float>(gy) + phase_turns + warp_turns * pert;
    float s_ang = 0.0f;
    float c_ang = 1.0f;
    sincos_turns(turns, s_ang, c_ang);
    const float carrier = c_ang;
    const float quad = -s_ang;

    const float luma = amp[0];
    const float pbr = amp[1];
    const float metal = is_dielectric ? 0.0f : amp[2];

    out_ch[0] = luma * carrier;
    out_ch[1] = luma * carrier;
    out_ch[2] = luma * carrier;
    out_ch[3] = (pbr * kDirCos16[static_cast<std::size_t>(dir_idx)]) * quad;
    out_ch[4] = (pbr * kDirSin16[static_cast<std::size_t>(dir_idx)]) * quad;
    out_ch[5] = (0.5f * pbr) * carrier;
    out_ch[6] = (-0.5f * pbr) * carrier;
    out_ch[7] = metal * carrier;
    out_ch[8] = 0.0f;
}

// Common canonical S3 dispatch used by the full native synthesizer and the
// offline exact-forward bridge. Same global coordinates and edge/corner kernels.
void eval_canonical_halo_fields(
    const oegproc_macroblock_b_param_f32* param,
    int32_t lx, int32_t ly, int32_t gx, int32_t gy, float wx, float wy,
    float f_ev[9], float f_eh[9], float f_c[9]) {
    const bool use_east = lx >= 128;
    const bool use_south = ly >= 128;
    const bool is_diel = param->is_dielectric != 0;
    const int ev_idx = use_east ? 1 : 0;
    const int eh_idx = use_south ? 3 : 2;
    const int cn_idx = (use_south ? 2 : 0) + (use_east ? 1 : 0);

    if (wx > 0.0f && wy > 0.0f) {
        eval_corner_f32(
            param->corner_seed[cn_idx],
            param->corner_dir_idx[cn_idx],
            param->corner_freq_idx[cn_idx],
            param->corner_phase_turns[cn_idx],
            param->corner_warp_turns[cn_idx],
            param->corner_amp[cn_idx],
            is_diel,
            gx,
            gy,
            f_c
        );
    }
    if (wx > 0.0f && wy < 1.0f) {
        eval_edge_f32(
            param->edge_seed[ev_idx],
            param->edge_log_cell[ev_idx],
            param->edge_kx_turns[ev_idx],
            param->edge_ky_turns[ev_idx],
            param->edge_phase_turns[ev_idx],
            param->edge_warp_turns[ev_idx],
            param->edge_amp[ev_idx],
            is_diel,
            gx,
            gy,
            f_ev
        );
    }
    if (wy > 0.0f && wx < 1.0f) {
        eval_edge_f32(
            param->edge_seed[eh_idx],
            param->edge_log_cell[eh_idx],
            param->edge_kx_turns[eh_idx],
            param->edge_ky_turns[eh_idx],
            param->edge_phase_turns[eh_idx],
            param->edge_warp_turns[eh_idx],
            param->edge_amp[eh_idx],
            is_diel,
            gx,
            gy,
            f_eh
        );
    }
}

void compose_shared_micro_ac(
    const oegproc_macroblock_b_param_f32* param,
    float w00, float w10, float w01, float w11,
    const float f_ev[9], const float f_eh[9], const float f_c[9],
    const float raw_detail[9], float shared_ac[9]) {
    const float wb = 1.0f - w00;
    if (wb <= 0.0f) return;
    float mat_base[OEGPROC_MATERIAL_CHANNELS]{};
    std::copy(param->material_base, param->material_base + OEGPROC_MATERIAL_CHANNELS, mat_base);
    const bool is_diel = param->is_dielectric != 0;
    if (is_diel) mat_base[7] = 0.0f;
    float detail[OEGPROC_MATERIAL_CHANNELS]{};
    std::copy(raw_detail, raw_detail + OEGPROC_MATERIAL_CHANNELS, detail);
    float border[OEGPROC_MATERIAL_CHANNELS]{};
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        if ((param->shared_micro_channel_mask & (1u << c)) == 0u) detail[c] = 0.0f;
        border[c] = mat_base[c] + (w10 * f_ev[c] + w01 * f_eh[c] + w11 * f_c[c]) / wb;
    }
    for (int c = 0; c < 3; ++c)
        border[c] = oegproc::physical_units::add_linear_rgb_detail(border[c], detail[c]);
    const float nx = std::clamp(border[3] * 2.0f - 1.0f, -0.97f, 0.97f);
    const float ny = std::clamp(border[4] * 2.0f - 1.0f, -0.97f, 0.97f);
    const float nz = std::sqrt(std::max(1.0f - nx*nx - ny*ny, 0.0324f));
    const float sx = oegproc::physical_units::add_prior_to_height_slope(nx, nz, detail[3], 0.0f);
    const float sy = oegproc::physical_units::add_prior_to_height_slope(ny, nz, detail[4], 0.0f);
    const float inv_n = 1.0f / std::sqrt(1.0f + sx*sx + sy*sy);
    border[3] = std::clamp(-sx*inv_n, -0.98f, 0.98f)*0.5f + 0.5f;
    border[4] = std::clamp(-sy*inv_n, -0.98f, 0.98f)*0.5f + 0.5f;
    for (int c = 5; c < OEGPROC_MATERIAL_CHANNELS; ++c) border[c] += detail[c];
    if (is_diel) border[7] = 0.0f;
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c)
        shared_ac[c] = wb * (border[c] - mat_base[c]);
}

int32_t validate_canonical_halo_fields(const oegproc_macroblock_b_param_f32* p) {
    for (int e = 0; e < OEGPROC_CANONICAL_EDGE_COUNT; ++e) {
        if (p->edge_log_cell[e] < 4 || p->edge_log_cell[e] > 8 ||
            !std::isfinite(p->edge_kx_turns[e]) || std::abs(p->edge_kx_turns[e]) > 0.25001f ||
            !std::isfinite(p->edge_ky_turns[e]) || std::abs(p->edge_ky_turns[e]) > 0.25001f ||
            !std::isfinite(p->edge_phase_turns[e]) ||
            !std::isfinite(p->edge_warp_turns[e]) || p->edge_warp_turns[e] < 0.0f || p->edge_warp_turns[e] > 0.25001f) {
            return -2;
        }
        for (int a = 0; a < 6; ++a) {
            if (!std::isfinite(p->edge_amp[e][a]) || std::abs(p->edge_amp[e][a]) > 1.0001f) {
                return -2;
            }
        }
    }

    for (int c = 0; c < 4; ++c) {
        if (p->corner_dir_idx[c] < 0 || p->corner_dir_idx[c] > 15 ||
            p->corner_freq_idx[c] < 0 || p->corner_freq_idx[c] > 15 ||
            !std::isfinite(p->corner_phase_turns[c]) ||
            !std::isfinite(p->corner_warp_turns[c]) || p->corner_warp_turns[c] < 0.0f || p->corner_warp_turns[c] > 0.118f) {
            return -2;
        }
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(p->corner_amp[c][a]) || std::abs(p->corner_amp[c][a]) > 1.0001f) {
                return -2;
            }
        }
    }
    return 0;
}

int32_t validate_macroblock_b_param(const oegproc_macroblock_b_param_f32* p) {
    if (!p || (p->rough_bin != 0 && p->rough_bin != 1) ||
        (p->is_dielectric != 0 && p->is_dielectric != 1) ||
        (p->enable_s3_halo != 0 && p->enable_s3_halo != 1) ||
        (p->enable_s3_shared_micro != 0 && p->enable_s3_shared_micro != 1) ||
        p->shared_micro_channel_mask > 0x1ffu ||
        p->shared_micro_latent[61] != 0 || p->shared_micro_latent[62] != 0 ||
        (p->enable_s3_shared_micro != 0 && p->enable_s3_halo == 0)) {
        return -1;
    }
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        if (!std::isfinite(p->material_base[c]) || !std::isfinite(p->header_dc[c])) {
            return -1;
        }
    }
    for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(p->header_bilinear[c][k])) {
                return -1;
            }
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(p->s0_meta[i])) {
            return -1;
        }
    }
    if (p->s0_meta[7] < 0.20f || p->s0_meta[10] < 0.20f || p->s0_meta[15] < 0.20f) {
        return -2;
    }

    for (int b = 0; b < OEGPROC_BAND32_MAX_GROUPS; ++b) {
        if (p->band_log_cell[b] < 4 || p->band_log_cell[b] > 8 ||
            !std::isfinite(p->band_kx_turns[b]) || std::abs(p->band_kx_turns[b]) > 0.25001f ||
            !std::isfinite(p->band_ky_turns[b]) || std::abs(p->band_ky_turns[b]) > 0.25001f ||
            !std::isfinite(p->band_phase_turns[b]) ||
            !std::isfinite(p->band_warp_turns[b]) || p->band_warp_turns[b] < 0.0f || p->band_warp_turns[b] > 0.25001f) {
            return -2;
        }
        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
            if (!std::isfinite(p->band_gain[b][c])) {
                return -1;
            }
        }
    }

    for (int k = 0; k < OEGPROC_PHASOR16_MAX_RECORDS; ++k) {
        if (p->phasor_oct_shift[k] < 0 || p->phasor_oct_shift[k] > 3 ||
            p->phasor_chroma_code[k] < 0 || p->phasor_chroma_code[k] > 7 ||
            (p->phasor_quad_normal[k] != 0 && p->phasor_quad_normal[k] != 1) ||
            !std::isfinite(p->phasor_cx_pos[k]) || p->phasor_cx_pos[k] < 0.0f || p->phasor_cx_pos[k] > 320.0f ||
            !std::isfinite(p->phasor_cy_pos[k]) || p->phasor_cy_pos[k] < 0.0f || p->phasor_cy_pos[k] > 320.0f ||
            !std::isfinite(p->phasor_dir_turns[k]) ||
            !std::isfinite(p->phasor_freq0[k]) || p->phasor_freq0[k] < 0.2499f || p->phasor_freq0[k] > 8.0001f ||
            !std::isfinite(p->phasor_phase_turns[k]) ||
            !std::isfinite(p->phasor_radius[k]) || p->phasor_radius[k] < 1.0f || p->phasor_radius[k] > 8.0f ||
            !std::isfinite(p->phasor_beta_perp[k]) || p->phasor_beta_perp[k] < 1.0f || p->phasor_beta_perp[k] > 4.5001f) {
            return -2;
        }
        for (int a = 0; a < 6; ++a) {
            if (!std::isfinite(p->phasor_amp[k][a])) {
                return -1;
            }
        }
    }

    for (int i = 0; i < OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES; ++i) {
        if (!std::isfinite(p->s2_latent[i]) || std::abs(p->s2_latent[i]) > 1.0001f) {
            return -2;
        }
    }

    for (int b = 0; b < 16; ++b) {
        if ((p->cond_mode[b] != 0 && p->cond_mode[b] != 1) ||
            !std::isfinite(p->cond_freq[b]) || p->cond_freq[b] <= 0.0f || p->cond_freq[b] > 1.0f ||
            !std::isfinite(p->cond_angle_turns[b]) ||
            !std::isfinite(p->cond_aspect[b]) || p->cond_aspect[b] < 0.25f || p->cond_aspect[b] > 4.0001f ||
            !std::isfinite(p->cond_bias[b]) || !std::isfinite(p->cond_gain[b]) ||
            !std::isfinite(p->cond_ridge_mix[b]) || p->cond_ridge_mix[b] < -1.0e-4f || p->cond_ridge_mix[b] > 1.0001f ||
            !std::isfinite(p->cond_s0_gate[b]) || std::abs(p->cond_s0_gate[b]) > 1.0001f) {
            return -2;
        }
        for (int r = 0; r < 8; ++r) {
            if (!std::isfinite(p->cond_proj[b][r])) {
                return -1;
            }
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
            if (!std::isfinite(p->s2_cross_mix[r][c])) {
                return -1;
            }
        }
    }

    for (int m = 0; m < OEGPROC_SLOPE_MOMENT16_MAX_RECORDS; ++m) {
        if (p->mom_cx_q8[m] < 0 || p->mom_cx_q8[m] > 255 ||
            p->mom_cy_q8[m] < 0 || p->mom_cy_q8[m] > 255 ||
            p->mom_region_spec[m] < 0 || p->mom_region_spec[m] > 255 ||
            p->mom_weight_q8[m] < 1 || p->mom_weight_q8[m] > 255 ||
            !std::isfinite(p->mom_ex[m]) || !std::isfinite(p->mom_ey[m]) ||
            !std::isfinite(p->mom_exx[m]) || !std::isfinite(p->mom_exy[m]) || !std::isfinite(p->mom_eyy[m]) ||
            !std::isfinite(p->mom_k_rough[m]) || p->mom_k_rough[m] < -1.0e-4f || p->mom_k_rough[m] > 1.0001f) {
            return -2;
        }
        const float ex = p->mom_ex[m];
        const float ey = p->mom_ey[m];
        const float exx = p->mom_exx[m];
        const float exy = p->mom_exy[m];
        const float eyy = p->mom_eyy[m];
        if (exx + 1.0e-3f < ex * ex || eyy + 1.0e-3f < ey * ey ||
            exy * exy > (exx + 1.0e-3f) * (eyy + 1.0e-3f)) {
            return -2;
        }
    }

    return validate_canonical_halo_fields(p);
}

}  // namespace

extern "C" uint32_t oegproc_macroblock_b_units_version() {
    return 5u;
}

// Offline-only exact forward of the fixed-prior shared contribution.
// 'prior_detail' is the deterministic native v2 grid generated from the
// candidate latent, NEVER a source pixel/payload or client-side dependency.
extern "C" int32_t oegproc_eval_macroblock_b_shared_s3_f32_grid(
    const oegproc_macroblock_b_param_f32* param, const float* prior_detail,
    int32_t local_x0, int32_t local_y0, int32_t width, int32_t height, float* out_shared_ac) {
    if (!param || !prior_detail || !out_shared_ac ||
        param->enable_s3_halo != 1 || param->enable_s3_shared_micro != 1 ||
        (param->is_dielectric != 0 && param->is_dielectric != 1) ||
        param->shared_micro_channel_mask > 0x1ffu ||
        width <= 0 || height <= 0 || width > 288 || height > 288 ||
        local_x0 < -16 || local_x0 > 272-width || local_y0 < -16 || local_y0 > 272-height)
        return -1;
    if (validate_canonical_halo_fields(param) != 0) return -2;
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c)
        if (!std::isfinite(param->material_base[c])) return -1;
    for (int iy = 0; iy < height; ++iy) for (int ix = 0; ix < width; ++ix) {
        const int32_t lx = local_x0 + ix, ly = local_y0 + iy;
        const int64_t gx64 = int64_t{param->origin_x} + lx;
        const int64_t gy64 = int64_t{param->origin_y} + ly;
        if (gx64 < std::numeric_limits<int32_t>::min()+16 || gx64 > std::numeric_limits<int32_t>::max()-16 ||
            gy64 < std::numeric_limits<int32_t>::min()+16 || gy64 > std::numeric_limits<int32_t>::max()-16)
            return -1;
        const std::size_t index = static_cast<std::size_t>(iy*width+ix)*OEGPROC_MATERIAL_CHANNELS;
        float* dst = out_shared_ac + index;
        std::fill(dst, dst + OEGPROC_MATERIAL_CHANNELS, 0.0f);
        const float wx = halo_weight_from_offset(lx >= 128 ? lx-256 : lx);
        const float wy = halo_weight_from_offset(ly >= 128 ? ly-256 : ly);
        if (wx == 0.0f && wy == 0.0f) continue;
        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c)
            if (!std::isfinite(prior_detail[index+c])) return -1;
        float f_ev[9]{}, f_eh[9]{}, f_c[9]{};
        eval_canonical_halo_fields(param, lx, ly, static_cast<int32_t>(gx64), static_cast<int32_t>(gy64),
                                   wx, wy, f_ev, f_eh, f_c);
        const float w00 = (1.0f-wx)*(1.0f-wy), w10 = wx*(1.0f-wy);
        const float w01 = (1.0f-wx)*wy, w11 = wx*wy;
        compose_shared_micro_ac(param, w00, w10, w01, w11, f_ev, f_eh, f_c, prior_detail+index, dst);
    }
    return 0;
}

extern "C" int32_t oegproc_eval_macroblock_b_f32_grid(
    const oegproc_macroblock_b_param_f32* param,
    const uint8_t* s0_stream,
    int32_t s0_stream_bytes,
    const uint8_t* prior_v2_bundle,
    int32_t prior_v2_bytes,
    int32_t local_x0,
    int32_t local_y0,
    int32_t width,
    int32_t height,
    float* out_channels
) {
    if (!out_channels || width <= 0 || height <= 0 || width > 288 || height > 288 ||
        local_x0 < -16 || local_x0 + width > 272 ||
        local_y0 < -16 || local_y0 + height > 272) {
        return -1;
    }
    const int32_t val_st = validate_macroblock_b_param(param);
    if (val_st != 0) {
        return val_st;
    }
    const int32_t pv2_st = oegproc_validate_micro_prior_v2(prior_v2_bundle, prior_v2_bytes);
    if (pv2_st != 0) {
        return pv2_st;
    }

    const std::size_t num_px = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<float> s0_grid(num_px * 3u);
    const int32_t s0_st = oegproc_eval_support_s0_grid(
        s0_stream,
        s0_stream_bytes,
        static_cast<float>(local_x0),
        static_cast<float>(local_y0),
        1.0f,
        1.0f,
        width,
        height,
        s0_grid.data()
    );
    if (s0_st != 0) {
        return s0_st;
    }

    // Prepare 16 stateless FastNoiseLite generators (0 px filter radius, pure pointwise global evaluation!).
    std::array<FastNoiseLite, 16> fnl_bands;
    std::array<float, 16> cond_cos{};
    std::array<float, 16> cond_sin{};
    for (std::size_t b = 0; b < 16; ++b) {
        fnl_bands[b].SetSeed(param->cond_seed[b]);
        fnl_bands[b].SetFrequency(param->cond_freq[b]);
        fnl_bands[b].SetNoiseType(param->cond_mode[b] == 0 ? FastNoiseLite::NoiseType_OpenSimplex2S
                                                           : FastNoiseLite::NoiseType_Cellular);
        fnl_bands[b].SetFractalType(FastNoiseLite::FractalType_None);
        fnl_bands[b].SetCellularDistanceFunction(FastNoiseLite::CellularDistanceFunction_EuclideanSq);
        fnl_bands[b].SetCellularReturnType(FastNoiseLite::CellularReturnType_Distance);
        sincos_turns(param->cond_angle_turns[b], cond_sin[b], cond_cos[b]);
    }

    // Precompute Phasor16 orientation unit vectors via exact sincos_turns.
    std::array<float, OEGPROC_PHASOR16_MAX_RECORDS> ph_ux{};
    std::array<float, OEGPROC_PHASOR16_MAX_RECORDS> ph_uy{};
    for (std::size_t k = 0; k < OEGPROC_PHASOR16_MAX_RECORDS; ++k) {
        sincos_turns(param->phasor_dir_turns[k], ph_uy[k], ph_ux[k]);
    }

    const bool is_diel = (param->is_dielectric != 0);
    float z_eff[OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES]{};
    for (int i = 0; i < OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES; ++i) {
        z_eff[i] = param->s2_latent[i];
    }
    if (is_diel) {
        z_eff[61] = 0.0f;
    }

    float mat_base[OEGPROC_MATERIAL_CHANNELS]{};
    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        mat_base[c] = param->material_base[c];
    }
    if (is_diel) {
        mat_base[7] = 0.0f;
    }

    for (int32_t iy = 0; iy < height; ++iy) {
        const int32_t ly = local_y0 + iy;
        const float ly_f = static_cast<float>(ly);
        const int64_t gy64 = int64_t{param->origin_y} + int64_t{ly};
        if (gy64 < std::numeric_limits<int32_t>::min() + 16 || gy64 > std::numeric_limits<int32_t>::max() - 16) {
            return -1;
        }
        const int32_t gy = static_cast<int32_t>(gy64);
        const float gy_f = static_cast<float>(gy);
        const float v_bil = std::clamp(ly_f * (1.0f / 256.0f), 0.0f, 1.0f);

        for (int32_t ix = 0; ix < width; ++ix) {
            const int32_t lx = local_x0 + ix;
            const float lx_f = static_cast<float>(lx);
            const int64_t gx64 = int64_t{param->origin_x} + int64_t{lx};
            if (gx64 < std::numeric_limits<int32_t>::min() + 16 || gx64 > std::numeric_limits<int32_t>::max() - 16) {
                return -1;
            }
            const int32_t gx = static_cast<int32_t>(gx64);
            const float gx_f = static_cast<float>(gx);
            const float u_bil = std::clamp(lx_f * (1.0f / 256.0f), 0.0f, 1.0f);

            const std::size_t px_idx = static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(ix);
            const float d_s0 = s0_grid[3u * px_idx + 0u];
            const float gx_s0 = s0_grid[3u * px_idx + 1u];
            const float gy_s0 = s0_grid[3u * px_idx + 2u];

            // 1. Local Header: 9 DC offsets + 8x4 bilinear spatial baseline.
            const float bw0 = (1.0f - u_bil) * (1.0f - v_bil);
            const float bw1 = u_bil * (1.0f - v_bil);
            const float bw2 = (1.0f - u_bil) * v_bil;
            const float bw3 = u_bil * v_bil;

            float acc[OEGPROC_MATERIAL_CHANNELS]{};
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                acc[c] = param->header_dc[c];
            }
            if (is_diel) {
                acc[7] = 0.0f;
            }
            for (int c = 0; c < 7; ++c) {
                const float* hb = param->header_bilinear[c];
                acc[c] += bw0 * hb[0] + bw1 * hb[1] + bw2 * hb[2] + bw3 * hb[3];
            }
            {
                const float* hb8 = param->header_bilinear[7];
                acc[8] += bw0 * hb8[0] + bw1 * hb8[1] + bw2 * hb8[2] + bw3 * hb8[3];
            }

            // 2. S0: Shared geometric signed distance + bevel gradient + independent soft-thresholded metallic support.
            const float* m = param->s0_meta;
            const float step_c = hermite01(0.5f + 0.5f * ((d_s0 - m[6]) / m[7])) - 0.5f;
            const float bev_t = (d_s0 - m[9]) / m[10];
            const float bev_bell = exp_neg(0.5f * bev_t * bev_t) * (1.0f + 0.5f * softsign(m[11]) * bev_t);

            acc[0] += step_c * m[0];
            acc[1] += step_c * m[1];
            acc[2] += step_c * m[2];
            acc[3] += (m[8] * bev_bell) * gx_s0;
            acc[4] += (m[8] * bev_bell) * gy_s0;
            acc[5] += step_c * m[3];
            acc[6] += step_c * m[4] + bev_bell * m[5];

            if (!is_diel) {
                const float u_met = (d_s0 - m[14]) / m[15];
                const float met_step = hermite01(0.5f * (u_met + 1.0f));
                const float rim_t = std::clamp(1.0f - std::abs(u_met), 0.0f, 1.0f);
                const float met_rim = rim_t * rim_t;
                acc[7] += std::max(0.0f, m[12]) * met_step + std::max(0.0f, m[13]) * met_rim;
            }

            // 3. S1a: 4 global Band32 phase-modulated carriers.
            for (int b = 0; b < OEGPROC_BAND32_MAX_GROUPS; ++b) {
                const float warp = param->band_warp_turns[b];
                const float pert = warp == 0.0f
                                       ? 0.0f
                                       : phase_perturbation(param->band_seed[b], gx, gy, static_cast<uint32_t>(param->band_log_cell[b]));
                const float turns = param->band_kx_turns[b] * gx_f + param->band_ky_turns[b] * gy_f +
                                    param->band_phase_turns[b] + warp * pert;
                float s_b = 0.0f;
                float c_b = 1.0f;
                sincos_turns(turns, s_b, c_b);
                for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                    if (is_diel && c == 7) {
                        continue;
                    }
                    acc[c] += param->band_gain[b][c] * c_b;
                }
            }

            // 4. S1b: 16 local Phasor16 Gabor impulses (exact Gate 1C material_phasor.cpp kernel, radius <= 8 px).
            const float rel_x16 = static_cast<float>(lx + 16);
            const float rel_y16 = static_cast<float>(ly + 16);
            for (std::size_t k = 0; k < OEGPROC_PHASOR16_MAX_RECORDS; ++k) {
                const float dx = rel_x16 - param->phasor_cx_pos[k];
                const float dy = rel_y16 - param->phasor_cy_pos[k];
                const float rad = param->phasor_radius[k];
                const float rad_sq = rad * rad;
                const float dist_sq = dx * dx + dy * dy;
                if (dist_sq >= rad_sq) {
                    continue;
                }
                const float ux = ph_ux[k];
                const float uy = ph_uy[k];
                const float u_par = dx * ux + dy * uy;
                const float u_perp = -dx * uy + dy * ux;
                const float inv_rad_sq = 1.0f / rad_sq;
                const float q = dist_sq * inv_rad_sq;
                const float beta = param->phasor_beta_perp[k];
                const float qa = (u_par * u_par + (beta * beta) * (u_perp * u_perp)) * inv_rad_sq;

                const float env = exp_neg(kPi * qa);
                float sq = 0.0f;
                float cq = 1.0f;
                sincos_turns(0.5f * q, sq, cq);
                const float win = env * (0.5f + 0.5f * cq);

                const float freq = param->phasor_freq0[k] * kOctaveScale[static_cast<std::size_t>(param->phasor_oct_shift[k])];
                float sp = 0.0f;
                float cp = 1.0f;
                sincos_turns(freq * u_par + param->phasor_phase_turns[k], sp, cp);
                const float psi = win * cp;
                const float psi_quad = -win * sp;

                const auto c_idx = static_cast<std::size_t>(param->phasor_chroma_code[k]);
                const float* pa = param->phasor_amp[k];
                acc[0] += (pa[0] * kChromaR[c_idx]) * psi;
                acc[1] += (pa[0] * kChromaG[c_idx]) * psi;
                acc[2] += (pa[0] * kChromaB[c_idx]) * psi;
                const float n_wave = (param->phasor_quad_normal[k] != 0) ? psi_quad : psi;
                acc[3] += (pa[1] * ux) * n_wave;
                acc[4] += (pa[1] * uy) * n_wave;
                acc[5] += pa[2] * psi;
                acc[6] += pa[3] * psi;
                if (!is_diel) {
                    acc[7] += pa[4] * psi;
                }
                acc[8] += pa[5] * psi;
            }

            // 5. S2a: Frozen MatSynth MicroPriorV2 conditioned on 64-dim continuous latent.
            float s2_prior[OEGPROC_MATERIAL_CHANNELS]{};
            const int32_t mp_st = oegproc_eval_micro_prior_v2_f32(
                prior_v2_bundle,
                prior_v2_bytes,
                z_eff,
                param->seed,
                param->rough_bin,
                param->origin_x,
                param->origin_y,
                lx,
                ly,
                s2_prior
            );
            if (mp_st != 0) {
                return mp_st;
            }
            // S2a was trained in linear RGB and +normal XY/Z slope, not in
            // encoded sRGB and UNORM XY. Defer those five channels until the
            // physical composition below. AO, roughness, metal and Aux are
            // already scalar linear quantities.
            for (int c = 5; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                acc[c] += s2_prior[c];
            }

            // 6. S2b: 16 stateless global FastNoiseLite (OpenSimplex2S / Cellular) bands + 8x9 cross-channel mixer.
            const float d_soft = d_s0 / (3.0f + std::abs(d_s0));
            float feat8[8]{};
            for (std::size_t b = 0; b < 16; ++b) {
                const float xr = cond_cos[b] * gx_f + cond_sin[b] * gy_f;
                const float yr = (-cond_sin[b] * gx_f + cond_cos[b] * gy_f) * param->cond_aspect[b];
                const float raw_n = fnl_bands[b].GetNoise(xr, yr);
                const float u_act = (raw_n - param->cond_bias[b]) * param->cond_gain[b];
                const float n_lin = softsign(u_act);
                const float n_ridge = 1.0f - 2.0f * std::abs(n_lin);
                const float rmix = param->cond_ridge_mix[b];
                const float shaped = ((1.0f - rmix) * n_lin + rmix * n_ridge) * (1.0f + param->cond_s0_gate[b] * d_soft);
                for (int r = 0; r < 8; ++r) {
                    feat8[r] += shaped * param->cond_proj[b][r];
                }
            }
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                    if (is_diel && c == 7) {
                        continue;
                    }
                    acc[c] += feat8[r] * param->s2_cross_mix[r][c];
                }
            }

            // 7. S3a: 8 SlopeMoment16 raw 1st & 2nd slope moments -> mean slope transport & Toksvig/LEAN effective roughness.
            float w_sum = 0.0f;
            float mu_x = 0.0f;
            float mu_y = 0.0f;
            float m_xx = 0.0f;
            float m_xy = 0.0f;
            float m_yy = 0.0f;
            float k_rough = 0.0f;
            for (int ml = 0; ml < OEGPROC_SLOPE_MOMENT16_MAX_RECORDS; ++ml) {
                const float w = eval_lobe_weight_det(
                    static_cast<uint8_t>(param->mom_cx_q8[ml]),
                    static_cast<uint8_t>(param->mom_cy_q8[ml]),
                    static_cast<uint8_t>(param->mom_region_spec[ml]),
                    static_cast<uint8_t>(param->mom_weight_q8[ml]),
                    lx_f,
                    ly_f,
                    d_s0
                );
                if (w > 0.0f) {
                    w_sum += w;
                    mu_x += w * param->mom_ex[ml];
                    mu_y += w * param->mom_ey[ml];
                    m_xx += w * param->mom_exx[ml];
                    m_xy += w * param->mom_exy[ml];
                    m_yy += w * param->mom_eyy[ml];
                    k_rough += w * param->mom_k_rough[ml];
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
            }
            float psd_xx = 0.0f;
            float psd_xy = 0.0f;
            float psd_yy = 0.0f;
            project_psd_2x2(m_xx - mu_x * mu_x, m_xy - mu_x * mu_y, m_yy - mu_y * mu_y, psd_xx, psd_xy, psd_yy);

            float full_pre_halo[OEGPROC_MATERIAL_CHANNELS]{};
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                full_pre_halo[c] = mat_base[c] + acc[c];
            }
            const float nx_cur = std::clamp(full_pre_halo[3] * 2.0f - 1.0f, -0.97f, 0.97f);
            const float ny_cur = std::clamp(full_pre_halo[4] * 2.0f - 1.0f, -0.97f, 0.97f);
            const float nz_cur = std::sqrt(std::max(1.0f - nx_cur * nx_cur - ny_cur * ny_cur, 0.0324f));
            for (int c = 0; c < 3; ++c) {
                full_pre_halo[c] = oegproc::physical_units::add_linear_rgb_detail(full_pre_halo[c], s2_prior[c]);
            }
            // S3 and the optical loss convention use height slope -Nxy/Nz;
            // the frozen S2 prior uses +Nxy/Nz. Transform once, in slope space.
            const float sx_new = oegproc::physical_units::add_prior_to_height_slope(
                nx_cur, nz_cur, s2_prior[3], mu_x);
            const float sy_new = oegproc::physical_units::add_prior_to_height_slope(
                ny_cur, nz_cur, s2_prior[4], mu_y);
            const float inv_nlen = 1.0f / std::sqrt(1.0f + sx_new * sx_new + sy_new * sy_new);
            full_pre_halo[3] = std::clamp(-sx_new * inv_nlen, -0.98f, 0.98f) * 0.5f + 0.5f;
            full_pre_halo[4] = std::clamp(-sy_new * inv_nlen, -0.98f, 0.98f) * 0.5f + 0.5f;

            const float r_cur = std::clamp(full_pre_halo[6], 0.03f, 1.0f);
            const float r2 = r_cur * r_cur;
            const float r4_base = r2 * r2;
            const float iso_cov = 0.5f * (psd_xx + psd_yy);
            const float r4_eff = std::clamp(r4_base * (1.0f + k_rough) + 2.0f * iso_cov, 0.0009f * 0.0009f, 1.0f);
            full_pre_halo[6] = std::sqrt(std::sqrt(r4_eff));

            float interior_ac[OEGPROC_MATERIAL_CHANNELS]{};
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                interior_ac[c] = full_pre_halo[c] - mat_base[c];
            }

            // 8. S3b: 4 x CanonicalEdge32 + 4 x Corner8 tensor-product 32 px Coons Halo closure.
            float final_ac[OEGPROC_MATERIAL_CHANNELS]{};
            if (param->enable_s3_halo != 0) {
                const bool use_east = (lx >= 128);
                const bool use_south = (ly >= 128);
                const int32_t off_x = use_east ? (lx - 256) : lx;
                const int32_t off_y = use_south ? (ly - 256) : ly;
                const float wx = halo_weight_from_offset(off_x);
                const float wy = halo_weight_from_offset(off_y);

                if (wx == 0.0f && wy == 0.0f) {
                    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                        final_ac[c] = interior_ac[c];
                    }
                } else {
                    float f_ev[OEGPROC_MATERIAL_CHANNELS]{};
                    float f_eh[OEGPROC_MATERIAL_CHANNELS]{};
                    float f_c[OEGPROC_MATERIAL_CHANNELS]{};
                    eval_canonical_halo_fields(param, lx, ly, gx, gy, wx, wy, f_ev, f_eh, f_c);
                    const float w00 = (1.0f - wx) * (1.0f - wy);
                    const float w10 = wx * (1.0f - wy);
                    const float w01 = (1.0f - wx) * wy;
                    const float w11 = wx * wy;
                    if (param->enable_s3_shared_micro != 0) {
                        // A material-shared frozen prior, evaluated on global coordinates,
                        // restores stochastic detail without sending another tile's records.
                        // The 62 B latent and 2 B mask are counted in S3, and 0x6a09e667 is a fixed seed namespace.
                        float detail[OEGPROC_MATERIAL_CHANNELS]{};
                        const int32_t shared_status = oegproc_eval_micro_prior_v2(
                            prior_v2_bundle, prior_v2_bytes, param->shared_micro_latent,
                            0x6a09e667u, mat_base[6] < 0.5f ? 0 : 1,
                            param->origin_x, param->origin_y, lx, ly, detail);
                        if (shared_status != 0) return shared_status;
                        float shared_ac[OEGPROC_MATERIAL_CHANNELS]{};
                        compose_shared_micro_ac(param, w00, w10, w01, w11, f_ev, f_eh, f_c, detail, shared_ac);
                        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c)
                            final_ac[c] = w00 * interior_ac[c] + shared_ac[c];
                    } else {
                        for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                            final_ac[c] = w00 * interior_ac[c] + w10 * f_ev[c] + w01 * f_eh[c] + w11 * f_c[c];
                        }
                    }
                }
            } else {
                for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                    final_ac[c] = interior_ac[c];
                }
            }

            float* dst = out_channels + px_idx * static_cast<std::size_t>(OEGPROC_MATERIAL_CHANNELS);
            for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
                dst[c] = std::clamp(mat_base[c] + final_ac[c], 0.0f, 1.0f);
            }
            if (is_diel) {
                dst[7] = 0.0f;
            }
        }
    }
    return 0;
}
