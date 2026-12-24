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
constexpr float kQuarterPi = 0.78539816339744830962f;
constexpr float kCoordStep12 = 320.0f / 4095.0f;
constexpr float kUnitStep10 = 1.0f / 1023.0f;
constexpr float kFreqStep10 = 7.75f / 1023.0f;
constexpr float kRadStep10 = 7.0f / 1023.0f;
constexpr double kPiD = 3.1415926535897932384626433832795;

// Vendor-independent IEEE-754 polynomial sin/cos(2*pi*turns) and exp(-y) (< 2e-7 vs f64, eliminating GPU MUFU drift).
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

constexpr std::array<float, 4> kOctaveScale = {{1.0f, 0.5f, 0.25f, 0.125f}};
constexpr std::array<float, 8> kChromaR = {{1.0f, 1.15f, 0.85f, 1.10f, 0.90f, 1.12f, 0.88f, 1.05f}};
constexpr std::array<float, 8> kChromaG = {{1.0f, 1.00f, 1.00f, 1.05f, 0.95f, 0.94f, 1.06f, 0.98f}};
constexpr std::array<float, 8> kChromaB = {{1.0f, 0.85f, 1.15f, 0.85f, 1.15f, 0.94f, 1.06f, 0.97f}};

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t{p[i]} << (8 * i));
    }
    return v;
}

uint32_t bit_slice(uint64_t packed, uint32_t shift, uint32_t bits) {
    return static_cast<uint32_t>((packed >> shift) & ((uint64_t{1} << bits) - 1u));
}

bool valid_phasor16_record(const uint8_t* rec) {
    if ((rec[15] & 0xFEu) != 0u) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (static_cast<int8_t>(rec[8 + i]) == -128) {
            return false;
        }
    }
    return true;
}

struct KernelEval {
    float psi;
    float psi_quad;
    float dpsi_dx;
    float dpsi_dy;
    float ux;
    float uy;
};

int32_t eval_record_kernel(
    const uint8_t* rec,
    int32_t anchor_x,
    int32_t anchor_y,
    int32_t global_x,
    int32_t global_y,
    float subpixel_x,
    float subpixel_y,
    KernelEval& out
) {
    if (!valid_phasor16_record(rec)) {
        return -2;
    }
    const int64_t rel_ix = int64_t{global_x} - int64_t{anchor_x};
    const int64_t rel_iy = int64_t{global_y} - int64_t{anchor_y};
    if (rel_ix < -16777216 || rel_ix > 16777216 || rel_iy < -16777216 || rel_iy > 16777216) {
        return -1;
    }

    const uint64_t geom = read_u64_le(rec);
    const float cx_pos = static_cast<float>(bit_slice(geom, 0u, 12u)) * kCoordStep12;
    const float cy_pos = static_cast<float>(bit_slice(geom, 12u, 12u)) * kCoordStep12;
    const float dir_turns = static_cast<float>(bit_slice(geom, 24u, 10u)) * kUnitStep10;
    const float freq0 = 0.25f + static_cast<float>(bit_slice(geom, 34u, 10u)) * kFreqStep10;
    const float phase_turns = static_cast<float>(bit_slice(geom, 44u, 10u)) * kUnitStep10;
    const float radius = 1.0f + static_cast<float>(bit_slice(geom, 54u, 10u)) * kRadStep10;

    const uint32_t group = rec[14];
    const float freq = freq0 * kOctaveScale[group & 0x3u];
    const float beta_perp = 1.0f + 0.5f * static_cast<float>((group >> 2u) & 0x7u);
    const float beta_sq = beta_perp * beta_perp;

    float uy = 0.0f;
    float ux = 1.0f;
    sincos_turns(dir_turns, uy, ux);
    const float dx = (static_cast<float>(rel_ix + 16) - cx_pos) + subpixel_x;
    const float dy = (static_cast<float>(rel_iy + 16) - cy_pos) + subpixel_y;
    const float dist_sq = dx * dx + dy * dy;
    const float rad_sq = radius * radius;

    out = KernelEval{0.0f, 0.0f, 0.0f, 0.0f, ux, uy};
    if (dist_sq >= rad_sq) {
        return 0;
    }

    const float vx = -uy;
    const float vy = ux;
    const float u_par = dx * ux + dy * uy;
    const float u_perp = dx * vx + dy * vy;
    const float inv_rad_sq = 1.0f / rad_sq;
    const float q = dist_sq * inv_rad_sq;
    const float qa = (u_par * u_par + beta_sq * u_perp * u_perp) * inv_rad_sq;

    const float env = exp_neg(kPi * qa);
    float sin_pi_q = 0.0f;
    float cos_pi_q = 1.0f;
    sincos_turns(0.5f * q, sin_pi_q, cos_pi_q);
    const float hann = 0.5f + 0.5f * cos_pi_q;
    const float win = env * hann;

    const float env_grad_scale = -2.0f * kPi * inv_rad_sq * env;
    const float denv_x = env_grad_scale * (u_par * ux + beta_sq * u_perp * vx);
    const float denv_y = env_grad_scale * (u_par * uy + beta_sq * u_perp * vy);
    const float dhann_scale = -kPi * sin_pi_q * inv_rad_sq;
    const float dwin_x = hann * denv_x + env * (dhann_scale * dx);
    const float dwin_y = hann * denv_y + env * (dhann_scale * dy);

    float s_ang = 0.0f;
    float c_ang = 1.0f;
    sincos_turns(freq * u_par + phase_turns, s_ang, c_ang);
    const float dphase_scale = kTwoPi * freq * win * s_ang;

    out.psi = win * c_ang;
    out.psi_quad = -win * s_ang;
    out.dpsi_dx = c_ang * dwin_x - dphase_scale * ux;
    out.dpsi_dy = c_ang * dwin_y - dphase_scale * uy;
    return 0;
}

struct Mat2D {
    // Column-major layout matching GLSL mat2: col0 = (m00, m01), col1 = (m10, m11).
    double m00, m01, m10, m11;
};

double det2x2(const Mat2D& m) {
    return m.m00 * m.m11 - m.m01 * m.m10;
}

Mat2D inv2x2(const Mat2D& m) {
    const double inv_det = 1.0 / det2x2(m);
    return Mat2D{m.m11 * inv_det, -m.m01 * inv_det, -m.m10 * inv_det, m.m00 * inv_det};
}

Mat2D mul2x2(const Mat2D& a, const Mat2D& b) {
    return Mat2D{
        a.m00 * b.m00 + a.m10 * b.m01,
        a.m01 * b.m00 + a.m11 * b.m01,
        a.m00 * b.m10 + a.m10 * b.m11,
        a.m01 * b.m10 + a.m11 * b.m11,
    };
}

}  // namespace

extern "C" int32_t oegproc_eval_upstream_gabor_impulse(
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
) {
    if (out_value == nullptr || !std::isfinite(a_bandwidth) || a_bandwidth <= 0.0f ||
        !std::isfinite(filter_sigma) || filter_sigma < 0.0f ||
        !std::isfinite(base_freq) || base_freq <= 0.0f ||
        !std::isfinite(mfreq) || mfreq <= 0.0f ||
        !std::isfinite(orientation_rad) || !std::isfinite(phase_turns) ||
        !std::isfinite(delta_x) || !std::isfinite(delta_y)) {
        return -1;
    }

    const double a = static_cast<double>(a_bandwidth);
    const double ainv = 1.0 / a;
    const double ifreq = static_cast<double>(base_freq) * static_cast<double>(mfreq);
    const double mu_x = ifreq * std::cos(static_cast<double>(orientation_rad));
    const double mu_y = ifreq * std::sin(static_cast<double>(orientation_rad));
    const double dx = static_cast<double>(delta_x);
    const double dy = static_cast<double>(delta_y);
    const double phi = static_cast<double>(phase_turns);

    bool has_filter = (filter_sigma > 0.0f) && (jacob_col_major != nullptr);
    Mat2D jacob{0.0, 0.0, 0.0, 0.0};
    if (has_filter) {
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(jacob_col_major[i])) {
                return -1;
            }
        }
        jacob = Mat2D{
            static_cast<double>(jacob_col_major[0]),
            static_cast<double>(jacob_col_major[1]),
            static_cast<double>(jacob_col_major[2]),
            static_cast<double>(jacob_col_major[3]),
        };
        if (std::abs(det2x2(jacob)) <= 1.0e-15) {
            has_filter = false;
        }
    }

    if (!has_filter) {
        // Exact analytical zero-footprint limit of gnoise.glsl (sigma_f_inv = 0 -> filter = I, filt_exp = 0, aps = a^2).
        const double aps = a * a;
        const double env = std::exp(-kPiD * aps * (dx * dx + dy * dy));
        const double osc = std::cos(2.0 * kPiD * (dx * mu_x + dy * mu_y + phi));
        *out_value = static_cast<float>((1.0 / static_cast<double>(mfreq)) * env * osc);
        return 0;
    }

    // Direct transcription of third_party/src/webgl_gabor_noise/gnoise.glsl lines 86-87 and 113-126.
    const Mat2D jacob_t{jacob.m00, jacob.m10, jacob.m01, jacob.m11};
    const Mat2D jjt = mul2x2(jacob, jacob_t);
    const double fs_scale = 4.0 * kPiD * kPiD * static_cast<double>(filter_sigma) * static_cast<double>(filter_sigma);
    const Mat2D sigma_f_inv{jjt.m00 * fs_scale, jjt.m01 * fs_scale, jjt.m10 * fs_scale, jjt.m11 * fs_scale};
    const Mat2D sigma_f = inv2x2(sigma_f_inv);

    const double sg_scale = 2.0 * kPiD * ainv * ainv;
    const Mat2D sigma_g_inv{sg_scale, 0.0, 0.0, sg_scale};
    const Mat2D sigma_g{1.0 / sg_scale, 0.0, 0.0, 1.0 / sg_scale};

    const Mat2D sigma_fg_inv{
        sigma_f_inv.m00 + sigma_g_inv.m00,
        sigma_f_inv.m01 + sigma_g_inv.m01,
        sigma_f_inv.m10 + sigma_g_inv.m10,
        sigma_f_inv.m11 + sigma_g_inv.m11,
    };
    const Mat2D sigma_fg = inv2x2(sigma_fg_inv);
    const Mat2D filter_mat = mul2x2(sigma_fg, sigma_g_inv);
    const Mat2D sigma_f_plus_g{
        sigma_f.m00 + sigma_g.m00,
        sigma_f.m01 + sigma_g.m01,
        sigma_f.m10 + sigma_g.m10,
        sigma_f.m11 + sigma_g.m11,
    };
    const Mat2D sigma_f_plus_g_inv = inv2x2(sigma_f_plus_g);

    const double det_fg = det2x2(sigma_fg);
    if (det_fg <= 0.0) {
        return -2;
    }
    const double aps = 2.0 * kPiD * std::sqrt(det_fg);
    const double filt_scale = aps * ainv * ainv;

    const double smu_x = sigma_f_plus_g_inv.m00 * mu_x + sigma_f_plus_g_inv.m10 * mu_y;
    const double smu_y = sigma_f_plus_g_inv.m01 * mu_x + sigma_f_plus_g_inv.m11 * mu_y;
    const double filt_exp = -0.5 * (mu_x * smu_x + mu_y * smu_y);

    const double fmu_x = filter_mat.m00 * mu_x + filter_mat.m10 * mu_y;
    const double fmu_y = filter_mat.m01 * mu_x + filter_mat.m11 * mu_y;

    const double val = (filt_scale / static_cast<double>(mfreq)) *
                       std::exp(-kPiD * aps * (dx * dx + dy * dy) + filt_exp) *
                       std::cos(2.0 * kPiD * (dx * fmu_x + dy * fmu_y + phi));
    *out_value = static_cast<float>(val);
    return 0;
}

extern "C" int32_t oegproc_eval_phasor16_kernel_grad(
    const uint8_t record16[OEGPROC_PHASOR16_BYTES],
    int32_t anchor_x,
    int32_t anchor_y,
    int32_t global_x,
    int32_t global_y,
    float subpixel_x,
    float subpixel_y,
    float out_val_grad[3]
) {
    if (record16 == nullptr || out_val_grad == nullptr ||
        !std::isfinite(subpixel_x) || !std::isfinite(subpixel_y) ||
        std::abs(subpixel_x) > 16.0f || std::abs(subpixel_y) > 16.0f) {
        return -1;
    }
    KernelEval ev{};
    const int32_t st = eval_record_kernel(
        record16, anchor_x, anchor_y, global_x, global_y, subpixel_x, subpixel_y, ev
    );
    if (st != 0) {
        return st;
    }
    const float a0 = static_cast<float>(static_cast<int8_t>(record16[8])) * (1.0f / 127.0f);
    out_val_grad[0] = a0 * ev.psi;
    out_val_grad[1] = a0 * ev.dpsi_dx;
    out_val_grad[2] = a0 * ev.dpsi_dy;
    return 0;
}

extern "C" int32_t oegproc_eval_phasors16(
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
) {
    if (out_channels == nullptr || count < 0 || count > OEGPROC_PHASOR16_MAX_RECORDS ||
        records_bytes != count * OEGPROC_PHASOR16_BYTES || (count != 0 && records == nullptr) ||
        local_x < -16 || local_x >= 272 || local_y < -16 || local_y >= 272) {
        return -1;
    }
    const int64_t gx64 = int64_t{origin_x} + int64_t{local_x};
    const int64_t gy64 = int64_t{origin_y} + int64_t{local_y};
    if (gx64 < std::numeric_limits<int32_t>::min() || gx64 > std::numeric_limits<int32_t>::max() ||
        gy64 < std::numeric_limits<int32_t>::min() || gy64 > std::numeric_limits<int32_t>::max()) {
        return -1;
    }
    const auto gx = static_cast<int32_t>(gx64);
    const auto gy = static_cast<int32_t>(gy64);

    float acc[OEGPROC_MATERIAL_CHANNELS]{};
    for (int32_t k = 0; k < count; ++k) {
        const uint8_t* rec = records + k * OEGPROC_PHASOR16_BYTES;
        KernelEval ev{};
        const int32_t st = eval_record_kernel(rec, anchor_x, anchor_y, gx, gy, 0.0f, 0.0f, ev);
        if (st != 0) {
            return st;
        }
        const uint32_t chroma_idx = (uint32_t{rec[14]} >> 5u) & 0x7u;
        const float a0 = static_cast<float>(static_cast<int8_t>(rec[8])) * (1.0f / 127.0f);
        const float a1 = static_cast<float>(static_cast<int8_t>(rec[9])) * (1.0f / 127.0f);
        const float a2 = static_cast<float>(static_cast<int8_t>(rec[10])) * (1.0f / 127.0f);
        const float a3 = static_cast<float>(static_cast<int8_t>(rec[11])) * (1.0f / 127.0f);
        const float a4 = static_cast<float>(static_cast<int8_t>(rec[12])) * (1.0f / 127.0f);
        const float a5 = static_cast<float>(static_cast<int8_t>(rec[13])) * (1.0f / 127.0f);

        acc[0] += (a0 * kChromaR[chroma_idx]) * ev.psi;
        acc[1] += (a0 * kChromaG[chroma_idx]) * ev.psi;
        acc[2] += (a0 * kChromaB[chroma_idx]) * ev.psi;

        const float n_wave = ((rec[15] & 1u) != 0u) ? ev.psi_quad : ev.psi;
        acc[3] += (a1 * ev.ux) * n_wave;
        acc[4] += (a1 * ev.uy) * n_wave;
        acc[5] += a2 * ev.psi;
        acc[6] += a3 * ev.psi;
        acc[7] += a4 * ev.psi;
        acc[8] += a5 * ev.psi;
    }

    for (int c = 0; c < OEGPROC_MATERIAL_CHANNELS; ++c) {
        out_channels[c] = acc[c];
    }
    return 0;
}
