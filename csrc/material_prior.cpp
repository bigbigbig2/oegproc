#include "material_operator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

// v1 baseline constants (1,432 B).
constexpr int kV1Channels = 7;
constexpr int kV1Factors = kV1Channels * (kV1Channels + 1) / 2;
constexpr int kV1Bins = 6;
constexpr int kHeaderBytes = 64;
constexpr int kV1BinBytes = 4 * (1 + 2 * kV1Factors);
constexpr int kV1TotalBytes = kHeaderBytes + kV1Bins * kV1BinBytes;

// v2 directional multi-scale GSM tree constants (429,248 B).
constexpr int kV2Archetypes = 32;
constexpr int kV2Scales = 3;
constexpr int kV2DetailDim = 21;
constexpr int kV2TrilCount = kV2DetailDim * (kV2DetailDim + 1) / 2; // 231
constexpr int kV2MatCount = kV2DetailDim * kV2DetailDim;            // 441
constexpr int kV2PriorWeightsOffset = 0;                            // 64 floats
constexpr int kV2GsmOffset = 64;                                    // 384 floats
constexpr int kV2CholOffset = 448;                                  // 22,176 floats
constexpr int kV2PredOffset = 22624;                                // 84,672 floats
constexpr int kV2PayloadFloats = 107296;

constexpr float kLn2 = 0.69314718f;
constexpr float kLn2p5 = 0.91629073f;
constexpr float kWin8[8] = {
    0.19509032f, 0.55557023f, 0.83146961f, 0.98078528f,
    0.98078528f, 0.83146961f, 0.55557023f, 0.19509032f
};
constexpr int32_t kLatticeOx[4] = {0, 4, 1, 5};
constexpr int32_t kLatticeOy[4] = {0, 1, 4, 5};

uint32_t load_le(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}

float load_f32(const uint8_t* p) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bits = load_le(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float payload_f32(const uint8_t* payload_base, int index) {
    return load_f32(payload_base + 4 * index);
}

// Pure IEEE-754 polynomial exp approximation (P_6(v/4))^4 matching WGSL 1:1.
float poly_exp4(float v) {
    const float x = v * 0.25f;
    float p = 1.0f / 720.0f;
    p = p * x + (1.0f / 120.0f);
    p = p * x + (1.0f / 24.0f);
    p = p * x + (1.0f / 6.0f);
    p = p * x + 0.5f;
    p = p * x + 1.0f;
    p = p * x + 1.0f;
    const float p2 = p * p;
    return p2 * p2;
}

float modulate_w0(float w0_base, float z_s) {
    const float w = std::clamp(w0_base, 1e-4f, 1.0f - 1e-4f);
    const float tilt = poly_exp4(1.5f * z_s);
    const float num = w * tilt;
    return num / (num + (1.0f - w));
}

// Authoritative CDF of native hard archetype sampling. Keep the exact
// float32 sequence; offline callers may request the same small table.
// The full client still computes it from the encoded latent and prior.
int32_t micro_prior_v2_cdf(const uint8_t* payload, const float z[64], int32_t rough_bin, float cdf[kV2Archetypes]) {
    float w_sum = 0.0f;
    for (int k = 0; k < kV2Archetypes; ++k) {
        const float pi_k = payload_f32(payload, kV2PriorWeightsOffset + rough_bin * kV2Archetypes + k);
        if (!(pi_k > 0.0f)) return -2;
        w_sum += pi_k * poly_exp4(4.0f * z[k]);
        cdf[k] = w_sum;
    }
    if (!(w_sum > 0.0f) || !std::isfinite(w_sum)) return -2;
    const float inv_w_sum = 1.0f / w_sum;
    for (int k = 0; k < kV2Archetypes; ++k) cdf[k] *= inv_w_sum;
    return 0;
}

uint32_t mix_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint32_t node_hash(uint32_t seed, uint32_t tag, int32_t bx, int32_t by, uint32_t idx) {
    uint32_t h = seed ^ (tag * 0x9e3779b9u);
    h = mix_u32(h ^ static_cast<uint32_t>(bx));
    h = mix_u32(h ^ static_cast<uint32_t>(by));
    return mix_u32(h ^ (idx * 0x85ebca6bu));
}

float uniform_01(uint32_t h) {
    return (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// 4-moment matched standard normal draw using only integer extracts and f32 FMAs.
float normal_draw(uint32_t seed, uint32_t tag, int32_t bx, int32_t by, uint32_t dim_idx) {
    const uint32_t h0 = node_hash(seed, tag, bx, by, 2u * dim_idx);
    const uint32_t h1 = node_hash(seed, tag, bx, by, 2u * dim_idx + 1u);
    const float u0 = (static_cast<float>(static_cast<int32_t>(h0 & 65535u) - 32768) + 0.5f) * (1.0f / 32768.0f);
    const float u1 = (static_cast<float>(static_cast<int32_t>((h0 >> 16) & 65535u) - 32768) + 0.5f) * (1.0f / 32768.0f);
    const float u2 = (static_cast<float>(static_cast<int32_t>(h1 & 65535u) - 32768) + 0.5f) * (1.0f / 32768.0f);
    const float u3 = (static_cast<float>(static_cast<int32_t>((h1 >> 16) & 65535u) - 32768) + 0.5f) * (1.0f / 32768.0f);
    const float s = 0.86602540f * (u0 + u1 + u2 + u3);
    return s * (0.94897168f + 0.01866483f * (s * s));
}

bool valid_v2_header(const uint8_t* bundle, int32_t bundle_bytes) {
    if (!bundle || bundle_bytes != OEGPROC_MICRO_PRIOR_V2_BYTES) {
        return false;
    }
    return std::memcmp(bundle, "OEGPRIOR", 8) == 0 &&
           load_le(bundle + 8) == 0x00040000u &&
           load_le(bundle + 12) == static_cast<uint32_t>(OEGPROC_MICRO_PRIOR_V2_BYTES) &&
           load_le(bundle + 16) == 2u &&
           load_le(bundle + 20) == static_cast<uint32_t>(kV2Archetypes) &&
           load_le(bundle + 24) == static_cast<uint32_t>(kV2Scales) &&
           load_le(bundle + 28) == static_cast<uint32_t>(kV2DetailDim);
}

}  // namespace

extern "C" int32_t oegproc_sample_micro_prior(
    const uint8_t* bundle, int32_t bundle_bytes, int32_t bin,
    float uniform_draw, const float standard_normal[7], float out_coefficient[7]
) {
    if (!bundle || !standard_normal || !out_coefficient || bundle_bytes != kV1TotalBytes ||
        bin < 0 || bin >= kV1Bins || !(uniform_draw >= 0.0f && uniform_draw < 1.0f)) {
        return -1;
    }
    if (std::memcmp(bundle, "OEGPRIOR", 8) != 0 || load_le(bundle + 8) != 0x00040000u ||
        load_le(bundle + 12) != kV1TotalBytes || load_le(bundle + 16) != 1u) {
        return -2;
    }
    const auto* record = bundle + kHeaderBytes + bin * kV1BinBytes;
    const float weight = load_f32(record);
    if (!(weight >= 0.0f && weight <= 1.0f)) {
        return -2;
    }
    const auto* factor = record + 4 + (uniform_draw < weight ? 0 : 4 * kV1Factors);
    float result[kV1Channels]{};
    for (int row = 0; row < kV1Channels; ++row) {
        for (int col = 0; col <= row; ++col, factor += 4) {
            const float value = load_f32(factor);
            if (!std::isfinite(value) || (col == row && !(value > 0.0f))) {
                return -2;
            }
            result[row] += value * standard_normal[col];
        }
        if (!std::isfinite(result[row])) {
            return -1;
        }
    }
    std::memcpy(out_coefficient, result, sizeof(result));
    return 0;
}

extern "C" int32_t oegproc_validate_micro_prior_v2(
    const uint8_t* bundle,
    int32_t bundle_bytes
) {
    if (!valid_v2_header(bundle, bundle_bytes)) {
        return -2;
    }
    const uint8_t* const payload = bundle + kHeaderBytes;
    for (int i = 0; i < kV2PayloadFloats; ++i) {
        if (!std::isfinite(payload_f32(payload, i))) {
            return -2;
        }
    }
    for (int b = 0; b < 2; ++b) {
        float sum = 0.0f;
        for (int k = 0; k < kV2Archetypes; ++k) {
            const float w = payload_f32(payload, kV2PriorWeightsOffset + b * kV2Archetypes + k);
            if (!(w > 0.0f && w <= 1.0f)) {
                return -2;
            }
            sum += w;
        }
        if (!(std::abs(sum - 1.0f) <= 1e-3f)) {
            return -2;
        }
    }
    for (int k = 0; k < kV2Archetypes; ++k) {
        for (int s = 0; s < kV2Scales; ++s) {
            const int gbase = kV2GsmOffset + (k * kV2Scales + s) * 4;
            const float w0 = payload_f32(payload, gbase + 0);
            const float s0 = payload_f32(payload, gbase + 1);
            const float s1 = payload_f32(payload, gbase + 2);
            const float gamma = payload_f32(payload, gbase + 3);
            if (!(w0 > 0.0f && w0 < 1.0f && s0 > 0.0f && s1 > 0.0f && gamma >= 0.0f)) {
                return -2;
            }
            const int cbase = kV2CholOffset + (k * kV2Scales + s) * kV2TrilCount;
            for (int r = 0; r < kV2DetailDim; ++r) {
                const int diag_idx = cbase + (r * (r + 1)) / 2 + r;
                if (!(payload_f32(payload, diag_idx) > 0.0f)) {
                    return -2;
                }
            }
        }
    }
    return 0;
}

// Offline exact hard-selection thresholds; no texture pixels are returned.
// This uses the same CDF and GSM modulation functions as the actual prior.
extern "C" int32_t oegproc_micro_prior_v2_hard_tables_f32(
    const uint8_t* bundle, int32_t bundle_bytes,
    const float latent_f32[64], int32_t rough_bin,
    float out_cdf[32], float out_w0[32*3]) {
    if (!latent_f32 || !out_cdf || !out_w0 || (rough_bin != 0 && rough_bin != 1)) return -1;
    if (!valid_v2_header(bundle, bundle_bytes)) return -2;
    const uint8_t* payload = bundle + kHeaderBytes;
    float z[64]{};
    for (int i = 0; i < 64; ++i) {
        if (!std::isfinite(latent_f32[i])) return -1;
        z[i] = std::clamp(latent_f32[i], -1.0f, 1.0f);
    }
    const int32_t status = micro_prior_v2_cdf(payload, z, rough_bin, out_cdf);
    if (status != 0) return status;
    for (int k = 0; k < kV2Archetypes; ++k) for (int scale = 0; scale < kV2Scales; ++scale) {
        const int gbase = kV2GsmOffset + (k*kV2Scales + scale)*4;
        const float w0 = payload_f32(payload, gbase);
        if (!(w0 > 0.0f && w0 < 1.0f)) return -2;
        out_w0[k*kV2Scales + scale] = modulate_w0(w0,z[58+scale]);
    }
    return 0;
}

extern "C" int32_t oegproc_eval_micro_prior_v2_f32(
    const uint8_t* bundle,
    int32_t bundle_bytes,
    const float latent_f32[OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES],
    uint32_t seed,
    int32_t rough_bin,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x,
    int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
) {
    if (!latent_f32 || !out_channels || (rough_bin != 0 && rough_bin != 1) ||
        local_x < -16 || local_x >= 272 || local_y < -16 || local_y >= 272) {
        return -1;
    }
    if (!valid_v2_header(bundle, bundle_bytes)) {
        return -2;
    }
    const int64_t gx64 = int64_t{origin_x} + local_x;
    const int64_t gy64 = int64_t{origin_y} + local_y;
    constexpr int64_t kCoordFloor = int64_t{std::numeric_limits<int32_t>::min()} + 16;
    constexpr int64_t kCoordCeil = int64_t{std::numeric_limits<int32_t>::max()} - 16;
    if (gx64 < kCoordFloor || gx64 > kCoordCeil || gy64 < kCoordFloor || gy64 > kCoordCeil) {
        return -1;
    }
    const int32_t gx = static_cast<int32_t>(gx64);
    const int32_t gy = static_cast<int32_t>(gy64);
    const uint8_t* const payload = bundle + kHeaderBytes;

    float z[64]{};
    for (int i = 0; i < 64; ++i) {
        if (!std::isfinite(latent_f32[i])) {
            return -1;
        }
        z[i] = std::clamp(latent_f32[i], -1.0f, 1.0f);
    }

    float cdf[kV2Archetypes]{};
    const int32_t cdf_status = micro_prior_v2_cdf(payload, z, rough_bin, cdf);
    if (cdf_status != 0) return cdf_status;

    const float rb_skew = poly_exp4(0.35f * z[63]);
    const float inv_rb_skew = 1.0f / rb_skew;
    float diag_gain[kV2Scales][kV2DetailDim]{};
    for (int s = 0; s < kV2Scales; ++s) {
        float og[3]{};
        for (int o = 0; o < 3; ++o) {
            og[o] = poly_exp4(kLn2 * z[32 + 3 * s + o]);
        }
        float cg5[5]{};
        for (int m = 0; m < 5; ++m) {
            cg5[m] = poly_exp4(kLn2p5 * z[41 + 5 * s + m]);
        }
        const float ch_g[7] = {
            cg5[0] * rb_skew, cg5[0], cg5[0] * inv_rb_skew,
            cg5[1], cg5[2], cg5[3], cg5[4]
        };
        for (int o = 0; o < 3; ++o) {
            for (int c = 0; c < 7; ++c) {
                diag_gain[s][7 * o + c] = og[o] * ch_g[c];
            }
        }
    }
    const float beta0 = 1.0f + 0.5f * z[56];
    const float beta1 = 1.0f + 0.5f * z[57];

    // 2. Compute L2-normalized 4-lattice cycle-spinning window weights (support <= 8 px).
    float wm[4]{};
    float wm_sq_sum = 0.0f;
    for (int m = 0; m < 4; ++m) {
        const uint32_t wx_idx = static_cast<uint32_t>(gx - kLatticeOx[m]) & 7u;
        const uint32_t wy_idx = static_cast<uint32_t>(gy - kLatticeOy[m]) & 7u;
        wm[m] = kWin8[wx_idx] * kWin8[wy_idx];
        wm_sq_sum += wm[m] * wm[m];
    }
    const float inv_wm_norm = 1.0f / std::sqrt(wm_sq_sum);

    float f7[7]{};
    for (int m = 0; m < 4; ++m) {
        const uint32_t mu = static_cast<uint32_t>(m);
        const int32_t sx_coord = gx - kLatticeOx[m];
        const int32_t sy_coord = gy - kLatticeOy[m];
        const int32_t lx = static_cast<int32_t>(static_cast<uint32_t>(sx_coord) & 7u);
        const int32_t ly = static_cast<int32_t>(static_cast<uint32_t>(sy_coord) & 7u);
        const int32_t bx = (sx_coord - lx) / 8;
        const int32_t by = (sy_coord - ly) / 8;

        const int32_t qx = (lx >> 2) & 1;
        const int32_t qy = (ly >> 2) & 1;
        const uint32_t q_id = static_cast<uint32_t>(qy * 2 + qx);
        const int32_t rx = (lx >> 1) & 1;
        const int32_t ry = (ly >> 1) & 1;
        const uint32_t r_id = static_cast<uint32_t>(ry * 2 + rx);
        const int32_t px = lx & 1;
        const int32_t py = ly & 1;

        // Archetype selection at 8x8 root (bx, by).
        const float u_arch = uniform_01(node_hash(seed, mu * 16u + 1u, bx, by, 0u));
        int k = kV2Archetypes - 1;
        for (int cand = 0; cand < kV2Archetypes - 1; ++cand) {
            if (u_arch < cdf[cand]) {
                k = cand;
                break;
            }
        }

        // Scale 0 (8x8 root).
        const int gbase0 = kV2GsmOffset + (k * kV2Scales + 0) * 4;
        const float w0_0 = modulate_w0(payload_f32(payload, gbase0 + 0), z[58]);
        const float u_c0 = uniform_01(node_hash(seed, mu * 16u + 2u, bx, by, 0u));
        const float scale0 = (u_c0 < w0_0) ? payload_f32(payload, gbase0 + 1) : payload_f32(payload, gbase0 + 2);
        float z0[kV2DetailDim]{};
        float e0_sum = 0.0f;
        for (int d = 0; d < kV2DetailDim; ++d) {
            z0[d] = normal_draw(seed, mu * 16u + 3u, bx, by, static_cast<uint32_t>(d));
            e0_sum += z0[d] * z0[d];
        }
        const float e0 = std::min(e0_sum * (1.0f / 21.0f), 16.0f);

        float u0[kV2DetailDim]{};
        const int cbase0 = kV2CholOffset + (k * kV2Scales + 0) * kV2TrilCount;
        int tri0 = cbase0;
        for (int row = 0; row < kV2DetailDim; ++row) {
            float acc = 0.0f;
            for (int col = 0; col <= row; ++col, ++tri0) {
                acc += payload_f32(payload, tri0) * z0[col];
            }
            u0[row] = diag_gain[0][row] * (scale0 * acc);
        }

        // Scale 1 (4x4 child q_id).
        const float psx0 = static_cast<float>(1 - 2 * qx);
        const float psy0 = static_cast<float>(1 - 2 * qy);
        const uint32_t tag1 = mu * 16u + 4u + q_id;
        const int gbase1 = kV2GsmOffset + (k * kV2Scales + 1) * 4;
        const float w0_1 = modulate_w0(payload_f32(payload, gbase1 + 0), z[59]);
        const float u_c1 = uniform_01(node_hash(seed, tag1, bx, by, 100u));
        const float vol1 = std::sqrt(1.0f + std::max(0.0f, payload_f32(payload, gbase1 + 3)) * e0);
        const float scale1 = ((u_c1 < w0_1) ? payload_f32(payload, gbase1 + 1) : payload_f32(payload, gbase1 + 2)) * vol1;

        float z1[kV2DetailDim]{};
        float e1_sum = 0.0f;
        for (int d = 0; d < kV2DetailDim; ++d) {
            z1[d] = normal_draw(seed, tag1, bx, by, static_cast<uint32_t>(d));
            e1_sum += z1[d] * z1[d];
        }
        const float e1 = std::min(e1_sum * (1.0f / 21.0f), 16.0f);

        float u1[kV2DetailDim]{};
        const int pbase0 = kV2PredOffset + (k * 2 + 0) * 3 * kV2MatCount;
        const int cbase1 = kV2CholOffset + (k * kV2Scales + 1) * kV2TrilCount;
        int tri1 = cbase1;
        for (int row = 0; row < kV2DetailDim; ++row) {
            float pred_acc = 0.0f;
            const int r_off = row * kV2DetailDim;
            for (int col = 0; col < kV2DetailDim; ++col) {
                const float m_val = payload_f32(payload, pbase0 + r_off + col) +
                                    psx0 * payload_f32(payload, pbase0 + kV2MatCount + r_off + col) +
                                    psy0 * payload_f32(payload, pbase0 + 2 * kV2MatCount + r_off + col);
                pred_acc += m_val * u0[col];
            }
            float chol_acc = 0.0f;
            for (int col = 0; col <= row; ++col, ++tri1) {
                chol_acc += payload_f32(payload, tri1) * z1[col];
            }
            u1[row] = beta0 * pred_acc + diag_gain[1][row] * (scale1 * chol_acc);
        }

        // Scale 2 (2x2 leaf q_id*4 + r_id).
        const float psx1 = static_cast<float>(1 - 2 * rx);
        const float psy1 = static_cast<float>(1 - 2 * ry);
        const uint32_t tag2 = mu * 256u + 64u + (q_id * 4u + r_id);
        const int gbase2 = kV2GsmOffset + (k * kV2Scales + 2) * 4;
        const float w0_2 = modulate_w0(payload_f32(payload, gbase2 + 0), z[60]);
        const float u_c2 = uniform_01(node_hash(seed, tag2, bx, by, 100u));
        const float vol2 = std::sqrt(1.0f + std::max(0.0f, payload_f32(payload, gbase2 + 3)) * e1);
        const float scale2 = ((u_c2 < w0_2) ? payload_f32(payload, gbase2 + 1) : payload_f32(payload, gbase2 + 2)) * vol2;

        float z2[kV2DetailDim]{};
        for (int d = 0; d < kV2DetailDim; ++d) {
            z2[d] = normal_draw(seed, tag2, bx, by, static_cast<uint32_t>(d));
        }

        float u2[kV2DetailDim]{};
        const int pbase1 = kV2PredOffset + (k * 2 + 1) * 3 * kV2MatCount;
        const int cbase2 = kV2CholOffset + (k * kV2Scales + 2) * kV2TrilCount;
        int tri2 = cbase2;
        for (int row = 0; row < kV2DetailDim; ++row) {
            float pred_acc = 0.0f;
            const int r_off = row * kV2DetailDim;
            for (int col = 0; col < kV2DetailDim; ++col) {
                const float m_val = payload_f32(payload, pbase1 + r_off + col) +
                                    psx1 * payload_f32(payload, pbase1 + kV2MatCount + r_off + col) +
                                    psy1 * payload_f32(payload, pbase1 + 2 * kV2MatCount + r_off + col);
                pred_acc += m_val * u1[col];
            }
            float chol_acc = 0.0f;
            for (int col = 0; col <= row; ++col, ++tri2) {
                chol_acc += payload_f32(payload, tri2) * z2[col];
            }
            u2[row] = beta1 * pred_acc + diag_gain[2][row] * (scale2 * chol_acc);
        }

        const float psx2 = static_cast<float>(1 - 2 * px);
        const float psy2 = static_cast<float>(1 - 2 * py);
        const float psxy0 = psx0 * psy0;
        const float psxy1 = psx1 * psy1;
        const float psxy2 = psx2 * psy2;
        const float w_lat = wm[m] * inv_wm_norm;

        for (int c = 0; c < 7; ++c) {
            const float d0 = psx0 * u0[c] + psy0 * u0[7 + c] + psxy0 * u0[14 + c];
            const float d1 = psx1 * u1[c] + psy1 * u1[7 + c] + psxy1 * u1[14 + c];
            const float d2 = psx2 * u2[c] + psy2 * u2[7 + c] + psxy2 * u2[14 + c];
            f7[c] += w_lat * (0.5f * (d0 + d1 + d2));
        }
    }

    for (int c = 0; c < 7; ++c) {
        if (!std::isfinite(f7[c])) {
            return -2;
        }
        out_channels[c] = f7[c];
    }
    const float luma_micro = (f7[0] + f7[1] + f7[2]) * (1.0f / 3.0f);
    const float gate_signal = 0.5f * luma_micro - 0.5f * f7[6];
    out_channels[7] = (0.25f * z[61]) * gate_signal;
    out_channels[8] = (0.25f * z[62]) * luma_micro;
    return 0;
}

extern "C" int32_t oegproc_eval_micro_prior_v2(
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
) {
    if (!latent_i8) {
        return -1;
    }
    float z[OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES]{};
    for (int i = 0; i < OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES; ++i) {
        z[i] = std::clamp(static_cast<float>(latent_i8[i]) * (1.0f / 127.0f), -1.0f, 1.0f);
    }
    return oegproc_eval_micro_prior_v2_f32(
        bundle, bundle_bytes, z, seed, rough_bin, origin_x, origin_y, local_x, local_y, out_channels
    );
}

extern "C" int32_t oegproc_eval_micro_prior_v2_grid(
    const uint8_t* bundle,
    int32_t bundle_bytes,
    const int8_t latent_i8[OEGPROC_MICRO_PRIOR_V2_LATENT_BYTES],
    uint32_t seed,
    int32_t rough_bin,
    int32_t origin_x,
    int32_t origin_y,
    int32_t local_x0,
    int32_t local_y0,
    int32_t width,
    int32_t height,
    float* out_channels
) {
    if (!latent_i8 || !out_channels || (rough_bin != 0 && rough_bin != 1) ||
        width <= 0 || height <= 0 || width > 288 || height > 288 ||
        local_x0 < -16 || local_x0 + width > 272 ||
        local_y0 < -16 || local_y0 + height > 272) {
        return -1;
    }
    if (!valid_v2_header(bundle, bundle_bytes)) {
        return -2;
    }
    for (int32_t iy = 0; iy < height; ++iy) {
        const int32_t ly = local_y0 + iy;
        for (int32_t ix = 0; ix < width; ++ix) {
            const int32_t lx = local_x0 + ix;
            float* dst = out_channels + (static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(ix)) *
                                            static_cast<std::size_t>(OEGPROC_MATERIAL_CHANNELS);
            const int32_t st = oegproc_eval_micro_prior_v2(
                bundle, bundle_bytes, latent_i8, seed, rough_bin, origin_x, origin_y, lx, ly, dst
            );
            if (st != 0) {
                return st;
            }
        }
    }
    return 0;
}
