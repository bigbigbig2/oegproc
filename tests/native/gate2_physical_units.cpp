#include "material_physical_units.h"
#include "material_operator.h"

#include <array>
#include <cstring>
#include <vector>
#include <cmath>
#include <iostream>

namespace {
double srgb_decode(double s) {
    return s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
}
double srgb_encode(double l) {
    return l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}
}

int main() {
    using oegproc::physical_units::add_linear_rgb_detail;
    using oegproc::physical_units::add_prior_to_height_slope;
    float max_color = 0.0f;
    const std::array<float, 9> bases = {0.0f, 0.01f, 0.04045f, 0.041f, 0.2f, 0.5f, 0.8f, 0.99f, 1.0f};
    const std::array<float, 6> deltas = {-1.2f, -0.07f, 0.0f, 0.003f, 0.05f, 1.2f};
    for (float s : bases) {
        for (float d : deltas) {
            const double expected = srgb_encode(std::clamp(srgb_decode(s) + d, 0.0, 1.0));
            const float error = static_cast<float>(std::abs(add_linear_rgb_detail(s, d) - expected));
            max_color = std::max(max_color, error);
            if (error > 2e-6f) return 1;
        }
    }
    // A linear-light residual of 0.05 must not be treated as an sRGB residual.
    if (std::abs(add_linear_rgb_detail(0.2f, 0.05f) - 0.25f) < 0.02f) return 2;
    for (const float p : {-0.35f, 0.0f, 0.1f, 0.7f}) {
        // At a flat base with no S3 deviation the encoded normal must point
        // in the prior's positive Nxy direction, with unit length.
        const float h = add_prior_to_height_slope(0.0f, 1.0f, p, 0.0f);
        const double n = -static_cast<double>(h) / std::sqrt(1.0 + static_cast<double>(h) * h);
        const double expected = p / std::sqrt(1.0 + static_cast<double>(p) * p);
        if (std::abs(n - expected) > 2e-6) return 3;
    }
    const float h = add_prior_to_height_slope(0.3f, 0.8f, 0.125f, 0.25f);
    if (std::abs(h - (-0.375f - 0.125f + 0.25f)) > 2e-6f) return 4;
    // Integrate the actual DLL, using a small synthetic analytical prior
    // only for this unit test (never a substitute for the frozen trained prior).
    // Runtime C ABI validates header and structural ranges; the production
    // host independently verifies the real bundle's SHA-256.
    if (oegproc_macroblock_b_units_version() != 5u) return 5;
    std::vector<uint8_t> bundle(OEGPROC_MICRO_PRIOR_V2_BYTES, 0u);
    const std::array<uint8_t, 8> magic = {'O','E','G','P','R','I','O','R'};
    std::copy(magic.begin(), magic.end(), bundle.begin());
    const auto put_u32 = [&bundle](std::size_t i, uint32_t value) {
        for (unsigned int b = 0; b < 4u; ++b) bundle[i+b] = static_cast<uint8_t>(value >> (8u*b));
    };
    const auto put_f32 = [&put_u32](std::size_t i, float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put_u32(64u + 4u*i, bits);
    };
    put_u32(8u, 0x00040000u);
    put_u32(12u, OEGPROC_MICRO_PRIOR_V2_BYTES);
    put_u32(16u, 2u);
    put_u32(20u, 32u);
    put_u32(24u, 3u);
    put_u32(28u, 21u);
    for (std::size_t i = 0; i < 64u; ++i) put_f32(i, 1.0f / 32.0f);
    for (std::size_t k = 0; k < 96u; ++k) {
        put_f32(64u+4u*k, 0.5f);
        put_f32(65u+4u*k, 0.35f);
        put_f32(66u+4u*k, 0.5f);
        for (std::size_t r = 0; r < 21u; ++r) put_f32(448u + 231u*k + r*(r+1u)/2u+r, 0.12f);
    }
    if (oegproc_validate_micro_prior_v2(bundle.data(), OEGPROC_MICRO_PRIOR_V2_BYTES) != 0) return 6;
    oegproc_macroblock_b_param_f32 p{};
    p.seed = 19019u;
    p.is_dielectric = 1;
    const std::array<float, 9> base = {0.2f, 0.5f, 0.8f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.5f};
    std::copy(base.begin(), base.end(), p.material_base);
    p.s0_meta[7] = p.s0_meta[10] = p.s0_meta[15] = 1.0f;
    for (int i = 0; i < OEGPROC_BAND32_MAX_GROUPS; ++i) p.band_log_cell[i] = 5;
    for (int i = 0; i < OEGPROC_PHASOR16_MAX_RECORDS; ++i) {
        p.phasor_freq0[i] = p.phasor_radius[i] = p.phasor_beta_perp[i] = 1.0f;
        p.cond_freq[i] = 0.1f;
        p.cond_aspect[i] = 1.0f;
    }
    for (int i = 0; i < OEGPROC_SLOPE_MOMENT16_MAX_RECORDS; ++i) p.mom_weight_q8[i] = 128;
    for (int i = 0; i < OEGPROC_CANONICAL_EDGE_COUNT; ++i) p.edge_log_cell[i] = 5;
    constexpr int side = 8;
    std::array<float, side*side*9> out{};
    if (oegproc_eval_macroblock_b_f32_grid(&p, nullptr, 0, bundle.data(),
             OEGPROC_MICRO_PRIOR_V2_BYTES, 100, 100, side, side, out.data()) != 0) return 7;
    float max_integration = 0.0f;
    float old_code_error = 0.0f;
    for (int y = 0; y < side; ++y) for (int x = 0; x < side; ++x) {
        std::array<float, 9> detail{};
        if (oegproc_eval_micro_prior_v2_f32(bundle.data(), OEGPROC_MICRO_PRIOR_V2_BYTES,
            p.s2_latent, p.seed, p.rough_bin, 0, 0, 100+x, 100+y, detail.data()) != 0) return 8;
        const std::size_t offset = static_cast<std::size_t>(9*(y*side+x));
        for (std::size_t c = 0; c < 3u; ++c) {
            const double reference = srgb_encode(std::clamp(srgb_decode(base[c]) + detail[c], 0.0, 1.0));
            max_integration = std::max(max_integration, static_cast<float>(std::abs(out[offset+c] - reference)));
            old_code_error = std::max(old_code_error, static_cast<float>(std::abs(reference - std::clamp(base[c]+detail[c], 0.0f, 1.0f))));
        }
        const double inv_len = 1.0 / std::sqrt(1.0 + static_cast<double>(detail[3])*detail[3] + static_cast<double>(detail[4])*detail[4]);
        for (std::size_t c = 3; c < 5u; ++c) {
            const double reference = .5 + .5*std::clamp(static_cast<double>(detail[c])*inv_len, -.98, .98);
            max_integration = std::max(max_integration, static_cast<float>(std::abs(out[offset+c] - reference)));
        }
        if (out[offset+7u] != 0.0f) return 9;
    }
    if (max_integration > 2e-6f || old_code_error < .005f) return 10;
    // With a shared prior, 16-pixel strips and 16x16 corner intersections
    // are generated identically from independent macroblock parameters.
    p.enable_s3_halo = 1;
    p.enable_s3_shared_micro = 1;
    p.shared_micro_channel_mask = 0x17fu;  // all but metal
    p.shared_micro_latent[41] = 20;
    oegproc_macroblock_b_param_f32 right = p;
    right.origin_x = 256;
    right.seed ^= 0x12345678u;
    right.header_dc[0] = 0.15f;
    std::array<float, 16*16*9> a{}, b{};
    float lo = 1.0f, hi = 0.0f;
    for (const int y0 : {100, 248}) {
        if (oegproc_eval_macroblock_b_f32_grid(&p, nullptr, 0, bundle.data(),
                OEGPROC_MICRO_PRIOR_V2_BYTES, 248, y0, 16, 16, a.data()) != 0 ||
            oegproc_eval_macroblock_b_f32_grid(&right, nullptr, 0, bundle.data(),
                OEGPROC_MICRO_PRIOR_V2_BYTES, -8, y0, 16, 16, b.data()) != 0) return 11;
        if (a != b) return 12;
        std::array<float, 16*16*9> raw{}, native_shared{};
        if (oegproc_eval_micro_prior_v2_grid(bundle.data(), OEGPROC_MICRO_PRIOR_V2_BYTES,
                p.shared_micro_latent, 0x6a09e667u, 1, 0, 0, 248, y0, 16, 16, raw.data()) != 0 ||
            oegproc_eval_macroblock_b_shared_s3_f32_grid(&p, raw.data(), 248, y0, 16, 16, native_shared.data()) != 0)
            return 14;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float expected = std::clamp(base[i%9u]+native_shared[i],0.0f,1.0f);
            if (expected != a[i]) return 15;
        }
        for (std::size_t i = 0; i < a.size(); i += 9u) {
            lo = std::min(lo, a[i]);
            hi = std::max(hi, a[i]);
        }
    }
    if (hi-lo < 0.005f) return 13;
    std::cout << "Native shared S3 edge/corner: zero float mismatch, nonconstant RGB span " << hi-lo << "\n";
    std::cout << "Native Group B isolated S2 integration: 64 pixels, max error " << max_integration
              << ", prior incorrect code-domain difference " << old_code_error << "\n";
    std::cout << "Group B physical-domain analytical reference: max RGB error " << max_color << "\n";
    return 0;
}
