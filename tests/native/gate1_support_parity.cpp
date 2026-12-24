#include "material_operator.h"
#include "material_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    // 1. Analytic weak-metallic (4/255) rounded-box fixture + 6,400-texel msdfgen f64 vs client f32 parity.
    constexpr int size = 80;
    constexpr float half_straight = 9.0f;
    constexpr float radius = 19.0f;
    constexpr float center = size / 2.0f;
    constexpr float weak = 4.0f / 255.0f;
    auto analytic_distance = [](float x, float y) {
        const float dx = std::abs(x - center) - half_straight;
        const float dy = std::abs(y - center) - half_straight;
        return radius - (std::hypot(std::max(dx, 0.0f), std::max(dy, 0.0f)) +
                         std::min(std::max(dx, dy), 0.0f));
    };

    std::array<float, size * size> source{};
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            source[y * size + x] = weak * std::clamp(0.5f + analytic_distance(float(x), float(y)), 0.0f, 1.0f);
        }
    }

    std::array<uint8_t, OEGPROC_SUPPORT_S0_MAX_BYTES> stream{};
    const int used = oegproc_fit_support_s0(
        source.data(), size, size, weak / 2.0f, 1.5f, 4.0f,
        stream.data(), static_cast<int>(stream.size())
    );
    if (used < 28 || used > 200) {
        std::fprintf(stderr, "unexpected chained rounded-box byte count: %d\n", used);
        return 1;
    }
    const int ring_count = stream[0];
    const int seg_count = stream[1];

    float worst_analytic_dist = 0.0f;
    float min_alignment = 1.0f;
    for (const auto& ray : std::array<std::array<float, 2>, 3>{{{{0.8f, 0.6f}}, {{0.6f, 0.8f}}, {{0.70710678f, 0.70710678f}}}}) {
        for (float offset : {-4.0f, 4.0f}) {
            const float x = center + half_straight + (radius + offset) * ray[0];
            const float y = center + half_straight + (radius + offset) * ray[1];
            float client_out[3]{};
            if (oegproc_eval_support_s0(stream.data(), used, x, y, client_out) != 0 ||
                !(std::abs(client_out[0] - analytic_distance(x, y)) <= 1.5f) ||
                !(-client_out[1] * ray[0] - client_out[2] * ray[1] > 0.9f)) {
                std::fprintf(stderr, "corner probe failed at (%.3f, %.3f): %.4f vs %.4f, grad (%.3f, %.3f)\n",
                             x, y, client_out[0], analytic_distance(x, y), client_out[1], client_out[2]);
                return 2;
            }
            worst_analytic_dist = std::max(worst_analytic_dist, std::abs(client_out[0] - analytic_distance(x, y)));
            min_alignment = std::min(min_alignment, -client_out[1] * ray[0] - client_out[2] * ray[1]);
        }
    }

    // Dense 80x80 grid (including exact integer vertex scanlines + half-texel offsets) client f32 vs msdfgen f64.
    float max_msdfgen_dist_diff = 0.0f;
    float max_msdfgen_grad_diff_far = 0.0f;
    float max_msdfgen_grad_diff_near = 0.0f;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            for (float delta : {0.0f, 0.375f}) {
                float ref_out[3]{};
                float cli_out[3]{};
                const float qx = static_cast<float>(x) + delta;
                const float qy = static_cast<float>(y) + delta;
                if (oegproc_support_s0_eval_msdfgen(stream.data(), used, qx, qy, ref_out) != 0 ||
                    oegproc_eval_support_s0(stream.data(), used, qx, qy, cli_out) != 0) {
                    std::fputs("dense parity evaluation returned non-zero\n", stderr);
                    return 3;
                }
                const float d_err = std::abs(ref_out[0] - cli_out[0]);
                max_msdfgen_dist_diff = std::max(max_msdfgen_dist_diff, d_err);
                const float abs_d = std::abs(ref_out[0]);
                if (abs_d > 1e-4f && abs_d < 7.999f) {
                    if ((ref_out[0] > 0.0f) != (cli_out[0] > 0.0f)) {
                        std::fprintf(stderr, "sign mismatch at (%.3f, %.3f): ref=%.6f cli=%.6f\n",
                                     qx, qy, ref_out[0], cli_out[0]);
                        return 4;
                    }
                    const float g_err = std::max(std::abs(ref_out[1] - cli_out[1]),
                                                 std::abs(ref_out[2] - cli_out[2]));
                    if (abs_d >= 0.1f) {
                        max_msdfgen_grad_diff_far = std::max(max_msdfgen_grad_diff_far, g_err);
                    } else {
                        max_msdfgen_grad_diff_near = std::max(max_msdfgen_grad_diff_near, g_err);
                    }
                }
            }
        }
    }
    // For |d| >= 0.1 px, f32 ULP / |d| <= 3.8e-5; for near-curve 1e-4 < |d| < 0.1 px, f32 ULP / |d| <= 1e-3.
    if (max_msdfgen_dist_diff > 5e-5f || max_msdfgen_grad_diff_far > 1e-4f || max_msdfgen_grad_diff_near > 1e-3f) {
        std::fprintf(stderr, "client vs msdfgen f64 drift too high: dist=%.6g grad_far=%.6g grad_near=%.6g\n",
                     max_msdfgen_dist_diff, max_msdfgen_grad_diff_far, max_msdfgen_grad_diff_near);
        return 5;
    }

    // Check weak metallic preservation inside/outside & empty stream semantics.
    float probe[3]{};
    if (oegproc_eval_support_s0(stream.data(), used, center, center, probe) != 0 || probe[0] != 8.0f ||
        weak * std::clamp(0.5f + probe[0], 0.0f, 1.0f) != weak ||
        oegproc_eval_support_s0(stream.data(), used, 0.0f, 0.0f, probe) != 0 || probe[0] != -8.0f ||
        weak * std::clamp(0.5f + probe[0], 0.0f, 1.0f) != 0.0f ||
        oegproc_eval_support_s0(nullptr, 0, 0.0f, 0.0f, probe) != 0 || probe[0] != -8.0f ||
        oegproc_fit_support_s0(source.data(), size, size, weak / 2.0f, 1.5f, 4.0f, stream.data(), 27) != -2) {
        std::fputs("interior/exterior, empty stream or small-capacity check failed\n", stderr);
        return 6;
    }

    // 2. Multi-ring + washer hole + 18 minor islands + 60 single-pixel quantization noise specks on 256x256.
    constexpr int macro = 256;
    std::vector<float> complex_field(macro * macro, 0.0f);
    // Outer washer (center 70, 70, R_out=42, R_in=18 -> even-odd hole at (70, 70) must be outside!).
    for (int y = 0; y < macro; ++y) {
        for (int x = 0; x < macro; ++x) {
            const float r = std::hypot(float(x - 70), float(y - 70));
            if (r <= 42.0f && r >= 18.0f) {
                complex_field[y * macro + x] = 0.85f;
            }
        }
    }
    // 16 stencil bars (total > 18 rings, exceeding the old 5-ring hard abort AND 12-ring cap to test graceful priority truncation).
    for (int k = 0; k < 16; ++k) {
        const int bx = 135 + (k % 4) * 28;
        const int by = 20 + (k / 4) * 55;
        const int w = 18 - (k % 3) * 3;
        const int h = 22 - (k % 4) * 3;
        for (int y = by; y < by + h && y < macro; ++y) {
            for (int x = bx; x < bx + w && x < macro; ++x) {
                complex_field[y * macro + x] = 0.6f;
            }
        }
    }
    // 60 isolated 1-pixel and 2-pixel quantization noise specks across the block.
    for (int s = 0; s < 60; ++s) {
        const int sx = (s * 37 + 11) % macro;
        const int sy = (s * 53 + 7) % macro;
        if (complex_field[sy * macro + sx] == 0.0f) {
            complex_field[sy * macro + sx] = weak;
        }
    }

    std::array<uint8_t, OEGPROC_SUPPORT_S0_MAX_BYTES> multi_stream{};
    const int multi_bytes = oegproc_fit_support_s0(
        complex_field.data(), macro, macro, weak / 2.0f, 1.5f, 4.0f,
        multi_stream.data(), static_cast<int>(multi_stream.size())
    );
    if (multi_bytes < 44 || multi_bytes > OEGPROC_SUPPORT_S0_MAX_BYTES) {
        std::fprintf(stderr, "multi-ring noisy macroblock fit failed: %d\n", multi_bytes);
        return 7;
    }
    // Verify washer ring interior is positive (+), while washer inner hole center (70, 70) is negative (-)!
    float washer_wall[3]{}, washer_hole[3]{}, ref_hole[3]{};
    if (oegproc_eval_support_s0(multi_stream.data(), multi_bytes, 100.0f, 70.0f, washer_wall) != 0 ||
        !(washer_wall[0] > 4.0f) ||
        oegproc_eval_support_s0(multi_stream.data(), multi_bytes, 70.0f, 70.0f, washer_hole) != 0 ||
        !(washer_hole[0] < -7.0f) ||
        oegproc_support_s0_eval_msdfgen(multi_stream.data(), multi_bytes, 70.0f, 70.0f, ref_hole) != 0 ||
        std::abs(washer_hole[0] - ref_hole[0]) > 1e-4f) {
        std::fprintf(stderr, "washer hole topology failed: wall=%.3f hole=%.3f\n",
                     washer_wall[0], washer_hole[0]);
        return 8;
    }

    // 3. Pure singleton 1-pixel noise and empty fields emit 0 bytes cleanly; corrupted streams are rejected.
    source.fill(0.0f);
    source[25] = weak;
    if (oegproc_fit_support_s0(source.data(), size, size, weak / 2.0f, 1.5f, 4.0f, stream.data(), 320) != 0) {
        std::fputs("singleton noise speck should prune to 0-byte empty macro support\n", stderr);
        return 9;
    }

    auto corrupted = multi_stream;
    corrupted[2] = 1; // Non-zero reserved header flags.
    if (oegproc_eval_support_s0(corrupted.data(), multi_bytes, 10.0f, 10.0f, probe) != -2) {
        std::fputs("corrupted header flags must be rejected\n", stderr);
        return 10;
    }
    corrupted = multi_stream;
    corrupted[multi_bytes - 2] ^= 0x04; // Break quantized ring closure on last segment endpoint.
    if (oegproc_eval_support_s0(corrupted.data(), multi_bytes, 10.0f, 10.0f, probe) != -2 ||
        oegproc_eval_support_s0(multi_stream.data(), multi_bytes - 4, 10.0f, 10.0f, probe) != -2) {
        std::fputs("unclosed ring or truncated byte count must be rejected\n", stderr);
        return 11;
    }

    std::printf(
        "S0 Gate 1A: rounded-box %d rings / %d segs = %d B (vs 320 B legacy); "
        "analytic err %.6g px, grad cos %.6g; msdfgen64 vs client32 max diff %.6g px (grad_far %.6g); "
        "noisy multi-ring+hole %d rings / %d segs = %d B\n",
        ring_count, seg_count, used, worst_analytic_dist, min_alignment,
        max_msdfgen_dist_diff, max_msdfgen_grad_diff_far,
        int(multi_stream[0]), int(multi_stream[1]), multi_bytes
    );
    return 0;
}
