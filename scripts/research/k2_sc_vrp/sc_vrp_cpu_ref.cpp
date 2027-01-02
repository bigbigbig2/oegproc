// Zero-PyTorch C++20 reference macroblock synthesizer for OEG-PROC SC-VRP (v4/v5 waffle-free pyramid).
// Exact 1:1 mirror of sc_vrp_numpy.forward_window_numpy & WebGPU WGSL compute pipeline on 288x288 -> 272x272.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define OEG_EXPORT extern "C" __declspec(dllexport)
#else
#define OEG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kPyrCh = 14;
constexpr int kZ4Ch = 2;
constexpr int kZ8Ch = 4;
constexpr int kMesoCh = 8;

struct OctaveSpec {
    int octave;
    int b00, b01, b10, b11;
};

constexpr OctaveSpec kRotatedOctaves[4] = {
    {3, 15, 7, -7, 15},
    {4, 13, -9, 9, 13},
    {5, 14, 11, -11, 14},
    {6, 15, -4, 4, 15},
};

inline int32_t floordiv_pos(int32_t n, int32_t d) {
    int32_t q = n / d;
    int32_t r = n - q * d;
    return (r < 0) ? (q - 1) : q;
}

inline int32_t floormod_pos(int32_t n, int32_t d) {
    int32_t r = n % d;
    return (r < 0) ? (r + d) : r;
}

inline int32_t pcg3d_u16(int32_t rx, int32_t ry, uint32_t seed) {
    uint32_t v0 = static_cast<uint32_t>(rx);
    uint32_t v1 = static_cast<uint32_t>(ry);
    uint32_t v2 = seed;
    v0 = v0 * 1664525u + 1013904223u;
    v1 = v1 * 1664525u + 1013904223u;
    v2 = v2 * 1664525u + 1013904223u;
    v0 = v0 + v1 * v2;
    v1 = v1 + v2 * v0;
    v2 = v2 + v0 * v1;
    v0 ^= (v0 >> 16u);
    v1 ^= (v1 >> 16u);
    v2 ^= (v2 >> 16u);
    v0 = v0 + v1 * v2;
    v1 = v1 + v2 * v0;
    v2 = v2 + v0 * v1;
    return static_cast<int32_t>(v0 >> 16u);
}

inline void eval_rotated_pcg_pixel(
    int32_t gx_coord,
    int32_t gy_coord,
    int32_t h_full,
    int32_t w_full,
    const uint32_t seeds[4],
    const float pcg_scales[4],
    float out12[12]
) {
    const int32_t xs = floormod_pos(gx_coord, w_full);
    const int32_t ys = floormod_pos(gy_coord, h_full);
    const int32_t p2x = 2 * xs + 1 - w_full;
    const int32_t p2y = 2 * ys + 1 - h_full;
    const int32_t sx_scale = w_full / 2048;
    const int32_t sy_scale = h_full / 2048;

    for (int idx = 0; idx < 4; ++idx) {
        const auto& sp = kRotatedOctaves[idx];
        const uint32_t seed = seeds[idx];
        const float sc = pcg_scales[idx];
        const int32_t shift = 1 << sp.octave;
        const int32_t num0 = (sp.b00 * p2x + sp.b01 * p2y) * shift;
        const int32_t num1 = (sp.b10 * p2x + sp.b11 * p2y) * shift;

        const int32_t a = (sp.b00 * sx_scale) * shift;
        const int32_t h = (sp.b01 * sy_scale) * shift;
        const int32_t j = (sp.b10 * sx_scale) * shift;
        const int32_t d = (sp.b11 * sy_scale) * shift;
        const int32_t det = a * d - h * j;

        const int32_t low0 = floordiv_pos(num0 - 2048, 4096);
        const int32_t low1 = floordiv_pos(num1 - 2048, 4096);
        const int32_t fx = num0 - 2048 - low0 * 4096;
        const int32_t fy = num1 - 2048 - low1 * 4096;

        auto corner = [&](int32_t k0, int32_t k1) -> int32_t {
            int32_t q0 = floordiv_pos(d * k0 - h * k1, det);
            int32_t q1 = floordiv_pos(a * k1 - j * k0, det);
            int32_t r0 = k0 - (a * q0 + h * q1);
            int32_t r1 = k1 - (j * q0 + d * q1);
            return pcg3d_u16(r0, r1, seed);
        };

        const int32_t v00 = corner(low0, low1);
        const int32_t v10 = corner(low0 + 1, low1);
        const int32_t v01 = corner(low0, low1 + 1);
        const int32_t v11 = corner(low0 + 1, low1 + 1);

        const int32_t top = (v00 * (4096 - fx) + v10 * fx + 2048) >> 12;
        const int32_t bot = (v01 * (4096 - fx) + v11 * fx + 2048) >> 12;
        const int32_t bilin = (top * (4096 - fy) + bot * fy + 2048) >> 12;

        const int32_t dn0 = (v10 - v00) * (4096 - fy) + (v11 - v01) * fy;
        const int32_t dn1 = (v01 - v00) * (4096 - fx) + (v11 - v10) * fx;
        const int32_t sg0 = (dn0 > 0) ? 1 : ((dn0 < 0) ? -1 : 0);
        const int32_t sg1 = (dn1 > 0) ? 1 : ((dn1 < 0) ? -1 : 0);
        const int32_t dg0 = sg0 * ((std::abs(dn0) + 2048) / 4096);
        const int32_t dg1 = sg1 * ((std::abs(dn1) + 2048) / 4096);

        constexpr float kInv20 = 1.0f / 1048576.0f;
        constexpr float kInv16 = 1.0f / 65536.0f;
        float nat0 = std::clamp(static_cast<float>(dg0 * sp.b00 + dg1 * sp.b10) * kInv20, -1.0f, 1.0f);
        float nat1 = std::clamp(static_cast<float>(dg0 * sp.b01 + dg1 * sp.b11) * kInv20, -1.0f, 1.0f);
        float centered = static_cast<float>(2 * bilin - 65536) * kInv16;
        out12[idx * 3 + 0] = centered * sc;
        out12[idx * 3 + 1] = nat0 * sc;
        out12[idx * 3 + 2] = nat1 * sc;
    }
}

inline float hard_gelu(float x) {
    float g = std::clamp(0.30f * x + 0.5f, 0.0f, 1.0f);
    return x * g;
}

inline float leaky_hard_sigmoid(float x) {
    return std::clamp(x + 0.5f, 0.0f, 1.0f);
}

inline float silu_fn(float x) {
    float xc = std::clamp(x, -40.0f, 40.0f);
    return x / (1.0f + std::exp(-xc));
}

inline float linear_to_srgb(float lin) {
    float x = std::clamp(lin, 0.0f, 1.0f);
    if (x <= 0.0031308f) {
        return 12.92f * x;
    }
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

}  // namespace

OEG_EXPORT int sc_vrp_eval_wafflefree_window_f32(
    int32_t body_ch,
    int32_t render_ch,
    int32_t bottleneck_ch,
    int32_t fine_ch,
    int32_t h_out,
    int32_t w_out,
    int32_t x0,
    int32_t y0,
    int32_t h_full,
    int32_t w_full,
    const uint32_t* seeds4,
    const float* pcg_scales4,
    const uint8_t* const_mask9,
    const float* const_values9,
    const float* ranges_lo7,
    const float* ranges_hi7,
    const float* feat14,          // (14, h4+4, w4+4)
    const float* all_weights_f32, // packed ordered_tensor_map() FP16->FP32
    int32_t has_alpha_mask,       // 1 if exact 1-bit alpha_mask_bits overrides channel 8, else 0
    const uint32_t* alpha_mask_bits, // packed 1-bit plane of (h_out * w_out + 31) / 32 u32 words (or nullptr)
    float* out_hwc9               // (h_out, w_out, 9) signed native F32
) {
    if (h_out <= 0 || w_out <= 0 || (h_out % 4) != 0 || (w_out % 4) != 0) {
        return -1;
    }
    bool all_const = true;
    for (int c = 0; c < 9; ++c) {
        if (!const_mask9[c]) all_const = false;
    }
    if (all_const) {
        for (int p = 0; p < h_out * w_out; ++p) {
            std::memcpy(out_hwc9 + p * 9, const_values9, 9 * sizeof(float));
        }
        return 0;
    }

    const int h4 = h_out / 4;
    const int w4 = w_out / 4;
    const int fh = h4 + 4;
    const int fw = w4 + 4;
    const int bh = h4 + 2;
    const int bw = w4 + 2;

    // Unpack weight pointers in exact ordered_tensor_map() order for is_v4=true
    const float* ptr = all_weights_f32;
    auto take = [&](size_t n) -> const float* {
        const float* p = ptr;
        ptr += n;
        return p;
    };

    const float* up0_w = take(static_cast<size_t>(body_ch) * kPyrCh);
    const float* up0_b = take(body_ch);
    const float* dcb1_w = take(static_cast<size_t>(body_ch) * body_ch);
    const float* dcb1_b = take(body_ch);
    const float* dcb2_w = take(static_cast<size_t>(body_ch) * 9);
    const float* dcb2_b = take(body_ch);
    const float* dcb3_w = take(static_cast<size_t>(body_ch) * body_ch);
    const float* dcb3_b = take(body_ch);
    const float* dcb4_w = take(static_cast<size_t>(body_ch * 2) * body_ch);
    const float* dcb4_b = take(body_ch * 2);
    const float* dcb5_w = take(static_cast<size_t>(body_ch) * (body_ch * 2));
    const float* dcb5_b = take(body_ch);
    const float* lat_up_w = take(static_cast<size_t>(bottleneck_ch * 16) * kZ4Ch);
    const float* in_proj_w = take(static_cast<size_t>(render_ch) * bottleneck_ch);
    const float* cond_proj_w = take(static_cast<size_t>(render_ch) * body_ch);
    const float* cond_proj_b = take(render_ch);
    const float* adaln_w = take(static_cast<size_t>(3 * render_ch) * render_ch);
    const float* adaln_b = take(3 * render_ch);
    const float* mlp0_w = take(static_cast<size_t>(render_ch) * render_ch);
    const float* mlp0_b = take(render_ch);
    const float* mlp2_w = take(static_cast<size_t>(render_ch) * render_ch);
    const float* mlp2_b = take(render_ch);
    const float* pcg_w = take(static_cast<size_t>(12) * render_ch);
    const float* pcg_b = take(12);
    const float* fine_in_w = take(static_cast<size_t>(fine_ch) * (render_ch + 12));
    const float* fine_in_b = take(fine_ch);
    const float* fine_dw_w = take(static_cast<size_t>(fine_ch) * 9);
    const float* fine_dw_b = take(fine_ch);
    const float* head_w = take(static_cast<size_t>(10) * fine_ch);
    const float* head_b = take(10);
    const float* skip_w = take(static_cast<size_t>(10) * kMesoCh);

    // 1. /4 Body: up0 + DCB + cond_4
    std::vector<float> b0(static_cast<size_t>(body_ch) * fh * fw);
    std::vector<float> d1(static_cast<size_t>(body_ch) * fh * fw);
    for (int y = 0; y < fh; ++y) {
        for (int x = 0; x < fw; ++x) {
            const int idx = y * fw + x;
            for (int oc = 0; oc < body_ch; ++oc) {
                float s = up0_b[oc];
                for (int ic = 0; ic < kPyrCh; ++ic) {
                    s += up0_w[oc * kPyrCh + ic] * feat14[ic * fh * fw + idx];
                }
                b0[oc * fh * fw + idx] = s;
            }
            for (int oc = 0; oc < body_ch; ++oc) {
                float s = dcb1_b[oc];
                for (int ic = 0; ic < body_ch; ++ic) {
                    s += dcb1_w[oc * body_ch + ic] * b0[ic * fh * fw + idx];
                }
                d1[oc * fh * fw + idx] = s;
            }
        }
    }

    std::vector<float> cond_4(static_cast<size_t>(render_ch) * bh * bw);
    std::vector<float> d2_vec(body_ch);
    std::vector<float> body_vec(body_ch);
    std::vector<float> ffn_h(body_ch * 2);
    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            for (int c = 0; c < body_ch; ++c) {
                float s = dcb2_b[c];
                const float* kw = dcb2_w + c * 9;
                const float* plane = d1.data() + c * fh * fw;
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        s += plane[(y + ky) * fw + (x + kx)] * kw[ky * 3 + kx];
                    }
                }
                d2_vec[c] = hard_gelu(s);
            }
            for (int oc = 0; oc < body_ch; ++oc) {
                float s = dcb3_b[oc];
                for (int ic = 0; ic < body_ch; ++ic) {
                    s += dcb3_w[oc * body_ch + ic] * d2_vec[ic];
                }
                body_vec[oc] = b0[oc * fh * fw + (y + 1) * fw + (x + 1)] + s;
            }
            for (int hc = 0; hc < body_ch * 2; ++hc) {
                float s = dcb4_b[hc];
                for (int ic = 0; ic < body_ch; ++ic) {
                    s += dcb4_w[hc * body_ch + ic] * body_vec[ic];
                }
                ffn_h[hc] = hard_gelu(s);
            }
            for (int oc = 0; oc < body_ch; ++oc) {
                float s = dcb5_b[oc];
                for (int hc = 0; hc < body_ch * 2; ++hc) {
                    s += dcb5_w[oc * (body_ch * 2) + hc] * ffn_h[hc];
                }
                body_vec[oc] += s;
            }
            const int bidx = y * bw + x;
            for (int rc = 0; rc < render_ch; ++rc) {
                float s = cond_proj_b[rc];
                for (int ic = 0; ic < body_ch; ++ic) {
                    s += cond_proj_w[rc * body_ch + ic] * body_vec[ic];
                }
                cond_4[rc * bh * bw + bidx] = s;
            }
        }
    }

    // 2. Fused native-pixel pass on (h_out+4, w_out+4) covering [x0-2, x0+w_out+2) -> f_in (fine_ch, h_out+4, w_out+4)
    const int ph = h_out + 4;
    const int pw = w_out + 4;
    std::vector<float> f_in(static_cast<size_t>(fine_ch) * ph * pw);
    std::vector<float> cond_px(render_ch);
    std::vector<float> silu_cond(render_ch);
    std::vector<float> x_px(render_ch);
    std::vector<float> res_px(render_ch);
    std::vector<float> mlp_h(render_ch);
    std::vector<float> cat_px(render_ch + 12);

    for (int py = 0; py < ph; ++py) {
        const int uy_c = py + 2;
        const int nyc = 2 * uy_c - 3;
        const int cy0 = floordiv_pos(nyc, 8);
        const int cy1 = cy0 + 1;
        const float cwy1 = static_cast<float>(floormod_pos(nyc, 8)) * 0.125f;
        const float cwy0 = 1.0f - cwy1;
        const int z4_cy = uy_c / 4;
        const int sub_y = uy_c % 4;

        for (int px = 0; px < pw; ++px) {
            const int ux_c = px + 2;
            const int nxc = 2 * ux_c - 3;
            const int cx0 = floordiv_pos(nxc, 8);
            const int cx1 = cx0 + 1;
            const float cwx1 = static_cast<float>(floormod_pos(nxc, 8)) * 0.125f;
            const float cwx0 = 1.0f - cwx1;

            for (int rc = 0; rc < render_ch; ++rc) {
                const float* cp = cond_4.data() + rc * bh * bw;
                float top = cp[cy0 * bw + cx0] * cwx0 + cp[cy0 * bw + cx1] * cwx1;
                float bot = cp[cy1 * bw + cx0] * cwx0 + cp[cy1 * bw + cx1] * cwx1;
                float cv = top * cwy0 + bot * cwy1;
                cond_px[rc] = cv;
                silu_cond[rc] = silu_fn(cv);
            }

            // PixelShuffle(4) of zero-bias Z4 contour renderer at (uy_c, ux_c)
            const int z4_cx = ux_c / 4;
            const int sub_x = ux_c % 4;
            const int z4_idx = (z4_cy + 1) * fw + (z4_cx + 1);
            const float z4_0 = feat14[0 * fh * fw + z4_idx];
            const float z4_1 = feat14[1 * fh * fw + z4_idx];
            float lat_bot[32];
            for (int bc = 0; bc < bottleneck_ch; ++bc) {
                int shuf_c = bc * 16 + sub_y * 4 + sub_x;
                lat_bot[bc] = lat_up_w[shuf_c * 2 + 0] * z4_0 + lat_up_w[shuf_c * 2 + 1] * z4_1;
            }
            for (int rc = 0; rc < render_ch; ++rc) {
                float s = 0.0f;
                for (int bc = 0; bc < bottleneck_ch; ++bc) {
                    s += in_proj_w[rc * bottleneck_ch + bc] * lat_bot[bc];
                }
                x_px[rc] = s;
            }

            // AdaLN modulation + MLP
            float gates[64];
            for (int rc = 0; rc < render_ch; ++rc) {
                float sh = adaln_b[rc];
                float sc = adaln_b[render_ch + rc];
                float gt = adaln_b[2 * render_ch + rc];
                for (int ic = 0; ic < render_ch; ++ic) {
                    float sc_in = silu_cond[ic];
                    sh += adaln_w[rc * render_ch + ic] * sc_in;
                    sc += adaln_w[(render_ch + rc) * render_ch + ic] * sc_in;
                    gt += adaln_w[(2 * render_ch + rc) * render_ch + ic] * sc_in;
                }
                res_px[rc] = x_px[rc] * leaky_hard_sigmoid(sc) + sh;
                gates[rc] = leaky_hard_sigmoid(gt);
            }
            for (int rc = 0; rc < render_ch; ++rc) {
                float s = mlp0_b[rc];
                for (int ic = 0; ic < render_ch; ++ic) {
                    s += mlp0_w[rc * render_ch + ic] * res_px[ic];
                }
                mlp_h[rc] = silu_fn(s);
            }
            for (int rc = 0; rc < render_ch; ++rc) {
                float s = mlp2_b[rc];
                for (int ic = 0; ic < render_ch; ++ic) {
                    s += mlp2_w[rc * render_ch + ic] * mlp_h[ic];
                }
                cat_px[rc] = x_px[rc] + gates[rc] * s;
            }

            // Inline Rotated PCG3D at exact global native coordinate (x0 - 2 + px, y0 - 2 + py)
            float pcg12[12];
            eval_rotated_pcg_pixel(x0 - 2 + px, y0 - 2 + py, h_full, w_full, seeds4, pcg_scales4, pcg12);
            for (int gc = 0; gc < 12; ++gc) {
                float s = pcg_b[gc];
                for (int ic = 0; ic < render_ch; ++ic) {
                    s += pcg_w[gc * render_ch + ic] * cond_px[ic];
                }
                cat_px[render_ch + gc] = leaky_hard_sigmoid(s) * pcg12[gc];
            }

            const int pidx = py * pw + px;
            for (int fc = 0; fc < fine_ch; ++fc) {
                float s = fine_in_b[fc];
                for (int ic = 0; ic < render_ch + 12; ++ic) {
                    s += fine_in_w[fc * (render_ch + 12) + ic] * cat_px[ic];
                }
                f_in[fc * ph * pw + pidx] = s;
            }
        }
    }

    // 3. fine_dw valid 3x3 + head + dyadic bilinear Z16 direct_skip on (h_out+2, w_out+2)
    const int rh = h_out + 2;
    const int rw = w_out + 2;
    std::vector<float> raw10(static_cast<size_t>(10) * rh * rw);
    std::vector<float> f_feat(fine_ch);
    float meso8_px[kMesoCh];

    for (int ry = 0; ry < rh; ++ry) {
        const int uy_m = ry + 7;
        const int nym = 2 * uy_m - 3;
        const int jy0 = floordiv_pos(nym, 8);
        const int jy1 = jy0 + 1;
        const float mwy1 = static_cast<float>(floormod_pos(nym, 8)) * 0.125f;
        const float mwy0 = 1.0f - mwy1;

        for (int rx = 0; rx < rw; ++rx) {
            for (int fc = 0; fc < fine_ch; ++fc) {
                float s = fine_dw_b[fc];
                const float* kw = fine_dw_w + fc * 9;
                const float* fp = f_in.data() + fc * ph * pw;
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        s += fp[(ry + ky) * pw + (rx + kx)] * kw[ky * 3 + kx];
                    }
                }
                f_feat[fc] = fp[(ry + 1) * pw + (rx + 1)] + hard_gelu(s);
            }

            const int ux_m = rx + 7;
            const int nxm = 2 * ux_m - 3;
            const int jx0 = floordiv_pos(nxm, 8);
            const int jx1 = jx0 + 1;
            const float mwx1 = static_cast<float>(floormod_pos(nxm, 8)) * 0.125f;
            const float mwx0 = 1.0f - mwx1;

            for (int mc = 0; mc < kMesoCh; ++mc) {
                const float* mp = feat14 + (kZ4Ch + kZ8Ch + mc) * fh * fw;
                float top = mp[jy0 * fw + jx0] * mwx0 + mp[jy0 * fw + jx1] * mwx1;
                float bot = mp[jy1 * fw + jx0] * mwx0 + mp[jy1 * fw + jx1] * mwx1;
                meso8_px[mc] = top * mwy0 + bot * mwy1;
            }

            const int ridx = ry * rw + rx;
            for (int oc = 0; oc < 10; ++oc) {
                float s = head_b[oc];
                for (int fc = 0; fc < fine_ch; ++fc) {
                    s += head_w[oc * fine_ch + fc] * f_feat[fc];
                }
                for (int mc = 0; mc < kMesoCh; ++mc) {
                    s += skip_w[oc * kMesoCh + mc] * meso8_px[mc];
                }
                raw10[oc * rh * rw + ridx] = s;
            }
        }
    }

    // 4. 1-px central diff on dh + coupled slope normal & bounded physical scalar head -> (h_out, w_out, 9)
    const float* dh_plane = raw10.data();
    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            const int cidx = (oy + 1) * rw + (ox + 1);
            const float gx = 0.5f * (dh_plane[(oy + 1) * rw + (ox + 2)] - dh_plane[(oy + 1) * rw + ox]);
            const float gy = 0.5f * (dh_plane[(oy + 2) * rw + (ox + 1)] - dh_plane[oy * rw + (ox + 1)]);
            const float sx = 2.5f * raw10[1 * rh * rw + cidx] + 3.0f * gx;
            const float sy = 2.5f * raw10[2 * rh * rw + cidx] + 3.0f * gy;
            const float inv_len = 1.0f / std::sqrt(1.0f + sx * sx + sy * sy);

            float phys7[7];
            for (int sc = 0; sc < 7; ++sc) {
                float rs = std::clamp(4.0f * raw10[(3 + sc) * rh * rw + cidx], -40.0f, 40.0f);
                float u = 1.0f / (1.0f + std::exp(-rs));
                phys7[sc] = ranges_lo7[sc] + (ranges_hi7[sc] - ranges_lo7[sc]) * u;
            }

            float* dst = out_hwc9 + (oy * w_out + ox) * 9;
            dst[0] = linear_to_srgb(phys7[0]);
            dst[1] = linear_to_srgb(phys7[1]);
            dst[2] = linear_to_srgb(phys7[2]);
            dst[3] = -sx * inv_len;
            dst[4] = -sy * inv_len;
            dst[5] = phys7[3];
            dst[6] = phys7[4];
            dst[7] = phys7[5];
            dst[8] = phys7[6];
            for (int c = 0; c < 9; ++c) {
                if (const_mask9[c]) {
                    dst[c] = const_values9[c];
                }
            }
            if (has_alpha_mask != 0 && alpha_mask_bits != nullptr) {
                const int pbit = oy * w_out + ox;
                dst[8] = ((alpha_mask_bits[pbit >> 5] >> (pbit & 31)) & 1u) ? 1.0f : 0.0f;
            }
        }
    }
    return 0;
}
