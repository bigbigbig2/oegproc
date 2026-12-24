#include "material_operator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr float kClipDistance = 8.0f;
constexpr float kClipDistanceSq = kClipDistance * kClipDistance;
constexpr float kQ6Scale = 0.015625f; // Exact 1/64 px binary fraction.
constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x;
    float y;
};

Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }

float dot2(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
Vec2 mix2(Vec2 a, Vec2 b, float t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}; }

uint32_t read_u16_le(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8);
}

int32_t decode_i16(const uint8_t* p) {
    const uint32_t u = read_u16_le(p);
    return static_cast<int32_t>(u ^ 32768u) - 32768;
}

float q6_to_f32(int32_t q) {
    return static_cast<float>(q) * kQ6Scale;
}

float safe_cbrt_pos(float v) {
    return v > 1e-30f ? std::pow(v, 1.0f / 3.0f) : 0.0f;
}

// Stable Citardauq quadratic solver matching runtime_wgsl/material_support.wgsl.
int solve_quadratic_f32(float out_t[2], float a, float b, float c) {
    if (a == 0.0f || std::abs(b) > 1e6f * std::abs(a)) {
        if (b == 0.0f) {
            return c == 0.0f ? -1 : 0;
        }
        out_t[0] = -c / b;
        return 1;
    }
    const float dscr = b * b - 4.0f * a * c;
    if (dscr > 0.0f) {
        const float s = std::sqrt(dscr);
        const float q = -0.5f * (b + (b >= 0.0f ? s : -s));
        float r0 = q / a;
        float r1 = (q != 0.0f) ? (c / q) : (-b / a);
        if (r0 > r1) {
            std::swap(r0, r1);
        }
        out_t[0] = r0;
        out_t[1] = r1;
        return 2;
    }
    if (dscr == 0.0f) {
        out_t[0] = -0.5f * b / a;
        return 1;
    }
    return 0;
}

int solve_cubic_normed_f32(float out_t[3], float a_in, float b, float c) {
    const float a2 = a_in * a_in;
    float q = (a2 - 3.0f * b) * (1.0f / 9.0f);
    const float r = (a_in * (2.0f * a2 - 9.0f * b) + 27.0f * c) * (1.0f / 54.0f);
    const float r2 = r * r;
    const float q3 = q * q * q;
    const float a = a_in * (1.0f / 3.0f);
    if (r2 < q3 && q > 0.0f) {
        const float ratio = std::clamp(r / std::sqrt(q3), -1.0f, 1.0f);
        const float theta = std::acos(ratio);
        const float scale = -2.0f * std::sqrt(q);
        out_t[0] = scale * std::cos(theta * (1.0f / 3.0f)) - a;
        out_t[1] = scale * std::cos((theta + 2.0f * kPi) * (1.0f / 3.0f)) - a;
        out_t[2] = scale * std::cos((theta - 2.0f * kPi) * (1.0f / 3.0f)) - a;
        return 3;
    }
    const float sign_r = (r < 0.0f) ? 1.0f : -1.0f;
    const float disc = std::max(r2 - q3, 0.0f);
    const float u = sign_r * safe_cbrt_pos(std::abs(r) + std::sqrt(disc));
    const float v = (u == 0.0f) ? 0.0f : (q / u);
    out_t[0] = (u + v) - a;
    if (u == v || std::abs(u - v) < 1e-6f * std::abs(u + v)) {
        out_t[1] = -0.5f * (u + v) - a;
        return 2;
    }
    return 1;
}

// Port of msdfgen v1.13 QuadraticSegment::scanlineIntersections with 1-step y polish.
int scanline_quadratic_f32(Vec2 p0, Vec2 p1, Vec2 p2, float y, float out_x[3]) {
    int total = 0;
    int next_dy = (y > p0.y) ? 1 : -1;
    out_x[0] = p0.x;
    if (p0.y == y) {
        if (p0.y < p1.y || (p0.y == p1.y && p0.y < p2.y)) {
            ++total;
        } else {
            next_dy = 1;
        }
    }
    const Vec2 ab = p1 - p0;
    const Vec2 br = (p2 - p1) - ab;
    float t[2]{};
    const int solutions = solve_quadratic_f32(t, br.y, 2.0f * ab.y, p0.y - y);
    for (int i = 0; i < solutions && total < 2; ++i) {
        if (t[i] >= 0.0f && t[i] <= 1.0f) {
            float ti = t[i];
            const float dfy = 2.0f * (ab.y + ti * br.y);
            if (std::abs(dfy) > 1e-6f) {
                const float fy = (p0.y - y) + ti * (2.0f * ab.y + ti * br.y);
                ti = std::clamp(ti - fy / dfy, 0.0f, 1.0f);
            }
            out_x[total] = p0.x + ti * (2.0f * ab.x + ti * br.x);
            if (static_cast<float>(next_dy) * (ab.y + ti * br.y) >= 0.0f) {
                ++total;
                next_dy = -next_dy;
            }
        }
    }
    if (p2.y == y) {
        if (next_dy > 0 && total > 0) {
            --total;
            next_dy = -1;
        }
        if ((p2.y < p1.y || (p2.y == p1.y && p2.y < p0.y)) && total < 2) {
            out_x[total] = p2.x;
            if (next_dy < 0) {
                ++total;
                next_dy = 1;
            }
        }
    }
    if (next_dy != ((y >= p2.y) ? 1 : -1)) {
        if (total > 0) {
            --total;
        } else {
            if (std::abs(p2.y - y) < std::abs(p0.y - y)) {
                out_x[total] = p2.x;
            }
            ++total;
        }
    }
    return total;
}

void update_closest_quadratic_f32(
    Vec2 q, Vec2 p0, Vec2 p1, Vec2 p2,
    float& best_dist_sq, Vec2& best_point, bool& found
) {
    const float min_x = std::min(p0.x, std::min(p1.x, p2.x));
    const float max_x = std::max(p0.x, std::max(p1.x, p2.x));
    const float min_y = std::min(p0.y, std::min(p1.y, p2.y));
    const float max_y = std::max(p0.y, std::max(p1.y, p2.y));
    const float dx_box = std::max(0.0f, std::max(min_x - q.x, q.x - max_x));
    const float dy_box = std::max(0.0f, std::max(min_y - q.y, q.y - max_y));
    if (dx_box * dx_box + dy_box * dy_box > best_dist_sq) {
        return;
    }

    const float d0_sq = dot2(q - p0, q - p0);
    if (d0_sq < best_dist_sq) {
        best_dist_sq = d0_sq;
        best_point = p0;
        found = true;
    }
    const float d2_sq = dot2(q - p2, q - p2);
    if (d2_sq < best_dist_sq) {
        best_dist_sq = d2_sq;
        best_point = p2;
        found = true;
    }

    const Vec2 qa = p0 - q;
    const Vec2 ab = p1 - p0;
    const Vec2 br = (p2 - p1) - ab;
    const float a = dot2(br, br);
    const float b = 3.0f * dot2(ab, br);
    const float c = 2.0f * dot2(ab, ab) + dot2(qa, br);
    const float d = dot2(qa, ab);

    float cands[4]{};
    int nc = 0;
    if (a > 1e-12f && std::abs(b) < 64.0f * a) {
        nc = solve_cubic_normed_f32(cands, b / a, c / a, d / a);
    } else {
        float qroots[2]{};
        const int qn = solve_quadratic_f32(qroots, b, c, d);
        for (int i = 0; i < qn; ++i) {
            cands[nc++] = qroots[i];
        }
        const Vec2 chord = p2 - p0;
        const float chord_sq = dot2(chord, chord);
        if (chord_sq > 1e-12f) {
            cands[nc++] = dot2(q - p0, chord) / chord_sq;
        }
    }

    for (int i = 0; i < nc; ++i) {
        if (!(cands[i] > -0.05f && cands[i] < 1.05f)) {
            continue;
        }
        float t = std::clamp(cands[i], 0.0f, 1.0f);
        for (int step = 0; step < 2; ++step) {
            const Vec2 qe = qa + (ab * 2.0f + br * t) * t;
            const Vec2 d1 = ab + br * t;
            const float g = dot2(qe, d1);
            const float gp = 2.0f * dot2(d1, d1) + dot2(qe, br);
            if (std::abs(gp) > 1e-12f) {
                t = std::clamp(t - g / gp, 0.0f, 1.0f);
            }
        }
        if (t > 0.0f && t < 1.0f) {
            const Vec2 pt = mix2(mix2(p0, p1, t), mix2(p1, p2, t), t);
            const float dist_sq = dot2(q - pt, q - pt);
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_point = pt;
                found = true;
            }
        }
    }
}

int32_t validate_support_s0_stream(const uint8_t* stream, int32_t stream_bytes) {
    if (stream_bytes < 0 || stream_bytes > OEGPROC_SUPPORT_S0_MAX_BYTES) {
        return -1;
    }
    if (stream_bytes == 0) {
        return 0;
    }
    if (!stream || stream_bytes < 28 || (stream_bytes & 3) != 0) {
        return -2;
    }

    const int32_t ring_count = stream[0];
    const int32_t total_segs = stream[1];
    if (ring_count < 1 || ring_count > OEGPROC_SUPPORT_S0_MAX_RINGS ||
        total_segs < 2 || total_segs > OEGPROC_SUPPORT_S0_MAX_SEGS ||
        stream[2] != 0 || stream[3] != 0 ||
        stream_bytes != 4 + 8 * ring_count + 8 * total_segs) {
        return -2;
    }

    const uint8_t* const rings_base = stream + 4;
    const uint8_t* const segs_base = rings_base + 8 * ring_count;

    // Validate complete topology and quantized ring closure prior to evaluation.
    int32_t expected_seg = 0;
    for (int32_t r = 0; r < ring_count; ++r) {
        const uint8_t* const rh = rings_base + 8 * r;
        const int32_t sx_q6 = decode_i16(rh);
        const int32_t sy_q6 = decode_i16(rh + 2);
        const int32_t first_seg = rh[4];
        const int32_t seg_count = rh[5];
        if (first_seg != expected_seg || seg_count < 2 ||
            first_seg + seg_count > total_segs || rh[6] != 0 || rh[7] != 0) {
            return -2;
        }
        int32_t px_q6 = sx_q6;
        int32_t py_q6 = sy_q6;
        for (int32_t s = 0; s < seg_count; ++s) {
            const uint8_t* const sh = segs_base + 8 * (first_seg + s);
            const int32_t cx_q6 = decode_i16(sh);
            const int32_t cy_q6 = decode_i16(sh + 2);
            const int32_t ex_q6 = decode_i16(sh + 4);
            const int32_t ey_q6 = decode_i16(sh + 6);
            if (px_q6 == ex_q6 && py_q6 == ey_q6 && px_q6 == cx_q6 && py_q6 == cy_q6) {
                return -2;
            }
            px_q6 = ex_q6;
            py_q6 = ey_q6;
        }
        if (px_q6 != sx_q6 || py_q6 != sy_q6) {
            return -2;
        }
        expected_seg += seg_count;
    }
    return expected_seg == total_segs ? 0 : -2;
}

void eval_validated_support_s0_point(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
) {
    if (stream_bytes == 0) {
        out_distance_gradient[0] = -kClipDistance;
        out_distance_gradient[1] = 0.0f;
        out_distance_gradient[2] = 0.0f;
        return;
    }

    const int32_t ring_count = stream[0];
    const uint8_t* const rings_base = stream + 4;
    const uint8_t* const segs_base = rings_base + 8 * ring_count;

    const Vec2 query{x, y};
    float best_dist_sq = kClipDistanceSq;
    Vec2 best_point{x, y};
    bool found = false;
    bool inside = false;

    for (int32_t r = 0; r < ring_count; ++r) {
        const uint8_t* const rh = rings_base + 8 * r;
        Vec2 p0{q6_to_f32(decode_i16(rh)), q6_to_f32(decode_i16(rh + 2))};
        const int32_t first_seg = rh[4];
        const int32_t seg_count = rh[5];
        for (int32_t s = 0; s < seg_count; ++s) {
            const uint8_t* const sh = segs_base + 8 * (first_seg + s);
            const Vec2 p1{q6_to_f32(decode_i16(sh)), q6_to_f32(decode_i16(sh + 2))};
            const Vec2 p2{q6_to_f32(decode_i16(sh + 4)), q6_to_f32(decode_i16(sh + 6))};

            const float min_y = std::min(p0.y, std::min(p1.y, p2.y));
            const float max_y = std::max(p0.y, std::max(p1.y, p2.y));
            const float max_x = std::max(p0.x, std::max(p1.x, p2.x));
            if (y >= min_y && y <= max_y && max_x > x) {
                float crossings[3]{};
                const int hits = scanline_quadratic_f32(p0, p1, p2, y, crossings);
                for (int k = 0; k < hits; ++k) {
                    if (crossings[k] > x) {
                        inside = !inside;
                    }
                }
            }

            update_closest_quadratic_f32(query, p0, p1, p2, best_dist_sq, best_point, found);
            p0 = p2;
        }
    }

    const float sign = inside ? 1.0f : -1.0f;
    if (!found || best_dist_sq >= kClipDistanceSq) {
        out_distance_gradient[0] = sign * kClipDistance;
        out_distance_gradient[1] = 0.0f;
        out_distance_gradient[2] = 0.0f;
        return;
    }
    const float dist = std::sqrt(best_dist_sq);
    if (dist <= 1e-12f) {
        out_distance_gradient[0] = 0.0f;
        out_distance_gradient[1] = 0.0f;
        out_distance_gradient[2] = 0.0f;
        return;
    }
    const float inv = sign / dist;
    out_distance_gradient[0] = sign * dist;
    out_distance_gradient[1] = (x - best_point.x) * inv;
    out_distance_gradient[2] = (y - best_point.y) * inv;
}

}  // namespace

extern "C" int32_t oegproc_eval_support_s0(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
) {
    if (!out_distance_gradient || !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }
    const int32_t st = validate_support_s0_stream(stream, stream_bytes);
    if (st != 0) {
        return st;
    }
    eval_validated_support_s0_point(stream, stream_bytes, x, y, out_distance_gradient);
    return 0;
}

extern "C" int32_t oegproc_eval_support_s0_grid(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x0,
    float y0,
    float step_x,
    float step_y,
    int32_t width,
    int32_t height,
    float* out_d_gx_gy
) {
    if (!out_d_gx_gy || width <= 0 || height <= 0 || width > 1024 || height > 1024 ||
        !std::isfinite(x0) || !std::isfinite(y0) ||
        !std::isfinite(step_x) || !std::isfinite(step_y)) {
        return -1;
    }
    const int32_t st = validate_support_s0_stream(stream, stream_bytes);
    if (st != 0) {
        return st;
    }
    for (int32_t iy = 0; iy < height; ++iy) {
        const float y = y0 + static_cast<float>(iy) * step_y;
        if (!std::isfinite(y)) {
            return -1;
        }
        for (int32_t ix = 0; ix < width; ++ix) {
            const float x = x0 + static_cast<float>(ix) * step_x;
            if (!std::isfinite(x)) {
                return -1;
            }
            eval_validated_support_s0_point(
                stream,
                stream_bytes,
                x,
                y,
                out_d_gx_gy + (static_cast<std::size_t>(iy) * static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(ix)) * 3u
            );
        }
    }
    return 0;
}
