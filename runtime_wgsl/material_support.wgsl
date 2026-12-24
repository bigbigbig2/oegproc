// Client S0 chained quadratic Bezier support evaluator (1:1 parity with csrc/material_support_eval.cpp).
// Host validates header, ring counts, byte length (<= 320 B) and ring closure before dispatch.

const SUPPORT_CLIP_DIST: f32 = 8.0;
const SUPPORT_CLIP_DIST_SQ: f32 = 64.0;
const SUPPORT_Q6_SCALE: f32 = 0.015625;
const SUPPORT_PI: f32 = 3.14159265358979323846;

struct SupportQuadRoots {
    count: i32,
    t0: f32,
    t1: f32,
}

struct SupportCubicRoots {
    count: i32,
    t0: f32,
    t1: f32,
    t2: f32,
}

struct SupportScanHits {
    count: i32,
    x0: f32,
    x1: f32,
}

fn support_lo_i16(word: u32) -> i32 {
    return i32((word & 65535u) ^ 32768u) - 32768;
}

fn support_hi_i16(word: u32) -> i32 {
    return i32(((word >> 16u) & 65535u) ^ 32768u) - 32768;
}

fn support_vec2_q6(word: u32) -> vec2<f32> {
    return vec2<f32>(
        f32(support_lo_i16(word)) * SUPPORT_Q6_SCALE,
        f32(support_hi_i16(word)) * SUPPORT_Q6_SCALE
    );
}

fn support_cbrt_pos(v: f32) -> f32 {
    if (v > 1e-30) {
        return pow(v, 1.0 / 3.0);
    }
    return 0.0;
}

fn support_solve_quadratic(a: f32, b: f32, c: f32) -> SupportQuadRoots {
    var res = SupportQuadRoots(0, 0.0, 0.0);
    if (a == 0.0 || abs(b) > 1e6 * abs(a)) {
        if (b == 0.0) {
            if (c == 0.0) {
                res.count = -1;
            }
            return res;
        }
        res.count = 1;
        res.t0 = -c / b;
        return res;
    }
    let dscr = b * b - 4.0 * a * c;
    if (dscr > 0.0) {
        let s = sqrt(dscr);
        var signed_s = -s;
        if (b >= 0.0) {
            signed_s = s;
        }
        let q = -0.5 * (b + signed_s);
        var r0 = q / a;
        var r1 = -b / a;
        if (q != 0.0) {
            r1 = c / q;
        }
        if (r0 > r1) {
            let tmp = r0;
            r0 = r1;
            r1 = tmp;
        }
        res.count = 2;
        res.t0 = r0;
        res.t1 = r1;
        return res;
    }
    if (dscr == 0.0) {
        res.count = 1;
        res.t0 = -0.5 * b / a;
    }
    return res;
}

fn support_solve_cubic_normed(a_in: f32, b: f32, c: f32) -> SupportCubicRoots {
    var res = SupportCubicRoots(0, 0.0, 0.0, 0.0);
    let a2 = a_in * a_in;
    let q = (a2 - 3.0 * b) * (1.0 / 9.0);
    let r = (a_in * (2.0 * a2 - 9.0 * b) + 27.0 * c) * (1.0 / 54.0);
    let r2 = r * r;
    let q3 = q * q * q;
    let a = a_in * (1.0 / 3.0);
    if (r2 < q3 && q > 0.0) {
        let ratio = clamp(r / sqrt(q3), -1.0, 1.0);
        let theta = acos(ratio);
        let scale = -2.0 * sqrt(q);
        res.count = 3;
        res.t0 = scale * cos(theta * (1.0 / 3.0)) - a;
        res.t1 = scale * cos((theta + 2.0 * SUPPORT_PI) * (1.0 / 3.0)) - a;
        res.t2 = scale * cos((theta - 2.0 * SUPPORT_PI) * (1.0 / 3.0)) - a;
        return res;
    }
    var sign_r = -1.0;
    if (r < 0.0) {
        sign_r = 1.0;
    }
    let disc = max(r2 - q3, 0.0);
    let u = sign_r * support_cbrt_pos(abs(r) + sqrt(disc));
    var v = 0.0;
    if (u != 0.0) {
        v = q / u;
    }
    res.t0 = (u + v) - a;
    if (u == v || abs(u - v) < 1e-6 * abs(u + v)) {
        res.count = 2;
        res.t1 = -0.5 * (u + v) - a;
        return res;
    }
    res.count = 1;
    return res;
}

fn support_scanline_quadratic(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, y: f32) -> SupportScanHits {
    var xs: array<f32, 3>;
    var total: i32 = 0;
    var next_dy: i32 = -1;
    if (y > p0.y) {
        next_dy = 1;
    }
    xs[0] = p0.x;
    if (p0.y == y) {
        if (p0.y < p1.y || (p0.y == p1.y && p0.y < p2.y)) {
            total = total + 1;
        } else {
            next_dy = 1;
        }
    }
    let ab = p1 - p0;
    let br = (p2 - p1) - ab;
    let qr = support_solve_quadratic(br.y, 2.0 * ab.y, p0.y - y);
    var ts: array<f32, 2>;
    ts[0] = qr.t0;
    ts[1] = qr.t1;
    var i: i32 = 0;
    loop {
        if (i >= qr.count || total >= 2) {
            break;
        }
        var ti = ts[i];
        if (ti >= 0.0 && ti <= 1.0) {
            let dfy = 2.0 * (ab.y + ti * br.y);
            if (abs(dfy) > 1e-6) {
                let fy = (p0.y - y) + ti * (2.0 * ab.y + ti * br.y);
                ti = clamp(ti - fy / dfy, 0.0, 1.0);
            }
            xs[total] = p0.x + ti * (2.0 * ab.x + ti * br.x);
            if (f32(next_dy) * (ab.y + ti * br.y) >= 0.0) {
                total = total + 1;
                next_dy = -next_dy;
            }
        }
        i = i + 1;
    }
    if (p2.y == y) {
        if (next_dy > 0 && total > 0) {
            total = total - 1;
            next_dy = -1;
        }
        if ((p2.y < p1.y || (p2.y == p1.y && p2.y < p0.y)) && total < 2) {
            xs[total] = p2.x;
            if (next_dy < 0) {
                total = total + 1;
                next_dy = 1;
            }
        }
    }
    var end_dy: i32 = -1;
    if (y >= p2.y) {
        end_dy = 1;
    }
    if (next_dy != end_dy) {
        if (total > 0) {
            total = total - 1;
        } else {
            if (abs(p2.y - y) < abs(p0.y - y)) {
                xs[total] = p2.x;
            }
            total = total + 1;
        }
    }
    return SupportScanHits(total, xs[0], xs[1]);
}

fn support_polish_t(t_init: f32, qa: vec2<f32>, ab: vec2<f32>, br: vec2<f32>) -> f32 {
    var t = clamp(t_init, 0.0, 1.0);
    for (var step = 0u; step < 2u; step++) {
        let qe = qa + (ab * 2.0 + br * t) * t;
        let d1 = ab + br * t;
        let g = dot(qe, d1);
        let gp = 2.0 * dot(d1, d1) + dot(qe, br);
        if (abs(gp) > 1e-12) {
            t = clamp(t - g / gp, 0.0, 1.0);
        }
    }
    return t;
}

struct MaterialSupportS0 {
    words: array<u32, 80>,
}

fn material_support_s0(stream: MaterialSupportS0, stream_bytes: u32, xy: vec2<f32>) -> vec3<f32> {
    if (stream_bytes == 0u) {
        return vec3<f32>(-SUPPORT_CLIP_DIST, 0.0, 0.0);
    }
    let header = stream.words[0u];
    let ring_count = header & 255u;
    let total_segs = (header >> 8u) & 255u;
    let rings_word_base = 1u;
    let segs_word_base = 1u + 2u * ring_count;

    var best_dist_sq: f32 = SUPPORT_CLIP_DIST_SQ;
    var best_point: vec2<f32> = xy;
    var found: bool = false;
    var inside: bool = false;

    for (var r: u32 = 0u; r < ring_count; r++) {
        let rw0 = stream.words[rings_word_base + 2u * r];
        let rw1 = stream.words[rings_word_base + 2u * r + 1u];
        var p0 = support_vec2_q6(rw0);
        let first_seg = rw1 & 255u;
        let seg_count = (rw1 >> 8u) & 255u;

        for (var s: u32 = 0u; s < seg_count; s++) {
            let sw_idx = segs_word_base + 2u * (first_seg + s);
            let p1 = support_vec2_q6(stream.words[sw_idx]);
            let p2 = support_vec2_q6(stream.words[sw_idx + 1u]);

            let min_y = min(p0.y, min(p1.y, p2.y));
            let max_y = max(p0.y, max(p1.y, p2.y));
            let max_x = max(p0.x, max(p1.x, p2.x));
            if (xy.y >= min_y && xy.y <= max_y && max_x > xy.x) {
                let hits = support_scanline_quadratic(p0, p1, p2, xy.y);
                if (hits.count >= 1 && hits.x0 > xy.x) {
                    inside = !inside;
                }
                if (hits.count >= 2 && hits.x1 > xy.x) {
                    inside = !inside;
                }
            }

            let min_x = min(p0.x, min(p1.x, p2.x));
            let dx_box = max(0.0, max(min_x - xy.x, xy.x - max_x));
            let dy_box = max(0.0, max(min_y - xy.y, xy.y - max_y));
            if (dx_box * dx_box + dy_box * dy_box <= best_dist_sq) {
                let d0 = xy - p0;
                let d0_sq = dot(d0, d0);
                if (d0_sq < best_dist_sq) {
                    best_dist_sq = d0_sq;
                    best_point = p0;
                    found = true;
                }
                let d2 = xy - p2;
                let d2_sq = dot(d2, d2);
                if (d2_sq < best_dist_sq) {
                    best_dist_sq = d2_sq;
                    best_point = p2;
                    found = true;
                }

                let qa = p0 - xy;
                let ab = p1 - p0;
                let br = (p2 - p1) - ab;
                let a = dot(br, br);
                let b = 3.0 * dot(ab, br);
                let c = 2.0 * dot(ab, ab) + dot(qa, br);
                let d = dot(qa, ab);

                var cands: array<f32, 4>;
                var nc: i32 = 0;
                if (a > 1e-12 && abs(b) < 64.0 * a) {
                    let cr = support_solve_cubic_normed(b / a, c / a, d / a);
                    nc = cr.count;
                    cands[0] = cr.t0;
                    cands[1] = cr.t1;
                    cands[2] = cr.t2;
                } else {
                    let qr = support_solve_quadratic(b, c, d);
                    if (qr.count >= 1) {
                        cands[nc] = qr.t0;
                        nc = nc + 1;
                    }
                    if (qr.count >= 2) {
                        cands[nc] = qr.t1;
                        nc = nc + 1;
                    }
                    let chord = p2 - p0;
                    let chord_sq = dot(chord, chord);
                    if (chord_sq > 1e-12) {
                        cands[nc] = dot(xy - p0, chord) / chord_sq;
                        nc = nc + 1;
                    }
                }

                var ci: i32 = 0;
                loop {
                    if (ci >= nc) {
                        break;
                    }
                    let raw_t = cands[ci];
                    if (raw_t > -0.05 && raw_t < 1.05) {
                        let t = support_polish_t(raw_t, qa, ab, br);
                        if (t > 0.0 && t < 1.0) {
                            let pt = mix(mix(p0, p1, t), mix(p1, p2, t), t);
                            let diff = xy - pt;
                            let dist_sq = dot(diff, diff);
                            if (dist_sq < best_dist_sq) {
                                best_dist_sq = dist_sq;
                                best_point = pt;
                                found = true;
                            }
                        }
                    }
                    ci = ci + 1;
                }
            }

            p0 = p2;
        }
    }

    var sign: f32 = -1.0;
    if (inside) {
        sign = 1.0;
    }
    if (!found || best_dist_sq >= SUPPORT_CLIP_DIST_SQ) {
        return vec3<f32>(sign * SUPPORT_CLIP_DIST, 0.0, 0.0);
    }
    let dist = sqrt(best_dist_sq);
    if (dist <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let inv = sign / dist;
    return vec3<f32>(sign * dist, (xy.x - best_point.x) * inv, (xy.y - best_point.y) * inv);
}
