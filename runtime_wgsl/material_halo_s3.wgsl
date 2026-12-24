// Gate 1C S3 8x16 B slope-moment LEAN covariance recovery & 4x32 B canonical edge/corner 32 px Halo synthesis.

struct MaterialSlopeMoment16 {
    words: array<u32, 4>,
}

struct MaterialCanonicalEdge32 {
    words: array<u32, 8>,
}

const S3_PI: f32 = 3.14159265358979323846;
const S3_TWO_PI: f32 = 6.28318530717958647692;
const S3_TURNS_PER_UNIT: f32 = 1.0 / 65536.0;

const S3_DIR_COS16: array<f32, 16> = array<f32, 16>(
    1.0, 0.92387953, 0.70710678, 0.38268343,
    0.0, -0.38268343, -0.70710678, -0.92387953,
    -1.0, -0.92387953, -0.70710678, -0.38268343,
    0.0, 0.38268343, 0.70710678, 0.92387953
);
const S3_DIR_SIN16: array<f32, 16> = array<f32, 16>(
    0.0, 0.38268343, 0.70710678, 0.92387953,
    1.0, 0.92387953, 0.70710678, 0.38268343,
    0.0, -0.38268343, -0.70710678, -0.92387953,
    -1.0, -0.92387953, -0.70710678, -0.38268343
);
const S3_BASE_KX16: array<i32, 16> = array<i32, 16>(
    512, 473, 362, 196, 0, -196, -362, -473,
    -512, -473, -362, -196, 0, 196, 362, 473
);
const S3_BASE_KY16: array<i32, 16> = array<i32, 16>(
    0, 196, 362, 473, 512, 473, 362, 196,
    0, -196, -362, -473, -512, -473, -362, -196
);

fn s3_signed16(u: u32) -> i32 {
    return i32((u & 65535u) ^ 32768u) - 32768;
}

fn s3_signed8(u: u32) -> i32 {
    return i32((u & 255u) ^ 128u) - 128;
}

fn s3_signed4(u: u32) -> i32 {
    return i32((u & 15u) ^ 8u) - 8;
}

fn s3_hermite01(t: f32) -> f32 {
    let c = clamp(t, 0.0, 1.0);
    return (c * c) * (3.0 - 2.0 * c);
}

fn s3_lattice_val(seed: u32, x: i32, y: i32) -> f32 {
    var hash = (seed ^ (bitcast<u32>(x) * 501125321u) ^ (bitcast<u32>(y) * 1136930381u)) * 0x27d4eb2du;
    hash *= hash;
    hash ^= hash << 19u;
    return f32(bitcast<i32>(hash)) * (1.0 / 2147483648.0);
}

fn s3_phase_perturbation(seed: u32, xy: vec2<i32>, log_cell: u32) -> f32 {
    let cell = 1u << log_cell;
    let rem = vec2<i32>(bitcast<vec2<u32>>(xy) & vec2<u32>(cell - 1u));
    let idx = (xy - rem) / vec2<i32>(i32(cell));
    let sx = s3_hermite01(f32(rem.x) / f32(cell));
    let sy = s3_hermite01(f32(rem.y) / f32(cell));
    let v00 = s3_lattice_val(seed, idx.x, idx.y);
    let v10 = s3_lattice_val(seed, idx.x + 1, idx.y);
    let v01 = s3_lattice_val(seed, idx.x, idx.y + 1);
    let v11 = s3_lattice_val(seed, idx.x + 1, idx.y + 1);
    let row0 = v00 + (v10 - v00) * sx;
    let row1 = v01 + (v11 - v01) * sx;
    return row0 + (row1 - row0) * sy;
}

fn s3_lobe_weight(
    cx_q8: u32,
    cy_q8: u32,
    region_spec: u32,
    weight_q8: u32,
    local_xy: vec2<f32>,
    s0_sdf: f32
) -> f32 {
    let base_w = f32(weight_q8) * (1.0 / 255.0);
    let mode = region_spec & 3u;
    if (mode == 0u) {
        let atten = (region_spec >> 2u) & 63u;
        return base_w / (1.0 + 0.125 * f32(atten));
    }
    if (mode == 1u) {
        let d0 = -4.0 + f32((region_spec >> 2u) & 31u) * (8.0 / 31.0);
        var half_w = 1.0;
        if ((region_spec & 128u) != 0u) {
            half_w = 2.0;
        }
        let t = abs(s0_sdf - d0) / half_w;
        if (t >= 1.0) {
            return 0.0;
        }
        return base_w * (0.5 + 0.5 * cos(S3_PI * t));
    }
    if (mode == 2u) {
        let width = 1.0 + 0.25 * f32((region_spec >> 2u) & 31u);
        var signed_d = s0_sdf;
        if ((region_spec & 128u) != 0u) {
            signed_d = -s0_sdf;
        }
        return base_w * s3_hermite01(0.5 + 0.5 * (signed_d / width));
    }
    let cx = -16.0 + f32(cx_q8) * (288.0 / 255.0);
    let cy = -16.0 + f32(cy_q8) * (288.0 / 255.0);
    let rad = 4.0 + 2.0 * f32((region_spec >> 2u) & 63u);
    let dx = local_xy.x - cx;
    let dy = local_xy.y - cy;
    let q = (dx * dx + dy * dy) / (rad * rad);
    if (q >= 1.0) {
        return 0.0;
    }
    return base_w * (0.5 + 0.5 * cos(S3_PI * q));
}

fn s3_project_psd(s_xx: f32, s_xy: f32, s_yy: f32) -> vec3<f32> {
    let tr = 0.5 * (s_xx + s_yy);
    let diff = 0.5 * (s_xx - s_yy);
    let radius = sqrt(diff * diff + s_xy * s_xy);
    let l_max = max(tr + radius, 0.0);
    let l_min = max(tr - radius, 0.0);
    if (radius <= 1.0e-12) {
        let iso = max(tr, 0.0);
        return vec3<f32>(iso, 0.0, iso);
    }
    let avg_new = 0.5 * (l_max + l_min);
    let scale = (0.5 * (l_max - l_min)) / radius;
    return vec3<f32>(avg_new + scale * diff, scale * s_xy, avg_new - scale * diff);
}

fn material_eval_slope_moment_finalize(
    w_sum: f32,
    acc_mu: vec2<f32>,
    acc_m: vec3<f32>,
    acc_k_rough: f32,
    base_roughness: f32,
    frame_q: vec4<f32>
) -> array<f32, 5> {
    var mu_x = 0.0;
    var mu_y = 0.0;
    var m_xx = 0.0;
    var m_xy = 0.0;
    var m_yy = 0.0;
    var k_rough = 1.0;

    if (w_sum > 1.0e-7) {
        let inv_w = 1.0 / w_sum;
        mu_x = acc_mu.x * inv_w;
        mu_y = acc_mu.y * inv_w;
        m_xx = acc_m.x * inv_w;
        m_xy = acc_m.y * inv_w;
        m_yy = acc_m.z * inv_w;
        k_rough = acc_k_rough * inv_w;
    }

    let q00 = frame_q.x;
    let q01 = frame_q.y;
    let q10 = frame_q.z;
    let q11 = frame_q.w;

    let t_mu_x = q00 * mu_x + q01 * mu_y;
    let t_mu_y = q10 * mu_x + q11 * mu_y;

    let mq00 = m_xx * q00 + m_xy * q01;
    let mq01 = m_xx * q10 + m_xy * q11;
    let mq10 = m_xy * q00 + m_yy * q01;
    let mq11 = m_xy * q10 + m_yy * q11;

    let t_m_xx = q00 * mq00 + q01 * mq10;
    let t_m_xy = q00 * mq01 + q01 * mq11;
    let t_m_yy = q10 * mq01 + q11 * mq11;

    let psd = s3_project_psd(
        t_m_xx - t_mu_x * t_mu_x,
        t_m_xy - t_mu_x * t_mu_y,
        t_m_yy - t_mu_y * t_mu_y
    );
    let r2 = base_roughness * base_roughness;
    let rough_var = k_rough * (r2 * r2);

    var out_m: array<f32, 5>;
    out_m[0] = t_mu_x;
    out_m[1] = t_mu_y;
    out_m[2] = psd.x + rough_var;
    out_m[3] = psd.y;
    out_m[4] = psd.z + rough_var;
    return out_m;
}

fn s3_eval_edge_interior16(edge: MaterialCanonicalEdge32, gxy: vec2<i32>) -> array<f32, 9> {
    let seed = edge.words[0];
    let kx_u16 = edge.words[1] & 65535u;
    let ky_u16 = edge.words[1] >> 16u;
    let ph_u16 = edge.words[2] & 65535u;
    let log_cell = (edge.words[2] >> 16u) & 255u;
    let warp = ((edge.words[2] >> 24u) & 255u) * 64u;

    let mod_phase = (bitcast<u32>(gxy.x) * kx_u16 + bitcast<u32>(gxy.y) * ky_u16 + ph_u16) & 65535u;
    var pert = 0.0;
    if (warp != 0u) {
        pert = s3_phase_perturbation(seed, gxy, log_cell);
    }
    let ang = S3_TWO_PI * ((f32(mod_phase) + f32(warp) * pert) * S3_TURNS_PER_UNIT);
    let carrier = cos(ang);
    let quad = -sin(ang);

    let kxf = f32(s3_signed16(kx_u16));
    let kyf = f32(s3_signed16(ky_u16));
    let klen = sqrt(kxf * kxf + kyf * kyf);
    var ux = 1.0;
    var uy = 0.0;
    if (klen > 0.0) {
        ux = kxf / klen;
        uy = kyf / klen;
    }

    let w3 = edge.words[3];
    let luma = f32(s3_signed8(w3 & 255u)) * (1.0 / 127.0);
    let nrm = f32(s3_signed8((w3 >> 8u) & 255u)) * (1.0 / 127.0);
    let b14 = (w3 >> 16u) & 255u;
    let b15 = (w3 >> 24u) & 255u;
    let ao = f32(s3_signed4(b14 & 15u)) * (1.0 / 7.0);
    let rough = f32(s3_signed4(b14 >> 4u)) * (1.0 / 7.0);
    let metal = f32(s3_signed4(b15 & 15u)) * (1.0 / 7.0);
    let aux = f32(s3_signed4(b15 >> 4u)) * (1.0 / 7.0);

    var ch: array<f32, 9>;
    ch[0] = luma * carrier;
    ch[1] = luma * carrier;
    ch[2] = luma * carrier;
    ch[3] = (nrm * ux) * quad;
    ch[4] = (nrm * uy) * quad;
    ch[5] = ao * carrier;
    ch[6] = rough * carrier;
    ch[7] = metal * carrier;
    ch[8] = aux * carrier;
    return ch;
}

fn s3_eval_corner8(seed: u32, packed_tail: u32, gxy: vec2<i32>) -> array<f32, 9> {
    let c4 = packed_tail & 255u;
    let c5 = (packed_tail >> 8u) & 255u;
    let c6 = (packed_tail >> 16u) & 255u;
    let c7 = (packed_tail >> 24u) & 255u;

    let dir_idx = c4 & 15u;
    let freq_step = i32((c4 >> 4u) & 15u) + 1;
    let kx_u16 = bitcast<u32>(S3_BASE_KX16[dir_idx] * freq_step) & 65535u;
    let ky_u16 = bitcast<u32>(S3_BASE_KY16[dir_idx] * freq_step) & 65535u;
    let ph_u16 = (c5 & 15u) * 4096u;
    let warp = ((c5 >> 4u) & 15u) * 512u;

    let mod_phase = (bitcast<u32>(gxy.x) * kx_u16 + bitcast<u32>(gxy.y) * ky_u16 + ph_u16) & 65535u;
    var pert = 0.0;
    if (warp != 0u) {
        pert = s3_phase_perturbation(seed, gxy, 4u);
    }
    let ang = S3_TWO_PI * ((f32(mod_phase) + f32(warp) * pert) * S3_TURNS_PER_UNIT);
    let carrier = cos(ang);
    let quad = -sin(ang);

    let luma = f32(s3_signed8(c6)) * (1.0 / 127.0);
    let pbr = f32(s3_signed4(c7 & 15u)) * (1.0 / 7.0);
    let metal = f32(s3_signed4(c7 >> 4u)) * (1.0 / 7.0);

    var ch: array<f32, 9>;
    ch[0] = luma * carrier;
    ch[1] = luma * carrier;
    ch[2] = luma * carrier;
    ch[3] = (pbr * S3_DIR_COS16[dir_idx]) * quad;
    ch[4] = (pbr * S3_DIR_SIN16[dir_idx]) * quad;
    ch[5] = (0.5 * pbr) * carrier;
    ch[6] = (-0.5 * pbr) * carrier;
    ch[7] = metal * carrier;
    ch[8] = 0.0;
    return ch;
}

fn s3_halo_weight(offset_from_boundary: i32) -> f32 {
    let rad = abs(f32(offset_from_boundary) + 0.5);
    if (rad <= 16.0) {
        return 1.0;
    }
    if (rad >= 32.0) {
        return 0.0;
    }
    return s3_hermite01((32.0 - rad) * (1.0 / 16.0));
}

fn material_eval_canonical_halo_s3(
    west: MaterialCanonicalEdge32,
    east: MaterialCanonicalEdge32,
    north: MaterialCanonicalEdge32,
    south: MaterialCanonicalEdge32,
    origin_xy: vec2<i32>,
    local_xy: vec2<i32>,
    interior: array<f32, 9>
) -> array<f32, 9> {
    let use_east = local_xy.x >= 128;
    let use_south = local_xy.y >= 128;
    var off_x = local_xy.x;
    if (use_east) {
        off_x = local_xy.x - 256;
    }
    var off_y = local_xy.y;
    if (use_south) {
        off_y = local_xy.y - 256;
    }

    let wx = s3_halo_weight(off_x);
    let wy = s3_halo_weight(off_y);
    if (wx == 0.0 && wy == 0.0) {
        return interior;
    }

    let gxy = origin_xy + local_xy;
    var edge_v = west;
    if (use_east) {
        edge_v = east;
    }
    var edge_h = north;
    if (use_south) {
        edge_h = south;
    }
    var c_seed = edge_v.words[4];
    var c_tail = edge_v.words[5];
    if (use_south) {
        c_seed = edge_v.words[6];
        c_tail = edge_v.words[7];
    }

    var f_corner: array<f32, 9>;
    if (wx > 0.0 && wy > 0.0) {
        f_corner = s3_eval_corner8(c_seed, c_tail, gxy);
        if (wx == 1.0 && wy == 1.0) {
            return f_corner;
        }
    }

    var f_ev: array<f32, 9>;
    if (wx > 0.0 && wy < 1.0) {
        f_ev = s3_eval_edge_interior16(edge_v, gxy);
        if (wx == 1.0) {
            var out_v: array<f32, 9>;
            for (var c = 0u; c < 9u; c++) {
                out_v[c] = (1.0 - wy) * f_ev[c] + wy * f_corner[c];
            }
            return out_v;
        }
    }

    var f_eh: array<f32, 9>;
    if (wy > 0.0 && wx < 1.0) {
        f_eh = s3_eval_edge_interior16(edge_h, gxy);
        if (wy == 1.0) {
            var out_h: array<f32, 9>;
            for (var c = 0u; c < 9u; c++) {
                out_h[c] = (1.0 - wx) * f_eh[c] + wx * f_corner[c];
            }
            return out_h;
        }
    }

    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;
    var out_all: array<f32, 9>;
    for (var c = 0u; c < 9u; c++) {
        out_all[c] = w00 * interior[c] + w10 * f_ev[c] + w01 * f_eh[c] + w11 * f_corner[c];
    }
    return out_all;
}
