// Client Gate 1B S2 directional multi-scale MatSynth micro-prior evaluator (1:1 parity with csrc/material_prior.cpp).
// Host verifies OEGPRIOR v2 header and SHA-256 before uploading the 107,296-float payload table.

const PRIOR_V2_ARCHETYPES: u32 = 32u;
const PRIOR_V2_SCALES: u32 = 3u;
const PRIOR_V2_DIM: u32 = 21u;
const PRIOR_V2_TRIL: u32 = 231u;
const PRIOR_V2_MAT: u32 = 441u;

const PRIOR_V2_WEIGHTS_OFF: u32 = 0u;
const PRIOR_V2_GSM_OFF: u32 = 64u;
const PRIOR_V2_CHOL_OFF: u32 = 448u;
const PRIOR_V2_PRED_OFF: u32 = 22624u;

const PRIOR_LN2: f32 = 0.69314718;
const PRIOR_LN2P5: f32 = 0.91629073;

struct MaterialLatent64 {
    words: array<u32, 16>,
}

fn prior_latent_byte(lat: MaterialLatent64, idx: u32) -> f32 {
    let shift = (idx & 3u) * 8u;
    let raw = (lat.words[idx >> 2u] >> shift) & 255u;
    let signed_val = i32(raw ^ 128u) - 128;
    return clamp(f32(signed_val) * (1.0 / 127.0), -1.0, 1.0);
}

fn prior_poly_exp4(v: f32) -> f32 {
    let x = v * 0.25;
    var p: f32 = 1.0 / 720.0;
    p = p * x + (1.0 / 120.0);
    p = p * x + (1.0 / 24.0);
    p = p * x + (1.0 / 6.0);
    p = p * x + 0.5;
    p = p * x + 1.0;
    p = p * x + 1.0;
    let p2 = p * p;
    return p2 * p2;
}

fn prior_modulate_w0(w0_base: f32, z_s: f32) -> f32 {
    let w = clamp(w0_base, 1e-4, 1.0 - 1e-4);
    let num = w * prior_poly_exp4(1.5 * z_s);
    return num / (num + (1.0 - w));
}

fn prior_mix_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn prior_node_hash(seed: u32, tag: u32, bx: i32, by: i32, idx: u32) -> u32 {
    var h = seed ^ (tag * 0x9e3779b9u);
    h = prior_mix_u32(h ^ bitcast<u32>(bx));
    h = prior_mix_u32(h ^ bitcast<u32>(by));
    return prior_mix_u32(h ^ (idx * 0x85ebca6bu));
}

fn prior_uniform_01(h: u32) -> f32 {
    return (f32(h >> 8u) + 0.5) * (1.0 / 16777216.0);
}

fn prior_normal_draw(seed: u32, tag: u32, bx: i32, by: i32, dim_idx: u32) -> f32 {
    let h0 = prior_node_hash(seed, tag, bx, by, 2u * dim_idx);
    let h1 = prior_node_hash(seed, tag, bx, by, 2u * dim_idx + 1u);
    let u0 = (f32(i32(h0 & 65535u) - 32768) + 0.5) * (1.0 / 32768.0);
    let u1 = (f32(i32((h0 >> 16u) & 65535u) - 32768) + 0.5) * (1.0 / 32768.0);
    let u2 = (f32(i32(h1 & 65535u) - 32768) + 0.5) * (1.0 / 32768.0);
    let u3 = (f32(i32((h1 >> 16u) & 65535u) - 32768) + 0.5) * (1.0 / 32768.0);
    let s = 0.86602540 * (u0 + u1 + u2 + u3);
    return s * (0.94897168 + 0.01866483 * (s * s));
}

fn prior_win8(idx: u32) -> f32 {
    switch (idx & 7u) {
        case 0u, 7u: { return 0.19509032; }
        case 1u, 6u: { return 0.55557023; }
        case 2u, 5u: { return 0.83146961; }
        default:     { return 0.98078528; }
    }
}

@group(0) @binding(0) var<storage, read> prior_v2_payload: array<f32>;

fn material_prior_v2_eval(
    lat: MaterialLatent64,
    seed: u32,
    rough_bin: u32,
    xy: vec2<i32>
) -> array<f32, 9> {
    var z: array<f32, 64>;
    for (var i: u32 = 0u; i < 64u; i++) {
        z[i] = prior_latent_byte(lat, i);
    }

    var cdf: array<f32, 32>;
    var w_sum: f32 = 0.0;
    let w_off = PRIOR_V2_WEIGHTS_OFF + rough_bin * PRIOR_V2_ARCHETYPES;
    for (var k: u32 = 0u; k < PRIOR_V2_ARCHETYPES; k++) {
        let pi_k = prior_v2_payload[w_off + k];
        w_sum = w_sum + pi_k * prior_poly_exp4(4.0 * z[k]);
        cdf[k] = w_sum;
    }
    let inv_w_sum = 1.0 / w_sum;
    for (var k: u32 = 0u; k < PRIOR_V2_ARCHETYPES; k++) {
        cdf[k] = cdf[k] * inv_w_sum;
    }

    let rb_skew = prior_poly_exp4(0.35 * z[63u]);
    let inv_rb_skew = 1.0 / rb_skew;
    var diag_gain: array<f32, 63>;
    for (var s: u32 = 0u; s < PRIOR_V2_SCALES; s++) {
        let og0 = prior_poly_exp4(PRIOR_LN2 * z[32u + 3u * s + 0u]);
        let og1 = prior_poly_exp4(PRIOR_LN2 * z[32u + 3u * s + 1u]);
        let og2 = prior_poly_exp4(PRIOR_LN2 * z[32u + 3u * s + 2u]);
        var ogs = array<f32, 3>(og0, og1, og2);

        let cg0 = prior_poly_exp4(PRIOR_LN2P5 * z[41u + 5u * s + 0u]);
        let cg1 = prior_poly_exp4(PRIOR_LN2P5 * z[41u + 5u * s + 1u]);
        let cg2 = prior_poly_exp4(PRIOR_LN2P5 * z[41u + 5u * s + 2u]);
        let cg3 = prior_poly_exp4(PRIOR_LN2P5 * z[41u + 5u * s + 3u]);
        let cg4 = prior_poly_exp4(PRIOR_LN2P5 * z[41u + 5u * s + 4u]);
        var ch_g = array<f32, 7>(cg0 * rb_skew, cg0, cg0 * inv_rb_skew, cg1, cg2, cg3, cg4);

        for (var o: u32 = 0u; o < 3u; o++) {
            for (var c: u32 = 0u; c < 7u; c++) {
                diag_gain[s * 21u + 7u * o + c] = ogs[o] * ch_g[c];
            }
        }
    }
    let beta0 = 1.0 + 0.5 * z[56u];
    let beta1 = 1.0 + 0.5 * z[57u];

    var lox = array<i32, 4>(0, 4, 1, 5);
    var loy = array<i32, 4>(0, 1, 4, 5);
    var wm: array<f32, 4>;
    var wm_sq_sum: f32 = 0.0;
    for (var m: u32 = 0u; m < 4u; m++) {
        let wx = bitcast<u32>(xy.x - lox[m]) & 7u;
        let wy = bitcast<u32>(xy.y - loy[m]) & 7u;
        let w = prior_win8(wx) * prior_win8(wy);
        wm[m] = w;
        wm_sq_sum = wm_sq_sum + w * w;
    }
    let inv_wm_norm = 1.0 / sqrt(wm_sq_sum);

    var f7: array<f32, 7>;
    for (var m: u32 = 0u; m < 4u; m++) {
        let sx_coord = xy.x - lox[m];
        let sy_coord = xy.y - loy[m];
        let lx = i32(bitcast<u32>(sx_coord) & 7u);
        let ly = i32(bitcast<u32>(sy_coord) & 7u);
        let bx = (sx_coord - lx) / 8;
        let by = (sy_coord - ly) / 8;

        let qx = (lx >> 2u) & 1;
        let qy = (ly >> 2u) & 1;
        let q_id = u32(qy * 2 + qx);
        let rx = (lx >> 1u) & 1;
        let ry = (ly >> 1u) & 1;
        let r_id = u32(ry * 2 + rx);
        let px = lx & 1;
        let py = ly & 1;

        let u_arch = prior_uniform_01(prior_node_hash(seed, m * 16u + 1u, bx, by, 0u));
        var k: u32 = PRIOR_V2_ARCHETYPES - 1u;
        for (var cand: u32 = 0u; cand < PRIOR_V2_ARCHETYPES - 1u; cand++) {
            if (u_arch < cdf[cand]) {
                k = cand;
                break;
            }
        }

        // Scale 0 (8x8 root)
        let gbase0 = PRIOR_V2_GSM_OFF + (k * PRIOR_V2_SCALES + 0u) * 4u;
        let w0_0 = prior_modulate_w0(prior_v2_payload[gbase0 + 0u], z[58u]);
        let u_c0 = prior_uniform_01(prior_node_hash(seed, m * 16u + 2u, bx, by, 0u));
        var scale0 = prior_v2_payload[gbase0 + 2u];
        if (u_c0 < w0_0) {
            scale0 = prior_v2_payload[gbase0 + 1u];
        }

        var z0: array<f32, 21>;
        var e0_sum: f32 = 0.0;
        for (var d: u32 = 0u; d < PRIOR_V2_DIM; d++) {
            let nd = prior_normal_draw(seed, m * 16u + 3u, bx, by, d);
            z0[d] = nd;
            e0_sum = e0_sum + nd * nd;
        }
        let e0 = min(e0_sum * (1.0 / 21.0), 16.0);

        var u0: array<f32, 21>;
        var tri0 = PRIOR_V2_CHOL_OFF + (k * PRIOR_V2_SCALES + 0u) * PRIOR_V2_TRIL;
        for (var row: u32 = 0u; row < PRIOR_V2_DIM; row++) {
            var acc: f32 = 0.0;
            for (var col: u32 = 0u; col <= row; col++) {
                acc = acc + prior_v2_payload[tri0] * z0[col];
                tri0 = tri0 + 1u;
            }
            u0[row] = diag_gain[row] * (scale0 * acc);
        }

        // Scale 1 (4x4 child q_id)
        let psx0 = f32(1 - 2 * qx);
        let psy0 = f32(1 - 2 * qy);
        let tag1 = m * 16u + 4u + q_id;
        let gbase1 = PRIOR_V2_GSM_OFF + (k * PRIOR_V2_SCALES + 1u) * 4u;
        let w0_1 = prior_modulate_w0(prior_v2_payload[gbase1 + 0u], z[59u]);
        let u_c1 = prior_uniform_01(prior_node_hash(seed, tag1, bx, by, 100u));
        let vol1 = sqrt(1.0 + max(0.0, prior_v2_payload[gbase1 + 3u]) * e0);
        var s1_raw = prior_v2_payload[gbase1 + 2u];
        if (u_c1 < w0_1) {
            s1_raw = prior_v2_payload[gbase1 + 1u];
        }
        let scale1 = s1_raw * vol1;

        var z1: array<f32, 21>;
        var e1_sum: f32 = 0.0;
        for (var d: u32 = 0u; d < PRIOR_V2_DIM; d++) {
            let nd = prior_normal_draw(seed, tag1, bx, by, d);
            z1[d] = nd;
            e1_sum = e1_sum + nd * nd;
        }
        let e1 = min(e1_sum * (1.0 / 21.0), 16.0);

        var u1: array<f32, 21>;
        let pbase0 = PRIOR_V2_PRED_OFF + (k * 2u + 0u) * 3u * PRIOR_V2_MAT;
        var tri1 = PRIOR_V2_CHOL_OFF + (k * PRIOR_V2_SCALES + 1u) * PRIOR_V2_TRIL;
        for (var row: u32 = 0u; row < PRIOR_V2_DIM; row++) {
            var pred_acc: f32 = 0.0;
            let r_off = row * PRIOR_V2_DIM;
            for (var col: u32 = 0u; col < PRIOR_V2_DIM; col++) {
                let m_val = prior_v2_payload[pbase0 + r_off + col] +
                            psx0 * prior_v2_payload[pbase0 + PRIOR_V2_MAT + r_off + col] +
                            psy0 * prior_v2_payload[pbase0 + 2u * PRIOR_V2_MAT + r_off + col];
                pred_acc = pred_acc + m_val * u0[col];
            }
            var chol_acc: f32 = 0.0;
            for (var col: u32 = 0u; col <= row; col++) {
                chol_acc = chol_acc + prior_v2_payload[tri1] * z1[col];
                tri1 = tri1 + 1u;
            }
            u1[row] = beta0 * pred_acc + diag_gain[21u + row] * (scale1 * chol_acc);
        }

        // Scale 2 (2x2 leaf)
        let psx1 = f32(1 - 2 * rx);
        let psy1 = f32(1 - 2 * ry);
        let tag2 = m * 256u + 64u + (q_id * 4u + r_id);
        let gbase2 = PRIOR_V2_GSM_OFF + (k * PRIOR_V2_SCALES + 2u) * 4u;
        let w0_2 = prior_modulate_w0(prior_v2_payload[gbase2 + 0u], z[60u]);
        let u_c2 = prior_uniform_01(prior_node_hash(seed, tag2, bx, by, 100u));
        let vol2 = sqrt(1.0 + max(0.0, prior_v2_payload[gbase2 + 3u]) * e1);
        var s2_raw = prior_v2_payload[gbase2 + 2u];
        if (u_c2 < w0_2) {
            s2_raw = prior_v2_payload[gbase2 + 1u];
        }
        let scale2 = s2_raw * vol2;

        var z2: array<f32, 21>;
        for (var d: u32 = 0u; d < PRIOR_V2_DIM; d++) {
            z2[d] = prior_normal_draw(seed, tag2, bx, by, d);
        }

        var u2: array<f32, 21>;
        let pbase1 = PRIOR_V2_PRED_OFF + (k * 2u + 1u) * 3u * PRIOR_V2_MAT;
        var tri2 = PRIOR_V2_CHOL_OFF + (k * PRIOR_V2_SCALES + 2u) * PRIOR_V2_TRIL;
        for (var row: u32 = 0u; row < PRIOR_V2_DIM; row++) {
            var pred_acc: f32 = 0.0;
            let r_off = row * PRIOR_V2_DIM;
            for (var col: u32 = 0u; col < PRIOR_V2_DIM; col++) {
                let m_val = prior_v2_payload[pbase1 + r_off + col] +
                            psx1 * prior_v2_payload[pbase1 + PRIOR_V2_MAT + r_off + col] +
                            psy1 * prior_v2_payload[pbase1 + 2u * PRIOR_V2_MAT + r_off + col];
                pred_acc = pred_acc + m_val * u1[col];
            }
            var chol_acc: f32 = 0.0;
            for (var col: u32 = 0u; col <= row; col++) {
                chol_acc = chol_acc + prior_v2_payload[tri2] * z2[col];
                tri2 = tri2 + 1u;
            }
            u2[row] = beta1 * pred_acc + diag_gain[42u + row] * (scale2 * chol_acc);
        }

        let psx2 = f32(1 - 2 * px);
        let psy2 = f32(1 - 2 * py);
        let psxy0 = psx0 * psy0;
        let psxy1 = psx1 * psy1;
        let psxy2 = psx2 * psy2;
        let w_lat = wm[m] * inv_wm_norm;

        for (var c: u32 = 0u; c < 7u; c++) {
            let d0 = psx0 * u0[c] + psy0 * u0[7u + c] + psxy0 * u0[14u + c];
            let d1 = psx1 * u1[c] + psy1 * u1[7u + c] + psxy1 * u1[14u + c];
            let d2 = psx2 * u2[c] + psy2 * u2[7u + c] + psxy2 * u2[14u + c];
            f7[c] = f7[c] + w_lat * (0.5 * (d0 + d1 + d2));
        }
    }

    var out: array<f32, 9>;
    for (var c: u32 = 0u; c < 7u; c++) {
        out[c] = f7[c];
    }
    let luma_micro = (f7[0u] + f7[1u] + f7[2u]) * (1.0 / 3.0);
    let gate_signal = 0.5 * luma_micro - 0.5 * f7[6u];
    out[7u] = (0.25 * z[61u]) * gate_signal;
    out[8u] = (0.25 * z[62u]) * luma_micro;
    return out;
}
