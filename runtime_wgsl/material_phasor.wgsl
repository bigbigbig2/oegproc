// Gate 1C S1 local 16x16 B Gabor / phasor kernel evaluator (<= 8 px compact support).
// Uses vendor-independent IEEE-754 polynomial sin/cos and exp(-y) (< 2e-7 vs f64) for universal WebGPU parity.

struct MaterialPhasor16 {
    words: array<u32, 4>,
}

const PHASOR_PI: f32 = 3.14159265358979323846;
const PHASOR_TWO_PI: f32 = 6.28318530717958647692;
const PHASOR_QUARTER_PI: f32 = 0.78539816339744830962;
const PHASOR_COORD_STEP12: f32 = 0.07814407814407814;
const PHASOR_UNIT_STEP10: f32 = 0.0009775171065493646;
const PHASOR_FREQ_STEP10: f32 = 0.007575757575757576;
const PHASOR_RAD_STEP10: f32 = 0.006842619745845552;
const PHASOR_OCT_SCALE: array<f32, 4> = array<f32, 4>(1.0, 0.5, 0.25, 0.125);
const PHASOR_CHROMA_R: array<f32, 8> = array<f32, 8>(1.0, 1.15, 0.85, 1.10, 0.90, 1.12, 0.88, 1.05);
const PHASOR_CHROMA_G: array<f32, 8> = array<f32, 8>(1.0, 1.00, 1.00, 1.05, 0.95, 0.94, 1.06, 0.98);
const PHASOR_CHROMA_B: array<f32, 8> = array<f32, 8>(1.0, 0.85, 1.15, 0.85, 1.15, 0.94, 1.06, 0.97);

fn phasor_signed8(b: u32) -> i32 {
    return i32((b & 255u) ^ 128u) - 128;
}

fn phasor_sincos_turns(turns: f32) -> vec2<f32> {
    let u = turns - floor(turns);
    let u8 = u * 8.0;
    let oct = u32(floor(u8)) & 7u;
    var frac = u8 - f32(oct);
    if ((oct & 1u) != 0u) {
        frac = 1.0 - frac;
    }
    let x = PHASOR_QUARTER_PI * frac;
    let x2 = x * x;
    let s = x * (1.0 + x2 * (-1.66666667e-1 + x2 * (8.33333333e-3 + x2 * (-1.98412698e-4 + x2 * 2.75573192e-6))));
    let c = 1.0 + x2 * (-0.5 + x2 * (4.16666667e-2 + x2 * (-1.38888889e-3 + x2 * 2.48015873e-5)));

    let swap_sc = ((oct + 1u) & 2u) != 0u;
    var cs = select(c, s, swap_sc);
    var sn = select(s, c, swap_sc);
    if (((oct + 2u) & 4u) != 0u) {
        cs = -cs;
    }
    if ((oct & 4u) != 0u) {
        sn = -sn;
    }
    return vec2<f32>(sn, cs);
}

fn phasor_exp_neg(y: f32) -> f32 {
    let yc = clamp(y, 0.0, 80.0);
    let k = u32(floor(yc * 1.44269504));
    if (k >= 126u) {
        return 0.0;
    }
    let r = yc - f32(k) * 0.69314718;
    let p = 1.0 + r * (-1.0 + r * (0.5 + r * (-1.66666667e-1 + r * (4.16666667e-2 +
            r * (-8.33333333e-3 + r * (1.38888889e-3 + r * (-1.98412698e-4 + r * 2.48015873e-5)))))));
    let scale = bitcast<f32>((127u - k) << 23u);
    return p * scale;
}

struct PhasorKernelEval {
    psi: f32,
    psi_quad: f32,
    dpsi_dx: f32,
    dpsi_dy: f32,
    ux: f32,
    uy: f32,
}

fn material_phasor16_eval_raw(
    rec: MaterialPhasor16,
    anchor_xy: vec2<i32>,
    global_xy: vec2<i32>,
    subpixel_xy: vec2<f32>
) -> PhasorKernelEval {
    let lo = rec.words[0];
    let hi = rec.words[1];
    let u12_cx = lo & 4095u;
    let u12_cy = (lo >> 12u) & 4095u;
    let u10_dir = ((lo >> 24u) | ((hi & 3u) << 8u)) & 1023u;
    let u10_freq = (hi >> 2u) & 1023u;
    let u10_phase = (hi >> 12u) & 1023u;
    let u10_rad = (hi >> 22u) & 1023u;

    let cx_pos = f32(u12_cx) * PHASOR_COORD_STEP12;
    let cy_pos = f32(u12_cy) * PHASOR_COORD_STEP12;
    let dir_turns = f32(u10_dir) * PHASOR_UNIT_STEP10;
    let freq0 = 0.25 + f32(u10_freq) * PHASOR_FREQ_STEP10;
    let phase_turns = f32(u10_phase) * PHASOR_UNIT_STEP10;
    let radius = 1.0 + f32(u10_rad) * PHASOR_RAD_STEP10;

    let group_byte = (rec.words[3] >> 16u) & 255u;
    let freq = freq0 * PHASOR_OCT_SCALE[group_byte & 3u];
    let beta_perp = 1.0 + 0.5 * f32((group_byte >> 2u) & 7u);
    let beta_sq = beta_perp * beta_perp;

    let dir_sc = phasor_sincos_turns(dir_turns);
    let uy = dir_sc.x;
    let ux = dir_sc.y;
    let rel_i = global_xy - anchor_xy;
    let dx = (f32(rel_i.x + 16) - cx_pos) + subpixel_xy.x;
    let dy = (f32(rel_i.y + 16) - cy_pos) + subpixel_xy.y;
    let dist_sq = dx * dx + dy * dy;
    let rad_sq = radius * radius;

    if (dist_sq >= rad_sq) {
        return PhasorKernelEval(0.0, 0.0, 0.0, 0.0, ux, uy);
    }

    let vx = -uy;
    let vy = ux;
    let u_par = dx * ux + dy * uy;
    let u_perp = dx * vx + dy * vy;
    let inv_rad_sq = 1.0 / rad_sq;
    let q = dist_sq * inv_rad_sq;
    let qa = (u_par * u_par + beta_sq * u_perp * u_perp) * inv_rad_sq;

    let env = phasor_exp_neg(PHASOR_PI * qa);
    let hann_sc = phasor_sincos_turns(0.5 * q);
    let sin_pi_q = hann_sc.x;
    let cos_pi_q = hann_sc.y;
    let hann = 0.5 + 0.5 * cos_pi_q;
    let win = env * hann;

    let env_grad_scale = -2.0 * PHASOR_PI * inv_rad_sq * env;
    let denv_x = env_grad_scale * (u_par * ux + beta_sq * u_perp * vx);
    let denv_y = env_grad_scale * (u_par * uy + beta_sq * u_perp * vy);
    let dhann_scale = -PHASOR_PI * sin_pi_q * inv_rad_sq;
    let dwin_x = hann * denv_x + env * (dhann_scale * dx);
    let dwin_y = hann * denv_y + env * (dhann_scale * dy);

    let carrier_sc = phasor_sincos_turns(freq * u_par + phase_turns);
    let s_ang = carrier_sc.x;
    let c_ang = carrier_sc.y;
    let dphase_scale = PHASOR_TWO_PI * freq * win * s_ang;

    let psi = win * c_ang;
    let psi_quad = -win * s_ang;
    let dpsi_dx = c_ang * dwin_x - dphase_scale * ux;
    let dpsi_dy = c_ang * dwin_y - dphase_scale * uy;
    return PhasorKernelEval(psi, psi_quad, dpsi_dx, dpsi_dy, ux, uy);
}

fn material_phasor16_kernel_grad(
    rec: MaterialPhasor16,
    anchor_xy: vec2<i32>,
    global_xy: vec2<i32>,
    subpixel_xy: vec2<f32>
) -> vec3<f32> {
    let ev = material_phasor16_eval_raw(rec, anchor_xy, global_xy, subpixel_xy);
    let a0 = f32(phasor_signed8(rec.words[2] & 255u)) * (1.0 / 127.0);
    return vec3<f32>(a0 * ev.psi, a0 * ev.dpsi_dx, a0 * ev.dpsi_dy);
}

fn material_phasor16_channels(
    rec: MaterialPhasor16,
    anchor_xy: vec2<i32>,
    global_xy: vec2<i32>
) -> array<f32, 9> {
    let ev = material_phasor16_eval_raw(rec, anchor_xy, global_xy, vec2<f32>(0.0, 0.0));
    let w2 = rec.words[2];
    let w3 = rec.words[3];
    let group_byte = (w3 >> 16u) & 255u;
    let flags_byte = (w3 >> 24u) & 255u;
    let chroma_idx = (group_byte >> 5u) & 7u;

    let a0 = f32(phasor_signed8(w2 & 255u)) * (1.0 / 127.0);
    let a1 = f32(phasor_signed8((w2 >> 8u) & 255u)) * (1.0 / 127.0);
    let a2 = f32(phasor_signed8((w2 >> 16u) & 255u)) * (1.0 / 127.0);
    let a3 = f32(phasor_signed8((w2 >> 24u) & 255u)) * (1.0 / 127.0);
    let a4 = f32(phasor_signed8(w3 & 255u)) * (1.0 / 127.0);
    let a5 = f32(phasor_signed8((w3 >> 8u) & 255u)) * (1.0 / 127.0);

    var n_wave = ev.psi;
    if ((flags_byte & 1u) != 0u) {
        n_wave = ev.psi_quad;
    }

    var out_ch: array<f32, 9>;
    out_ch[0] = (a0 * PHASOR_CHROMA_R[chroma_idx]) * ev.psi;
    out_ch[1] = (a0 * PHASOR_CHROMA_G[chroma_idx]) * ev.psi;
    out_ch[2] = (a0 * PHASOR_CHROMA_B[chroma_idx]) * ev.psi;
    out_ch[3] = (a1 * ev.ux) * n_wave;
    out_ch[4] = (a1 * ev.uy) * n_wave;
    out_ch[5] = a2 * ev.psi;
    out_ch[6] = a3 * ev.psi;
    out_ch[7] = a4 * ev.psi;
    out_ch[8] = a5 * ev.psi;
    return out_ch;
}
