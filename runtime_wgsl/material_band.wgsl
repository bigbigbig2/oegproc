// Band32 little-endian words. Host validates count, fields and addresses as
// specified in GATE0_OPERATOR_AND_RATE_CONTRACT.md before dispatch.
struct MaterialBand32 {
    words: array<u32, 8>,
}

fn band_u16(band: MaterialBand32, offset: u32) -> u32 {
    return (band.words[offset >> 2u] >> ((offset & 2u) * 8u)) & 65535u;
}

fn band_signed16(value: u32) -> i32 {
    return i32(value ^ 32768u) - 32768;
}

// FastNoiseLite v1.1.1 Hash, ValCoord and SingleValue.
fn band_lattice(seed: u32, x: i32, y: i32) -> f32 {
    var hash = (seed ^ (bitcast<u32>(x) * 501125321u) ^ (bitcast<u32>(y) * 1136930381u)) * 0x27d4eb2du;
    hash *= hash;
    hash ^= hash << 19u;
    return f32(bitcast<i32>(hash)) * (1.0 / 2147483648.0);
}

fn band_hermite(t: f32) -> f32 {
    return (t * t) * (3.0 - 2.0 * t);
}

fn band_lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn band_noise(seed: u32, xy: vec2<i32>, log_cell: u32) -> f32 {
    let cell = 1u << log_cell;
    let rem = vec2<i32>(bitcast<vec2<u32>>(xy) & vec2<u32>(cell - 1u));
    let index = (xy - rem) / vec2<i32>(i32(cell));
    let sx = band_hermite(f32(rem.x) / f32(cell));
    let sy = band_hermite(f32(rem.y) / f32(cell));
    return band_lerp(
        band_lerp(band_lattice(seed, index.x, index.y), band_lattice(seed, index.x + 1, index.y), sx),
        band_lerp(band_lattice(seed, index.x, index.y + 1), band_lattice(seed, index.x + 1, index.y + 1), sx),
        sy
    );
}

fn material_band32(band: MaterialBand32, xy: vec2<i32>) -> array<f32, 9> {
    let phase = (bitcast<u32>(xy.x) * band_u16(band, 4u) +
                 bitcast<u32>(xy.y) * band_u16(band, 6u) + band_u16(band, 8u)) & 65535u;
    let warp = band_u16(band, 10u);
    var perturbation = 0.0;
    if warp != 0u {
        perturbation = band_noise(band.words[0], xy, band.words[3] & 255u);
    }
    let turns = (f32(phase) + f32(warp) * perturbation) * (1.0 / 65536.0);
    let carrier = cos(6.28318530717958647692 * turns);
    var result: array<f32, 9>;
    for (var channel = 0u; channel < 9u; channel++) {
        let gain = f32(band_signed16(band_u16(band, 14u + 2u * channel))) * (1.0 / 32768.0);
        result[channel] = gain * carrier;
    }
    return result;
}
