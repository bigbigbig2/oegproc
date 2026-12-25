#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "material_operator.h"

extern "C" float gate1_fastnoise_c_sample(
    int mode,
    int seed,
    float frequency,
    float x,
    float y
);

namespace {

int quantize_noise(float value) {
    return static_cast<int>(std::lround(static_cast<double>(value) * 1'000'000.0));
}

bool check_fast_noise() {
    constexpr int seed = 90210;
    constexpr float frequency = 0.0375f;
    constexpr std::array<std::array<float, 2>, 8> points = {{
        {{-7.25f, -3.5f}},
        {{-1.0f, 0.0f}},
        {{-0.125f, 2.75f}},
        {{0.0f, 0.0f}},
        {{0.25f, 4.5f}},
        {{3.0f, -2.0f}},
        {{11.75f, 8.125f}},
        {{256.5f, -127.25f}},
    }};

    for (int mode = 0; mode < 2; ++mode) {
        for (const auto& point : points) {
            const int c_value = quantize_noise(
                gate1_fastnoise_c_sample(mode, seed, frequency, point[0], point[1])
            );
            float cpp_noise = 0.0f;
            if (oegproc_material_noise2d(mode, seed, frequency, point[0], point[1], &cpp_noise) != 0) {
                std::fprintf(stderr, "material noise C ABI rejected a valid sample\n");
                return false;
            }
            const int cpp_value = quantize_noise(cpp_noise);
            if (c_value != cpp_value) {
                std::fprintf(
                    stderr,
                    "FastNoiseLite parity mismatch mode=%d point=(%.8f, %.8f) c=%d cpp=%d\n",
                    mode,
                    point[0],
                    point[1],
                    c_value,
                    cpp_value
                );
                return false;
            }
        }
    }
    return true;
}

bool check_phasor_local_support() {
    oegproc_phasor16 record{};
    record.amplitude[0] = 127;

    float center_value = 0.0f;
    float outside_value = 0.0f;
    if (oegproc_eval_phasor16(&record, -16.0f, -16.0f, &center_value) != 0 ||
        oegproc_eval_phasor16(&record, -14.0f, -16.0f, &outside_value) != 0) {
        std::fprintf(stderr, "phasor C ABI rejected a valid support probe\n");
        return false;
    }
    if (std::abs(center_value - 1.0f) > 1.0e-6f || std::abs(outside_value) > 1.0e-6f) {
        std::fprintf(
            stderr,
            "phasor support mismatch center=%.9f outside=%.9f\n",
            center_value,
            outside_value
        );
        return false;
    }
    // Independent double-precision evaluation of eval_cell's impulse term
    // with identity filter, zero attenuation and unit normalization. The
    // local Hann window is accounted for separately.
    constexpr double pi = 3.14159265358979323846;
    constexpr uint64_t direction = 175;
    constexpr uint64_t phase = 378;
    record.geometry_packed = (direction << 24) | (phase << 44) | (uint64_t{1023} << 54);
    constexpr std::array<std::array<float, 2>, 5> offsets = {{
        {{0, 0}}, {{1, -1}}, {{-3, 4}}, {{7.75f, 0}}, {{8, 0}}
    }};
    for (const auto& xy : offsets) {
        float value = 0;
        const double q = (double{xy[0]} * xy[0] + double{xy[1]} * xy[1]) / 64.0;
        const double angle = 2 * pi * direction / 1023.0;
        const double projection = xy[0] * std::cos(angle) + xy[1] * std::sin(angle);
        const double reference = q >= 1 ? 0 : std::exp(-pi * q) *
            std::cos(2 * pi * (0.25 * projection + phase / 1023.0)) * std::pow(std::cos(pi * q / 2), 2);
        if (oegproc_eval_phasor16(&record, xy[0] - 16, xy[1] - 16, &value) != 0 ||
            !(std::abs(value - reference) <= 4e-6)) {
            std::fprintf(stderr, "single impulse mismatch at (%.2f, %.2f): %.9g vs %.9g\n",
                         xy[0], xy[1], value, reference);
            return false;
        }
    }
    return true;
}

void put16(uint8_t* p, uint16_t u) {
    p[0] = static_cast<uint8_t>(u);
    p[1] = static_cast<uint8_t>(u >> 8);
}

bool check_coherent_bands() {
    constexpr double pi = 3.14159265358979323846;
    std::array<uint8_t, 128> records{};
    auto* band = records.data();
    put16(band, 1337);
    put16(band + 4, 4096);                  // 1/16 turn per texel
    put16(band + 6, static_cast<uint16_t>(-8192));  // -1/8 turn per texel
    band[12] = 4;
    put16(band + 14, 16384);
    put16(band + 30, static_cast<uint16_t>(-8192));
    std::array<float, 9> a{}, b{};
    for (const auto& xy : std::array<std::array<int, 2>, 5>{{{{0, 0}}, {{4, 0}}, {{0, 4}}, {{1, 2}}, {{-1, -3}}}}) {
        const double carrier = std::cos(2 * pi * (xy[0] / 16.0 - xy[1] / 8.0));
        if (oegproc_eval_bands32(band, 32, 1, 0, 0, xy[0], xy[1], a.data()) ||
            !(std::abs(a[0] - .5 * carrier) <= 2e-6) ||
            !(std::abs(a[8] + .25 * carrier) <= 2e-6) || a[4] != 0) {
            std::fputs("band orientation, phase or gain mismatch\n", stderr);
            return false;
        }
    }
    put16(band + 8, 12345);
    put16(band + 10, 16384);
    float largest_error = 0.0f;
    for (int y = -17; y <= 17; ++y) {
        for (int x = 240; x < 272; ++x) {
            const float noise = gate1_fastnoise_c_sample(2, 1337, 1.0f / 16.0f, float(x), float(y));
            const double reference = .5 * std::cos(2 * pi *
                (x / 16.0 - y / 8.0 + 12345.0 / 65536.0 + .25 * noise));
            if (oegproc_eval_bands32(band, 32, 1, 0, -16, x, y + 16, a.data()) ||
                oegproc_eval_bands32(band, 32, 1, 256, -16, x - 256, y + 16, b.data()) ||
                a != b || !(std::abs(a[0] - reference) <= 2e-6)) {
                std::fprintf(stderr, "band overlap or upstream reference mismatch at (%d, %d)\n", x, y);
                return false;
            }
            const auto error = static_cast<float>(std::abs(a[0] - reference));
            largest_error = error > largest_error ? error : largest_error;
        }
    }
    for (int k = 1; k < 4; ++k) {
        for (int byte = 0; byte < 32; ++byte) {
            records[32 * k + byte] = records[byte];
        }
    }
    if (oegproc_eval_bands32(band, 32, 1, 1 << 27, 0, 0, 0, a.data()) ||
        oegproc_eval_bands32(band, 128, 4, 1 << 27, 0, 0, 0, b.data()) ||
        b[0] != 4 * a[0] ||
        oegproc_eval_bands32(band, 31, 1, 0, 0, 0, 0, b.data()) != -1 ||
        oegproc_eval_bands32(band, 32, 1, std::numeric_limits<int32_t>::max(), 0, 1, 0, b.data()) != -1) {
        std::fputs("band count, accumulation or address validation mismatch\n", stderr);
        return false;
    }
    band[13] = 1;
    if (oegproc_eval_bands32(band, 32, 1, 0, 0, 0, 0, b.data()) != -2 ||
        oegproc_eval_bands32(nullptr, 0, 0, 0, 0, 0, 0, b.data()) ||
        b != std::array<float, 9>{}) {
        std::fputs("band reserved byte or empty stream mismatch\n", stderr);
        return false;
    }
    std::printf("S1: 1120 shared-strip texels, exact overlap; largest reference error %.9g\n", largest_error);
    return true;
}

bool check_material_input_guards() {
    float value = 0.0f;
    if (oegproc_material_noise2d(2, 1, 0.1f, 0.0f, 0.0f, &value) != -1 ||
        oegproc_material_noise2d(0, 1, 0.0f, 0.0f, 0.0f, &value) != -1 ||
        oegproc_material_noise2d(0, 1, 0.1f, 0.0f, 0.0f, nullptr) != -1 ||
        oegproc_material_noise2d(0, 1, 2.0f, std::numeric_limits<float>::max(), 0.0f, &value) != -1) {
        std::fprintf(stderr, "material noise input guard mismatch\n");
        return false;
    }

    std::array<uint8_t, 16> malformed{};
    std::array<uint8_t, 4> output{};
    if (oegproc_rans4_decode_u2(malformed.data(), 16, 4, output.data()) != -2 ||
        oegproc_rans4_decode_u2(malformed.data(), 16, 3, output.data()) != -1 ||
        oegproc_rans4_encode_u2(output.data(), 4, malformed.data(), 8) != -1) {
        std::fprintf(stderr, "rANS input guard mismatch\n");
        return false;
    }
    return true;
}

uint32_t read_u32_le(const uint8_t* bytes) {
    return static_cast<uint32_t>(bytes[0]) |
           (static_cast<uint32_t>(bytes[1]) << 8u) |
           (static_cast<uint32_t>(bytes[2]) << 16u) |
           (static_cast<uint32_t>(bytes[3]) << 24u);
}

bool check_rans_interleaved() {
    constexpr uint32_t scale_bits = 10;
    constexpr std::array<uint32_t, 4> frequencies = {{128u, 256u, 256u, 384u}};
    constexpr std::array<uint32_t, 4> starts = {{0u, 128u, 384u, 640u}};
    constexpr std::size_t symbol_count = 4096;

    std::vector<uint8_t> symbols(symbol_count);
    for (std::size_t index = 0; index < symbols.size(); ++index) {
        symbols[index] = static_cast<uint8_t>((index * 17u + index / 7u) & 3u);
    }

    std::array<uint8_t, OEGPROC_RANS4_MAX_BYTES> encoded{};
    const int32_t encoded_size = oegproc_rans4_encode_u2(
        symbols.data(),
        static_cast<int32_t>(symbols.size()),
        encoded.data(),
        static_cast<int32_t>(encoded.size())
    );
    if (encoded_size < 16) {
        std::fprintf(stderr, "production rANS encoder returned an invalid stream\n");
        return false;
    }

    const uint8_t* state_pointer = encoded.data();
    const uint8_t* byte_pointer = encoded.data() + 16;
    const uint8_t* byte_end = encoded.data() + encoded_size;
    std::array<uint32_t, 4> decode_states{};
    for (uint32_t& state : decode_states) {
        state = read_u32_le(state_pointer);
        state_pointer += 4;
    }

    std::vector<uint8_t> decoded(symbol_count);
    const uint32_t mask = (1u << scale_bits) - 1u;
    for (std::size_t index = 0; index < decoded.size(); ++index) {
        const std::size_t lane = index & 3u;
        const uint32_t slot = decode_states[lane] & mask;
        uint8_t symbol = 0;
        while (symbol < frequencies.size() && slot >= starts[symbol] + frequencies[symbol]) {
            ++symbol;
        }
        if (symbol >= frequencies.size()) {
            std::fprintf(stderr, "rANS reference decoder found an invalid slot\n");
            return false;
        }

        uint32_t state = decode_states[lane];
        state = frequencies[symbol] * (state >> scale_bits) + slot - starts[symbol];
        while (state < (1u << 23) && byte_pointer < byte_end) {
            state = (state << 8u) | *byte_pointer++;
        }
        decode_states[lane] = state;
        decoded[index] = symbol;
    }

    if (decoded != symbols || byte_pointer != byte_end) {
        std::fprintf(stderr, "rANS independent scalar parity mismatch\n");
        return false;
    }

    std::vector<uint8_t> production_decoded(symbol_count);
    if (oegproc_rans4_decode_u2(
            encoded.data(),
            encoded_size,
            static_cast<int32_t>(symbol_count),
            production_decoded.data()) != encoded_size ||
        production_decoded != symbols) {
        std::fprintf(stderr, "production rANS decoder mismatch\n");
        return false;
    }
    std::array<uint8_t, 16> short_buffer;
    short_buffer.fill(0xA5);
    const auto before = short_buffer;
    if (oegproc_rans4_encode_u2(symbols.data(), static_cast<int32_t>(symbol_count),
                              short_buffer.data(), static_cast<int32_t>(short_buffer.size())) != -3 ||
        short_buffer != before ||
        oegproc_rans4_decode_u2(encoded.data(), encoded_size - 1, static_cast<int32_t>(symbol_count),
                              production_decoded.data()) != -3 ||
        oegproc_rans4_decode_u2(encoded.data(), encoded_size, static_cast<int32_t>(symbol_count) - 4,
                              production_decoded.data()) != -3) {
        std::fprintf(stderr, "rANS capacity, truncation, or count check failed\n");
        return false;
    }
    return true;
}

void write_u64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

bool check_gate1c_phasor_and_s3() {
    constexpr double pi = 3.14159265358979323846;
    // 1. Upstream MIT webgl-gabor-noise single-impulse & analytic gradient parity.
    std::array<uint8_t, 16> rec{};
    constexpr uint64_t u12_cx = 2048;
    constexpr uint64_t u12_cy = 2048;
    constexpr uint64_t u10_dir = 213;
    constexpr uint64_t u10_freq = 0;  // 0.25 cycles/px
    constexpr uint64_t u10_phase = 197;
    constexpr uint64_t u10_rad = 1023;  // radius = 8.0 px
    const uint64_t geom = u12_cx | (u12_cy << 12u) | (u10_dir << 24u) |
                          (u10_freq << 34u) | (u10_phase << 44u) | (u10_rad << 54u);
    write_u64_le(rec.data(), geom);
    rec[8] = 127;   // BaseColor
    rec[9] = 64;    // Normal
    rec[10] = static_cast<uint8_t>(-32);  // AO: preserve signed -32 on wire
    rec[11] = 48;   // Roughness
    rec[12] = 0;    // Metallic = 0 (dielectric zero leak)
    rec[13] = 25;   // Aux
    rec[14] = 0;    // group: oct=0, aniso=0 (isotropic upstream Gaussian), neutral chroma
    rec[15] = 1;    // quadrature normal wave

    const float cx_rel = -16.0f + (static_cast<float>(u12_cx) / 4095.0f) * 320.0f;
    const float cy_rel = -16.0f + (static_cast<float>(u12_cy) / 4095.0f) * 320.0f;
    const float theta = static_cast<float>((static_cast<double>(u10_dir) / 1023.0) * 2.0 * pi);
    const float ph_turns = static_cast<float>(static_cast<double>(u10_phase) / 1023.0);

    for (const auto& pt : std::array<std::array<int32_t, 2>, 5>{{
             {{140, 142}}, {{144, 144}}, {{147, 141}}, {{138, 146}}, {{152, 144}}}}) {
        float vg[3]{};
        if (oegproc_eval_phasor16_kernel_grad(rec.data(), 0, 0, pt[0], pt[1], 0.0f, 0.0f, vg) != 0) {
            std::fputs("phasor16 kernel grad failed\n", stderr);
            return false;
        }
        const float dx = static_cast<float>(pt[0]) - cx_rel;
        const float dy = static_cast<float>(pt[1]) - cy_rel;
        const float q = (dx * dx + dy * dy) / 64.0f;
        float upstream_val = 0.0f;
        if (oegproc_eval_upstream_gabor_impulse(
                1.0f / 8.0f, 0.0f, nullptr, 0.25f, 1.0f, theta, ph_turns, dx, dy, &upstream_val) != 0) {
            std::fputs("upstream gabor impulse evaluation failed\n", stderr);
            return false;
        }
        const float hann = q >= 1.0f ? 0.0f : (0.5f + 0.5f * std::cos(static_cast<float>(pi) * q));
        if (std::abs(vg[0] - upstream_val * hann) > 4.0e-6f) {
            std::fprintf(stderr, "upstream gabor parity mismatch: %.9g vs %.9g\n", vg[0], upstream_val * hann);
            return false;
        }
        if (q < 0.92f) {
            constexpr float eps = 1.0e-3f;
            float xp[3]{}, xm[3]{}, yp[3]{}, ym[3]{};
            oegproc_eval_phasor16_kernel_grad(rec.data(), 0, 0, pt[0], pt[1], eps, 0.0f, xp);
            oegproc_eval_phasor16_kernel_grad(rec.data(), 0, 0, pt[0], pt[1], -eps, 0.0f, xm);
            oegproc_eval_phasor16_kernel_grad(rec.data(), 0, 0, pt[0], pt[1], 0.0f, eps, yp);
            oegproc_eval_phasor16_kernel_grad(rec.data(), 0, 0, pt[0], pt[1], 0.0f, -eps, ym);
            const float fdx = (xp[0] - xm[0]) / (2.0f * eps);
            const float fdy = (yp[0] - ym[0]) / (2.0f * eps);
            if (std::abs(vg[1] - fdx) > 5.0e-4f || std::abs(vg[2] - fdy) > 5.0e-4f) {
                std::fprintf(stderr, "phasor analytic grad mismatch: (%.6g, %.6g) vs (%.6g, %.6g)\n",
                             vg[1], vg[2], fdx, fdy);
                return false;
            }
        }
    }

    // Shared canonical anchor across adjacent blocks -> exact 0.0 overlap & 0.0 metallic channel.
    std::array<float, 9> ca{}, cb{};
    if (oegproc_eval_phasors16(rec.data(), 16, 1, 256, 0, 0, 0, 250, 120, ca.data()) != 0 ||
        oegproc_eval_phasors16(rec.data(), 16, 1, 256, 0, 256, 0, -6, 120, cb.data()) != 0 ||
        ca != cb || ca[7] != 0.0f) {
        std::fputs("phasors16 canonical overlap or dielectric metal gate mismatch\n", stderr);
        return false;
    }

    // 2. S3 raw slope moments: O(2) mirror-reflection equivariance M' - mu' mu'^T = Q (M - mu mu^T) Q^T.
    std::array<uint8_t, 16> mrec{};
    put16(mrec.data() + 0, static_cast<uint16_t>(int16_t{1024}));   // E[sx] = 0.25
    put16(mrec.data() + 2, static_cast<uint16_t>(int16_t{-512}));   // E[sy] = -0.125
    put16(mrec.data() + 4, 256);                                    // E[sx^2] = 0.25
    put16(mrec.data() + 6, static_cast<uint16_t>(int16_t{-64}));    // E[sx sy] = -0.0625
    put16(mrec.data() + 8, 160);                                    // E[sy^2] = 0.15625
    mrec[12] = 0;    // global mode
    mrec[13] = 255;  // k_rough = 1.0
    mrec[14] = 255;  // weight = 1.0
    mrec[15] = 0;

    const float id_frame[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    // Mirror reflection + 36.87-degree rotation in O(2) (det = -1): Q = [[0.8, 0.6], [0.6, -0.8]].
    const float o2_frame[4] = {0.8f, 0.6f, 0.6f, -0.8f};
    float mom_id[5]{}, mom_o2[5]{};
    if (oegproc_eval_slope_moments16(mrec.data(), 16, 1, 32.0f, 32.0f, 0.0f, 0.5f, id_frame, mom_id) != 0 ||
        oegproc_eval_slope_moments16(mrec.data(), 16, 1, 32.0f, 32.0f, 0.0f, 0.5f, o2_frame, mom_o2) != 0) {
        std::fputs("slope moments evaluation failed\n", stderr);
        return false;
    }
    const float exp_cxx = 0.8f * (0.8f * mom_id[2] + 0.6f * mom_id[3]) + 0.6f * (0.8f * mom_id[3] + 0.6f * mom_id[4]);
    const float exp_cxy = 0.8f * (0.6f * mom_id[2] - 0.8f * mom_id[3]) + 0.6f * (0.6f * mom_id[3] - 0.8f * mom_id[4]);
    const float exp_cyy = 0.6f * (0.6f * mom_id[2] - 0.8f * mom_id[3]) - 0.8f * (0.6f * mom_id[3] - 0.8f * mom_id[4]);
    if (std::abs(mom_o2[2] - exp_cxx) > 2.0e-6f ||
        std::abs(mom_o2[3] - exp_cxy) > 2.0e-6f ||
        std::abs(mom_o2[4] - exp_cyy) > 2.0e-6f) {
        std::fputs("O(2) slope covariance equivariance mismatch\n", stderr);
        return false;
    }

    // 3. S3 4x32 B canonical edges & 4-way corner Halo exact 0.0 overlap across 2x2 macroblocks.
    auto make_corner = [](int32_t cx, int32_t cy) {
        std::array<uint8_t, 8> c{};
        const uint32_t key = oegproc_canonical_corner_key(cx, cy);
        write_u32_le(c.data(), key);
        c[4] = static_cast<uint8_t>((key & 0xFu) | (((key >> 4u) & 0x7u) << 4u));
        c[5] = static_cast<uint8_t>((key >> 8u) & 0xFFu);
        c[6] = static_cast<uint8_t>(int8_t{45});
        c[7] = 0x03u;  // pbr=3, metal=0
        return c;
    };
    auto make_edge = [&](int32_t orient, int32_t ex, int32_t ey) {
        std::array<uint8_t, 32> e{};
        const uint32_t key = oegproc_canonical_edge_key(orient, ex, ey);
        write_u32_le(e.data(), key);
        put16(e.data() + 4, static_cast<uint16_t>(int16_t{2048}));
        put16(e.data() + 6, static_cast<uint16_t>(int16_t{-1536}));
        put16(e.data() + 8, static_cast<uint16_t>(key & 0xFFFFu));
        e[10] = 5;
        e[11] = 32;
        e[12] = static_cast<uint8_t>(int8_t{60});
        e[13] = static_cast<uint8_t>(int8_t{-40});
        e[14] = 0x23u;
        e[15] = 0x10u;  // metal=0, aux=1
        const auto c0 = make_corner(ex, ey);
        const auto c1 = (orient == 0) ? make_corner(ex, ey + 256) : make_corner(ex + 256, ey);
        for (int i = 0; i < 8; ++i) {
            e[16 + i] = c0[i];
            e[24 + i] = c1[i];
        }
        return e;
    };
    auto make_block_s3 = [&](int32_t ox, int32_t oy) {
        std::array<uint8_t, 128> blk{};
        const auto w = make_edge(0, ox, oy);
        const auto e = make_edge(0, ox + 256, oy);
        const auto n = make_edge(1, ox, oy);
        const auto s = make_edge(1, ox, oy + 256);
        for (int i = 0; i < 32; ++i) {
            blk[0 + i] = w[i];
            blk[32 + i] = e[i];
            blk[64 + i] = n[i];
            blk[96 + i] = s[i];
        }
        return blk;
    };

    const auto s3_00 = make_block_s3(0, 0);
    const auto s3_10 = make_block_s3(256, 0);
    const auto s3_01 = make_block_s3(0, 256);
    const auto s3_11 = make_block_s3(256, 256);
    const std::array<float, 9> int_00 = {{0.1f, 0.2f, 0.3f, 0.1f, -0.1f, 0.9f, 0.4f, 0.0f, 0.0f}};
    const std::array<float, 9> int_10 = {{0.8f, 0.1f, 0.2f, -0.3f, 0.2f, 0.5f, 0.7f, 0.0f, 1.0f}};
    const std::array<float, 9> int_01 = {{0.3f, 0.9f, 0.4f, 0.2f, 0.4f, 0.7f, 0.2f, 0.0f, 0.5f}};
    const std::array<float, 9> int_11 = {{0.6f, 0.5f, 0.8f, -0.2f, -0.4f, 0.8f, 0.6f, 0.0f, 0.2f}};

    // Check 4-way corner intersection [240, 272) x [240, 272) -> exact 0.0 across all 4 blocks!
    for (int gy = 240; gy < 272; gy += 5) {
        for (int gx = 240; gx < 272; gx += 5) {
            std::array<float, 9> r00{}, r10{}, r01{}, r11{};
            if (oegproc_eval_canonical_halo_s3(s3_00.data(), 128, 0, 0, gx, gy, int_00.data(), r00.data()) != 0 ||
                oegproc_eval_canonical_halo_s3(s3_10.data(), 128, 256, 0, gx - 256, gy, int_10.data(), r10.data()) != 0 ||
                oegproc_eval_canonical_halo_s3(s3_01.data(), 128, 0, 256, gx, gy - 256, int_01.data(), r01.data()) != 0 ||
                oegproc_eval_canonical_halo_s3(s3_11.data(), 128, 256, 256, gx - 256, gy - 256, int_11.data(), r11.data()) != 0 ||
                r00 != r10 || r00 != r01 || r00 != r11 || r00[7] != 0.0f) {
                std::fprintf(stderr, "4-way S3 corner Halo mismatch at (%d, %d)\n", gx, gy);
                return false;
            }
        }
    }
    // Check 2-way vertical edge [240, 272) x [-16, 272) including collar y in [16, 32) -> exact 0.0!
    for (int gy : std::array<int, 7>{{-16, 0, 15, 22, 128, 231, 271}}) {
        for (int gx : std::array<int, 4>{{240, 255, 256, 271}}) {
            std::array<float, 9> r00{}, r10{};
            if (oegproc_eval_canonical_halo_s3(s3_00.data(), 128, 0, 0, gx, gy, int_00.data(), r00.data()) != 0 ||
                oegproc_eval_canonical_halo_s3(s3_10.data(), 128, 256, 0, gx - 256, gy, int_10.data(), r10.data()) != 0 ||
                r00 != r10) {
                std::fprintf(stderr, "2-way S3 vertical edge Halo mismatch at (%d, %d)\n", gx, gy);
                return false;
            }
        }
    }
    // Corrupting one duplicated corner byte must fail validation with -2.
    auto bad_s3 = s3_00;
    bad_s3[16 + 6] ^= 1u;
    if (oegproc_validate_canonical_edges_s3(bad_s3.data(), 128, 0, 0) != -2) {
        std::fputs("expected duplicated corner mismatch rejection\n", stderr);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_fast_noise()) {
        return 1;
    }
    if (!check_phasor_local_support()) {
        return 1;
    }
    if (!check_coherent_bands()) {
        return 1;
    }
    if (!check_material_input_guards()) {
        return 1;
    }
    if (!check_rans_interleaved()) {
        return 1;
    }
    if (!check_gate1c_phasor_and_s3()) {
        return 1;
    }
    std::puts("gate1_operator_parity: passed");
    return 0;
}
