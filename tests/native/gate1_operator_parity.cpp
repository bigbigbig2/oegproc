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
    std::puts("gate1_operator_parity: passed");
    return 0;
}
