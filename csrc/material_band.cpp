#include "material_operator.h"

#include <cmath>
#include <limits>

namespace {

constexpr float turns_to_radians = 6.28318530717958647692f;
constexpr float turns_per_unit = 0x1p-16f;

uint32_t read16(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8);
}

int32_t signed16(uint32_t u) {
    return static_cast<int32_t>(u ^ 32768u) - 32768;
}

// FastNoiseLite v1.1.1 Hash and ValCoord, with explicit wrapping arithmetic.
float lattice_value(uint32_t seed, int32_t x, int32_t y) {
    uint32_t hash = (seed ^ (uint32_t(x) * 501125321u) ^ (uint32_t(y) * 1136930381u)) * 0x27d4eb2du;
    hash *= hash;
    hash ^= hash << 19;
    // This conversion is modulo 2^32 under the C++20 integral conversion rule.
    return static_cast<float>(static_cast<int32_t>(hash)) * 0x1p-31f;
}

float hermite(float t) {
    return (t * t) * (3.0f - 2.0f * t);
}

float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

float phase_noise(uint32_t seed, int32_t x, int32_t y, uint32_t log_cell) {
    const uint32_t cell = 1u << log_cell;
    const int32_t rx = static_cast<int32_t>(uint32_t(x) & (cell - 1u));
    const int32_t ry = static_cast<int32_t>(uint32_t(y) & (cell - 1u));
    const int32_t ix = (x - rx) / static_cast<int32_t>(cell);
    const int32_t iy = (y - ry) / static_cast<int32_t>(cell);
    const float sx = hermite(static_cast<float>(rx) / static_cast<float>(cell));
    const float sy = hermite(static_cast<float>(ry) / static_cast<float>(cell));
    return lerp(
        lerp(lattice_value(seed, ix, iy), lattice_value(seed, ix + 1, iy), sx),
        lerp(lattice_value(seed, ix, iy + 1), lattice_value(seed, ix + 1, iy + 1), sx),
        sy
    );
}

bool valid_band(const uint8_t* band) {
    // See the phase derivative and Nyquist bound in the Gate 0 contract.
    return std::abs(signed16(read16(band + 4))) <= 16384 &&
           std::abs(signed16(read16(band + 6))) <= 16384 &&
           read16(band + 10) <= 16384 && band[12] >= 4 && band[12] <= 8 && band[13] == 0;
}

}  // namespace

extern "C" int32_t oegproc_eval_bands32(
    const uint8_t* records, int32_t records_bytes, int32_t count,
    int32_t origin_x, int32_t origin_y, int32_t local_x, int32_t local_y,
    float out_channels[OEGPROC_MATERIAL_CHANNELS]
) {
    if (out_channels == nullptr || count < 0 || count > OEGPROC_BAND32_MAX_GROUPS ||
        records_bytes != count * OEGPROC_BAND32_BYTES || (count != 0 && records == nullptr) ||
        local_x < -16 || local_x >= 272 || local_y < -16 || local_y >= 272) {
        return -1;
    }
    const int64_t global_x = int64_t{origin_x} + local_x;
    const int64_t global_y = int64_t{origin_y} + local_y;
    if (global_x < std::numeric_limits<int32_t>::min() || global_x > std::numeric_limits<int32_t>::max() ||
        global_y < std::numeric_limits<int32_t>::min() || global_y > std::numeric_limits<int32_t>::max()) {
        return -1;
    }
    const auto x = static_cast<int32_t>(global_x);
    const auto y = static_cast<int32_t>(global_y);
    float result[OEGPROC_MATERIAL_CHANNELS]{};
    for (int32_t k = 0; k < count; ++k) {
        const auto* band = records + k * OEGPROC_BAND32_BYTES;
        if (!valid_band(band)) {
            return -2;
        }
        const uint32_t seed = read16(band) | (read16(band + 2) << 16);
        // The low 16 bits of the unsigned sum are the phase modulo one turn.
        // Multiplying the integer address first avoids f32 cancellation.
        const uint32_t phase = (uint32_t(x) * read16(band + 4) +
                                uint32_t(y) * read16(band + 6) + read16(band + 8)) & 65535u;
        const uint32_t warp = read16(band + 10);
        const float perturbation = warp == 0 ? 0.0f : phase_noise(seed, x, y, band[12]);
        const float turns = (static_cast<float>(phase) + static_cast<float>(warp) * perturbation) * turns_per_unit;
        const float carrier = std::cos(turns_to_radians * turns);
        for (int channel = 0; channel < OEGPROC_MATERIAL_CHANNELS; ++channel) {
            const float gain = static_cast<float>(signed16(read16(band + 14 + 2 * channel))) * 0x1p-15f;
            result[channel] += gain * carrier;
        }
    }
    for (int channel = 0; channel < OEGPROC_MATERIAL_CHANNELS; ++channel) {
        out_channels[channel] = result[channel];
    }
    return 0;
}
