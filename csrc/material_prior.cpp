#include "material_operator.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace {

constexpr int channels = 7;
constexpr int factors = channels * (channels + 1) / 2;
constexpr int bins = 6;
constexpr int header_bytes = 64;
constexpr int bin_bytes = 4 * (1 + 2 * factors);
constexpr int total_bytes = header_bytes + bins * bin_bytes;

uint32_t load_le(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}

float load_f32(const uint8_t* p) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bits = load_le(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

} // namespace

extern "C" int32_t oegproc_sample_micro_prior(
    const uint8_t* bundle, int32_t bundle_bytes, int32_t bin,
    float uniform_draw, const float standard_normal[7], float out_coefficient[7]
) {
    if (!bundle || !standard_normal || !out_coefficient || bundle_bytes != total_bytes ||
        bin < 0 || bin >= bins || !(uniform_draw >= 0.0f && uniform_draw < 1.0f)) {
        return -1;
    }
    if (std::memcmp(bundle, "OEGPRIOR", 8) != 0 || load_le(bundle + 8) != 0x00040000u ||
        load_le(bundle + 12) != total_bytes || load_le(bundle + 16) != 1) {
        return -2;
    }
    const auto* record = bundle + header_bytes + bin * bin_bytes;
    const float weight = load_f32(record);
    if (!(weight >= 0.0f && weight <= 1.0f)) {
        return -2;
    }
    const auto* factor = record + 4 + (uniform_draw < weight ? 0 : 4 * factors);
    float result[channels]{};
    for (int row = 0; row < channels; ++row) {
        for (int col = 0; col <= row; ++col, factor += 4) {
            const float value = load_f32(factor);
            if (!std::isfinite(value) || (col == row && !(value > 0.0f))) {
                return -2;
            }
            result[row] += value * standard_normal[col];
        }
        if (!std::isfinite(result[row])) {
            return -1;
        }
    }
    std::memcpy(out_coefficient, result, sizeof(result));
    return 0;
}
