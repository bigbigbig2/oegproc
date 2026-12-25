#ifndef OEGPROC_MATERIAL_PHYSICAL_UNITS_H
#define OEGPROC_MATERIAL_PHYSICAL_UNITS_H

#include <algorithm>
#include <cmath>

namespace oegproc::physical_units {

// The frozen Haar micro-prior stores linear RGB detail. The surrounding
// Group B field and the BC7 colour plane use sRGB code values.
inline float add_linear_rgb_detail(float srgb, float detail) {
    const float s = std::clamp(srgb, 0.0f, 1.0f);
    const float base = s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
    const float q = std::clamp(base + detail, 0.0f, 1.0f);
    return q <= 0.0031308f ? 12.92f * q : 1.055f * std::pow(q, 1.0f / 2.4f) - 0.055f;
}

// The prior stores +Nxy/Nz; S3 and the optical metrics use height slope -Nxy/Nz.
// The caller reconstructs a bounded positive Nz using the existing S3 contract.
inline float add_prior_to_height_slope(float normal_component, float normal_z, float prior_slope, float height_slope) {
    return (-normal_component / normal_z) - prior_slope + height_slope;
}

}  // namespace oegproc::physical_units
#endif
