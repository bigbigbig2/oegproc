#include "material_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

int main() {
    constexpr int size = 80;
    constexpr float half_straight = 9;
    constexpr float radius = 19;
    constexpr float center = size / 2;
    constexpr float weak = 4.0f / 255.0f;
    auto distance = [](float x, float y) {
        const float dx = std::abs(x - center) - half_straight;
        const float dy = std::abs(y - center) - half_straight;
        return radius - (std::hypot(std::max(dx, 0.0f), std::max(dy, 0.0f)) +
                         std::min(std::max(dx, dy), 0.0f));
    };
    std::array<float, size * size> source{};
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            source[y * size + x] = weak * std::clamp(.5f + distance(float(x), float(y)), 0.0f, 1.0f);
        }
    }
    std::array<uint8_t, OEGPROC_CURVE20_BYTES * OEGPROC_CURVE20_LIMIT> records{};
    // Allow up to 1.5 px fit error against the digitized contour. The
    // 45-degree convex boundary is within sqrt(2) of a contour texel and
    // the fixture's analytic radial probes then allow 3 px total error.
    const int count = oegproc_fit_support20(source.data(), size, size, weak / 2, 1.5f,
                                            records.data(), static_cast<int>(records.size()));
    if (count <= 0 || count > OEGPROC_CURVE20_LIMIT) {
        std::fprintf(stderr, "rounded-box fit failed: %d\n", count);
        return 1;
    }
    const int used = count * OEGPROC_CURVE20_BYTES;
    float sample[3]{};
    float worst_distance = 0;
    float min_alignment = 1;
    for (const auto& ray : std::array<std::array<float, 2>, 3>{{{{.8f, .6f}}, {{.6f, .8f}}, {{.70710678f, .70710678f}}}}) {
        for (float offset : {-4.0f, 4.0f}) {
            const float x = center + half_straight + (radius + offset) * ray[0];
            const float y = center + half_straight + (radius + offset) * ray[1];
            if (oegproc_support_distance20(records.data(), used, x, y, sample) != 0 ||
                !(std::abs(sample[0] - distance(x, y)) <= 3.0f) ||
                !(-sample[1] * ray[0] - sample[2] * ray[1] > .7f)) {
                std::fprintf(stderr, "corner probe (%.3f, %.3f): %.3f vs %.3f, gradient (%.3f, %.3f)\n",
                             x, y, sample[0], distance(x, y), sample[1], sample[2]);
                return 2;
            }
            worst_distance = std::max(worst_distance, std::abs(sample[0] - distance(x, y)));
            min_alignment = std::min(min_alignment, -sample[1] * ray[0] - sample[2] * ray[1]);
        }
    }
    if (oegproc_support_distance20(records.data(), used, center, center, sample) || sample[0] != 8 ||
        weak * std::clamp(.5f + sample[0], 0.0f, 1.0f) != weak ||
        oegproc_support_distance20(records.data(), used, 0, 0, sample) || sample[0] != -8 ||
        weak * std::clamp(.5f + sample[0], 0.0f, 1.0f) != 0 ||
        oegproc_support_distance20(nullptr, 0, 0, 0, sample) || sample[0] != -8 ||
        oegproc_fit_support20(source.data(), size, size, weak / 2, 1.5f, records.data(), 19) != -2) {
        std::fputs("support interior/exterior, empty stream or output capacity mismatch\n", stderr);
        return 3;
    }
    source.fill(0);
    source[25] = weak;
    if (oegproc_fit_support20(source.data(), size, size, weak / 2, 1.5f, records.data(), 320) != -2) {
        std::fputs("singleton support must be rejected by the curve initializer\n", stderr);
        return 4;
    }
    std::printf("S0: %d curves, %d B; max distance error %.6g px, min gradient cosine %.6g\n",
                count, used, worst_distance, min_alignment);
    return 0;
}
