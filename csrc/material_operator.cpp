#include "material_operator.h"

#include <array>
#include <cmath>
#include <cstring>

#include "FastNoiseLite.h"
#include "rans_byte.h"

namespace {

constexpr uint32_t kRansScaleBits = 10;
constexpr uint32_t kRansFrequencies[4] = {128u, 256u, 256u, 384u};
constexpr uint32_t kRansStarts[4] = {0u, 128u, 384u, 640u};
constexpr int32_t kRansStateBytes = 4 * 4;
constexpr uint32_t kRansStateLimit = RANS_BYTE_L << 8;

// Let y be the initial state divided by 256 if a byte is emitted and
// the initial state otherwise. The smallest emission threshold is 2^28,
// so y >= 2^20. The update is >= ((y - 1) / 384 - 1) * 1024 >= 2*y.
// Four final states each hold less than eight bits above the initial state.
static_assert(OEGPROC_RANS4_MAX_SYMBOLS == 8 * (OEGPROC_RANS4_MAX_BYTES - kRansStateBytes) + 32);

static_assert(sizeof(oegproc_phasor16) == 16, "phasor records must remain 16 bytes");

float decode_unit(uint32_t value, uint32_t bits) {
    const uint32_t mask = (1u << bits) - 1u;
    return static_cast<float>(value & mask) / static_cast<float>(mask);
}

uint32_t packed_field(uint64_t packed, uint32_t shift, uint32_t bits) {
    return static_cast<uint32_t>((packed >> shift) & ((uint64_t{1} << bits) - 1u));
}

uint8_t decode_rans_symbol(uint32_t slot) {
    uint8_t symbol = 0;
    while (symbol < 3 && slot >= kRansStarts[symbol + 1]) {
        ++symbol;
    }
    return symbol;
}

uint32_t read_u32_le(const uint8_t* bytes) {
    return uint32_t{bytes[0]} | (uint32_t{bytes[1]} << 8) |
           (uint32_t{bytes[2]} << 16) | (uint32_t{bytes[3]} << 24);
}

}  // namespace

extern "C" int32_t oegproc_material_noise2d(
    int32_t mode,
    int32_t seed,
    float frequency,
    float x,
    float y,
    float* out_value
) {
    if (out_value == nullptr || (mode != 0 && mode != 1) || !std::isfinite(frequency) || frequency <= 0.0f ||
        !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }
    // OpenSimplex2S skew increases either component by less than 2x.
    // Leave integer range for the floor/round and lattice neighbor offsets.
    constexpr float lattice_limit = 0x1p29f;
    if (!(std::abs(x * frequency) < lattice_limit && std::abs(y * frequency) < lattice_limit)) {
        return -1;
    }
    FastNoiseLite noise(seed);
    noise.SetFrequency(frequency);
    noise.SetNoiseType(mode == 0 ? FastNoiseLite::NoiseType_OpenSimplex2S
                                 : FastNoiseLite::NoiseType_Cellular);
    noise.SetFractalType(FastNoiseLite::FractalType_None);
    noise.SetCellularDistanceFunction(FastNoiseLite::CellularDistanceFunction_EuclideanSq);
    noise.SetCellularReturnType(FastNoiseLite::CellularReturnType_Distance);
    *out_value = noise.GetNoise(x, y);
    return 0;
}

extern "C" int32_t oegproc_material_noise2d_grid(
    int32_t mode,
    int32_t seed,
    float frequency,
    const float* xy_pairs,
    int32_t count,
    float* out_values
) {
    if (xy_pairs == nullptr || out_values == nullptr || count <= 0 || count > 1048576 ||
        (mode != 0 && mode != 1) || !std::isfinite(frequency) || frequency <= 0.0f) {
        return -1;
    }
    constexpr float lattice_limit = 0x1p29f;
    FastNoiseLite noise(seed);
    noise.SetFrequency(frequency);
    noise.SetNoiseType(mode == 0 ? FastNoiseLite::NoiseType_OpenSimplex2S
                                 : FastNoiseLite::NoiseType_Cellular);
    noise.SetFractalType(FastNoiseLite::FractalType_None);
    noise.SetCellularDistanceFunction(FastNoiseLite::CellularDistanceFunction_EuclideanSq);
    noise.SetCellularReturnType(FastNoiseLite::CellularReturnType_Distance);

    for (int32_t i = 0; i < count; ++i) {
        const float x = xy_pairs[2 * i];
        const float y = xy_pairs[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y) ||
            !(std::abs(x * frequency) < lattice_limit && std::abs(y * frequency) < lattice_limit)) {
            return -1;
        }
        out_values[i] = noise.GetNoise(x, y);
    }
    return 0;
}

extern "C" int32_t oegproc_eval_phasor16(
    const oegproc_phasor16* record,
    float x,
    float y,
    float* out_value
) {
    if (record == nullptr || out_value == nullptr || !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }

    const float cx = -16.0f + decode_unit(packed_field(record->geometry_packed, 0, 12), 12) * 320.0f;
    const float cy = -16.0f + decode_unit(packed_field(record->geometry_packed, 12, 12), 12) * 320.0f;
    const float direction = decode_unit(packed_field(record->geometry_packed, 24, 10), 10) * 6.28318530717958647692f;
    const float frequency = 0.25f + decode_unit(packed_field(record->geometry_packed, 34, 10), 10) * 7.75f;
    const float phase = decode_unit(packed_field(record->geometry_packed, 44, 10), 10) * 6.28318530717958647692f;
    const float radius = 1.0f + decode_unit(packed_field(record->geometry_packed, 54, 10), 10) * 7.0f;

    const float dx = x - cx;
    const float dy = y - cy;
    const float radius_sq = radius * radius;
    const float distance_sq = dx * dx + dy * dy;
    if (distance_sq >= radius_sq) {
        *out_value = 0.0f;
        return 0;
    }

    const float normalized_distance_sq = distance_sq / radius_sq;
    const float hann = 0.5f + 0.5f * std::cos(3.14159265358979323846f * normalized_distance_sq);
    const float envelope = std::exp(-3.14159265358979323846f * normalized_distance_sq);
    const float projection = dx * std::cos(direction) + dy * std::sin(direction);
    const float phase_value = std::cos(6.28318530717958647692f * frequency * projection + phase);
    *out_value = (static_cast<float>(record->amplitude[0]) / 127.0f) * envelope * hann * phase_value;
    return 0;
}

extern "C" int32_t oegproc_rans4_encode_u2(
    const uint8_t* symbols,
    int32_t count,
    uint8_t* out_buf,
    int32_t out_cap
) {
    if (symbols == nullptr || out_buf == nullptr || count <= 0 ||
        count > OEGPROC_RANS4_MAX_SYMBOLS || (count & 3) != 0 || out_cap < kRansStateBytes) {
        return -1;
    }

    std::array<uint8_t, OEGPROC_RANS4_MAX_BYTES> scratch;
    const int32_t capacity = out_cap < OEGPROC_RANS4_MAX_BYTES ? out_cap : OEGPROC_RANS4_MAX_BYTES;
    uint8_t* const end = scratch.data() + capacity;
    uint8_t* const body_begin = scratch.data() + kRansStateBytes;
    uint8_t* write_pointer = end;
    RansState states[4] = {};
    for (RansState& state : states) {
        RansEncInit(&state);
    }

    for (int32_t index = count; index-- > 0;) {
        const uint8_t symbol = symbols[index];
        if (symbol >= 4) {
            return -2;
        }
        const uint32_t lane = static_cast<uint32_t>(index) & 3u;
        // RansEncPut writes at most one byte for this model. After one shift
        // the state is below 2^23, while the smallest threshold is 2^28.
        const uint32_t threshold = ((RANS_BYTE_L >> kRansScaleBits) << 8) * kRansFrequencies[symbol];
        if (write_pointer == body_begin && states[lane] >= threshold) {
            return -3;
        }
        RansEncPut(
            &states[lane],
            &write_pointer,
            kRansStarts[symbol],
            kRansFrequencies[symbol],
            kRansScaleBits
        );
    }
    for (int lane = 3; lane >= 0; --lane) {
        RansEncFlush(&states[lane], &write_pointer);
    }

    const auto encoded_size = end - write_pointer;
    std::memcpy(out_buf, write_pointer, static_cast<std::size_t>(encoded_size));
    return static_cast<int32_t>(encoded_size);
}

extern "C" int32_t oegproc_rans4_decode_u2(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_count,
    uint8_t* out_symbols
) {
    if (in_buf == nullptr || out_symbols == nullptr || in_len < kRansStateBytes ||
        in_len > OEGPROC_RANS4_MAX_BYTES || expected_count <= 0 ||
        expected_count > OEGPROC_RANS4_MAX_SYMBOLS || (expected_count & 3) != 0) {
        return -1;
    }

    const uint8_t* state_pointer = in_buf;
    const uint8_t* byte_pointer = in_buf + kRansStateBytes;
    const uint8_t* byte_end = in_buf + in_len;
    RansState states[4] = {};
    for (RansState& state : states) {
        state = read_u32_le(state_pointer);
        state_pointer += 4;
        if (state < RANS_BYTE_L || state >= kRansStateLimit) {
            return -2;
        }
    }

    for (int32_t index = 0; index < expected_count; ++index) {
        const uint32_t lane = static_cast<uint32_t>(index) & 3u;
        const uint32_t slot = RansDecGet(&states[lane], kRansScaleBits);
        const uint8_t symbol = decode_rans_symbol(slot);
        out_symbols[index] = symbol;
        RansDecAdvanceStep(
            &states[lane],
            kRansStarts[symbol],
            kRansFrequencies[symbol],
            kRansScaleBits
        );
        if (states[lane] < RANS_BYTE_L) {
            if (byte_pointer == byte_end) {
                return -3;
            }
            states[lane] = (states[lane] << 8u) | *byte_pointer++;
        }
    }
    for (RansState state : states) {
        if (state != RANS_BYTE_L) {
            return -3;
        }
    }
    return byte_pointer == byte_end ? in_len : -3;
}
