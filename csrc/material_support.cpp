#include "material_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "edge-segments.h"

namespace {

using Point = msdfgen::Point2;
using Curve = std::array<Point, 3>;
using Record = std::array<uint8_t, OEGPROC_CURVE20_BYTES>;
using Records = std::array<Record, OEGPROC_CURVE20_LIMIT>;

constexpr double coordinate_scale = 64.0; // 1/64 px, max component rounding 1/128 px.
constexpr float clip_distance = 8.0f;

void write16(uint8_t* p, int32_t value) {
    const auto u = static_cast<uint16_t>(value);
    p[0] = static_cast<uint8_t>(u);
    p[1] = static_cast<uint8_t>(u >> 8);
}

double read_coordinate(const uint8_t* p) {
    const uint32_t u = uint32_t{p[0]} | (uint32_t{p[1]} << 8);
    return (static_cast<int>(u ^ 32768u) - 32768) / coordinate_scale;
}

Curve decode_curve(const uint8_t* p) {
    return {{{read_coordinate(p), read_coordinate(p + 2)},
             {read_coordinate(p + 4), read_coordinate(p + 6)},
             {read_coordinate(p + 8), read_coordinate(p + 10)}}};
}

bool pack_curve(Record& record, const Curve& curve, uint8_t contour) {
    for (int j = 0; j < 3; ++j) {
        for (int axis = 0; axis < 2; ++axis) {
            const double value = axis == 0 ? curve[j].x : curve[j].y;
            if (!std::isfinite(value) || value < -512.0 || value > 32767 / coordinate_scale) {
                return false;
            }
            write16(record.data() + j * 4 + axis * 2, static_cast<int32_t>(std::lround(value * coordinate_scale)));
        }
    }
    record[12] = contour;
    return true;
}

bool equal(Point a, Point b) {
    return a.x == b.x && a.y == b.y;
}

Point point_at(const std::vector<cv::Point>& ring, int i) {
    const auto p = ring[static_cast<std::size_t>(i) % ring.size()];
    return {double(p.x), double(p.y)};
}

// Least squares for the one free control point with endpoints held fixed.
bool fit_arc(const std::vector<cv::Point>& ring, int first, int last,
             float tolerance, uint8_t contour, Records& records, int& count, int pending = 0) {
    while (first < last) {
        if (count + pending >= OEGPROC_CURVE20_LIMIT) {
            return false;
        }
        const auto start = point_at(ring, first);
        const auto end = point_at(ring, last);
        Point numerator(0, 0);
        double denominator = 0;
        for (int i = first + 1; i < last; ++i) {
            const double t = double(i - first) / (last - first);
            const double u = 1 - t;
            const double w = 2 * t * u;
            numerator += w * (point_at(ring, i) - u*u*start - t*t*end);
            denominator += w*w;
        }
        const auto control = denominator > 0 ? numerator / denominator : .5 * (start + end);
        int split = first;
        double largest = tolerance;
        Record candidate{};
        if (!pack_curve(candidate, {start, control, end}, contour)) {
            return false;
        }
        const auto curve = decode_curve(candidate.data());
        const msdfgen::QuadraticSegment segment(curve[0], curve[1], curve[2]);
        for (int i = first + 1; i < last; ++i) {
            const double t = double(i - first) / (last - first);
            const double error = (segment.point(t) - point_at(ring, i)).length();
            if (error > largest) {
                largest = error;
                split = i;
            }
        }
        if (split == first) {
            records[count++] = candidate;
            return true;
        }
        // Offline recursion is bounded by the paid curve count, including its
        // pending right-hand pieces. Splits occur at an existing contour point.
        if (!fit_arc(ring, first, split, tolerance, contour, records, count, pending + 1)) {
            return false;
        }
        first = split;
    }
    return true;
}

} // namespace

extern "C" int32_t oegproc_fit_support20(
    const float* values, int32_t width, int32_t height, float iso, float max_fit_error,
    uint8_t* records, int32_t records_cap
) {
    if (!values || !records || width <= 0 || width > 288 || height <= 0 || height > 288 ||
        records_cap < 0 || !(iso > 0 && iso <= 1) ||
        !(max_fit_error > 0 && max_fit_error <= clip_distance)) {
        return -1;
    }
    try {
        cv::Mat mask(height, width, CV_8UC1);
        for (int y = 0; y < height; ++y) {
            auto* row = mask.ptr<uint8_t>(y);
            for (int x = 0; x < width; ++x) {
                const float sample = values[y * width + x];
                if (!(sample >= 0 && sample <= 1)) {
                    return -1;
                }
                row[x] = sample >= iso ? 255 : 0;
            }
        }
        cv::Mat labels;
        const int components = cv::connectedComponents(mask, labels, 8, CV_32S) - 1;
        if (components > OEGPROC_CURVE20_LIMIT / 3) {
            return -2;
        }
        std::vector<std::vector<cv::Point>> rings;
        cv::findContours(mask, rings, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        if (rings.size() > OEGPROC_CURVE20_LIMIT / 3) {
            return -2;
        }
        Records buffer{};
        int count = 0;
        for (std::size_t id = 0; id < rings.size(); ++id) {
            auto& ring = rings[id];
            if (ring.size() < 3 || cv::contourArea(ring) == 0) {
                return -2;
            }
            std::vector<cv::Point> corners;
            cv::approxPolyDP(ring, corners, max_fit_error, true);
            if (corners.size() < 3 || corners.size() > OEGPROC_CURVE20_LIMIT - static_cast<unsigned>(count)) {
                return -2;
            }
            const auto start = std::find(ring.begin(), ring.end(), corners.front());
            if (start == ring.end()) {
                return -2;
            }
            std::rotate(ring.begin(), start, ring.end());
            int previous = 0;
            for (int i = 1; i <= static_cast<int>(ring.size()); ++i) {
                const auto& vertex = ring[static_cast<std::size_t>(i) % ring.size()];
                if (std::find(corners.begin(), corners.end(), vertex) != corners.end()) {
                    if (!fit_arc(ring, previous, i, max_fit_error, static_cast<uint8_t>(id), buffer, count)) {
                        return -2;
                    }
                    previous = i;
                }
            }
        }
        if (count * OEGPROC_CURVE20_BYTES > records_cap) {
            return -2;
        }
        std::memcpy(records, buffer.data(), static_cast<std::size_t>(count) * OEGPROC_CURVE20_BYTES);
        return count;
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t oegproc_support_distance20(
    const uint8_t* records, int32_t records_bytes, float x, float y, float out[3]
) {
    constexpr int max_bytes = OEGPROC_CURVE20_BYTES * OEGPROC_CURVE20_LIMIT;
    if (!out || records_bytes < 0 || records_bytes > max_bytes ||
        records_bytes % OEGPROC_CURVE20_BYTES != 0 || (records_bytes && !records) ||
        !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }
    const Point query(x, y);
    Point closest(0, 0);
    Point first(0, 0);
    Point last(0, 0);
    double minimum = clip_distance;
    int previous_id = -1;
    int ring_count = 0;
    bool inside = false;
    for (int i = 0; i < records_bytes; i += OEGPROC_CURVE20_BYTES) {
        const auto curve = decode_curve(records + i);
        const int id = records[i + 12];
        if (id != previous_id) {
            if (id != previous_id + 1 || (ring_count && (ring_count < 3 || !equal(last, first)))) {
                return -2;
            }
            ring_count = 0;
            first = curve[0];
            previous_id = id;
        } else if (!equal(last, curve[0])) {
            return -2;
        }
        if (equal(curve[0], curve[2])) {
            return -2;
        }
        last = curve[2];
        ++ring_count;
        const msdfgen::QuadraticSegment segment(curve[0], curve[1], curve[2]);
        double crossings[3];
        int directions[3];
        const int count = segment.scanlineIntersections(crossings, directions, y);
        for (int k = 0; k < count; ++k) {
            inside ^= crossings[k] > x;
        }
        double t;
        segment.signedDistance(query, t);
        // The upstream endpoint parameter can be an extrapolation. Compare
        // both endpoints with the clamped curve candidate before deriving the gradient.
        auto point = segment.point(std::max(0.0, std::min(t, 1.0)));
        auto distance = (query - point).length();
        for (int j : {0, 2}) {
            const auto endpoint_distance = (query - curve[j]).length();
            if (endpoint_distance < distance) {
                distance = endpoint_distance;
                point = curve[j];
            }
        }
        if (distance < minimum) {
            minimum = distance;
            closest = point;
        }
    }
    if (ring_count && (ring_count < 3 || !equal(last, first))) {
        return -2;
    }
    const float sign = inside ? 1.0f : -1.0f;
    Point gradient(0, 0);
    if (minimum > 0 && minimum < clip_distance) {
        gradient = (query - closest).normalize();
    }
    out[0] = minimum == 0 ? 0.0f : sign * static_cast<float>(minimum);
    out[1] = sign * static_cast<float>(gradient.x);
    out[2] = sign * static_cast<float>(gradient.y);
    return 0;
}
