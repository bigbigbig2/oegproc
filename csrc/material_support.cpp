#include "material_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "edge-segments.h"

namespace {

using Point = msdfgen::Point2;

constexpr double kCoordScale = 64.0; // Exact 1/64 px quantization grid.
constexpr double kClipDistance = 8.0;
constexpr int kMinStreamBytes = 28;  // 4 B header + 1*8 B ring + 2*8 B segments.

struct Q6Point {
    int32_t x;
    int32_t y;
    bool operator==(const Q6Point& other) const { return x == other.x && y == other.y; }
    bool operator!=(const Q6Point& other) const { return !(*this == other); }
};

struct PackedSeg {
    Q6Point ctrl;
    Q6Point end;
};

struct PackedRing {
    Q6Point start;
    std::vector<PackedSeg> segs;
};

void write_u16_le(uint8_t* p, int32_t value) {
    const auto u = static_cast<uint16_t>(value);
    p[0] = static_cast<uint8_t>(u);
    p[1] = static_cast<uint8_t>(u >> 8);
}

int32_t read_i16_le(const uint8_t* p) {
    const uint32_t u = uint32_t{p[0]} | (uint32_t{p[1]} << 8);
    return static_cast<int32_t>(u ^ 32768u) - 32768;
}

Point q6_to_point(Q6Point q) {
    return {static_cast<double>(q.x) / kCoordScale, static_cast<double>(q.y) / kCoordScale};
}

bool quantize_point(Point pt, Q6Point& out) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
        return false;
    }
    const long rx = std::lround(pt.x * kCoordScale);
    const long ry = std::lround(pt.y * kCoordScale);
    if (rx < -32768L || rx > 32767L || ry < -32768L || ry > 32767L) {
        return false;
    }
    out = {static_cast<int32_t>(rx), static_cast<int32_t>(ry)};
    return true;
}

Point ring_point(const std::vector<cv::Point>& ring, int idx) {
    const auto p = ring[static_cast<std::size_t>(idx) % ring.size()];
    return {static_cast<double>(p.x), static_cast<double>(p.y)};
}

// Constrained least-squares quadratic Bezier arc fitter with fixed endpoints.
bool fit_arc_chained(
    const std::vector<cv::Point>& ring,
    int first,
    int last,
    double tolerance,
    int max_segs,
    std::vector<PackedSeg>& out_segs,
    int pending = 0
) {
    while (first < last) {
        if (static_cast<int>(out_segs.size()) + pending >= max_segs) {
            return false;
        }
        const Point start_pt = ring_point(ring, first);
        const Point end_pt = ring_point(ring, last);
        Q6Point start_q{}, end_q{};
        if (!quantize_point(start_pt, start_q) || !quantize_point(end_pt, end_q)) {
            return false;
        }

        Point numerator(0.0, 0.0);
        double denominator = 0.0;
        for (int i = first + 1; i < last; ++i) {
            const double t = static_cast<double>(i - first) / static_cast<double>(last - first);
            const double u = 1.0 - t;
            const double w = 2.0 * t * u;
            numerator += w * (ring_point(ring, i) - (u * u) * start_pt - (t * t) * end_pt);
            denominator += w * w;
        }
        const Point ctrl_raw = (denominator > 0.0) ? (numerator / denominator) : (0.5 * (start_pt + end_pt));
        Q6Point ctrl_q{};
        if (!quantize_point(ctrl_raw, ctrl_q)) {
            // Clamp control point into Q6 representable range if sharp bend overshot.
            const Point clamped{
                std::clamp(ctrl_raw.x, -511.0, 511.0),
                std::clamp(ctrl_raw.y, -511.0, 511.0)
            };
            if (!quantize_point(clamped, ctrl_q)) {
                return false;
            }
        }

        const msdfgen::QuadraticSegment segment(
            q6_to_point(start_q), q6_to_point(ctrl_q), q6_to_point(end_q)
        );
        int split = first;
        double largest = tolerance;
        for (int i = first + 1; i < last; ++i) {
            const double t = static_cast<double>(i - first) / static_cast<double>(last - first);
            const double err = (segment.point(t) - ring_point(ring, i)).length();
            if (err > largest) {
                largest = err;
                split = i;
            }
        }
        if (split == first) {
            if (!(start_q == ctrl_q && ctrl_q == end_q)) {
                out_segs.push_back({ctrl_q, end_q});
            }
            return true;
        }
        if (!fit_arc_chained(ring, first, split, tolerance, max_segs, out_segs, pending + 1)) {
            return false;
        }
        first = split;
    }
    return true;
}

bool fit_closed_ring_with_tol(
    const std::vector<cv::Point>& raw_ring,
    double tolerance,
    int max_segs,
    PackedRing& out_ring
) {
    if (raw_ring.size() < 3 || max_segs < 2) {
        return false;
    }
    std::vector<cv::Point> corners;
    cv::approxPolyDP(raw_ring, corners, tolerance, true);
    if (corners.empty()) {
        return false;
    }

    std::vector<cv::Point> ring = raw_ring;
    const auto start_it = std::find(ring.begin(), ring.end(), corners.front());
    if (start_it != ring.end()) {
        std::rotate(ring.begin(), start_it, ring.end());
    }

    // Build strictly monotonic index anchors along the closed chain so repeated
    // pixel coordinates on pinched necks never false-match an earlier index.
    const int n = static_cast<int>(ring.size());
    std::vector<int> anchors;
    anchors.reserve(corners.size() + 2);
    anchors.push_back(0);
    int cursor = 1;
    for (std::size_t c = 1; c < corners.size() && cursor < n; ++c) {
        for (int i = cursor; i < n; ++i) {
            if (ring[static_cast<std::size_t>(i)] == corners[c]) {
                anchors.push_back(i);
                cursor = i + 1;
                break;
            }
        }
    }
    if (anchors.size() < 2) {
        anchors.push_back(n / 2);
    }
    anchors.push_back(n);

    if (static_cast<int>(anchors.size()) - 1 > max_segs) {
        return false;
    }

    Q6Point start_q{};
    if (!quantize_point(ring_point(ring, 0), start_q)) {
        return false;
    }

    std::vector<PackedSeg> segs;
    segs.reserve(static_cast<std::size_t>(max_segs));
    for (std::size_t m = 0; m + 1 < anchors.size(); ++m) {
        if (!fit_arc_chained(ring, anchors[m], anchors[m + 1], tolerance, max_segs, segs)) {
            return false;
        }
    }

    // If a 2-anchor loop collapsed to 1 segment or needs closure guarantee:
    if (segs.size() < 2) {
        segs.clear();
        const int mid = std::max(1, n / 2);
        if (!fit_arc_chained(ring, 0, mid, tolerance, max_segs, segs) ||
            !fit_arc_chained(ring, mid, n, tolerance, max_segs, segs) ||
            segs.size() < 2) {
            return false;
        }
    }
    segs.back().end = start_q;
    out_ring.start = start_q;
    out_ring.segs = std::move(segs);
    return true;
}

double compute_ring_contrast_score(
    const std::vector<cv::Point>& ring,
    double area,
    const float* values,
    int32_t width,
    int32_t height
) {
    const int n = static_cast<int>(ring.size());
    const int stride = std::max(1, n / 64);
    double contrast_sum = 0.0;
    int samples = 0;
    for (int i = 0; i < n; i += stride) {
        const int cx = ring[static_cast<std::size_t>(i)].x;
        const int cy = ring[static_cast<std::size_t>(i)].y;
        float lo = 1.0f;
        float hi = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            const int yy = std::clamp(cy + dy, 0, height - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = std::clamp(cx + dx, 0, width - 1);
                const float v = values[yy * width + xx];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        contrast_sum += static_cast<double>(hi - lo);
        ++samples;
    }
    const double mean_contrast = samples > 0 ? (contrast_sum / samples) : 0.0;
    return area * (0.25 + mean_contrast);
}

}  // namespace

extern "C" int32_t oegproc_fit_support_s0(
    const float* values,
    int32_t width,
    int32_t height,
    float iso,
    float max_fit_error,
    float min_ring_area,
    uint8_t* out_stream,
    int32_t out_cap
) {
    if (!values || width <= 0 || width > 288 || height <= 0 || height > 288 ||
        out_cap < 0 || (out_cap > 0 && !out_stream) ||
        !(iso > 0.0f && iso <= 1.0f) ||
        !(max_fit_error > 0.0f && max_fit_error <= static_cast<float>(kClipDistance)) ||
        !(std::isfinite(min_ring_area) && min_ring_area >= 0.0f)) {
        return -1;
    }
    try {
        cv::Mat mask(height, width, CV_8UC1);
        for (int32_t y = 0; y < height; ++y) {
            auto* row = mask.ptr<uint8_t>(y);
            for (int32_t x = 0; x < width; ++x) {
                const float sample = values[y * width + x];
                if (!(sample >= 0.0f && sample <= 1.0f)) {
                    return -1;
                }
                row[x] = (sample >= iso) ? 255 : 0;
            }
        }

        std::vector<std::vector<cv::Point>> rings;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(mask, rings, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_NONE);
        if (rings.empty()) {
            return 0;
        }

        const double area_floor = std::max(static_cast<double>(min_ring_area), 1.0);
        const int num_rings = static_cast<int>(rings.size());
        std::vector<bool> valid(static_cast<std::size_t>(num_rings), false);
        std::vector<double> scores(static_cast<std::size_t>(num_rings), 0.0);
        int valid_count = 0;

        for (int i = 0; i < num_rings; ++i) {
            const auto& r = rings[static_cast<std::size_t>(i)];
            if (r.size() < 3) {
                continue;
            }
            const double area = std::abs(cv::contourArea(r));
            if (area < area_floor) {
                continue;
            }
            valid[static_cast<std::size_t>(i)] = true;
            scores[static_cast<std::size_t>(i)] = compute_ring_contrast_score(r, area, values, width, height);
            ++valid_count;
        }

        if (valid_count == 0) {
            return 0;
        }
        const int byte_limit = std::min<int>(out_cap, OEGPROC_SUPPORT_OFFLINE_MAX_BYTES);
        if (byte_limit < kMinStreamBytes) {
            return -2;
        }

        std::vector<int> order;
        order.reserve(static_cast<std::size_t>(valid_count));
        for (int i = 0; i < num_rings; ++i) {
            if (valid[static_cast<std::size_t>(i)]) {
                order.push_back(i);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
        });

        std::vector<PackedRing> chosen;
        std::vector<bool> accepted(static_cast<std::size_t>(num_rings), false);
        int used_segs = 0;

        auto try_add_ring = [&](int idx, auto&& self) -> void {
            if (accepted[static_cast<std::size_t>(idx)] ||
                static_cast<int>(chosen.size()) >= OEGPROC_SUPPORT_OFFLINE_MAX_RINGS) {
                return;
            }
            // Ensure valid enclosing parent is emitted before an inner hole so
            // even-odd parity never inverts an orphan hole into a filled island.
            const int parent = hierarchy[static_cast<std::size_t>(idx)][3];
            if (parent >= 0) {
                if (!valid[static_cast<std::size_t>(parent)]) {
                    return;
                }
                if (!accepted[static_cast<std::size_t>(parent)]) {
                    self(parent, self);
                    if (!accepted[static_cast<std::size_t>(parent)]) {
                        return;
                    }
                }
            }
            if (static_cast<int>(chosen.size()) >= OEGPROC_SUPPORT_OFFLINE_MAX_RINGS) {
                return;
            }
            const int bytes_used = 4 + 8 * static_cast<int>(chosen.size()) + 8 * used_segs;
            const int rem_bytes = byte_limit - bytes_used - 8; // 8 B for this ring header.
            const int max_segs_by_bytes = rem_bytes / 8;
            const int max_segs_left = std::min(
                max_segs_by_bytes,
                OEGPROC_SUPPORT_OFFLINE_MAX_SEGS - used_segs
            );
            if (max_segs_left < 2) {
                return;
            }

            const std::array<double, 3> tolerances{
                static_cast<double>(max_fit_error),
                std::min(kClipDistance, static_cast<double>(max_fit_error) * 1.6),
                std::min(kClipDistance, static_cast<double>(max_fit_error) * 2.5)
            };
            PackedRing fitted{};
            for (double tol : tolerances) {
                if (fit_closed_ring_with_tol(rings[static_cast<std::size_t>(idx)], tol, max_segs_left, fitted)) {
                    used_segs += static_cast<int>(fitted.segs.size());
                    chosen.push_back(std::move(fitted));
                    accepted[static_cast<std::size_t>(idx)] = true;
                    return;
                }
            }
        };

        for (int idx : order) {
            try_add_ring(idx, try_add_ring);
        }

        if (chosen.empty()) {
            return -2;
        }

        const int total_bytes = 4 + 8 * static_cast<int>(chosen.size()) + 8 * used_segs;
        if (total_bytes > byte_limit) {
            return -2;
        }

        std::array<uint8_t, OEGPROC_SUPPORT_OFFLINE_MAX_BYTES> buf{};
        buf[0] = static_cast<uint8_t>(chosen.size());
        buf[1] = static_cast<uint8_t>(used_segs);
        buf[2] = 0;
        buf[3] = 0;

        uint8_t* ring_out = buf.data() + 4;
        uint8_t* seg_out = ring_out + 8 * chosen.size();
        int seg_cursor = 0;
        for (const auto& r : chosen) {
            write_u16_le(ring_out, r.start.x);
            write_u16_le(ring_out + 2, r.start.y);
            ring_out[4] = static_cast<uint8_t>(seg_cursor);
            ring_out[5] = static_cast<uint8_t>(r.segs.size());
            ring_out[6] = 0;
            ring_out[7] = 0;
            ring_out += 8;
            for (const auto& s : r.segs) {
                write_u16_le(seg_out, s.ctrl.x);
                write_u16_le(seg_out + 2, s.ctrl.y);
                write_u16_le(seg_out + 4, s.end.x);
                write_u16_le(seg_out + 6, s.end.y);
                seg_out += 8;
                ++seg_cursor;
            }
        }

        std::memcpy(out_stream, buf.data(), static_cast<std::size_t>(total_bytes));
        return total_bytes;
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t oegproc_support_s0_eval_msdfgen(
    const uint8_t* stream,
    int32_t stream_bytes,
    float x,
    float y,
    float out_distance_gradient[3]
) {
    if (!out_distance_gradient || stream_bytes < 0 ||
        stream_bytes > OEGPROC_SUPPORT_OFFLINE_MAX_BYTES ||
        !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }
    if (stream_bytes == 0) {
        out_distance_gradient[0] = -static_cast<float>(kClipDistance);
        out_distance_gradient[1] = 0.0f;
        out_distance_gradient[2] = 0.0f;
        return 0;
    }
    if (!stream || stream_bytes < kMinStreamBytes || (stream_bytes & 3) != 0) {
        return -2;
    }

    const int32_t ring_count = stream[0];
    const int32_t total_segs = stream[1];
    if (ring_count < 1 || ring_count > OEGPROC_SUPPORT_OFFLINE_MAX_RINGS ||
        total_segs < 2 || total_segs > OEGPROC_SUPPORT_OFFLINE_MAX_SEGS ||
        stream[2] != 0 || stream[3] != 0 ||
        stream_bytes != 4 + 8 * ring_count + 8 * total_segs) {
        return -2;
    }

    const uint8_t* const rings_base = stream + 4;
    const uint8_t* const segs_base = rings_base + 8 * ring_count;

    int32_t expected_seg = 0;
    for (int32_t r = 0; r < ring_count; ++r) {
        const uint8_t* const rh = rings_base + 8 * r;
        const Q6Point start_q{read_i16_le(rh), read_i16_le(rh + 2)};
        const int32_t first_seg = rh[4];
        const int32_t seg_count = rh[5];
        if (first_seg != expected_seg || seg_count < 2 ||
            first_seg + seg_count > total_segs || rh[6] != 0 || rh[7] != 0) {
            return -2;
        }
        Q6Point prev_q = start_q;
        for (int32_t s = 0; s < seg_count; ++s) {
            const uint8_t* const sh = segs_base + 8 * (first_seg + s);
            const Q6Point ctrl_q{read_i16_le(sh), read_i16_le(sh + 2)};
            const Q6Point end_q{read_i16_le(sh + 4), read_i16_le(sh + 6)};
            if (prev_q == ctrl_q && ctrl_q == end_q) {
                return -2;
            }
            prev_q = end_q;
        }
        if (prev_q != start_q) {
            return -2;
        }
        expected_seg += seg_count;
    }
    if (expected_seg != total_segs) {
        return -2;
    }

    const Point query(static_cast<double>(x), static_cast<double>(y));
    Point closest(0.0, 0.0);
    double minimum = kClipDistance;
    bool inside = false;

    for (int32_t r = 0; r < ring_count; ++r) {
        const uint8_t* const rh = rings_base + 8 * r;
        Point p0 = q6_to_point({read_i16_le(rh), read_i16_le(rh + 2)});
        const int32_t first_seg = rh[4];
        const int32_t seg_count = rh[5];
        for (int32_t s = 0; s < seg_count; ++s) {
            const uint8_t* const sh = segs_base + 8 * (first_seg + s);
            const Point p1 = q6_to_point({read_i16_le(sh), read_i16_le(sh + 2)});
            const Point p2 = q6_to_point({read_i16_le(sh + 4), read_i16_le(sh + 6)});

            const msdfgen::QuadraticSegment segment(p0, p1, p2);
            double crossings[3]{};
            int directions[3]{};
            const int count = segment.scanlineIntersections(crossings, directions, query.y);
            for (int k = 0; k < count; ++k) {
                inside ^= (crossings[k] > query.x);
            }
            double t = 0.0;
            segment.signedDistance(query, t);
            Point point = segment.point(std::clamp(t, 0.0, 1.0));
            double distance = (query - point).length();
            for (const Point& ep : {p0, p2}) {
                const double ep_dist = (query - ep).length();
                if (ep_dist < distance) {
                    distance = ep_dist;
                    point = ep;
                }
            }
            if (distance < minimum) {
                minimum = distance;
                closest = point;
            }
            p0 = p2;
        }
    }

    const float sign = inside ? 1.0f : -1.0f;
    Point gradient(0.0, 0.0);
    if (minimum > 0.0 && minimum < kClipDistance) {
        gradient = (query - closest).normalize();
    }
    out_distance_gradient[0] = (minimum == 0.0) ? 0.0f : (sign * static_cast<float>(minimum));
    out_distance_gradient[1] = sign * static_cast<float>(gradient.x);
    out_distance_gradient[2] = sign * static_cast<float>(gradient.y);
    return 0;
}
