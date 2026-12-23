#include "asset.h"
#include "mikktspace.h"
#include <algorithm>
#include <cmath>
#include <limits>


namespace {
struct Mesh {
    int faces;
    const float *positions, *normals, *uv;
    const uint32_t *indices;
    float *output;

    size_t vertex(int face, int corner) const {
        return indices[3 * face + corner];
    }
};

const Mesh& mesh(const SMikkTSpaceContext* context) {
    return *static_cast<const Mesh*>(context->m_pUserData);
}

bool finite_array(const float* data, size_t size) {
    return std::all_of(data, data + size, [](float value) {
        return std::isfinite(value);
    });
}
}

int oeg_mikk_v1(size_t vertices, const float* positions, const float* normals,
                const float* uv, size_t triangles, const uint32_t* indices,
                float* output, size_t output_floats) {
    if (!triangles) return 0;
    // Mikk packs a face and a two-bit corner number into a signed int.
    if (!vertices || vertices > SIZE_MAX / (3 * sizeof(float)) ||
        triangles > std::numeric_limits<int>::max() / 4 ||
        triangles > SIZE_MAX / (12 * sizeof(float)) || output_floats < 12 * triangles ||
        !positions || !normals || !uv || !indices || !output) return 1;
    for (size_t i = 0; i < 3 * triangles; ++i) {
        if (indices[i] >= vertices) return 1;
    }
    if (!finite_array(positions, vertices * 3) || !finite_array(normals, vertices * 3) ||
        !finite_array(uv, vertices * 2)) return 1;

    Mesh input{static_cast<int>(triangles), positions, normals, uv, indices, output};
    SMikkTSpaceInterface api{};
    api.m_getNumFaces = [](const auto* ctx) { return mesh(ctx).faces; };
    api.m_getNumVerticesOfFace = [](const auto*, int) { return 3; };
    api.m_getPosition = [](const auto* ctx, float* dst, int face, int corner) {
        const auto& m = mesh(ctx);
        std::copy_n(m.positions + 3 * m.vertex(face, corner), 3, dst);
    };
    api.m_getNormal = [](const auto* ctx, float* dst, int face, int corner) {
        const auto& m = mesh(ctx);
        std::copy_n(m.normals + 3 * m.vertex(face, corner), 3, dst);
    };
    api.m_getTexCoord = [](const auto* ctx, float* dst, int face, int corner) {
        const auto& m = mesh(ctx);
        std::copy_n(m.uv + 2 * m.vertex(face, corner), 2, dst);
    };
    api.m_setTSpaceBasic = [](const auto* ctx, const float* t, float sign, int face, int corner) {
        auto* dst = mesh(ctx).output + 4u * (3ull * face + corner);
        std::copy_n(t, 3, dst);
        dst[3] = sign;
    };
    SMikkTSpaceContext context{&api, &input};
    return genTangSpaceDefault(&context) && finite_array(output, triangles * 12) ? 0 : 2;
}
