// Independent unindexed callbacks into the vendored upstream C implementation.
#include "asset.h"
#include "mikktspace.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

struct Corner {
    float p[3], n[3], uv[2], result[4];
};
using Context = const SMikkTSpaceContext*;
static Corner& corner(Context ctx, int i, int j) {
    return static_cast<Corner*>(ctx->m_pUserData)[3*i+j];
}

int main() {
    // Two opposite-handed faces sharing vertices, skew UVs and a degenerate face.
    const float p[]{0,0,0, 1,0,0, 0,1,0, 1,1,0};
    const float n[]{0,0,1, 0,0,1, 0,0,1, 0,0,1};
    const float uv[]{0,0, 1,.2f, .4f,1, 0,0};
    uint32_t ids[]{0,1,2, 1,3,2, 0,0,1};
    Corner corners[9]{};
    for (int i=0; i<9; ++i) {
        std::copy_n(p + 3*ids[i], 3, corners[i].p);
        std::copy_n(n + 3*ids[i], 3, corners[i].n);
        std::copy_n(uv + 2*ids[i], 2, corners[i].uv);
    }
    SMikkTSpaceInterface api{};
    api.m_getNumFaces = [](Context) { return 3; };
    api.m_getNumVerticesOfFace = [](Context, int) { return 3; };
    api.m_getPosition = [](Context c, float* dst, int i, int j) { std::copy_n(corner(c,i,j).p,3,dst); };
    api.m_getNormal = [](Context c, float* dst, int i, int j) { std::copy_n(corner(c,i,j).n,3,dst); };
    api.m_getTexCoord = [](Context c, float* dst, int i, int j) { std::copy_n(corner(c,i,j).uv,2,dst); };
    api.m_setTSpaceBasic = [](Context c, const float* t, float sign, int i, int j) {
        auto* dst = corner(c,i,j).result;
        std::copy_n(t,3,dst);
        dst[3] = sign;
    };
    SMikkTSpaceContext ctx{&api, corners};
    float actual[36]{};
    if (!genTangSpaceDefault(&ctx) || oeg_mikk_v1(4,p,n,uv,3,ids,actual,36)) return 1;
    for (int i=0; i<36; ++i) {
        if (actual[i] != corners[i/4].result[i%4]) return 2;
    }
    if (actual[3] != -actual[15]) return 3;
    if (oeg_mikk_v1(4,p,n,uv,3,ids,actual,35) != 1) return 4;
    ids[8] = 4;
    if (oeg_mikk_v1(4,p,n,uv,3,ids,actual,36) != 1) return 5;
    return 0;
}
