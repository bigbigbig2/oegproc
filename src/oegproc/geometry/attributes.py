"""Optional GEOM554 vertex streams in final strip/prototype vertex order."""
import struct

import numpy as np
import zstandard as zstd

from ..asset import Primitive

# UV2D has four legal step sizes. For an input rounding error bounded by
# 2^(-shift-1), the maximum per-axis texel error is ||D R S||_inf times that.
# Half a texel is the radius of a texel cell along each axis.
TEXEL_RADIUS = 0.5


def uv_shift(bindings, primary, minimum):
    stretch = max((np.linalg.norm(b.texel_matrix, ord=np.inf)
                   for b in bindings if b.uv_set == primary), default=0.)
    return next((k for k in (10, 11, 12, 14)
                 if k >= minimum and stretch / (2 << k) <= TEXEL_RADIUS), 14)


def texel_error(binding, original, reconstructed):
    delta = reconstructed.astype(np.float64) - original
    return float(np.max(np.abs(delta @ binding.texel_matrix.T), initial=0.))


def encode_attributes(
    mesh_index: int,
    prim: Primitive,
    order,
    *,
    exact_primary: bool,
    preserve_authored_tangent: bool,
) -> bytes:
    extra = {k: u for k, u in prim.uv_sets.items() if k != prim.primary or exact_primary}
    has_tangent = preserve_authored_tangent and prim.authored
    if not extra and not prim.primary and not has_tangent and prim.uv_sets:
        return b""
    # -1 marks a mesh with no UV. A repeated primary is an exact precision escape.
    data = bytearray(struct.pack("<IiIB", mesh_index, prim.primary if prim.uv_sets else -1,
                                 len(extra), int(has_tangent)))
    for key, uv in sorted(extra.items()):
        data.extend(struct.pack("<I", key))
        data.extend(uv[order].astype("<f4").tobytes())
    if has_tangent:
        data.extend(prim.tangent[order].astype("<f4").tobytes())
    return bytes(data)


def decode_attributes(meshes, compressed):
    for mesh in meshes:
        mesh["uv_sets"] = {0: mesh["uv"]}
        mesh["primary_uv"] = 0
    if compressed is None:
        return
    # Bound decompression before allocating. One float4 tangent and at most
    # 32 UV sets per vertex. Check the same limit before writing.
    limit = sum(13 + 32 * 4 + len(m["pos"]) * (32 * 8 + 16) for m in meshes)
    size = zstd.frame_content_size(compressed)
    if not 0 < size <= limit:
        raise ValueError("Invalid VAT1 size")
    data = zstd.ZstdDecompressor().decompress(compressed)
    offset = 0
    seen = set()

    def read_vectors(n, width):
        nonlocal offset
        result = np.frombuffer(data, "<f4", n * width, offset).reshape(n, width)
        offset += result.nbytes
        if not np.isfinite(result).all():
            raise ValueError("Non-finite VAT1 attribute")
        return result.copy()

    while offset < len(data):
        mi, primary, count, tangent = struct.unpack_from("<IiIB", data, offset)
        offset += 13
        if mi in seen or mi >= len(meshes) or primary < -1 or count > 32 or tangent > 1:
            raise ValueError("Invalid VAT1 record")
        seen.add(mi)
        mesh = meshes[mi]
        n = len(mesh["pos"])
        sets = {}
        for _ in range(count):
            key, = struct.unpack_from("<I", data, offset)
            offset += 4
            if key in sets or primary < 0:
                raise ValueError("Invalid VAT1 coordinate set")
            sets[key] = read_vectors(n, 2)
        if primary >= 0:
            mesh["uv"] = sets.setdefault(primary, mesh["uv"])
        mesh.update(uv_sets=sets, primary_uv=primary)
        if tangent:
            values = read_vectors(n, 4)
            if (np.abs(values[:, 3]) != 1).any() or (np.linalg.norm(values[:, :3], axis=1) == 0).any():
                raise ValueError("Invalid VAT1 tangent")
            mesh["tangent"] = values
