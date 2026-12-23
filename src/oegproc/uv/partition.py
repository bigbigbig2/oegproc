"""Native, single-UV atlas partitioning and Judge V3 mesh correspondence."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..gltf_io import UniversalGltfScene


@dataclass
class Partition:
    islands: np.ndarray
    pairs: np.ndarray
    stats: dict

    @property
    def active(self):
        return self.islands != 0


def _rasterize(ids, vertices, chart):
    """Test texel centers. Reused chart pixels remain active and are flagged."""
    a, b, c = vertices
    u, v = b-a, c-a
    det = u[0]*v[1]-u[1]*v[0]
    if det == 0:
        raise ValueError("degenerate UV triangle")
    x0, y0 = np.ceil(vertices.min(0)).astype(int)
    x1, y1 = np.floor(vertices.max(0)).astype(int)+1
    x = np.arange(x0, x1)-a[0]
    for row in range(y0, y1, 128):
        y = np.arange(row, min(row+128, y1))[:, None]-a[1]
        s = (x*v[1]-y*v[0])/det
        t = (y*u[0]-x*u[1])/det
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        region = ids[row:row+len(y), x0:x1]
        previous = region[inside]
        region[inside] = np.where((previous == 0) | (previous == chart), chart, -1)


def repeat_rasterize(ids, tri, chart):
    """Rasterize wrapped REPEAT UV triangles before modulo wrap."""
    height, width = ids.shape
    extent = np.array([width, height])
    if (tri.min(axis=0) >= -0.5).all() and (tri.max(axis=0) <= extent - 0.5).all():
        _rasterize(ids, tri, chart)
        return
    start = np.ceil(tri.min(axis=0)).astype(int)
    w, h = np.floor(tri.max(axis=0)).astype(int) + 1 - start
    if w * h > ids.size * 4:
        raise ValueError("excessive repeat footprint, requires tiled rasterizer")
    patch = np.zeros((h, w), np.int32)
    _rasterize(patch, tri - start, chart)
    y, x = np.nonzero(patch)
    y, x = (y + start[1]) % height, (x + start[0]) % width
    prev = ids[y, x]
    ids[y, x] = np.where((prev == 0) | (prev == chart), chart, -1)


def _frame(edge, normal, tangent, t):
    # Express the same oriented physical edge in each local normal-map basis.
    def unit(v):
        length = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(length == 0):
            raise ValueError("degenerate seam frame")
        return v/length

    n = unit((1-t)*normal[0]+t*normal[1])
    vec = (1-t)*tangent[0, :3]+t*tangent[1, :3]
    tx = unit(vec-n*np.sum(vec*n, axis=1, keepdims=True))
    ty = np.cross(n, tx)*tangent[0, 3]
    return unit(np.column_stack((tx@edge, ty@edge)))


def partition(scene: UniversalGltfScene, mesh_indices, shape, *, repeat_rasterizer=None):
    height, width = shape
    ids = np.zeros(shape, np.int32)
    half_edges = defaultdict(list)
    triangles = []
    parent = []
    sources = []
    originals = {id(p): (i, j) for i, m in enumerate(scene.raw_gltf["meshes"])
                 for j, p in enumerate(m["primitives"])}
    for index in mesh_indices:
        prim = scene.gltf["meshes"][index]["primitives"][0]
        source, part = originals[id(prim)]
        material = prim.get("material", -1)
        pos, normal, uv, faces = scene.read_primitive_arrays(index)
        tangent, authored = scene.read_primitive_tangents(index)
        if not all(np.isfinite(v).all() for v in (pos, normal, uv, tangent)):
            raise ValueError("invalid mesh attributes")
        if repeat_rasterizer is None and ((uv < 0).any() or (uv > 1).any()):
            raise ValueError("wrapped UV requires a tiling representation")
        if material >= 0:
            desc = scene.extract_material_descriptor(material, include_ext_payloads=False)
            if desc["tex_transforms"]:
                raise ValueError("transformed UV requires chart remapping")
            mat = scene.gltf["materials"][material]
            refs = [v for group in (mat, mat.get("pbrMetallicRoughness", {}))
                    for k, v in group.items() if k.endswith("Texture") and isinstance(v, dict)]
            semantics = {f"TEXCOORD_{v.get('texCoord', 0)}" for v in refs}
            if len(semantics) > 1 or not semantics.issubset(prim["attributes"]):
                raise ValueError("incompatible texture coordinates")
        sources.append(dict(mesh=source, primitive=part, canonical=index, material=material,
                            authored_tangents=authored, triangles=len(faces)))
        xy = uv.astype(float)*[width, height]-0.5
        for face in faces:
            if repeat_rasterizer is not None:
                # R0 periodic coverage excludes faces with zero UV area from
                # both rasterization and seam pairing. Geometry stays intact.
                a, b, c = xy[face]
                u, v = b-a, c-a
                if u[0]*v[1] == u[1]*v[0]:
                    continue
            face_id = len(parent)
            parent.append(face_id)
            triangles.append(xy[face])
            for a, b in zip(face, np.roll(face, -1)):
                direct = tuple(pos[a]) < tuple(pos[b])
                i, j = (a, b) if direct else (b, a)
                key = source, material, tuple(pos[i]), tuple(pos[j])
                half_edges[key].append((face_id, direct, xy[[i,j]], normal[[i,j]], tangent[[i,j]]))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    samples = []
    counts = dict(boundary=0, ambiguous=0, mirror=0, seams=0)
    for (_, _, start, end), edges in half_edges.items():
        if len(edges) == 1:
            counts["boundary"] += 1
            continue
        if len(edges) != 2 or edges[0][1] == edges[1][1]:
            counts["ambiguous"] += 1
            continue
        (ia, _, a, na, ta), (ib, _, b, nb, tb) = edges
        if np.array_equal(a, b):
            parent[root(ib)] = root(ia)
            continue
        hand = np.r_[ta[:, 3], tb[:, 3]]
        if abs(hand[0]) != 1 or not (hand == hand[0]).all():
            counts["mirror"] += 1
            continue
        # One midpoint per texel of the longer side, in common 3D edge order.
        length = max(np.linalg.norm(p[1]-p[0]) for p in (a, b))
        count = max(1, int(np.ceil(length)))
        t = (np.arange(count)[:, None]+0.5)/count
        edge = np.subtract(end, start)
        ea, eb = _frame(edge, na, ta, t), _frame(edge, nb, tb, t)
        cosine = np.sum(ea*eb, axis=1)
        sine = eb[:, 0]*ea[:, 1]-eb[:, 1]*ea[:, 0]
        pa, pb = [(1-t)*p[0]+t*p[1] for p in (a, b)]
        samples.append(np.column_stack((pa[:, ::-1], pb[:, ::-1], cosine, sine)))
        counts["seams"] += 1
    charts = {}
    rasterize = repeat_rasterizer or _rasterize
    for i, tri in enumerate(triangles):
        rasterize(ids, tri, charts.setdefault(root(i), len(charts)+1))
    pairs = np.vstack(samples).astype(np.float32) if samples else np.empty((0, 6), np.float32)
    if repeat_rasterizer is not None:
        # Wrap interpolated samples, never the vertices of a straddling face.
        pairs[:, :4] = (pairs[:, :4]+0.5) % [height, width, height, width] - 0.5
    stats = dict(shape=list(shape), sources=sources, charts=len(charts), edges=counts,
                 ambiguous_pixels=int((ids < 0).sum()), active_pixels=int((ids != 0).sum()),
                 generated_pairs=len(pairs))
    return Partition(ids, pairs, stats)
