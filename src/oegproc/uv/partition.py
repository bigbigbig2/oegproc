"""Slot-specific atlas partitioning and Judge V3 mesh correspondence."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..asset import CLAMP, MIRROR, REPEAT, Primitive, Sampler, transform_uv
from ..gltf_io import UniversalGltfScene


@dataclass
class Partition:
    islands: np.ndarray
    pairs: np.ndarray
    stats: dict
    mirror_pairs: np.ndarray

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
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, ids.shape[1]), min(y1, ids.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    x = np.arange(x0, x1)-a[0]
    for row in range(y0, y1, 128):
        y = np.arange(row, min(row+128, y1))[:, None]-a[1]
        s = (x*v[1]-y*v[0])/det
        t = (y*u[0]-x*u[1])/det
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        region = ids[row:row+len(y), x0:x1]
        previous = region[inside]
        region[inside] = np.where((previous == 0) | (previous == chart), chart, -1)


def _address(x, size, mode):
    if mode == CLAMP:
        return np.clip(x, 0, size - 1)
    if mode == MIRROR:
        return np.clip(size - np.abs((x + .5) % (2 * size) - size) - .5, 0, size - 1)
    return (x + .5) % size - .5


def _addressed_rasterize(ids, tri, chart, sampler):
    """Rasterize before folding. Tile the unwrapped extent to bound scratch."""
    height, width = ids.shape
    extent = np.array([width, height])
    if (tri.min(axis=0) >= -0.5).all() and (tri.max(axis=0) <= extent - 0.5).all():
        _rasterize(ids, tri, chart)
        return
    start = np.ceil(tri.min(axis=0)).astype(int)
    stop = np.floor(tri.max(axis=0)).astype(int) + 1
    for top in range(start[1], stop[1], 256):
        for left in range(start[0], stop[0], 256):
            h, w = min(256, stop[1]-top), min(256, stop[0]-left)
            patch = np.zeros((h, w), np.int32)
            _rasterize(patch, tri - [left, top], chart)
            y, x = np.nonzero(patch)
            y = _address(y + top, height, sampler.wrap_t).astype(np.intp)
            x = _address(x + left, width, sampler.wrap_s).astype(np.intp)
            prev = ids[y, x]
            ids[y, x] = np.where((prev == 0) | (prev == chart), chart, -1)


def repeat_rasterize(ids, tri, chart):
    _addressed_rasterize(ids, tri, chart, Sampler())


def _world_frame(surface, matrix):
    linear = matrix[:3, :3]
    pos = surface.position @ linear.T + matrix[:3, 3]
    n = surface.normal @ np.linalg.inv(linear)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = surface.tangent.astype(np.float64)
    t[:, :3] = t[:, :3] @ linear.T
    t[:, :3] /= np.linalg.norm(t[:, :3], axis=1, keepdims=True)
    t[:, 3] *= np.sign(np.linalg.det(linear))
    return pos, n, t


def _frame(edge, normal, tangent, t):
    # Express the same oriented physical edge in each local normal-map basis.
    n_raw = (1-t)*normal[0]+t*normal[1]
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n = n_raw / np.maximum(n_len, 1e-12)
    edge_raw = np.broadcast_to(edge, n.shape)
    bad_n = n_len[:, 0] < 1e-10
    if np.any(bad_n):
        # Opposite authored normals can cancel at a shared corner. The
        # physical edge supplies a stable tangent-plane direction.
        edge_len = np.linalg.norm(edge_raw[bad_n], axis=1, keepdims=True)
        n[bad_n] = edge_raw[bad_n] / np.maximum(edge_len, 1e-12)
    vec = (1-t)*tangent[0, :3]+t*tangent[1, :3]
    tx_raw = vec-n*np.sum(vec*n, axis=1, keepdims=True)
    tx_len = np.linalg.norm(tx_raw, axis=1, keepdims=True)
    fallback = edge_raw-n*np.sum(edge_raw*n, axis=1, keepdims=True)
    fallback_len = np.linalg.norm(fallback, axis=1, keepdims=True)
    bad_t = tx_len[:, 0] < 1e-10
    tx_raw[bad_t] = fallback[bad_t]
    tx_len[bad_t] = fallback_len[bad_t]
    bad_fallback = tx_len[:, 0] < 1e-10
    if np.any(bad_fallback):
        axis = np.zeros_like(n[bad_fallback])
        least = np.argmin(np.abs(n[bad_fallback]), axis=1)
        axis[np.arange(len(axis)), least] = 1.0
        tx_raw[bad_fallback] = np.cross(axis, n[bad_fallback])
        tx_len[bad_fallback] = np.linalg.norm(tx_raw[bad_fallback], axis=1, keepdims=True)
    tx = tx_raw / np.maximum(tx_len, 1e-12)
    ty = np.cross(n, tx)*np.where(tangent[0, 3] < 0, -1.0, 1.0)
    basis = np.column_stack((tx@edge, ty@edge))
    return basis / np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1e-12)


def partition(scene: UniversalGltfScene, mesh_indices, shape, *, slot=None,
              node_indices=None, repeat_rasterizer=None):
    """Select one texture domain. Optional mesh-to-node indices select instances."""
    surfaces = []
    originals = {id(p): (i, j) for i, m in enumerate(scene.raw_gltf["meshes"])
                 for j, p in enumerate(m["primitives"])}
    for index in mesh_indices:
        source, part = originals[id(scene.gltf["meshes"][index]["primitives"][0])]
        surface = scene.read_primitive(index, tangents=True)
        bindings = scene.material(surface.material).bindings if surface.material >= 0 else {}
        binding = bindings[slot] if slot else next(iter(bindings.values()), None)
        uv = binding.sampled_uv(surface.uv_sets) if binding else surface.uv
        sampler = binding.sampler if binding else Sampler()
        matrix = None
        if node_indices is not None:
            node = node_indices[index]
            if scene.gltf["nodes"][node].get("mesh") != index:
                raise ValueError("Node does not instance this mesh")
            matrix = scene.world_mat(node)
        surfaces.append((index, source, part, surface, uv, sampler, matrix))
    return _partition(surfaces, shape, repeat_rasterizer)


def decoded_partition(scene, mesh_indices, shape, *, slot="bc", node_indices=None):
    """Rebuild the same frames from the decoded GEOM554 mesh and OP5N bindings."""
    surfaces = []
    for index in mesh_indices:
        mesh = scene["meshes"][index]
        mat = mesh["mat_id"]
        md = scene["materials"][mat] if mat >= 0 else {}
        sets = mesh.get("uv_sets", {0: mesh["uv"]})
        base = Primitive(mesh["pos"], mesh["nrm"], sets, mesh["tris"], mat,
                         mesh.get("primary_uv", 0), mesh.get("tangent"), "tangent" in mesh)

        def coordinates(key, uv_sets):
            tf = md.get("tex_transforms", {}).get(key, {})
            settings = md.get("bindings", {}).get(key, {})
            uv_set = tf.get("texCoord", settings.get("texCoord", 0))
            return transform_uv(uv_sets[uv_set], tf)

        surface = base.with_tangents(coordinates("nm", base.uv_sets) if md.get("has_nm_tex") else base.uv)
        sampler = Sampler.parse(md.get("bindings", {}).get(slot, {}).get("sampler", {}))
        matrix = None
        if node_indices is not None:
            node = node_indices[index]
            if scene["nodes"][node].get("mesh") != index:
                raise ValueError("Node does not instance this mesh")
            matrix = scene["world_mats"][node]
        surfaces.append((index, mesh.get("source_mesh", index), 0, surface,
                         coordinates(slot, surface.uv_sets), sampler, matrix))
    return _partition(surfaces, shape, None)


def _partition(surfaces, shape, repeat_rasterizer):
    height, width = shape
    ids = np.zeros(shape, np.int32)
    half_edges = defaultdict(list)
    triangles = []
    parent = []
    sources = []
    for index, source, part, surface, uv, sampler, matrix in surfaces:
        material, faces = surface.material, surface.triangles
        pos, normal, tangent = surface.position, surface.normal, surface.tangent
        if matrix is not None:
            pos, normal, tangent = _world_frame(surface, matrix)
        if not all(np.isfinite(v).all() for v in (pos, normal, uv, tangent)):
            raise ValueError("Invalid mesh attributes")
        sources.append(dict(mesh=source, primitive=part, canonical=index, material=material,
                            authored_tangents=surface.authored, triangles=len(faces)))
        xy = uv.astype(float)*[width, height]-0.5
        for face in faces:
            a, b, c = xy[face]
            u, v = b-a, c-a
            if u[0]*v[1] == u[1]*v[0]:
                continue
            face_id = len(parent)
            parent.append(face_id)
            triangles.append((xy[face], sampler))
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

    samples, reflections = [], []
    counts = dict(boundary=0, ambiguous=0, mirror=0, seams=0)
    for (_, _, start, end), edges in half_edges.items():
        if len(edges) == 1:
            counts["boundary"] += 1
            continue
        if len(edges) != 2 or edges[0][1] == edges[1][1]:
            counts["ambiguous"] += 1
            continue
        (ia, _, a, na, ta), (ib, _, b, nb, tb) = edges
        if any(abs(t[0, 3]) != 1 or t[0, 3] != t[1, 3] for t in (ta, tb)):
            counts["ambiguous"] += 1
            continue
        mirror = ta[0, 3] != tb[0, 3]
        if np.array_equal(a, b) and not mirror:
            parent[root(ib)] = root(ia)
            continue
        # One midpoint per texel of the longer side, in common 3D edge order.
        length = max(np.linalg.norm(p[1]-p[0]) for p in (a, b))
        count = max(1, int(np.ceil(length)))
        t = (np.arange(count)[:, None]+0.5)/count
        edge = np.subtract(end, start)
        ea, eb = _frame(edge, na, ta, t), _frame(edge, nb, tb, t)
        pa, pb = [(1-t)*p[0]+t*p[1] for p in (a, b)]
        for points, face_id in ((pa, ia), (pb, ib)):
            sampler = triangles[face_id][1]
            points[:, 0] = _address(points[:, 0], width, sampler.wrap_s)
            points[:, 1] = _address(points[:, 1], height, sampler.wrap_t)
        if mirror:
            # R(a) diag(1,-1) R(b)^T. Six-column Judge pairs encode
            # rotations only, so retain all four matrix entries separately.
            cosine = ea[:, 0]*eb[:, 0] - ea[:, 1]*eb[:, 1]
            sine = ea[:, 0]*eb[:, 1] + ea[:, 1]*eb[:, 0]
            reflections.append(np.column_stack((pa[:, ::-1], pb[:, ::-1], cosine, sine, sine, -cosine)))
            counts["mirror"] += 1
        else:
            cosine = np.sum(ea*eb, axis=1)
            sine = eb[:, 0]*ea[:, 1]-eb[:, 1]*ea[:, 0]
            samples.append(np.column_stack((pa[:, ::-1], pb[:, ::-1], cosine, sine)))
        counts["seams"] += 1
    charts = {}
    for i, (tri, sampler) in enumerate(triangles):
        chart = charts.setdefault(root(i), len(charts)+1)
        if repeat_rasterizer and sampler.wrap_s == sampler.wrap_t == REPEAT:
            repeat_rasterizer(ids, tri, chart)
        else:
            _addressed_rasterize(ids, tri, chart, sampler)
    pairs = np.vstack(samples).astype(np.float32) if samples else np.empty((0, 6), np.float32)
    mirrors = np.vstack(reflections).astype(np.float32) if reflections else np.empty((0, 8), np.float32)
    stats = dict(shape=list(shape), sources=sources, charts=len(charts), edges=counts,
                 ambiguous_pixels=int((ids < 0).sum()), active_pixels=int((ids != 0).sum()),
                 generated_pairs=len(pairs), mirror_pairs=len(mirrors))
    return Partition(ids, pairs, stats, mirrors)
