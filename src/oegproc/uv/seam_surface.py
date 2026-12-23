"""Runtime geometry-only O(2) seam & mirror-reflection tangent correspondence."""
from collections import defaultdict

import numpy as np


def _face_basis(position, uv, tri, normals=None, tangents=None):
    p = position[tri]
    q = uv[tri]
    dp1, dp2 = p[1] - p[0], p[2] - p[0]
    dq1, dq2 = q[1] - q[0], q[2] - q[0]
    det = float(dq1[0] * dq2[1] - dq1[1] * dq2[0])
    if det == 0.0:
        return None
    tangent_raw = (dp1 * dq2[1] - dp2 * dq1[1]) / det
    bitangent_raw = (-dp1 * dq2[0] + dp2 * dq1[0]) / det
    normal_raw = np.mean(normals[tri], axis=0) if normals is not None else np.cross(dp1, dp2)
    normal_length = np.linalg.norm(normal_raw)
    if normal_length == 0.0:
        return None
    normal = normal_raw / normal_length
    if tangents is not None:
        tangent_raw = np.mean(tangents[tri, :3], axis=0)
    tangent = tangent_raw - normal * np.dot(tangent_raw, normal)
    tangent_length = np.linalg.norm(tangent)
    if tangent_length == 0.0:
        return None
    tangent /= tangent_length
    bitangent = np.cross(normal, tangent)
    if tangents is not None:
        handedness = np.sign(np.mean(tangents[tri, 3]))
    else:
        handedness = np.sign(np.dot(bitangent, bitangent_raw))
    if handedness == 0.0:
        handedness = np.sign(det)
    bitangent *= handedness
    return np.column_stack((tangent, bitangent))


def edge_samples(meshes, materials, shape, origin, side, spacing, world_mats=None, node_indices=None):
    """Pair UV half edges on the decoded surface, also retaining reflections.

    Rows contain yA xA yB xB and the 2x2 B-to-A tangent transformation.
    Use the UV differential of each face for diagnostics on reflected edges.
    No source-derived chart or seam table is needed at runtime.
    """
    edges = defaultdict(list)
    if node_indices is not None and len(node_indices) != len(meshes):
        raise ValueError("node_indices must align with meshes")
    if world_mats is not None and node_indices is None and len(world_mats) != len(meshes):
        raise ValueError("world_mats must be mesh-aligned when node_indices is omitted")
    world_aware = world_mats is not None or any("world_mat" in mesh for mesh in meshes)
    for index, mesh in enumerate(meshes):
        if mesh["mat_id"] not in materials:
            continue
        xyz = mesh["pos"].astype(float)
        uv = mesh["uv"].astype(float)*shape[::-1] - 0.5 - origin[::-1]
        normals = mesh.get("nrm")
        tangents = mesh.get("tangent")
        if world_aware:
            matrix = mesh.get("world_mat")
            if matrix is None and world_mats is not None:
                matrix = world_mats[node_indices[index] if node_indices is not None else index]
            if matrix is not None:
                matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
                linear = matrix[:3, :3]
                xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
                if normals is not None:
                    normals = normals.astype(np.float64) @ np.linalg.inv(linear)
                    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                if tangents is not None:
                    tangents = tangents.astype(np.float64).copy()
                    tangents[:, :3] = tangents[:, :3] @ linear.T
                    tangents[:, :3] /= np.maximum(np.linalg.norm(tangents[:, :3], axis=1, keepdims=True), 1e-12)
                    tangents[:, 3] *= np.sign(np.linalg.det(linear))
        for tri in mesh["tris"]:
            a, b, c = uv[tri]
            u, v = b-a, c-a
            det = u[0]*v[1]-u[1]*v[0]
            if det == 0:
                continue
            face_basis = _face_basis(xyz, uv, tri, normals=normals, tangents=tangents) if world_aware else None
            for i, j in zip(tri, (tri[1], tri[2], tri[0])):
                if np.any(np.maximum(uv[i], uv[j]) < -1) or np.any(np.minimum(uv[i], uv[j]) > side):
                    continue
                forward = tuple(xyz[i]) < tuple(xyz[j])
                if not forward:
                    i, j = j, i
                key = index, tuple(xyz[i]), tuple(xyz[j])
                edges[key].append((forward, uv[[i, j]], np.sign(det), face_basis))
    rows = []
    for items in edges.values():
        if len(items) != 2:
            continue
        (fa, a, ha, basis_a), (fb, b, hb, basis_b) = items
        if fa == fb or (ha == hb and np.array_equal(a, b)):
            continue
        da, db = a[1]-a[0], b[1]-b[0]
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        if min(la, lb) == 0:
            continue
        if world_aware:
            if basis_a is None or basis_b is None:
                continue
            transform = basis_a.T @ basis_b
        else:
            # Same 3D edge direction on both sides. UV handedness determines the
            # sign of its perpendicular for the legacy geometry-only call.
            def basis(dir_xy, hand):
                x, y = dir_xy
                return np.array([[x, -hand*y], [y, hand*x]])
            transform = basis(da/la, ha) @ basis(db/lb, hb).T
        count = int(np.ceil(max(la, lb)/spacing))
        t = (np.arange(count)[:, None]+0.5)/count
        points = np.column_stack(((a[0]+t*da)[:, ::-1], (b[0]+t*db)[:, ::-1]))
        points = points[((points >= 0) & (points <= side-1)).all(axis=1)]
        if len(points):
            rows.append(np.column_stack((points, np.tile(transform.ravel(), (len(points), 1)))))
    return np.vstack(rows).astype(np.float32) if rows else np.empty((0, 8), np.float32)

