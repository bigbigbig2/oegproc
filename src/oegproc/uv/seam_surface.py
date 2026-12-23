"""Runtime geometry-only O(2) seam & mirror-reflection tangent correspondence."""
from collections import defaultdict

import numpy as np

from .partition import _frame


def _face_frame(position, uv, tri):
    p = position[tri]
    q = uv[tri]
    dp1, dp2 = p[1] - p[0], p[2] - p[0]
    dq1, dq2 = q[1] - q[0], q[2] - q[0]
    det = float(dq1[0] * dq2[1] - dq1[1] * dq2[0])
    if det == 0.0:
        return None
    tangent_raw = (dp1 * dq2[1] - dp2 * dq1[1]) / det
    bitangent_raw = (-dp1 * dq2[0] + dp2 * dq1[0]) / det
    normal_raw = np.cross(dp1, dp2)
    normal_length = np.linalg.norm(normal_raw)
    if normal_length == 0.0:
        return None
    normal = normal_raw / normal_length
    tangent = tangent_raw - normal * np.dot(tangent_raw, normal)
    tangent_length = np.linalg.norm(tangent)
    if tangent_length == 0.0:
        return None
    tangent /= tangent_length
    bitangent = np.cross(normal, tangent)
    handedness = np.sign(np.dot(bitangent, bitangent_raw))
    if handedness == 0.0:
        handedness = np.sign(det)
    return normal, np.append(tangent, handedness)


def edge_samples(meshes, materials, shape, origin, side, spacing, world_mats=None, node_indices=None):
    """Pair UV half edges on the decoded surface, also retaining reflections.

    Rows contain yA xA yB xB and a 2x2 B-to-A transformation. Legacy calls
    return image-space rotations/reflections. With world matrices, the matrix
    acts on the supplied shading frames (normal and tangent arrays) or the
    geometric face frames when those attributes are absent. Supply node indices
    aligned with meshes when passing a scene's node-ordered world matrices.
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
            face_frame = None
            if world_aware and (normals is None or tangents is None):
                face_frame = _face_frame(xyz, uv, tri)
                if face_frame is None:
                    continue
            for i, j in zip(tri, (tri[1], tri[2], tri[0])):
                if np.any(np.maximum(uv[i], uv[j]) < -1) or np.any(np.minimum(uv[i], uv[j]) > side):
                    continue
                forward = tuple(xyz[i]) < tuple(xyz[j])
                if not forward:
                    i, j = j, i
                key = index, tuple(xyz[i]), tuple(xyz[j])
                frame = None
                if face_frame is not None:
                    frame = tuple(np.stack((v, v)) for v in face_frame)
                elif world_aware:
                    frame = normals[[i, j]], tangents[[i, j]]
                edges[key].append((forward, uv[[i, j]], np.sign(det), frame))
    rows = []
    for (_, start, end), items in edges.items():
        if len(items) != 2:
            continue
        (fa, a, ha, frame_a), (fb, b, hb, frame_b) = items
        if fa == fb or (ha == hb and np.array_equal(a, b)):
            continue
        da, db = a[1]-a[0], b[1]-b[0]
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        if min(la, lb) == 0:
            continue
        count = int(np.ceil(max(la, lb)/spacing))
        t = (np.arange(count)[:, None]+0.5)/count
        points = np.column_stack(((a[0]+t*da)[:, ::-1], (b[0]+t*db)[:, ::-1]))
        inside = ((points >= 0) & (points <= side-1)).all(axis=1)
        if not inside.any():
            continue
        if world_aware:
            normals_a, tangents_a = frame_a
            normals_b, tangents_b = frame_b
            ha, hb = tangents_a[0, 3], tangents_b[0, 3]
            if abs(ha) != 1 or abs(hb) != 1 or ha != tangents_a[1, 3] or hb != tangents_b[1, 3]:
                continue
            edge = np.subtract(end, start)
            ea = _frame(edge, normals_a, tangents_a, t[inside])
            eb = _frame(edge, normals_b, tangents_b, t[inside])
            nonzero = (np.linalg.norm(ea, axis=1) > 0) & (np.linalg.norm(eb, axis=1) > 0)
            points = points[inside][nonzero]
            ea, eb = ea[nonzero], eb[nonzero]
        else:
            points = points[inside]
            ea = np.broadcast_to(da/la, (len(points), 2))
            eb = np.broadcast_to(db/lb, (len(points), 2))
        # Match the direction along the edge and unfold both perpendiculars
        # into one plane. A direct world projection contracts across a crease.
        ax, ay = ea.T
        bx, by = eb.T
        hand = ha * hb
        cosine = ax*bx + hand*ay*by
        sine = ay*bx - hand*ax*by
        rows.append(np.column_stack((points, cosine, -hand*sine, sine, hand*cosine)))
    return np.vstack(rows).astype(np.float32) if rows else np.empty((0, 8), np.float32)

