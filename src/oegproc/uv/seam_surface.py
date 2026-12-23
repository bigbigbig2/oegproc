"""Runtime geometry-only O(2) seam & mirror-reflection tangent correspondence."""
from collections import defaultdict

import numpy as np


def edge_samples(meshes, materials, shape, origin, side, spacing):
    """Pair UV half edges on the decoded surface, also retaining reflections.

    Rows contain yA xA yB xB and the 2x2 B-to-A tangent transformation.
    Use the UV differential of each face for diagnostics on reflected edges.
    No source-derived chart or seam table is needed at runtime.
    """
    edges = defaultdict(list)
    for index, mesh in enumerate(meshes):
        if mesh["mat_id"] not in materials:
            continue
        xyz = mesh["pos"].astype(float)
        uv = mesh["uv"].astype(float)*shape[::-1] - 0.5 - origin[::-1]
        for tri in mesh["tris"]:
            a, b, c = uv[tri]
            u, v = b-a, c-a
            det = u[0]*v[1]-u[1]*v[0]
            if det == 0:
                continue
            for i, j in zip(tri, (tri[1], tri[2], tri[0])):
                if np.any(np.maximum(uv[i], uv[j]) < -1) or np.any(np.minimum(uv[i], uv[j]) > side):
                    continue
                forward = tuple(xyz[i]) < tuple(xyz[j])
                if not forward:
                    i, j = j, i
                key = index, tuple(xyz[i]), tuple(xyz[j])
                edges[key].append((forward, uv[[i, j]], np.sign(det)))
    rows = []
    for items in edges.values():
        if len(items) != 2:
            continue
        (fa, a, ha), (fb, b, hb) = items
        if fa == fb or (ha == hb and np.array_equal(a, b)):
            continue
        da, db = a[1]-a[0], b[1]-b[0]
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        if min(la, lb) == 0:
            continue
        # Same 3D edge direction on both sides. UV handedness determines the
        # sign of its perpendicular. This UV frame is an approximation under shear.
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

