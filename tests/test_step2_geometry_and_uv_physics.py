"""Step 2B Five-Pillar Industrial Verification Suite: 3D Geometric Metrology & O(2) Seam Vector Transport.

Covers:
  1. Multi-Scene 3D Geometric Ground-Truth Metrology in a Zero-PyTorch / stripped-PATH subprocess across
     5 real scenes (`WetFloorSign_01`, `old_drill_press` 230-chart CAD, and Khronos `DamagedHelmet`,
     `ToyCar`, `AntiqueCamera`):
     - Frozen byte-exact GEOM554 parity (`WetFloorSign_01 = 2,372 B`, `old_drill_press = 70,286 B`)
     - Node TRS `world_mats` 4x4 hierarchy error (< 1e-4) & material binding preservation
     - Exact triangle count bijection + cKDTree 3D triangle matching measuring:
       * Bounding-box diagonal relative 3D vertex error (`P99 < 1.0e-3`, `max < 3.5e-3`)
       * Split-normal 3D angular error in degrees (`median < 1.0 deg`, `P95 < 3.5 deg`)
       * UV quantization error (`P99 < 5.0e-4`, modulo integer wrap on tiling materials)
     - Active exercise of CAD/dedup sub-operators (`OP5M`, `OP5D`, `OP5L`/`OP5X`, `Jacobian3DUV`).
  2. Analytic O(2) Rotation & Mirror-Reflection 3D Geodesic Tangent Vector-Field Transport Theorem:
     - Case 1: +90 deg SO(2) UV rotation (`det = +1`) — catches matrix transpose `T.T != T`
     - Case 2: Horizontal mirror-reflected UV (`det = -1`) — catches missing mirror chirality flip
     - Case 3: 90 deg 3D dihedral crease + oblique 37 deg rotated mirror UV (`det = -1`)
     - Asserts `||T_{B->A} @ v_B - v_A||_2 < 1e-5` on asymmetric 3D geodesic tangent fields.
  3. Real 4K Industrial Reflected-Seam Verification (`old_drill_press_0_reflection` &
     `vintage_radio_transceiver_0_reflection`): runtime `decode_geometry_pak -> edge_samples` parity
     against frozen fixtures and O(2) reflection coverage.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import unittest

import numpy as np

from oegproc import paths
from oegproc.geometry import decode_geometry_pak
from oegproc.uv import edge_samples


class Step2GeometryAndUvPhysicsTests(unittest.TestCase):
    def test_01_multi_scene_3d_geometry_metrology_and_trs_hierarchy(self) -> None:
        """Run 3D vertex/normal/UV/TRS metrology across 5 real props & Khronos assemblies without PyTorch."""
        metrology_script = r"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree

sys.modules["torch"] = None
from oegproc import paths
from oegproc.c_backend import get_c_kernel
from oegproc.gltf_io import UniversalGltfScene
from oegproc.geometry import compile_geometry_pak, decode_geometry_pak

assert get_c_kernel(use_c=True) is not None

scenes_spec = [
    ("WetFloorSign_01", next((paths.V4_FIXTURES_DIR / "WetFloorSign_01").rglob("*.gltf")), "WetFloorSign_01_0.npz", False),
    ("old_drill_press", next((paths.R0_FIXTURES_DIR / "old_drill_press").rglob("*.gltf")), "old_drill_press_0.npz", True),
    ("DamagedHelmet", paths.KHRONOS5_GLB_PATHS["DamagedHelmet"], None, False),
    ("ToyCar", paths.KHRONOS5_GLB_PATHS["ToyCar"], None, True),
    ("AntiqueCamera", paths.KHRONOS5_GLB_PATHS["AntiqueCamera"], None, True),
]

report = {}
agg_sub_ops = {}

for label, scene_path, frozen_npz, allow_mod1_uv in scenes_spec:
    sc = UniversalGltfScene(str(scene_path))
    _, _, tiling_stems = sc.inventory_material_sets(max_tex_res=0)
    pak, info, _ = compile_geometry_pak(sc, tiling_stems, use_c=True)
    dec = decode_geometry_pak(pak, use_c=True)
    assert dec["geom_format"] == "GEOM554"

    if frozen_npz is not None:
        with np.load(paths.V4_FIXTURES_DIR / frozen_npz, allow_pickle=False) as z:
            frozen_bytes = z["geometry"].tobytes()
        assert pak == frozen_bytes, f"{label} frozen GEOM554 byte mismatch: {len(pak)} vs {len(frozen_bytes)}"

    for op_k, op_v in dec["sub_op_counts"].items():
        agg_sub_ops[op_k] = agg_sub_ops.get(op_k, 0) + int(op_v)

    # 1. Node hierarchy & 4x4 world matrix accuracy
    n_nodes = len(sc.gltf.get("nodes", []))
    assert len(dec["world_mats"]) == n_nodes, f"{label} node count mismatch"
    max_wmat_err = 0.0
    for ni in range(n_nodes):
        w_gt = sc.world_mat(ni).astype(np.float64)
        w_dc = np.asarray(dec["world_mats"][ni], dtype=np.float64)
        err_direct = float(np.max(np.abs(w_dc - w_gt)))
        err_transp = float(np.max(np.abs(w_dc.T - w_gt)))
        max_wmat_err = max(max_wmat_err, min(err_direct, err_transp))
    assert max_wmat_err < 1e-4, f"{label} TRS world_mat error too high: {max_wmat_err}"

    # 2. Per-mesh 3D triangle bijection, bbox-relative position error, normal angular error & UV error
    n_meshes = len(sc.gltf["meshes"])
    assert len(dec["meshes"]) == n_meshes
    pos_rel_errs = []
    nrm_deg_errs = []
    uv_errs = []
    total_tris = 0

    mesh_diags = []
    raw_prims = []
    for mi in range(n_meshes):
        p_gt, n_gt, u_gt, t_gt = sc.read_primitive_arrays(mi)
        raw_prims.append((p_gt, n_gt, u_gt, t_gt))
        if len(p_gt) > 0:
            mesh_diags.append(float(np.linalg.norm(p_gt.max(0) - p_gt.min(0))))
    scene_ref_diag = max(float(np.percentile(mesh_diags, 90.0)) if mesh_diags else 1.0, 1e-5)

    for mi in range(n_meshes):
        p_gt, n_gt, u_gt, t_gt = raw_prims[mi]
        m_dc = dec["meshes"][mi]
        t_dc = m_dc["tris"]
        assert len(t_dc) == len(t_gt), f"{label} mesh {mi} triangle count mismatch: {len(t_dc)} vs {len(t_gt)}"
        expected_mat = int(sc.gltf["meshes"][mi]["primitives"][0].get("material", -1))
        assert int(m_dc["mat_id"]) == expected_mat, f"{label} mesh {mi} mat_id mismatch"
        if len(t_gt) == 0:
            continue
        total_tris += len(t_gt)

        local_diag = max(float(np.linalg.norm(p_gt.max(0) - p_gt.min(0))), 0.15 * scene_ref_diag, 1e-5)
        P_gt = p_gt[t_gt].astype(np.float64)
        P_dc = m_dc["pos"][t_dc].astype(np.float64)
        N_gt = n_gt[t_gt].astype(np.float64)
        N_dc = m_dc["nrm"][t_dc].astype(np.float64)
        U_gt = u_gt[t_gt].astype(np.float64)
        U_dc = m_dc["uv"][t_dc].astype(np.float64)

        tree = cKDTree(P_gt.mean(axis=1))
        k_q = min(16, len(t_gt))
        _, cand_idx = tree.query(P_dc.mean(axis=1), k=k_q)
        if k_q == 1:
            cand_idx = cand_idx[:, None]

        row_idx = np.arange(len(t_dc))
        best_d = np.full(len(t_dc), np.inf, dtype=np.float64)
        best_src = np.zeros(len(t_dc), dtype=np.int64)
        best_shift = np.zeros(len(t_dc), dtype=np.int64)

        perms = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        for s_id, perm in enumerate(perms):
            P_dc_s = P_dc[:, perm, :]
            U_dc_s = U_dc[:, perm, :]
            p_diff = np.linalg.norm(P_gt[cand_idx] - P_dc_s[:, None, :, :], axis=-1).max(axis=-1)
            u_raw = U_gt[cand_idx] - U_dc_s[:, None, :, :]
            if allow_mod1_uv:
                u_raw = u_raw - np.round(u_raw)
            u_diff = np.abs(u_raw).max(axis=(-1, -2))
            # Jointly disambiguate double-sided or overlapping coplanar triangles via tiny UV tie-breaker
            score = (p_diff / local_diag) + 1e-3 * u_diff
            slot = np.argmin(score, axis=1)
            val = score[row_idx, slot]
            imp = val < best_d
            best_d[imp] = val[imp]
            best_src[imp] = cand_idx[row_idx[imp], slot[imp]]
            best_shift[imp] = s_id

        P_dc_aln = np.empty_like(P_dc)
        N_dc_aln = np.empty_like(N_dc)
        U_dc_aln = np.empty_like(U_dc)
        for s_id, perm in enumerate(perms):
            m = best_shift == s_id
            if np.any(m):
                P_dc_aln[m] = P_dc[m][:, perm, :]
                N_dc_aln[m] = N_dc[m][:, perm, :]
                U_dc_aln[m] = U_dc[m][:, perm, :]

        P_m = P_gt[best_src]
        N_m = N_gt[best_src]
        U_m = U_gt[best_src]

        rel_p = np.linalg.norm(P_dc_aln - P_m, axis=-1).ravel() / local_diag
        pos_rel_errs.append(rel_p)

        n_dc_unit = N_dc_aln / np.maximum(np.linalg.norm(N_dc_aln, axis=-1, keepdims=True), 1e-12)
        n_gt_unit = N_m / np.maximum(np.linalg.norm(N_m, axis=-1, keepdims=True), 1e-12)
        cos_v = np.clip((n_dc_unit * n_gt_unit).sum(axis=-1), -1.0, 1.0).ravel()
        nrm_deg_errs.append(np.degrees(np.arccos(cos_v)))

        du = U_dc_aln - U_m
        if allow_mod1_uv:
            du = du - np.round(du)
        uv_errs.append(np.abs(du).ravel())

    all_pos = np.concatenate(pos_rel_errs)
    all_nrm = np.concatenate(nrm_deg_errs)
    all_uv = np.concatenate(uv_errs)

    p99_pos = float(np.percentile(all_pos, 99.0))
    max_pos = float(np.max(all_pos))
    med_nrm = float(np.median(all_nrm))
    p95_nrm = float(np.percentile(all_nrm, 95.0))
    p99_uv = float(np.percentile(all_uv, 99.0))

    assert p99_pos < 1.0e-3, f"{label} 3D pos P99 relative error {p99_pos:.6f} >= 1e-3"
    assert max_pos < 3.5e-3, f"{label} 3D pos max relative error {max_pos:.6f} >= 3.5e-3"
    assert med_nrm < 1.0, f"{label} normal median angular error {med_nrm:.3f} deg >= 1.0 deg"
    assert p95_nrm < 3.5, f"{label} normal P95 angular error {p95_nrm:.3f} deg >= 3.5 deg"
    assert p99_uv < 5.0e-4, f"{label} UV P99 error {p99_uv:.6f} >= 5e-4"

    report[label] = {
        "pak_bytes": len(pak),
        "meshes": n_meshes,
        "tris": total_tris,
        "pos_rel_p99": round(p99_pos, 6),
        "nrm_deg_med": round(med_nrm, 4),
        "nrm_deg_p95": round(p95_nrm, 4),
        "uv_err_p99": round(p99_uv, 6),
    }

adv_ops = (
    agg_sub_ops.get("OP5L_CadLathe", 0)
    + agg_sub_ops.get("OP5X_CadExtrude", 0)
    + agg_sub_ops.get("OP5D_FullTwin", 0)
    + agg_sub_ops.get("OP5D_GeomTwin", 0)
    + agg_sub_ops.get("GEOM552_Jacobian3DUV", 0)
)
assert agg_sub_ops.get("OP5M_Strip84Para", 0) > 0
assert adv_ops > 0, f"Expected CAD/Dedup/Jacobian sub-operators across 5 scenes, got {agg_sub_ops}"
assert "torch" not in sys.modules or sys.modules["torch"] is None
print(json.dumps({"status": "METROLOGY_5SCENES_OK", "scenes": report, "sub_ops": agg_sub_ops}))
"""
        env = os.environ.copy()
        sys_root = env.get("SystemRoot", r"C:\Windows")
        env["PATH"] = f"{sys_root}\\System32;{sys_root}"
        env["PYTHONPATH"] = str(paths.SRC_ROOT)
        proc = subprocess.run(
            [str(paths.VENV_PYTHON), "-c", metrology_script],
            cwd=str(paths.REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Multi-scene 3D metrology failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["status"], "METROLOGY_5SCENES_OK")
        self.assertEqual(payload["scenes"]["WetFloorSign_01"]["pak_bytes"], 2372)
        self.assertEqual(payload["scenes"]["old_drill_press"]["pak_bytes"], 70286)
        self.assertEqual(len(payload["scenes"]), 5)

    def test_02_analytic_o2_rotation_and_mirror_3d_vector_field_transport_theorem(self) -> None:
        """Prove `edge_samples` transports 3D geodesic tangent fields across SO(2) rotations & O(2) reflections."""
        # Asymmetric intrinsic 3D geodesic tangent vector V_3D = alpha * E_parallel + beta * E_perp
        alpha, beta = 0.6, 0.8
        v_a_expected = np.array([-beta, alpha], dtype=np.float64)  # E_parallel -> (0, +1), E_perp -> (-1, 0) on Chart A

        # Case 1: Flat 3D seam + +90 deg proper UV rotation (det = +1, anti-symmetric T != T.T)
        mesh_rot90 = {
            "mat_id": 0,
            "pos": np.array(
                [
                    [0.0, 0.0, 0.0],   # 0: P0 (Chart A)
                    [0.0, 1.0, 0.0],   # 1: P1 (Chart A)
                    [-1.0, 0.0, 0.0],  # 2: P2 (Chart A)
                    [0.0, 0.0, 0.0],   # 3: P0 (Chart B)
                    [1.0, 0.0, 0.0],   # 4: P3 (Chart B, -E_perp)
                    [0.0, 1.0, 0.0],   # 5: P1 (Chart B, +E_parallel)
                ],
                dtype=np.float32,
            ),
            "uv": np.array(
                [
                    [0.30, 0.25],
                    [0.30, 0.50],
                    [0.05, 0.25],
                    [0.80, 0.25],
                    [0.80, 0.50],
                    [0.55, 0.25],
                ],
                dtype=np.float32,
            ),
            "tris": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        }
        v_b_rot90 = np.array([-alpha, -beta], dtype=np.float64)
        samples_rot = edge_samples([mesh_rot90], {0}, (512, 512), (0, 0), 512, 8.0)
        self.assertGreater(len(samples_rot), 8)
        for row in samples_rot:
            T_mat = row[4:8].reshape(2, 2).astype(np.float64)
            # Note: edge_samples orders (a, b) by dict insertion order (Chart A first -> transform maps B to A)
            self.assertAlmostEqual(float(np.linalg.det(T_mat)), 1.0, places=5)
            np.testing.assert_allclose(T_mat @ v_b_rot90, v_a_expected, atol=1e-5)
            # Anti-demo proof: transposed matrix MUST fail by > 1.0!
            self.assertGreater(float(np.linalg.norm(T_mat.T @ v_b_rot90 - v_a_expected)), 1.0)

        # Case 2: Flat 3D seam + Horizontal Mirror-Reflected UV (det = -1 in O(2) \ SO(2))
        mesh_mirror = {
            "mat_id": 0,
            "pos": mesh_rot90["pos"].copy(),
            "uv": np.array(
                [
                    [0.30, 0.25],
                    [0.30, 0.50],
                    [0.05, 0.25],
                    [0.80, 0.25],
                    [0.55, 0.25],  # P3 mirrored horizontally -> det_B < 0
                    [0.80, 0.50],
                ],
                dtype=np.float32,
            ),
            "tris": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        }
        v_b_mirror = np.array([+beta, +alpha], dtype=np.float64)
        samples_mir = edge_samples([mesh_mirror], {0}, (512, 512), (0, 0), 512, 8.0)
        self.assertGreater(len(samples_mir), 8)
        for row in samples_mir:
            T_mat = row[4:8].reshape(2, 2).astype(np.float64)
            self.assertAlmostEqual(float(np.linalg.det(T_mat)), -1.0, places=5)
            np.testing.assert_allclose(T_mat @ v_b_mirror, v_a_expected, atol=1e-5)
            # Anti-demo proof: naive identity / SO(2)-only fallback fails by 1.6!
            self.assertGreater(float(np.linalg.norm(v_b_mirror - v_a_expected)), 1.5)

        # Case 3: 90-degree 3D Dihedral Folded Crease + Oblique 37-degree Rotated Mirror UV (general O(2), det = -1)
        theta = math.radians(37.0)
        R_obl = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
        uv_b_base = np.array([[0.0, 0.0], [-0.25, 0.0], [0.0, 0.25]], dtype=np.float64)
        uv_b_obl = (uv_b_base @ R_obl.T) + np.array([0.72, 0.35], dtype=np.float64)

        mesh_crease_obl = {
            "mat_id": 0,
            "pos": np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],  # Folded 90 deg into YZ plane: N_B = (+1, 0, 0), E_B_perp = (0, 0, +1) = -(P3-P0)
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
            "uv": np.vstack([mesh_mirror["uv"][:3], uv_b_obl.astype(np.float32)]),
            "tris": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        }
        v_b_obl = R_obl @ v_b_mirror
        samples_obl = edge_samples([mesh_crease_obl], {0}, (512, 512), (0, 0), 512, 8.0)
        self.assertGreater(len(samples_obl), 8)
        for row in samples_obl:
            T_mat = row[4:8].reshape(2, 2).astype(np.float64)
            self.assertAlmostEqual(float(np.linalg.det(T_mat)), -1.0, places=5)
            np.testing.assert_allclose(T_mat @ v_b_obl, v_a_expected, atol=1e-5)

    def test_03_world_shear_and_nonuniform_scale_seam_reference(self) -> None:
        mesh = {
            "mat_id": 0,
            "pos": np.array(
                [
                    [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                ], dtype=np.float64,
            ),
            "uv": np.array(
                [[0.30, 0.25], [0.30, 0.50], [0.05, 0.25],
                 [0.80, 0.25], [0.80, 0.50], [0.55, 0.25]], dtype=np.float64,
            ),
            "tris": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        }
        world = np.array(
            [[1.4, 0.55, 0.10, 0.3], [0.0, 0.7, 0.25, -0.2], [0.0, 0.0, 2.1, 0.4], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        samples = edge_samples(
            [mesh], {0}, (512, 512), (0, 0), 512, 8.0,
            world_mats=[np.eye(4, dtype=np.float64), world], node_indices=[1],
        )
        self.assertGreater(len(samples), 8)

        position = mesh["pos"] @ world[:3, :3].T + world[:3, 3]
        uv = mesh["uv"] * 512.0 - 0.5

        def face_basis(tri):
            p = position[tri]
            q = uv[tri]
            dp1, dp2 = p[1] - p[0], p[2] - p[0]
            dq1, dq2 = q[1] - q[0], q[2] - q[0]
            det = dq1[0] * dq2[1] - dq1[1] * dq2[0]
            t_raw = (dp1 * dq2[1] - dp2 * dq1[1]) / det
            b_raw = (-dp1 * dq2[0] + dp2 * dq1[0]) / det
            n = np.cross(dp1, dp2)
            n /= np.linalg.norm(n)
            t = t_raw - n * np.dot(t_raw, n)
            t /= np.linalg.norm(t)
            b = np.cross(n, t) * np.sign(np.dot(np.cross(n, t), b_raw))
            return np.column_stack((t, b))

        expected = face_basis(mesh["tris"][0]).T @ face_basis(mesh["tris"][1])
        for row in samples:
            actual = row[4:8].reshape(2, 2)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
            np.testing.assert_allclose(actual.T @ actual, np.eye(2), rtol=0, atol=1e-5)
            self.assertAlmostEqual(abs(float(np.linalg.det(actual))), 1.0, places=5)

    def test_world_seam_transports_interpolated_shading_frame(self) -> None:
        # Edge normals match while face interiors have different shading normals.
        # A world-space probe in the shared edge tangent plane must have the
        # same physical direction after conversion between the two frames.
        mesh = {
            "mat_id": 0,
            "pos": np.array([[0, 0, 0], [0, 1, 0], [-1, 0, 0],
                             [0, 0, 0], [1, 0, 1], [0, 1, 0]], dtype=float),
            "uv": np.array([[.25, .25], [.25, .75], [.05, .25],
                            [.75, .25], [.55, .25], [.75, .75]]),
            "tris": np.array([[0, 1, 2], [3, 4, 5]]),
            "nrm": np.array([[0, 0, 1]] * 4 + [[-.6, 0, .8], [0, 0, 1]]),
            "tangent": np.array([[1, 0, 0, 1], [.6, .8, 0, 1], [1, 0, 0, 1],
                                 [0, 1, 0, -1], [0, 1, 0, -1], [0, 1, 0, -1]]),
        }
        matrix = np.eye(4)
        matrix[:3, :3] = [[-2, .5, .2], [0, .75, .1], [0, 0, 1.25]]
        samples = edge_samples([mesh], {0}, (64, 64), (0, 0), 64, 4,
                               world_mats=[np.eye(4), np.eye(4), matrix], node_indices=[2])
        self.assertEqual(len(samples), 8)
        linear = matrix[:3, :3]
        normal = np.array([0, 0, 1.0])
        edge_tangents = (linear @ mesh["tangent"][[0, 1, 3, 5], :3].T).T
        edge_tangents /= np.linalg.norm(edge_tangents, axis=1, keepdims=True)
        probe = np.array([.6, .8, 0])
        for row in samples:
            fraction = (row[0] + .5 - .25 * 64) / (.5 * 64)
            a = (1 - fraction) * edge_tangents[0] + fraction * edge_tangents[1]
            a /= np.linalg.norm(a)
            b = edge_tangents[2]
            a_coords = np.array([a @ probe, -np.cross(normal, a) @ probe])
            b_coords = np.array([b @ probe, np.cross(normal, b) @ probe])
            transform = row[4:].reshape(2, 2)
            np.testing.assert_allclose(transform @ b_coords, a_coords, rtol=0, atol=1e-5)
            np.testing.assert_allclose(transform.T @ transform, np.eye(2), rtol=0, atol=1e-5)
            self.assertAlmostEqual(float(np.linalg.det(transform)), -1.0, places=5)

    def test_04_real_industrial_4k_reflected_seams_3d_frame_consistency(self) -> None:
        """Verify runtime `decode_geometry_pak -> edge_samples` recovers all 3 frozen 4K O(2) reflection windows."""
        from scipy.spatial import cKDTree

        manifest = json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))
        for key in (
            "old_drill_press_0_reflection",
            "vintage_radio_transceiver_0_reflection",
            "vintage_radio_transceiver_1_reflection",
        ):
            meta = manifest[key]
            with np.load(paths.V4_FIXTURES_DIR / f"{key}.npz", allow_pickle=False) as z:
                pak_bytes = z["geometry"].tobytes()
                frozen_mirror = z["mirror"]

            dec = decode_geometry_pak(pak_bytes, use_c=True)
            rt_edges = edge_samples(
                dec["meshes"],
                set(meta["materials"]),
                tuple(meta["native_shape"]),
                tuple(meta["origin"]),
                512,
                1.0,
            )
            self.assertGreater(len(rt_edges), 0, f"Zero runtime seam edges on {key}")
            mats = rt_edges[:, 4:8].reshape(-1, 2, 2)
            dets = np.linalg.det(mats)
            np.testing.assert_allclose(np.abs(dets), 1.0, atol=1e-4)
            gram = np.matmul(np.swapaxes(mats, -1, -2), mats)
            np.testing.assert_allclose(gram, np.broadcast_to(np.eye(2, dtype=np.float32), gram.shape), atol=1e-4)

            neg = rt_edges[dets < -0.5]
            self.assertGreaterEqual(
                len(neg),
                len(frozen_mirror),
                f"Runtime reflected seam loss on {key}: got {len(neg)} < frozen {len(frozen_mirror)}",
            )

            # Match every frozen mirror sample against runtime decoded reflected edges (up to A<->B orientation swap)
            neg_swapped = np.column_stack(
                [neg[:, 2:4], neg[:, 0:2], neg[:, 4:8].reshape(-1, 2, 2).swapaxes(-1, -2).reshape(-1, 4)]
            )
            pool = np.vstack([neg, neg_swapped])
            d4, idx = cKDTree(pool[:, :4]).query(frozen_mirror[:, :4], k=1)
            t_err = np.max(np.abs(pool[idx, 4:8] - frozen_mirror[:, 4:8]), axis=1)

            coord_p99 = float(np.percentile(d4, 99.0))
            t_err_p99 = float(np.percentile(t_err, 99.0))
            self.assertLess(coord_p99, 1.0, f"{key} runtime mirror seam coordinate drift P99={coord_p99:.4f}px >= 1.0px")
            self.assertLess(t_err_p99, 0.15, f"{key} runtime O(2) matrix drift P99={t_err_p99:.4f} >= 0.15")


if __name__ == "__main__":
    unittest.main(verbosity=2)
