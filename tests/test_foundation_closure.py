"""Production-grade closure tests for OEG-PROC v4 core foundations.

Step 2 scope:
  1. Zero-PyTorch process isolation & standalone C99 `oegproc_kernel.dll` loading
     (with MinGW toolchain stripped from PATH).
  2. Bit-exact C99 vs pure-Python parity on GEOM554 rANS, Causal ARM rANS, and BC7/BC5.
  3. Real glTF `GEOM554` 3D mesh compilation/decoding round-trip & frozen byte-parity
     (`WetFloorSign_01` 2K + `old_drill_press` 4K 230-chart industrial mesh).
  4. Single-UV chart partitioning (`uv.partition`) & runtime geometry-only O(2)
     mirror-reflection + rotation seam correspondence (`uv.seam_surface.edge_samples`).
  5. Whole-repo AST & raw-byte hygiene audit (0 lines of historical OP6N/OP7F/PGLC/DCT
     texture codec dead code, 0 CRLF, 0 UTF-8 BOM).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from oegproc import paths
from oegproc.c_backend import (
    decode_bc5_rg,
    decode_bc7_mode6,
    decode_geom554_rans,
    decode_rans_arm,
    encode_bc5_rg,
    encode_bc7_mode6,
    encode_geom554_rans,
    encode_rans_arm,
    fit_causal_arm_weights_q8,
    get_c_kernel,
)
from oegproc.geometry import compile_geometry_pak, decode_geometry_pak
from oegproc.gltf_io import UniversalGltfScene
from oegproc.uv import edge_samples, partition, repeat_rasterize


class Step2GeometryUvAndC99FoundationTests(unittest.TestCase):
    def test_01_zero_torch_isolated_subprocess_and_standalone_dll(self) -> None:
        """Verify oegproc loads C99 DLL & runs GEOM554 + O(2) seams with torch blocked and MinGW off PATH."""
        script = r"""
import json, sys
import numpy as np

sys.modules["torch"] = None
import oegproc
from oegproc import paths
from oegproc.c_backend import get_c_kernel
from oegproc.gltf_io import UniversalGltfScene
from oegproc.geometry import compile_geometry_pak, decode_geometry_pak
from oegproc.uv import partition, repeat_rasterize, edge_samples

lib = get_c_kernel(use_c=True)
assert lib is not None, "Failed to load standalone C99 oegproc_kernel.dll!"
for sym in (
    "oegproc_encode_strip84",
    "oegproc_decode_strip84",
    "oegproc_geom554_rans_encode_i32",
    "oegproc_geom554_rans_decode_i32",
    "oegproc_encode_multipara_masked_nd",
    "oegproc_decode_multipara_masked_nd",
    "oegproc_encode_uv_jacobian3d",
    "oegproc_decode_uv_jacobian3d",
    "oegproc_rans_arm_encode",
    "oegproc_rans_arm_decode",
    "oegproc_encode_bc7_mode6_rgba",
    "oegproc_encode_bc5_rg",
):
    assert hasattr(lib, sym), f"Missing C99 export: {sym}"

# 1. WetFloorSign_01 real GEOM554 round-trip vs frozen V4 fixture
wfs_gltf = next((paths.V4_FIXTURES_DIR / "WetFloorSign_01").rglob("*.gltf"))
sc_wfs = UniversalGltfScene(str(wfs_gltf))
_, _, tiling_wfs = sc_wfs.inventory_material_sets(max_tex_res=0)
pak_wfs, info_wfs, _ = compile_geometry_pak(sc_wfs, tiling_wfs)
dec_wfs = decode_geometry_pak(pak_wfs)
assert dec_wfs["geom_format"] == "GEOM554"
with np.load(paths.V4_FIXTURES_DIR / "WetFloorSign_01_0.npz", allow_pickle=False) as z:
    frozen_geom = z["geometry"].tobytes()
assert pak_wfs == frozen_geom, f"WetFloorSign GEOM554 mismatch: {len(pak_wfs)} vs {len(frozen_geom)}"

# 2. old_drill_press 4K 230-chart industrial mesh GEOM554 + O(2) mirror seam extraction
odp_gltf = next((paths.R0_FIXTURES_DIR / "old_drill_press").rglob("*.gltf"))
sc_odp = UniversalGltfScene(str(odp_gltf))
_, _, tiling_odp = sc_odp.inventory_material_sets(max_tex_res=0)
pak_odp, info_odp, _ = compile_geometry_pak(sc_odp, tiling_odp)
dec_odp = decode_geometry_pak(pak_odp)
assert dec_odp["geom_format"] == "GEOM554"
with np.load(paths.V4_FIXTURES_DIR / "old_drill_press_0.npz", allow_pickle=False) as z:
    frozen_odp_geom = z["geometry"].tobytes()
assert pak_odp == frozen_odp_geom, f"old_drill_press GEOM554 mismatch: {len(pak_odp)} vs {len(frozen_odp_geom)}"

# Compile-time UV partition on 4096x4096
mesh_ids = list(range(len(sc_odp.gltf["meshes"])))
part_odp = partition(sc_odp, mesh_ids, (4096, 4096), repeat_rasterizer=repeat_rasterize)
assert part_odp.stats["charts"] == 230, f"Expected 230 charts, got {part_odp.stats['charts']}"
assert part_odp.stats["edges"]["mirror"] > 0, "Expected mirror edges on old_drill_press!"
assert len(part_odp.pairs) > 1000

# Runtime geometry-only O(2) seam & mirror-reflection recovery on frozen reflection window
manifest = json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))
refl_meta = manifest["old_drill_press_0_reflection"]
origin = tuple(refl_meta["origin"])
mats = set(refl_meta["materials"])
rt_edges = edge_samples(dec_odp["meshes"], mats, (4096, 4096), origin, 512, 1.0)
assert rt_edges.shape[1] == 8 and len(rt_edges) > 50
mats_2x2 = rt_edges[:, 4:8].reshape(-1, 2, 2)
dets = np.linalg.det(mats_2x2)
# Verify orthogonal O(2) matrices: |det| == 1 and M^T M == I, with actual det < 0 reflections present!
assert np.allclose(np.abs(dets), 1.0, atol=1e-4), "Non-unit determinant in O(2) seam transform!"
gram = np.matmul(np.swapaxes(mats_2x2, -1, -2), mats_2x2)
eye = np.broadcast_to(np.eye(2, dtype=np.float32), gram.shape)
assert np.allclose(gram, eye, atol=1e-4), "Non-orthogonal 2x2 seam transform!"
n_reflected = int((dets < -0.5).sum())
assert n_reflected > 0, "Expected reflected (det = -1) seam pairs in old_drill_press_0_reflection!"

assert "torch" not in sys.modules or sys.modules["torch"] is None
print(json.dumps({
    "status": "ZERO_TORCH_STEP2_OK",
    "wfs_geom_bytes": len(pak_wfs),
    "odp_geom_bytes": len(pak_odp),
    "odp_charts": part_odp.stats["charts"],
    "odp_g5_pairs": len(part_odp.pairs),
    "odp_mirror_edges": part_odp.stats["edges"]["mirror"],
    "refl_window_o2_samples": len(rt_edges),
    "refl_window_det_neg1_samples": n_reflected,
}))
"""
        env = os.environ.copy()
        sys_root = env.get("SystemRoot", r"C:\Windows")
        # Strip MinGW & user toolchains from PATH to prove DLL has zero external non-OS DLL dependencies
        env["PATH"] = f"{sys_root}\\System32;{sys_root}"
        env["PYTHONPATH"] = str(_REPO_ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Zero-PyTorch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["status"], "ZERO_TORCH_STEP2_OK")
        self.assertEqual(payload["wfs_geom_bytes"], 2372)
        self.assertEqual(payload["odp_geom_bytes"], 70286)
        self.assertEqual(payload["odp_charts"], 230)
        self.assertGreater(payload["refl_window_det_neg1_samples"], 0)

    def test_02_c99_vs_pure_python_bit_exact_parity(self) -> None:
        """Verify C99 kernel and pure-Python fallback produce bit-identical bitstreams & BCn decodes."""
        self.assertIsNotNone(get_c_kernel(use_c=True))
        rng = np.random.default_rng(20261223)

        # 1. GEOM554 Order-1 Exp-Golomb rANS parity
        arr = rng.laplace(0.0, 4.0, size=4096).astype(np.int32)
        b_c = encode_geom554_rans(arr, use_c=True)
        b_py = encode_geom554_rans(arr, use_c=False)
        self.assertEqual(b_c, b_py)
        dec_c, off_c = decode_geom554_rans(b_c, offset=0, expected_count=len(arr), use_c=True)
        dec_py, off_py = decode_geom554_rans(b_c, offset=0, expected_count=len(arr), use_c=False)
        self.assertEqual(off_c, len(b_c))
        self.assertEqual(off_py, len(b_c))
        self.assertTrue(np.array_equal(dec_c, arr))
        self.assertTrue(np.array_equal(dec_py, arr))

        # 2. General 6-tap Causal ARM rANS parity
        q_chw = rng.integers(-12, 13, size=(4, 16, 16), dtype=np.int16)
        w_q8 = fit_causal_arm_weights_q8(q_chw)
        arm_c = encode_rans_arm(q_chw, weights_q8=w_q8, use_c=True)
        arm_py = encode_rans_arm(q_chw, weights_q8=w_q8, use_c=False)
        self.assertEqual(arm_c, arm_py)
        arm_dec_c, a_off_c = decode_rans_arm(arm_c, offset=0, C=4, H=16, W=16, use_c=True)
        arm_dec_py, a_off_py = decode_rans_arm(arm_c, offset=0, C=4, H=16, W=16, use_c=False)
        self.assertEqual(a_off_c, len(arm_c))
        self.assertEqual(a_off_py, len(arm_c))
        self.assertTrue(np.array_equal(arm_dec_c, q_chw))
        self.assertTrue(np.array_equal(arm_dec_py, q_chw))

        # 3. Hardware BC5 & BC7 Mode 6 C99 vs Python exact decoder parity (<= 1 float32 ULP)
        y, x = np.indices((16, 16), dtype=np.float32) / 15.0
        rg = np.stack([x, y], axis=-1).astype(np.float32)
        bc5_c = encode_bc5_rg(rg, use_c=True)
        dec5_c = decode_bc5_rg(bc5_c, 16, 16, use_c=True)
        dec5_py = decode_bc5_rg(bc5_c, 16, 16, use_c=False)
        np.testing.assert_allclose(dec5_c, dec5_py, atol=1e-7)
        self.assertLess(float(np.max(np.abs(dec5_c - rg))), 0.015)

        # BC7 Mode 6 uses a single shared 4-bit index line in 4D RGBA space:
        # 1) arbitrary 4D random blocks must decode within <= 1 float32 ULP between C99 & Python;
        # 2) collinear 4D ramps must reconstruct within <= 0.015 (~3.8/255).
        rgba_rand = rng.random((16, 16, 4), dtype=np.float32)
        bc7_rand = encode_bc7_mode6(rgba_rand, use_c=True)
        np.testing.assert_allclose(
            decode_bc7_mode6(bc7_rand, 16, 16, channels=4, use_c=True),
            decode_bc7_mode6(bc7_rand, 16, 16, channels=4, use_c=False),
            atol=1e-7,
        )
        t_1d = 0.5 * (x + y)
        rgba_collinear = np.stack([t_1d, 0.5 * t_1d + 0.25, 0.8 * t_1d + 0.1, t_1d], axis=-1).astype(np.float32)
        bc7_c = encode_bc7_mode6(rgba_collinear, use_c=True)
        dec7_c = decode_bc7_mode6(bc7_c, 16, 16, channels=4, use_c=True)
        self.assertLess(float(np.max(np.abs(dec7_c - rgba_collinear))), 0.015)

    def test_03_zero_legacy_texture_dead_code_and_lf_hygiene(self) -> None:
        """Guarantee zero lines of historical OP6N/OP7F/PGLC/DCT texture dead code or CRLF/BOM."""
        banned_tokens = (
            "op6n",
            "op7f",
            "pglc",
            "fgp3",
            "idct8",
            "dct8_vec",
            "ycocg420",
            "synthesize_aniso_wood",
            "eengine - 副本",
        )
        checked_files = 0
        for sub in ("csrc", "src"):
            for fp in sorted((_REPO_ROOT / sub).rglob("*")):
                if fp.is_dir() or "__pycache__" in fp.parts or fp.suffix in (".dll", ".so", ".pyd"):
                    continue
                raw = fp.read_bytes()
                rel = fp.relative_to(_REPO_ROOT).as_posix()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}")
                self.assertNotIn(b"\r\n", raw, f"CRLF line ending found in {rel}")
                txt = raw.decode("utf-8")
                if fp.suffix == ".py":
                    ast.parse(txt)
                low = txt.lower()
                for tok in banned_tokens:
                    self.assertNotIn(tok, low, f"Historical dead-code token {tok!r} leaked into {rel}!")
                checked_files += 1
        self.assertGreaterEqual(checked_files, 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
