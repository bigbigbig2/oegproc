"""Step 1 Five-Pillar Industrial Verification Suite: Workspace, Single-Root Isolation & Frozen Fixtures.

Covers:
  1. Single-root all-in-one self-containment (`REPO_ROOT`: `.venv/`, `datasets/`, `artifacts/`),
     zero hardcoded drive letters in `oegproc.paths`, and lightweight Git tracked footprint (< 3.0 MiB).
  2. Deep tensor contract on all 16 frozen V4 `512x512` `.npz` fixtures:
     - Byte-exact SHA-256 against `benchmarks/v4_inputs.json` (16/16)
     - 5-key schema (`raw`, `active`, `pairs`, `mirror`, `geometry`), exact shapes & dtypes
     - Zero NaN/Inf, strict pixel coordinate bounds `[0, 512)`, and O(2) orthogonality (`|det| == 1`, `M^T M == I`)
     - Presence of actual reflected (`det = -1`) seam samples in designated reflection windows
  3. OS-level Read-Only (`IsReadOnly = True`) write-protection enforcement across all 5 dataset families
     (`matsynth_train`, `matsynth_test`, `v4_fixtures`, `khronos5`, `bistro`).
  4. Repository-wide UTF-8 without BOM, pure LF (`0 CRLF`), Python AST validity, and zero historical
     texture codec dead-code tokens.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import unittest
from pathlib import Path

import numpy as np

from oegproc import paths


class Step1WorkspaceAndFixturesTests(unittest.TestCase):
    def test_01_single_root_self_containment_and_zero_drive_hardcoding(self) -> None:
        root = paths.REPO_ROOT
        self.assertTrue((root / ".git").is_dir())
        self.assertTrue(paths.VENV_PYTHON.is_file(), f"Missing unified venv python: {paths.VENV_PYTHON}")
        self.assertTrue(paths.DATASETS_ROOT.is_dir(), f"Missing datasets root: {paths.DATASETS_ROOT}")

        created_dirs = paths.ensure_artifacts_dirs()
        self.assertEqual(len(created_dirs), 5)
        for d in created_dirs:
            self.assertTrue(d.is_dir())
            self.assertEqual(d.resolve().parents[1], root.resolve())

        # Verify `src/oegproc/paths.py` has zero hardcoded drive-letter paths in code (comments/docstrings aside)
        paths_src = (paths.SRC_ROOT / "oegproc" / "paths.py").read_text("utf-8")
        tree = ast.parse(paths_src)
        drive_pat = re.compile(r"^[A-Za-z]:[\\/]")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Skip module/function docstrings by checking if value looks like a Windows drive path
                self.assertIsNone(
                    drive_pat.match(node.value.strip()),
                    f"Hardcoded Windows drive path literal {node.value!r} forbidden in paths.py!",
                )

        # Verify total Git-tracked repository footprint stays lightweight (< 3.0 MiB)
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        tracked_files = [root / line.strip() for line in proc.stdout.splitlines() if line.strip()]
        self.assertGreaterEqual(len(tracked_files), 20)
        total_tracked_bytes = sum(p.stat().st_size for p in tracked_files if p.is_file())
        self.assertLess(
            total_tracked_bytes,
            3 * 1024 * 1024,
            f"Git tracked footprint {total_tracked_bytes}B exceeded 3.0 MiB ceiling!",
        )

    def test_02_sixteen_v4_fixtures_sha256_schema_bounds_and_o2_orthogonality(self) -> None:
        manifest = json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))
        self.assertEqual(len(manifest), 16)

        reflection_keys = {
            "old_drill_press_0_reflection",
            "vintage_radio_transceiver_0_reflection",
            "vintage_radio_transceiver_1_reflection",
        }
        expected_npz_keys = {"raw", "active", "pairs", "mirror", "geometry"}

        for name, meta in manifest.items():
            npz_path = paths.V4_FIXTURES_DIR / f"{name}.npz"
            self.assertTrue(npz_path.is_file(), f"Missing frozen fixture: {npz_path}")
            raw_bytes = npz_path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            self.assertEqual(sha, meta["fixture_sha256"], f"SHA-256 tamper detected on {name}!")

            with np.load(npz_path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), expected_npz_keys, f"Schema mismatch in {name}")
                raw = z["raw"]
                active = z["active"]
                pairs = z["pairs"]
                mirror = z["mirror"]
                geom = z["geometry"]

                self.assertEqual(raw.shape, (512, 512, 9))
                self.assertEqual(raw.dtype, np.uint8)
                self.assertEqual(active.shape, (512, 512))
                self.assertEqual(active.dtype, np.bool_)
                self.assertGreater(int(active.sum()), 1024, f"Too few active texels in {name}")

                self.assertEqual(geom.ndim, 1)
                self.assertEqual(geom.dtype, np.uint8)
                if len(geom) > 0:
                    self.assertEqual(geom[:8].tobytes(), b"OP5PAK01", f"Invalid geometry header in {name}")

                self.assertEqual(pairs.ndim, 2)
                self.assertEqual(pairs.shape[1], 6)
                self.assertEqual(pairs.dtype, np.float32)
                self.assertTrue(np.isfinite(pairs).all(), f"NaN/Inf in G5 pairs of {name}")
                if len(pairs) > 0:
                    coords_p = pairs[:, :4]
                    self.assertGreaterEqual(float(coords_p.min()), 0.0, f"Negative pair coord in {name}")
                    self.assertLessEqual(float(coords_p.max()), 511.001, f"OOB pair coord in {name}")

                self.assertEqual(mirror.ndim, 2)
                self.assertEqual(mirror.shape[1], 8)
                self.assertEqual(mirror.dtype, np.float32)
                self.assertTrue(np.isfinite(mirror).all(), f"NaN/Inf in O(2) mirror array of {name}")
                if len(mirror) > 0:
                    coords_m = mirror[:, :4]
                    self.assertGreaterEqual(float(coords_m.min()), 0.0)
                    self.assertLessEqual(float(coords_m.max()), 511.001)
                    mats = mirror[:, 4:8].reshape(-1, 2, 2)
                    dets = np.linalg.det(mats)
                    np.testing.assert_allclose(np.abs(dets), 1.0, atol=1e-4)
                    gram = np.matmul(np.swapaxes(mats, -1, -2), mats)
                    eye = np.broadcast_to(np.eye(2, dtype=np.float32), gram.shape)
                    np.testing.assert_allclose(gram, eye, atol=1e-4)
                    if name in reflection_keys:
                        self.assertGreater(
                            int((dets < -0.5).sum()),
                            0,
                            f"Reflection fixture {name} missing det=-1 mirror samples!",
                        )

    def test_03_all_five_datasets_present_and_os_readonly_locked(self) -> None:
        train_tars = sorted(paths.MATSYNTH_TRAIN_DIR.glob("*.tar"))
        test_tars = sorted(paths.MATSYNTH_TEST_DIR.glob("*.tar"))
        self.assertEqual(len(train_tars), 4, f"Expected 4 MatSynth train tars, got {len(train_tars)}")
        self.assertEqual(len(test_tars), 1, f"Expected 1 MatSynth test tar, got {len(test_tars)}")

        khronos_files = list(paths.KHRONOS5_GLB_PATHS.values())
        self.assertEqual(len(khronos_files), 5)
        for kp in khronos_files:
            self.assertTrue(kp.is_file(), f"Missing Khronos5 GLB: {kp}")
            self.assertGreater(kp.stat().st_size, 1_000_000)

        self.assertTrue(paths.BISTRO_GLTF_PATH.is_file(), f"Missing Bistro gltf: {paths.BISTRO_GLTF_PATH}")
        r0_gltfs = list(paths.R0_FIXTURES_DIR.rglob("*.gltf"))
        self.assertGreaterEqual(len(r0_gltfs), 3)

        # OS write-lock (`PermissionError`) verification across all 5 dataset families
        sample_locked_files = [
            train_tars[0],
            test_tars[0],
            paths.V4_FIXTURES_DIR / "WetFloorSign_01_0.npz",
            r0_gltfs[0],
            khronos_files[0],
            paths.BISTRO_GLTF_PATH,
        ]
        for fp in sample_locked_files:
            with self.assertRaises(PermissionError, msg=f"Read-only OS lock missing on {fp}!"):
                with open(fp, "ab"):
                    pass

    def test_04_whole_repo_lf_utf8_bom_and_dead_code_hygiene(self) -> None:
        banned_code_tokens = (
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
        skip_top = {".git", ".venv", "datasets", "artifacts", ".pytest_cache"}
        binary_exts = {".dll", ".so", ".pyd", ".bin", ".pak", ".npz", ".tar", ".glb"}

        checked_total = 0
        checked_code = 0
        for fp in sorted(paths.REPO_ROOT.rglob("*")):
            if fp.is_dir():
                continue
            rel_parts = fp.relative_to(paths.REPO_ROOT).parts
            if any(p in skip_top or p == "__pycache__" for p in rel_parts):
                continue
            if fp.suffix.lower() in binary_exts:
                continue

            raw = fp.read_bytes()
            rel = fp.relative_to(paths.REPO_ROOT).as_posix()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM forbidden in {rel}")
            self.assertNotIn(b"\r\n", raw, f"CRLF line ending forbidden in {rel}")
            txt = raw.decode("utf-8")
            if fp.suffix == ".py":
                ast.parse(txt, filename=rel)
            checked_total += 1

            if rel_parts[0] in ("csrc", "src"):
                if rel == "src/oegproc/judge/judge_v3.py":
                    # Byte-sealed Judge V3 carries historical `FG-PGLC v3.0` docstring; enforce exact SHA-256 seal!
                    self.assertEqual(
                        hashlib.sha256(raw).hexdigest(),
                        "2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3",
                    )
                else:
                    low = txt.lower()
                    for tok in banned_code_tokens:
                        self.assertNotIn(tok, low, f"Legacy dead-code token {tok!r} leaked into {rel}!")
                checked_code += 1

        self.assertGreaterEqual(checked_total, 25)
        self.assertGreaterEqual(checked_code, 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
