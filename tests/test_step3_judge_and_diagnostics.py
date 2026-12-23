"""Step 3 Five-Pillar Verification Suite: Sealed Judge V3 & Blind-Spot Diagnostics.

Covers (`docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md` §4 Step 3):
  - Pillar 1: `judge_v3.py` exact 56,861-byte SHA-256 seal, OS read-only `PermissionError`
              enforcement, AST zero-legacy-import firewall, LF/no-BOM hygiene, and
              PyTorch-free (`sys.modules['torch'] = None`) subprocess execution.
  - Pillar 2: Positive calibration (`P0` Exact Identity, `P1` Stochastic Phase Resampling
              passing Judge V3 while pixel-locked 2D FLIP > 0.068 fails, `P2` +90-deg
              rotated 3D UV seam), `DifferentiableJudgeV3Loss` finite gradient check,
              and real 2048x2048 Khronos `.glb` (`DamagedHelmet`, `AntiqueCamera`)
              zero-heuristic `M_lock <= 6.5%` audit via pure `gltf_io + uv.partition`.
  - Pillar 3: Negative anti-cheat circuit-breaker vetoes (`N1` VAE blur, `N2` GAN
              checkerboard, `N3` plastic normal flattening, `N4` anisotropy collapse,
              `N5` 5px decal/seam shift, `N6` dielectric metal leak + hue drift,
              `N7` 3D rotated UV seam tear).
  - Pillar 4: Three adversarial poison-pill tests proving `diagnostics.py` closes
              `Judge V3`'s three blind spots (100% clean pass, 100% poison detection):
                1) Diluted distinct-texel `G5` seam jump on real `vintage_radio_transceiver_1_reflection`
                   (where 95.8% same-texel pairs dilute naive `Judge V3` P95 to `0.0`);
                2) `det = -1` mirror-reflected `45-deg` anisotropy & OpenGL MikkTSpace
                   normal-chirality herringbone tear (analytic + real `old_drill_press_0_reflection`);
                3) `288x288 -> 12x 144x144` `16 px` Halo overlap `1 LSB` texel & `1-bit`
                   raw `248,832 B` BC7/BC5 block tampering.
  - Pillar 5: All-16 `v4_fixtures` baseline diagnostics sweep throughput & audit ledger
              emission to `artifacts/gate_reports/step3_judge_calibration_ledger.json`.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import json
import math
import os
import subprocess
import time
import unittest
from pathlib import Path
from typing import Any, Dict

import cv2
import flip_evaluator
import numpy as np
import torch

from oegproc import paths
from oegproc.gltf_io import UniversalGltfScene
from oegproc.judge import (
    DifferentiableJudgeV3Loss,
    RAW_MACRO288_BC_BYTES,
    audit_deduplicated_g5_seams,
    audit_macro288_halo_consistency,
    audit_o2_reflected_seams,
    evaluate_3d_uv_seam_continuity,
    evaluate_supplementary_diagnostics,
    evaluate_svbrdf_judge_v3,
    extract_phase_lock_mask,
    extract_quadrant_pages_from_macro288,
)
from oegproc.uv.partition import partition, repeat_rasterize

EXPECTED_JUDGE_V3_BYTES = 56_861
EXPECTED_JUDGE_V3_SHA256 = "2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3"


def _raw9_u8_to_maps(raw_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert `(H, W, 9)` uint8 `v4_fixtures` tensor into canonical `Judge V3` float32 maps."""
    f = raw_u8.astype(np.float32) / np.float32(255.0)
    return {
        "albedo": np.clip(f[..., 0:3], 0.0, 1.0),
        "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ao": np.clip(f[..., 5], 0.0, 1.0),
        "rough": np.clip(f[..., 6], 0.03, 1.0),
        "metal": np.clip(f[..., 7], 0.0, 1.0),
    }


def _synthesize_hero_svbrdf(
    H: int = 512,
    W: int = 512,
    seed: int = 42,
    isotropic_right: bool = False,
) -> Dict[str, np.ndarray]:
    """Synthesize multi-zone leather + brushed metal + phase-locked `OEG-V3` decal hero asset."""
    rng = np.random.default_rng(seed)

    n_raw_1 = rng.standard_normal((H, W)).astype(np.float32)
    n_raw_2 = rng.standard_normal((H, W)).astype(np.float32)
    pores_fine = cv2.GaussianBlur(n_raw_1, (0, 0), 0.9, borderType=cv2.BORDER_REFLECT101) - cv2.GaussianBlur(
        n_raw_1, (0, 0), 2.8, borderType=cv2.BORDER_REFLECT101
    )
    pores_med = cv2.GaussianBlur(n_raw_2, (0, 0), 1.8, borderType=cv2.BORDER_REFLECT101) - cv2.GaussianBlur(
        n_raw_2, (0, 0), 5.5, borderType=cv2.BORDER_REFLECT101
    )
    leather_h = np.tanh(2.1 * pores_fine + 1.4 * pores_med).astype(np.float32)

    m_raw = rng.standard_normal((H, W)).astype(np.float32)
    if isotropic_right:
        brush_h = cv2.GaussianBlur(m_raw, (0, 0), 1.15, borderType=cv2.BORDER_REFLECT101) - cv2.GaussianBlur(
            m_raw, (0, 0), 3.6, borderType=cv2.BORDER_REFLECT101
        )
    else:
        k_long = cv2.GaussianBlur(m_raw, (31, 3), sigmaX=8.5, sigmaY=0.70, borderType=cv2.BORDER_REFLECT101)
        k_base = cv2.GaussianBlur(m_raw, (31, 15), sigmaX=8.5, sigmaY=3.8, borderType=cv2.BORDER_REFLECT101)
        brush_h = k_long - k_base
    brush_h = brush_h / (np.std(brush_h) + np.float32(1e-6)) * np.float32(0.48)

    is_metal = np.zeros((H, W), dtype=bool)
    is_metal[:, W // 2 :] = True

    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    macro_shade = np.float32(0.88) + np.float32(0.12) * np.cos(yy * math.pi)
    leather_rgb = (
        np.stack(
            [
                0.34 + 0.065 * leather_h,
                0.21 + 0.048 * leather_h,
                0.13 + 0.035 * leather_h,
            ],
            axis=-1,
        )
        * macro_shade[..., None]
    )
    metal_rgb = np.stack(
        [
            0.74 + 0.075 * brush_h,
            0.76 + 0.075 * brush_h,
            0.79 + 0.075 * brush_h,
        ],
        axis=-1,
    )
    albedo = np.where(is_metal[..., None], metal_rgb, leather_rgb)

    h_field = np.where(is_metal, brush_h * 0.42, leather_h * 0.46).astype(np.float32)
    dh_dx = cv2.Sobel(h_field, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.28)
    dh_dy = cv2.Sobel(h_field, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.28)
    inv_len = np.float32(1.0) / np.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + np.float32(1.0))
    nx = (-dh_dx * inv_len).astype(np.float32)
    ny = (-dh_dy * inv_len).astype(np.float32)

    rough = np.where(is_metal, 0.22 - 0.05 * brush_h, 0.48 - 0.08 * leather_h).astype(np.float32)
    metal = np.where(is_metal, 1.0, 0.0).astype(np.float32)
    ao = np.clip(
        0.90 + 0.07 * np.where(is_metal, brush_h, leather_h) * (0.85 + 0.15 * xx),
        0.5,
        1.0,
    ).astype(np.float32)

    canvas = np.zeros((H, W), dtype=np.uint8)
    cv2.putText(canvas, "OEG-V3", (72, 248), cv2.FONT_HERSHEY_SIMPLEX, 1.45, 255, thickness=4, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (58, 198), (242, 264), 255, thickness=2, lineType=cv2.LINE_AA)
    decal_alpha = canvas.astype(np.float32) / 255.0
    decal_mask = decal_alpha > 0.05

    decal_color = np.array([0.93, 0.78, 0.16], dtype=np.float32)
    albedo = albedo * (1.0 - decal_alpha[..., None]) + decal_color * decal_alpha[..., None]
    rough = np.where(decal_mask, 0.18, rough)
    metal = np.where(decal_mask, 0.0, metal)
    nx = np.where(decal_mask, 0.0, nx)
    ny = np.where(decal_mask, 0.0, ny)

    return {
        "albedo": np.clip(albedo, 0.0, 1.0).astype(np.float32),
        "nx": np.clip(nx, -0.98, 0.98).astype(np.float32),
        "ny": np.clip(ny, -0.98, 0.98).astype(np.float32),
        "rough": np.clip(rough, 0.04, 0.98).astype(np.float32),
        "metal": np.clip(metal, 0.0, 1.0).astype(np.float32),
        "ao": np.clip(ao, 0.0, 1.0).astype(np.float32),
    }


def _copy_maps(mp: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: v.copy() for k, v in mp.items()}


class Step3JudgeAndDiagnosticsTest(unittest.TestCase):
    ledger: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        paths.ensure_artifacts_dirs()
        cls.gt = _synthesize_hero_svbrdf(512, 512, seed=101)
        cls.act = np.ones((512, 512), dtype=bool)
        cls.m_lock, cls.lock_stats = extract_phase_lock_mask(cls.gt, uv_active=cls.act)
        cls.ledger = {
            "sealed_judge_v3": {},
            "hero_lock_stats": cls.lock_stats,
            "calibration_cases": {},
            "real_2k_glb_lock_audit": {},
            "poison_pills": {},
            "v4_fixtures_diagnostics_baseline": {},
        }

    @classmethod
    def tearDownClass(cls) -> None:
        work = os.environ.get("OEGPROC_STAGE_WORK")
        if not work:
            return  # A partial pytest invocation must not overwrite official evidence.
        out_path = Path(work) / "step3_judge_calibration_ledger.json"
        out_path.write_bytes((json.dumps(cls.ledger, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    def test_01_pillar1_judge_v3_seal_readonly_ast_and_notorch_isolation(self) -> None:
        """Verify byte-exact `judge_v3.py` seal, OS write-lock, zero legacy AST imports, and PyTorch-free runtime."""
        judge_dir = paths.SRC_ROOT / "oegproc" / "judge"
        jv3_path = judge_dir / "judge_v3.py"
        self.assertTrue(jv3_path.is_file())

        raw_bytes = jv3_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        self.assertEqual(len(raw_bytes), EXPECTED_JUDGE_V3_BYTES)
        self.assertEqual(sha, EXPECTED_JUDGE_V3_SHA256)

        with self.assertRaises(PermissionError):
            with open(jv3_path, "ab"):
                pass

        banned_modules = {"oegproc.judge.metrics", "metrics", "oegproc.cook", "props_compiler"}
        for py_file in sorted(judge_dir.glob("*.py")):
            b = py_file.read_bytes()
            self.assertFalse(b.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM forbidden in {py_file}")
            self.assertNotIn(b"\r\n", b, f"CRLF line endings forbidden in {py_file}")
            tree = ast.parse(b.decode("utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in banned_modules:
                            self.assertNotIn(bad, alias.name, f"Banned legacy import {alias.name} in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for bad in banned_modules:
                        self.assertNotIn(bad, node.module, f"Banned legacy import {node.module} in {py_file}")

        # Verify pure NumPy metrology + supplementary diagnostics run with `torch` blocked
        iso_code = """
import json, sys
sys.modules["torch"] = None
import numpy as np
from oegproc.judge import evaluate_svbrdf_judge_v3, evaluate_supplementary_diagnostics
H = W = 64
m = {
    "albedo": np.full((H, W, 3), 0.5, np.float32),
    "nx": np.zeros((H, W), np.float32),
    "ny": np.zeros((H, W), np.float32),
    "rough": np.full((H, W), 0.4, np.float32),
    "metal": np.zeros((H, W), np.float32),
    "ao": np.ones((H, W), np.float32),
}
r1 = evaluate_svbrdf_judge_v3(m, m)
r2 = evaluate_supplementary_diagnostics(m, m, macro_a_288=np.zeros((288, 288, 4), np.float32))
assert r1["all_gates_passed"] and r2["all_diagnostics_passed"]
print(json.dumps({"notorch_ok": True}))
"""
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [str(paths.VENV_PYTHON), "-c", iso_code],
            cwd=str(paths.REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"PyTorch-free judge subprocess failed:\n{proc.stderr}")
        self.assertTrue(json.loads(proc.stdout.strip().splitlines()[-1])["notorch_ok"])

        self.ledger["sealed_judge_v3"] = {
            "bytes": len(raw_bytes),
            "sha256": sha,
            "readonly_enforced": True,
            "notorch_isolated_ok": True,
        }

    def test_02_pillar2_positive_calibration_diff_loss_and_real_2k_glb_audit(self) -> None:
        """Verify `P0` identity, `P1` stochastic phase resampling, `DifferentiableJudgeV3Loss`, and 2K Khronos GLBs."""
        # P0: Exact Identity
        rep_p0 = evaluate_svbrdf_judge_v3(self.gt, self.gt, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["P0_Exact_Identity"] = rep_p0
        self.assertTrue(rep_p0["all_gates_passed"], f"P0 Identity failed: {rep_p0['veto_reasons']}")
        self.assertGreaterEqual(self.lock_stats["locked_area_frac"], 0.010)
        self.assertLessEqual(self.lock_stats["locked_area_frac"], 0.060)

        # P1: Generative Stochastic Phase Resampling outside M_lock
        alt = _synthesize_hero_svbrdf(512, 512, seed=9999)
        p1 = _copy_maps(alt)
        for k in p1:
            if p1[k].ndim == 3:
                p1[k] = np.where(self.m_lock[..., None], self.gt[k], alt[k])
            else:
                p1[k] = np.where(self.m_lock, self.gt[k], alt[k])

        _, flip_mean_2d, _ = flip_evaluator.evaluate(
            np.ascontiguousarray(self.gt["albedo"]),
            np.ascontiguousarray(p1["albedo"]),
            "LDR",
        )
        rep_p1 = evaluate_svbrdf_judge_v3(self.gt, p1, uv_active=self.act, phase_lock_mask=self.m_lock)
        rep_p1["pixel_locked_2d_flip_mean"] = round(float(flip_mean_2d), 4)
        self.ledger["calibration_cases"]["P1_Stochastic_Phase_Resampled"] = rep_p1

        self.assertGreater(
            float(flip_mean_2d),
            0.068,
            f"Expected pixel-locked 2D FLIP to reject resampled phase (>0.068), got {flip_mean_2d:.4f}",
        )
        self.assertTrue(
            rep_p1["all_gates_passed"],
            f"Judge V3 MUST pass phase-resampled micro-textures, got vetoes: {rep_p1['veto_reasons']}",
        )

        # Differentiable PyTorch RDO loss finite gradient verification
        loss_fn = DifferentiableJudgeV3Loss(n_proj=24)
        gt_t = torch.from_numpy(
            np.stack(
                [
                    self.gt["albedo"][..., 0],
                    self.gt["albedo"][..., 1],
                    self.gt["albedo"][..., 2],
                    self.gt["nx"] * 0.5 + 0.5,
                    self.gt["ny"] * 0.5 + 0.5,
                    self.gt["ao"],
                    self.gt["rough"],
                    self.gt["metal"],
                ],
                axis=0,
            )[None]
        )
        gen = torch.Generator().manual_seed(2026)
        noise = torch.randn(gt_t.shape, generator=gen, dtype=gt_t.dtype)
        pr_t = (gt_t + 0.03 * noise).clamp(0.0, 1.0).detach().requires_grad_(True)
        ml_t = torch.from_numpy(self.m_lock.astype(np.float32)[None, None])
        loss, parts = loss_fn(pr_t, gt_t, ml_t)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertIsNotNone(pr_t.grad)
        self.assertGreater(float(pr_t.grad.abs().mean().item()), 1e-6)
        self.ledger["differentiable_loss_parts"] = parts

        # Real 2048x2048 Khronos `.glb` zero-heuristic `M_lock` area audit using pure `gltf_io + uv.partition`
        for glb_name in ("DamagedHelmet.glb", "AntiqueCamera.glb"):
            glb_path = paths.KHRONOS5_DIR / glb_name
            self.assertTrue(glb_path.is_file(), f"Missing Khronos fixture: {glb_path}")
            sc = UniversalGltfScene(glb_path)
            _, prop_sets, _ = sc.inventory_material_sets(max_tex_res=0)
            self.assertGreater(len(prop_sets), 0)
            stem0, entry0 = next(iter(sorted(prop_sets.items())))
            mat0 = sc.load_canonical_material_maps(entry0)
            He, We = int(mat0["He"]), int(mat0["We"])
            part0 = partition(sc, entry0["mesh_indices"], (He, We), repeat_rasterizer=repeat_rasterize)
            uv_cov = part0.active
            gt_real = {
                "albedo": mat0["diff"].astype(np.float32),
                "nx": mat0["nx"].astype(np.float32),
                "ny": mat0["ny"].astype(np.float32),
                "rough": mat0["rough"].astype(np.float32),
                "metal": mat0["metal"].astype(np.float32),
                "ao": mat0["ao"].astype(np.float32),
            }
            del sc, mat0, part0
            gc.collect()
            _, st_real = extract_phase_lock_mask(gt_real, uv_active=uv_cov)
            del gt_real, uv_cov
            gc.collect()
            st_real["material_stem"] = stem0
            st_real["shape"] = [He, We]
            self.ledger["real_2k_glb_lock_audit"][glb_name] = st_real
            self.assertGreater(st_real["locked_area_frac"], 0.001)
            self.assertLessEqual(
                st_real["locked_area_frac"],
                0.065,
                f"Real 2K {glb_name} locked_area_frac exceeded 6.5% cap: {st_real}",
            )

    def test_03_pillar3_negative_anticheat_circuit_breakers_n1_to_n7(self) -> None:
        """Verify all 7 classic generative/compression cheat modes (`N1..N7`) trigger hard vetoes."""
        # N1: VAE Gaussian Over-Smoothing
        n1 = _copy_maps(self.gt)
        for k in ("albedo", "nx", "ny", "rough"):
            blurred = cv2.GaussianBlur(n1[k], (0, 0), 2.1, borderType=cv2.BORDER_REFLECT101)
            n1[k] = np.where(self.m_lock[..., None] if n1[k].ndim == 3 else self.m_lock, self.gt[k], blurred)
        rep_n1 = evaluate_svbrdf_judge_v3(self.gt, n1, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N1_VAE_Blur_Cheat"] = rep_n1
        self.assertFalse(rep_n1["all_gates_passed"])
        v1 = " ".join(rep_n1["veto_reasons"])
        self.assertTrue("G2_RADIAL_PSD_HF_ROLLOFF" in v1 or "G2_STOCH_SWD" in v1, v1)

        # N2: GAN / PixelShuffle Periodic Checkerboard
        n2 = _copy_maps(self.gt)
        yy, xx = np.indices((512, 512))
        checker = (((yy % 2) ^ (xx % 2)).astype(np.float32) * 2.0 - 1.0) * np.float32(0.032)
        checker4 = ((((yy // 2) % 2) ^ ((xx // 2) % 2)).astype(np.float32) * 2.0 - 1.0) * np.float32(0.025)
        ripple = np.where(self.m_lock, np.float32(0.0), checker + checker4)
        n2["albedo"] = np.clip(n2["albedo"] + ripple[..., None], 0.0, 1.0)
        n2["nx"] = np.clip(n2["nx"] + ripple * 1.5, -0.98, 0.98)
        rep_n2 = evaluate_svbrdf_judge_v3(self.gt, n2, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N2_Checkerboard_Cheat"] = rep_n2
        self.assertFalse(rep_n2["all_gates_passed"])
        self.assertTrue(any("G2_PSD_CHECKERBOARD_SPIKE" in v for v in rep_n2["veto_reasons"]), rep_n2["veto_reasons"])

        # N3: Plastic Normal Flattening Without Roughness Variance Compensation
        n3 = _copy_maps(self.gt)
        n3["nx"] = np.where(self.m_lock, self.gt["nx"], self.gt["nx"] * np.float32(0.20))
        n3["ny"] = np.where(self.m_lock, self.gt["ny"], self.gt["ny"] * np.float32(0.20))
        rep_n3 = evaluate_svbrdf_judge_v3(self.gt, n3, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N3_Plastic_Normal_Flattening_Cheat"] = rep_n3
        self.assertFalse(rep_n3["all_gates_passed"])
        self.assertTrue(
            any("G3_LEAN_SLOPE_COV_FROB" in v or "G3_GRAZING_82" in v for v in rep_n3["veto_reasons"]),
            rep_n3["veto_reasons"],
        )

        # N4: Brushed-Metal Anisotropy Collapse to Equal-RMS Isotropic Noise
        iso = _synthesize_hero_svbrdf(512, 512, seed=202, isotropic_right=True)
        n4 = _copy_maps(iso)
        for k in n4:
            n4[k] = np.where(self.m_lock[..., None] if n4[k].ndim == 3 else self.m_lock, self.gt[k], iso[k])
        rep_n4 = evaluate_svbrdf_judge_v3(self.gt, n4, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N4_Anisotropy_Collapse_Cheat"] = rep_n4
        self.assertFalse(rep_n4["all_gates_passed"])
        self.assertTrue(
            any("G2_AZIMUTHAL_PSD_ANISO" in v or "G3_LEAN_ANISO_COV" in v for v in rep_n4["veto_reasons"]),
            rep_n4["veto_reasons"],
        )

        # N5: 5px Decal Typography & Metallic Seam Phase Shift
        n5 = {k: np.roll(v, shift=5, axis=1) for k, v in self.gt.items()}
        rep_n5 = evaluate_svbrdf_judge_v3(self.gt, n5, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N5_Text_Seam_Shift_Cheat"] = rep_n5
        self.assertFalse(rep_n5["all_gates_passed"])
        self.assertTrue(any(v.startswith("G1_LOCK_") for v in rep_n5["veto_reasons"]), rep_n5["veto_reasons"])

        # N6: Dielectric Metallic Leakage + Regional Hue Drift
        n6 = _copy_maps(self.gt)
        n6["metal"] = np.where(self.gt["metal"] <= 0.02, np.float32(0.032), n6["metal"])
        n6["albedo"][..., 0] = np.clip(n6["albedo"][..., 0] + np.float32(0.06), 0.0, 1.0)
        rep_n6 = evaluate_svbrdf_judge_v3(self.gt, n6, uv_active=self.act, phase_lock_mask=self.m_lock)
        self.ledger["calibration_cases"]["N6_Metal_Leak_And_Color_Drift_Cheat"] = rep_n6
        self.assertFalse(rep_n6["all_gates_passed"])
        v6 = " ".join(rep_n6["veto_reasons"])
        self.assertIn("G3_DIELECTRIC_METAL_LEAK", v6)
        self.assertIn("G2_MACRO_LAB_W1", v6)

        # P2 & N7: 3D Rotated (+90 deg) UV Seam Positive Resampling vs Negative Seam Tear
        rng0 = np.random.default_rng(101)
        rng1 = np.random.default_rng(202)
        H, W = 256, 256
        _, xx2 = np.indices((H, W), dtype=np.float32)

        def _make_two_rotated_charts(r_gen: np.random.Generator) -> Dict[str, np.ndarray]:
            n_a = r_gen.standard_normal((H, W)).astype(np.float32)
            streak_a = cv2.GaussianBlur(n_a, (31, 3), sigmaX=9.0, sigmaY=0.7)
            ny_a = np.clip(cv2.Sobel(streak_a, cv2.CV_32F, 0, 1, ksize=3) * 0.25, -0.85, 0.85)
            nx_a = np.clip(cv2.Sobel(streak_a, cv2.CV_32F, 1, 0, ksize=3) * 0.06, -0.85, 0.85)

            n_b = r_gen.standard_normal((H, W)).astype(np.float32)
            streak_b = cv2.GaussianBlur(n_b, (3, 31), sigmaX=0.7, sigmaY=9.0)
            nx_b = np.clip(cv2.Sobel(streak_b, cv2.CV_32F, 1, 0, ksize=3) * 0.25, -0.85, 0.85)
            ny_b = np.clip(-cv2.Sobel(streak_b, cv2.CV_32F, 0, 1, ksize=3) * 0.06, -0.85, 0.85)

            return {
                "albedo": np.full((H, W, 3), [0.68, 0.70, 0.73], dtype=np.float32),
                "nx": np.where(xx2 < 128, nx_a, nx_b).astype(np.float32),
                "ny": np.where(xx2 < 128, ny_a, ny_b).astype(np.float32),
                "rough": np.full((H, W), 0.34, dtype=np.float32),
                "metal": np.ones((H, W), dtype=np.float32),
                "ao": np.ones((H, W), dtype=np.float32),
            }

        gt_2c = _make_two_rotated_charts(rng0)
        pr_good = _make_two_rotated_charts(rng1)
        ys = np.linspace(24, 232, 16, dtype=np.float32)
        seam_pairs = np.stack(
            [ys, np.full_like(ys, 108.0), ys, np.full_like(ys, 148.0), np.zeros_like(ys), np.ones_like(ys)],
            axis=-1,
        )

        pos_seam = evaluate_3d_uv_seam_continuity(gt_2c, pr_good, seam_pairs=seam_pairs)
        pos_dedup = audit_deduplicated_g5_seams(gt_2c, pr_good, seam_pairs=seam_pairs)
        self.ledger["calibration_cases"]["P2_3D_Rotated_UV_Seam_Resampled"] = pos_seam
        self.assertLessEqual(pos_seam["seam3d_lab_de_p95"], 1.20)
        self.assertLessEqual(pos_seam["seam3d_lean_cov_jump"], 0.080)
        self.assertTrue(pos_dedup["passed"], pos_dedup)

        pr_bad = _copy_maps(pr_good)
        pr_bad["albedo"][:, 128:, :] = np.clip(pr_bad["albedo"][:, 128:, :] + 0.045, 0.0, 1.0)
        pr_bad["nx"][:, 128:], pr_bad["ny"][:, 128:] = pr_good["ny"][:, 128:].copy(), pr_good["nx"][:, 128:].copy()
        neg_rep = evaluate_svbrdf_judge_v3(gt_2c, pr_bad, seam_pairs=seam_pairs)
        neg_dedup = audit_deduplicated_g5_seams(gt_2c, pr_bad, seam_pairs=seam_pairs)
        self.ledger["calibration_cases"]["N7_3D_UV_Seam_Tear_Cheat"] = neg_rep
        self.assertFalse(neg_rep["all_gates_passed"])
        v7 = " ".join(neg_rep["veto_reasons"])
        self.assertIn("G5_SEAM3D_LAB_DE_P95", v7)
        self.assertIn("G5_SEAM3D_LEAN_COV_JUMP", v7)
        self.assertFalse(neg_dedup["passed"])

    def test_04_pillar4_poison_pill_1_diluted_distinct_texel_g5_seam_tear(self) -> None:
        """Poison Pill 1: Real `vintage_radio_transceiver_1_reflection` 95.8% same-texel G5 dilution trap."""
        with np.load(paths.V4_FIXTURES_DIR / "vintage_radio_transceiver_1_reflection.npz", allow_pickle=False) as z:
            gt_maps = _raw9_u8_to_maps(z["raw"])
            act = z["active"].astype(bool)
            pairs = z["pairs"].astype(np.float32)

        # Clean baseline must pass
        clean_diag = audit_deduplicated_g5_seams(gt_maps, gt_maps, seam_pairs=pairs, uv_active=act)
        self.assertTrue(clean_diag["passed"])
        self.assertEqual(clean_diag["raw_num_pairs"], 1146)
        self.assertEqual(clean_diag["same_texel_dropped"], 1098)
        self.assertGreater(clean_diag["same_texel_dilution_frac"], 0.95)
        self.assertEqual(clean_diag["dedup_seam3d_lab_de_p95"], 0.0)

        # Poison Pill: Tear albedo ONLY around side B of distinct-texel `(iya, ixa) != (iyb, ixb)` pairs
        # (ensuring side A neighborhoods stay untouched so distinct pairs see a stark cross-seam step jump,
        # while the 1,098 same-center `(iya, ixa) == (iyb, ixb)` pairs still evaluate `pl_a - pl_b == 0.0`!)
        poison = _copy_maps(gt_maps)
        H, W = act.shape
        ia = np.rint(pairs[:, 0:2]).astype(int)
        ib = np.rint(pairs[:, 2:4]).astype(int)
        distinct_mask = ~np.all(ia == ib, axis=1)

        # Build mask of side-B patches that do not overlap side-A patches of those distinct pairs
        side_a_guard = np.zeros((H, W), dtype=bool)
        for ya, xa in ia[distinct_mask]:
            side_a_guard[max(0, ya - 9) : min(H, ya + 10), max(0, xa - 9) : min(W, xa + 10)] = True

        tamper_mask = np.zeros((H, W), dtype=bool)
        for yb, xb in ib[distinct_mask]:
            y0, y1 = max(0, yb - 8), min(H, yb + 9)
            x0, x1 = max(0, xb - 8), min(W, xb + 9)
            tamper_mask[y0:y1, x0:x1] |= ~side_a_guard[y0:y1, x0:x1]

        self.assertGreater(int(tamper_mask.sum()), 100)
        poison["albedo"] = np.where(
            tamper_mask[..., None],
            np.clip(poison["albedo"] + np.array([0.22, -0.14, 0.18], dtype=np.float32), 0.0, 1.0),
            poison["albedo"],
        )

        # Sealed Judge V3 is BLIND to this tear at P95 because 95.8% of pairs are same-center zeros!
        naive_g5 = evaluate_3d_uv_seam_continuity(gt_maps, poison, seam_pairs=pairs, uv_active=act)
        dedup_g5 = audit_deduplicated_g5_seams(gt_maps, poison, seam_pairs=pairs, uv_active=act)

        self.ledger["poison_pills"]["pill1_diluted_g5"] = {
            "naive_judge_v3_g5": naive_g5,
            "diagnostics_dedup_g5": dedup_g5,
        }

        self.assertLessEqual(
            naive_g5["seam3d_lab_de_p95"],
            1.20,
            f"Expected >95% same-center dilution blind spot in naive G5 P95, got {naive_g5}",
        )
        self.assertFalse(dedup_g5["passed"], "Poison Pill 1 escaped `audit_deduplicated_g5_seams`!")
        self.assertGreater(dedup_g5["dedup_seam3d_lab_de_p95"], 8.0)
        self.assertTrue(any("DIAG_DEDUP_G5_LAB_DE_P95" in v for v in dedup_g5["veto_reasons"]))

    def test_05_pillar4_poison_pill_2_o2_mirror_reflected_chirality_herringbone_tear(self) -> None:
        """Poison Pill 2: `det = -1` mirror seam 45-deg anisotropy & MikkTSpace normal-chirality inversion."""
        H, W = 256, 256
        _, xx = np.indices((H, W), dtype=np.float32)

        # Horizontal mirror across seam: Chart A (x < 128) <-> Chart B (x >= 128) with T_uv = diag(-1, +1) (det = -1)
        # In 3D, a +45 deg diagonal brushed groove on Chart A corresponds to a MIRRORED -45 deg groove on Chart B!
        def _make_mirrored_45deg_charts(seed: int, flip_chart_b_properly: bool) -> Dict[str, np.ndarray]:
            rng = np.random.default_rng(seed)
            # Rotate white noise by +45 deg via affine warp or anisotropic oriented kernel
            ang_a = math.radians(45.0)
            # Oriented 2D Gaussian kernel: major sigma=9.0 along `ang`, minor sigma=0.75 perpendicular
            rad = 18
            ky, kx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)

            def _oriented_field(noise: np.ndarray, theta: float) -> np.ndarray:
                u = kx * math.cos(theta) + ky * math.sin(theta)
                v = -kx * math.sin(theta) + ky * math.cos(theta)
                kern = np.exp(-0.5 * ((u / 9.0) ** 2 + (v / 0.70) ** 2))
                kern /= np.sum(kern)
                return cv2.filter2D(noise, cv2.CV_32F, kern.astype(np.float32), borderType=cv2.BORDER_REFLECT101)

            h_a = _oriented_field(rng.standard_normal((H, W)).astype(np.float32), ang_a)
            # Proper horizontal mirror reflection (x -> -x) flips +45 deg to (180 - 45) = 135 deg (-45 deg)!
            # Poison pill forgets `det = -1` reflection and uses +45 deg on Chart B -> 90-deg herringbone break!
            ang_b = math.radians(135.0) if flip_chart_b_properly else math.radians(45.0)
            h_b = _oriented_field(rng.standard_normal((H, W)).astype(np.float32), ang_b)

            h_full = np.where(xx < 128, h_a, h_b).astype(np.float32)

            # OpenGL +Y-up MikkTSpace normal map from heightfield `h(x, y_row)`:
            # `+X_nrm = +x_col`, `+Y_nrm = -y_row` => `nx = -dh/dx`, `ny = +dh/dy_row`!
            dh_dx_a = cv2.Sobel(h_a, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.30)
            dh_dy_a = cv2.Sobel(h_a, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.30)
            inv_a = np.float32(1.0) / np.sqrt(dh_dx_a ** 2 + dh_dy_a ** 2 + np.float32(1.0))

            dh_dx_b = cv2.Sobel(h_b, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.30)
            dh_dy_b = cv2.Sobel(h_b, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.30)
            inv_b = np.float32(1.0) / np.sqrt(dh_dx_b ** 2 + dh_dy_b ** 2 + np.float32(1.0))

            nx = np.where(xx < 128, -dh_dx_a * inv_a, -dh_dx_b * inv_b).astype(np.float32)
            ny = np.where(xx < 128, +dh_dy_a * inv_a, +dh_dy_b * inv_b).astype(np.float32)

            alb = np.clip(0.68 + 0.08 * h_full[..., None] * np.array([1.0, 1.02, 1.05], np.float32), 0.0, 1.0)
            rough = np.clip(0.32 - 0.08 * h_full, 0.05, 0.95).astype(np.float32)
            return {
                "albedo": alb.astype(np.float32),
                "nx": np.clip(nx, -0.95, 0.95),
                "ny": np.clip(ny, -0.95, 0.95),
                "rough": rough,
                "metal": np.ones((H, W), dtype=np.float32),
                "ao": np.ones((H, W), dtype=np.float32),
            }

        gt_mir = _make_mirrored_45deg_charts(seed=303, flip_chart_b_properly=True)
        pr_mir_clean = _make_mirrored_45deg_charts(seed=404, flip_chart_b_properly=True)
        pr_mir_poison = _make_mirrored_45deg_charts(seed=404, flip_chart_b_properly=False)

        ys = np.linspace(24, 232, 24, dtype=np.float32)
        # T_uv = [[-1, 0], [0, 1]] (horizontal reflection across shared vertical 3D seam, det = -1)
        mirror_samples = np.column_stack(
            [
                ys,
                np.full_like(ys, 106.0),
                ys,
                np.full_like(ys, 150.0),
                np.full_like(ys, -1.0),
                np.zeros_like(ys),
                np.zeros_like(ys),
                np.ones_like(ys),
            ]
        ).astype(np.float32)

        rep_clean = audit_o2_reflected_seams(gt_mir, pr_mir_clean, o2_seam_samples=mirror_samples, only_reflections=True)
        rep_poison = audit_o2_reflected_seams(gt_mir, pr_mir_poison, o2_seam_samples=mirror_samples, only_reflections=True)

        self.assertTrue(rep_clean["passed"], f"Clean O(2) reflected resampled chart failed: {rep_clean}")
        self.assertEqual(rep_clean["num_reflected_samples"], 24)

        self.assertFalse(rep_poison["passed"], f"Poison Pill 2 herringbone tear escaped: {rep_poison}")
        self.assertGreater(rep_poison["o2_lean_cov_jump"], 0.35)
        self.assertGreater(rep_poison["o2_struct_aniso_jump"], 0.35)
        vp = " ".join(rep_poison["veto_reasons"])
        self.assertIn("DIAG_O2_LEAN_COV_JUMP", vp)
        self.assertIn("DIAG_O2_STRUCT_ANISO_JUMP", vp)

        # Also verify on real industrial 4K reflected seam fixture `old_drill_press_0_reflection` (496 det=-1 rows)
        with np.load(paths.V4_FIXTURES_DIR / "old_drill_press_0_reflection.npz", allow_pickle=False) as z:
            dp_gt = _raw9_u8_to_maps(z["raw"])
            dp_act = z["active"].astype(bool)
            dp_mir = z["mirror"].astype(np.float32)

        dp_clean = audit_o2_reflected_seams(dp_gt, dp_gt, o2_seam_samples=dp_mir, uv_active=dp_act)
        self.assertTrue(dp_clean["passed"])
        self.assertEqual(dp_clean["num_reflected_samples"], 496)

        dp_poison = _copy_maps(dp_gt)
        # Inject wrong-chirality normal tilt on lower reflected islands (y >= 340)
        dp_poison["nx"][340:, :] = np.clip(dp_poison["nx"][340:, :] + np.float32(0.32), -0.95, 0.95)
        dp_poison_rep = audit_o2_reflected_seams(dp_gt, dp_poison, o2_seam_samples=dp_mir, uv_active=dp_act)
        self.assertFalse(dp_poison_rep["passed"], f"Real drill press O(2) poison escaped: {dp_poison_rep}")

        self.ledger["poison_pills"]["pill2_o2_herringbone"] = {
            "analytic_clean": rep_clean,
            "analytic_herringbone_poison": rep_poison,
            "real_drill_press_clean": dp_clean,
            "real_drill_press_poison": dp_poison_rep,
        }

    def test_06_pillar4_poison_pill_3_macro288_16px_halo_1lsb_and_bc_bit_tamper(self) -> None:
        """Poison Pill 3: `288x288 -> 12x 144x144` `16 px` Halo overlap `1 LSB` texel & `1-bit` BC7/BC5 tamper."""
        rng = np.random.default_rng(20261223)
        # Coherent global 288 x 544 x 9 field -> Macroblock A `[0:288, 0:288]`, Macroblock B `[0:288, 256:544]` (step_yx=(0, 256))
        global_tex = rng.integers(0, 256, size=(288, 544, 9), dtype=np.uint8).astype(np.float32) / np.float32(255.0)
        macro_a = global_tex[:, 0:288, :].copy()
        macro_b = global_tex[:, 256:544, :].copy()
        pages_a = extract_quadrant_pages_from_macro288(macro_a)
        pages_b = extract_quadrant_pages_from_macro288(macro_b)
        self.assertEqual(pages_a.shape, (4, 144, 144, 9))

        clean_tex_rep = audit_macro288_halo_consistency(
            pages_a=pages_a,
            pages_b=pages_b,
            step_yx=(0, 256),
            macro_a_288=macro_a,
            macro_b_288=macro_b,
        )
        self.assertTrue(clean_tex_rep["passed"])
        self.assertTrue(clean_tex_rep["exact_zero_diff"])
        self.assertEqual(clean_tex_rep["max_abs_diff"], 0.0)
        self.assertEqual(clean_tex_rep["mismatched_elements"], 0)
        self.assertEqual(clean_tex_rep["num_seams_checked"], 11)

        # Poison Pill 3A: Single-pixel `1 LSB` (`1/255`) tamper inside `q1`'s left `16 px` Halo (`[row=77, col=5, ch=2]`)
        tampered_pages_a = pages_a.copy()
        tampered_pages_a[1, 77, 5, 2] += np.float32(1.0 / 255.0)
        pill_3a = audit_macro288_halo_consistency(pages_a=tampered_pages_a, pages_b=pages_b, step_yx=(0, 256))
        self.assertFalse(pill_3a["passed"], "1-LSB intra-macroblock Halo tamper escaped!")
        self.assertFalse(pill_3a["exact_zero_diff"])
        self.assertEqual(pill_3a["mismatched_elements"], 1)
        self.assertEqual(pill_3a["first_violation"]["seam"], "macroA:intra_q0_right_vs_q1_left")
        self.assertEqual(pill_3a["first_violation"]["local_coord"], [77, 5, 2])

        # Coherent raw `248,832 B` BC7/BC5 hardware page payloads from global `72 x 136` `4x4` BC block grid
        # (288 px = 72 BC blocks, 544 px = 136 BC blocks, step 256 px = 64 BC blocks, offset 8 px = 2 BC blocks, 144 px = 36 BC blocks)
        global_bc = rng.integers(0, 256, size=(3, 72, 136, 16), dtype=np.uint8)

        def _pack_macro_bc_bytes(bx0: int) -> bytes:
            quads = np.stack(
                [
                    global_bc[:, 2:38, bx0 + 2 : bx0 + 38, :],
                    global_bc[:, 2:38, bx0 + 34 : bx0 + 70, :],
                    global_bc[:, 34:70, bx0 + 2 : bx0 + 38, :],
                    global_bc[:, 34:70, bx0 + 34 : bx0 + 70, :],
                ],
                axis=0,
            )  # (4, 3, 36, 36, 16)
            raw_b = np.ascontiguousarray(quads).tobytes()
            assert len(raw_b) == RAW_MACRO288_BC_BYTES
            return raw_b

        bc_bytes_a = _pack_macro_bc_bytes(0)
        bc_bytes_b = _pack_macro_bc_bytes(64)
        clean_bc_rep = audit_macro288_halo_consistency(pages_a=bc_bytes_a, pages_b=bc_bytes_b, step_yx=(0, 256))
        self.assertTrue(clean_bc_rep["passed"])
        self.assertEqual(clean_bc_rep["mode"], "bc_blocks")
        self.assertEqual(clean_bc_rep["max_abs_diff"], 0.0)

        # Poison Pill 3B: Flip 1 single bit (`^= 0x01`) in `bc_bytes_b` `q=2, plane=1, bc_gy=19, bc_gx=2, byte=11`
        # Note: `bc_gx=2` is inside `B.q2`'s left 4-block Halo (`0..4`), but NOT inside `B.q2`'s top 4-block Halo (`bc_gy=19 >= 4`),
        # so intra-macroB seams stay clean while inter-macroblock `A.q3_right <-> B.q2_left` catches the 1-bit flip!
        bc_arr_b_bad = np.frombuffer(bc_bytes_b, dtype=np.uint8).reshape(4, 3, 36, 36, 16).copy()
        bc_arr_b_bad[2, 1, 19, 2, 11] ^= np.uint8(0x01)
        pill_3b = audit_macro288_halo_consistency(
            pages_a=bc_bytes_a,
            pages_b=bc_arr_b_bad.tobytes(),
            step_yx=(0, 256),
        )
        self.assertFalse(pill_3b["passed"], "1-bit inter-macroblock BC block Halo tamper escaped!")
        self.assertEqual(pill_3b["mismatched_elements"], 1)
        self.assertEqual(pill_3b["max_abs_diff"], 1.0)
        self.assertEqual(pill_3b["first_violation"]["seam"], "inter_A_q3_right_vs_B_q2_left")
        self.assertEqual(pill_3b["first_violation"]["local_coord"], [1, 19, 2, 11])

        self.ledger["poison_pills"]["pill3_halo_tamper"] = {
            "clean_texel_halo": clean_tex_rep,
            "pill_3a_1lsb_texel_tamper": pill_3a,
            "clean_bc_bytes_halo": clean_bc_rep,
            "pill_3b_1bit_bc_tamper": pill_3b,
        }

    def test_07_pillar5_all_16_v4_fixtures_diagnostics_baseline_and_latency(self) -> None:
        """Sweep all 16 frozen `v4_fixtures` through `evaluate_supplementary_diagnostics` and check throughput."""
        npz_files = sorted(paths.V4_FIXTURES_DIR.glob("*.npz"))
        self.assertEqual(len(npz_files), 16)

        t0 = time.perf_counter()
        tot_raw_g5 = 0
        tot_same_g5 = 0
        tot_distinct_g5 = 0
        tot_mirror = 0

        for p in npz_files:
            with np.load(p, allow_pickle=False) as z:
                maps = _raw9_u8_to_maps(z["raw"])
                act = z["active"].astype(bool)
                pairs = z["pairs"]
                mirror = z["mirror"]

            rep = evaluate_supplementary_diagnostics(
                maps,
                maps,
                uv_active=act,
                seam_pairs=pairs,
                o2_seam_samples=mirror,
            )
            self.assertTrue(rep["all_diagnostics_passed"], f"GT identity diagnostics failed on {p.name}: {rep}")
            g5 = rep["dedup_g5"]
            o2 = rep["o2_reflected_seams"]
            tot_raw_g5 += g5["raw_num_pairs"]
            tot_same_g5 += g5["same_texel_dropped"]
            tot_distinct_g5 += g5["distinct_evaluated_pairs"]
            tot_mirror += o2["num_reflected_samples"]
            self.ledger["v4_fixtures_diagnostics_baseline"][p.stem] = {
                "raw_g5_pairs": g5["raw_num_pairs"],
                "same_texel_dropped": g5["same_texel_dropped"],
                "distinct_g5_pairs": g5["distinct_evaluated_pairs"],
                "reflected_o2_samples": o2["num_reflected_samples"],
            }

        elapsed = time.perf_counter() - t0
        self.assertEqual(tot_raw_g5, 4551)
        self.assertEqual(tot_same_g5, 2191)
        self.assertEqual(tot_mirror, 532)
        self.assertLess(elapsed, 8.0, f"16-fixture diagnostics sweep exceeded 8.0s latency budget: {elapsed:.3f}s")
        self.ledger["v4_fixtures_diagnostics_summary"] = {
            "fixtures_swept": 16,
            "total_raw_g5_pairs": tot_raw_g5,
            "total_same_texel_dropped": tot_same_g5,
            "overall_same_texel_dilution_frac": round(tot_same_g5 / tot_raw_g5, 5),
            "total_distinct_evaluated_g5_pairs": tot_distinct_g5,
            "total_reflected_o2_samples": tot_mirror,
            "sweep_elapsed_sec": round(elapsed, 3),
        }


if __name__ == "__main__":
    unittest.main(verbosity=2)
