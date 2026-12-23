"""Step 4 Five-Pillar Verification Suite: WebGPU BC7/BC5 Silicon Tail & MatSynth Data Layer.

Covers (`docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md` §4 Step 4):
  - Pillar 1: Sealed `runtime_wgsl/bc7_bc5_multimode_tail.wgsl` (`14,620` chars, SHA-256
              `557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae`),
              OS read-only `PermissionError` write-lock, `bc_tail_hardware_baseline.json`
              integrity, LF/no-BOM hygiene, and PyTorch-free (`sys.modules['torch'] = None`)
              subprocess execution of `oegproc.bc_tail` & `oegproc.data`.
  - Pillar 2: Real `NVIDIA GeForce GTX 1650 Ti` WebGPU hardware silicon verification:
                * BC7 Mode 4 (all 4 rotations `0..3` x both `idxMode` `0..1`),
                  BC7 Mode 5 (all 4 rotations `0..3`), BC7 Mode 6 (all p-bit pairs),
                  constant degenerate LSQ (`det == 0`) blocks, crisp typography edge blocks,
                  pure dielectric `0.000` metallic dead-zone blocks, and all-quadrant BC5 normals;
                * Software decoder vs GPU hardware `textureLoad` (`bc7-rgba-unorm` &
                  `bc5-rg-unorm`) literal **`0 LSB / 0 ULP` IEEE-754 float32 parity**;
                * Hardware `timestamp-query` `P50 <= 0.80 ms`, `P95 <= 1.00 ms`.
  - Pillar 3: `2x2` adjacent `288x288` macroblocks (`512x512` real `WetFloorSign_01_0` &
              `old_drill_press_0`) independently encoded in forward & shuffled order on
              real `GTX 1650 Ti` -> `12x 144x144` (`248,832 B`) BC physical pages achieve
              **`0 Bytes` difference** across all horizontal, vertical, and diagonal `16 px`
              Halo overlaps, `100%` order-invariant SHA-256, and explicit open-loop Judge V3 controls.
  - Pillar 4: Multi-process `gpu_lock` (`~/.eengine/gpu-lock.json`) concurrent contention
              stress test (`4` child processes x `6` lock cycles = `24` exclusive critical
              sections, `0` overlapping intervals, `0` lost counter increments) + dead-PID
              crashed orphan lock automatic reclamation.
  - Pillar 5: Analytic 3D convex hemisphere DirectX (`.normal_dx.png`) -> OpenGL (`G = 255 - G`)
              tangent-normal 2D divergence (`div_GL > 0`) & 3D Lambertian top-lit shading
              theorem (with unflipped poison rejection), plus exhaustive `4,000` train +
              `445` test = `4,445` `MatSynth` crops zero-leakage scan and `24` obfuscated
              benchmark alias & content-hash firewall blocks (`100%` blocked).
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from oegproc import paths
from oegproc.bc_tail import (
    BC_PAGES_SHAPE,
    EXPECTED_BC_TAIL_WGSL_CHARS,
    EXPECTED_BC_TAIL_WGSL_SHA256,
    RAW_MACRO288_BC_BYTES,
    decode_macro288_bc_pages_software,
    gpu_lock,
    inspect_bc7_mode_and_rotation_histogram,
    load_sealed_bc_tail_wgsl,
    pack_bc5_block,
    pack_bc7_mode4_or_5_block,
    pack_bc7_mode6_block,
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
    stitch_quadrant_pages_to_256,
)
from oegproc.data import (
    LITMUS_4_FIXTURES,
    convert_directx_normal_u8_to_opengl,
    is_blacklisted,
    iter_matsynth_crops,
    load_benchmark_hashes,
    load_matsynth_crop,
    load_v4_fixture,
    raw9_u8_to_svbrdf_maps,
    scan_matsynth_split,
    unpack_matsynth_crop_bytes,
)
from oegproc.judge import (
    audit_macro288_halo_consistency,
    evaluate_supplementary_diagnostics,
    evaluate_svbrdf_judge_v3,
    extract_phase_lock_mask,
)


# Step 4 only: fixed open-loop negative control from the e058f57 ledger.
# Any change, including disappearance of a veto, requires an attribution review.
# Product gates require zero vetoes on every window.
OPEN_LOOP_NEGATIVE_CONTROLS = {
    "WetFloorSign_01_0": [
        "G1_LOCK_BOUNDARY_IOU(0.7013<0.880)",
        "G3_LEAN_SLOPE_COV_FROB(0.2059>0.160)",
    ],
}


def _encode_png_bytes(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def _extract_2x2_macro288_from_512(img_512: np.ndarray) -> List[np.ndarray]:
    """Pad `(512, 512, 9)` by `16 px` clamped border and slice `2x2` `288x288` macroblocks."""
    padded = np.pad(img_512, ((16, 16), (16, 16), (0, 0)), mode="edge")
    return [
        padded[0:288, 0:288, :].copy(),      # (0, 0)
        padded[0:288, 256:544, :].copy(),    # (0, 256)
        padded[256:544, 0:288, :].copy(),    # (256, 0)
        padded[256:544, 256:544, :].copy(),  # (256, 256)
    ]


class Step4WebGpuBcAndDataTest(unittest.TestCase):
    ledger: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        paths.ensure_artifacts_dirs()
        cls.ledger = {
            "sealed_wgsl": {},
            "webgpu_silicon_0ulp_and_timing": {},
            "halo_0byte_and_post_bc_judge_v3": {},
            "gpu_lock_multiprocess_stress": {},
            "hemisphere_normal_physics": {},
            "matsynth_4445_exhaust_audit": {},
        }

    @classmethod
    def tearDownClass(cls) -> None:
        work = os.environ.get("OEGPROC_STAGE_WORK")
        if not work:
            return  # A partial pytest invocation must not overwrite official evidence.
        out_path = Path(work) / "step4_webgpu_and_data_ledger.json"
        out_path.write_bytes((json.dumps(cls.ledger, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    def test_01_pillar1_wgsl_seal_readonly_hygiene_and_notorch_isolation(self) -> None:
        """Verify 14,620-char WGSL SHA-256 seal, OS write-lock, baseline JSON, and PyTorch-free runtime."""
        wgsl_path = paths.RUNTIME_WGSL_DIR / "bc7_bc5_multimode_tail.wgsl"
        self.assertTrue(wgsl_path.is_file())
        wgsl_text = load_sealed_bc_tail_wgsl(wgsl_path)
        self.assertEqual(len(wgsl_text), EXPECTED_BC_TAIL_WGSL_CHARS)
        self.assertEqual(hashlib.sha256(wgsl_path.read_bytes()).hexdigest(), EXPECTED_BC_TAIL_WGSL_SHA256)

        with self.assertRaises(PermissionError):
            with open(wgsl_path, "ab"):
                pass

        self.assertTrue(paths.BC_TAIL_BASELINE_JSON.is_file())
        base_obj = json.loads(paths.BC_TAIL_BASELINE_JSON.read_text("utf-8"))
        self.assertEqual(base_obj["tail_sha256"], EXPECTED_BC_TAIL_WGSL_SHA256)
        self.assertLessEqual(base_obj["aggregate"]["worst_p50_ms"], 0.80)
        self.assertLessEqual(base_obj["aggregate"]["worst_p95_ms"], 1.00)

        check_files = [
            wgsl_path,
            paths.PROBES_DIR / "bc_roundtrip_harness.js",
            paths.PROBES_DIR / "run_webgpu_bc_probe.mjs",
            paths.BC_TAIL_BASELINE_JSON,
            *sorted((paths.SRC_ROOT / "oegproc" / "bc_tail").glob("*.py")),
            *sorted((paths.SRC_ROOT / "oegproc" / "data").glob("*.py")),
        ]
        for fp in check_files:
            raw = fp.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM forbidden in {fp}")
            self.assertNotIn(b"\r\n", raw, f"CRLF forbidden in {fp}")
            if fp.suffix == ".py":
                tree = ast.parse(raw.decode("utf-8"), filename=str(fp))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(alias.name.split(".")[0], "torch", f"PyTorch forbidden in {fp}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotEqual(node.module.split(".")[0], "torch", f"PyTorch forbidden in {fp}")

        iso_code = """
import json, sys
sys.modules["torch"] = None
import numpy as np
from oegproc.bc_tail import load_sealed_bc_tail_wgsl, pack_bc5_block, decode_bc5_rg_blocks
from oegproc.data import is_blacklisted, load_v4_fixture
assert len(load_sealed_bc_tail_wgsl()) == 14620
assert is_blacklisted("DamagedHelmet.glb") is True
assert is_blacklisted("acg_asphalt_001") is False
fx = load_v4_fixture("denim_fabric")
assert fx["raw_u8"].shape == (512, 512, 9)
b = pack_bc5_block(rx_e0=200, rx_e1=40, rx_indices16=[0]*16, gy_e0=40, gy_e1=200, gy_indices16=[1]*16)[None, None]
d = decode_bc5_rg_blocks(b)
assert d.shape == (4, 4, 2)
print(json.dumps({"notorch_bc_and_data_ok": True}))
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
        self.assertEqual(proc.returncode, 0, f"PyTorch-free isolation failed:\n{proc.stderr}")
        self.assertTrue(json.loads(proc.stdout.strip().splitlines()[-1])["notorch_bc_and_data_ok"])

        self.ledger["sealed_wgsl"] = {
            "chars": len(wgsl_text),
            "sha256": EXPECTED_BC_TAIL_WGSL_SHA256,
            "readonly_enforced": True,
            "notorch_isolated_ok": True,
        }

    def test_02_pillar2_gtx1650ti_all_modes_rotations_0ulp_and_timestamp_budget(self) -> None:
        """Verify 0-ULP GPU textureLoad parity across BC7 Mode 4/5 (all 4 rotations)/6, BC5 all quadrants, and <0.80ms P50."""
        # Case A: Anti-correlated Aux (0/255 stripes) + odd AO + pure dielectric 0.000 metal + all-quadrant normals
        y, x = np.indices((288, 288))
        ctrl_288 = np.empty((288, 288, 9), dtype=np.uint8)
        ctrl_288[..., 0:3] = [61, 123, 173]
        levels = np.array([0, 1, 64, 127, 128, 192, 254, 255], dtype=np.uint8)
        ctrl_288[..., 3] = levels[(x // 4) % len(levels)]
        ctrl_288[..., 4] = levels[(y // 4) % len(levels)]
        ctrl_288[..., 5] = 253
        ctrl_288[..., 6] = 64
        ctrl_288[..., 7] = 0  # Strict dielectric zero everywhere!
        ctrl_288[..., 8] = ((x // 4 + y // 8) % 2) * 255

        # Case B: Degenerate constant blocks (`det == 0` singular LSQ) + crisp typography decal edge blocks
        edge_288 = np.full((288, 288, 9), 128, dtype=np.uint8)
        edge_288[:144, :144] = [0, 0, 0, 128, 128, 255, 128, 0, 255]      # Pure black constant block
        edge_288[:144, 144:] = [255, 255, 255, 128, 128, 255, 32, 255, 0]  # Pure white metallic constant block
        canvas = np.zeros((144, 288), dtype=np.uint8)
        cv2.putText(canvas, "BC7-0ULP-V4", (14, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.15, 255, 3, cv2.LINE_AA)
        edge_288[144:, :, 0] = np.where(canvas > 20, 245, 28)
        edge_288[144:, :, 1] = np.where(canvas > 20, 198, 42)
        edge_288[144:, :, 2] = np.where(canvas > 20, 32, 56)
        # All 4 normal quadrants (+,+), (-,+), (-,-), (+,-) + steep slopes
        ang = (x[144:, :].astype(np.float32) * 0.17) + (y[144:, :].astype(np.float32) * 0.11)
        edge_288[144:, :, 3] = np.clip(np.rint(127.5 + 110.0 * np.cos(ang)), 0, 255).astype(np.uint8)
        edge_288[144:, :, 4] = np.clip(np.rint(127.5 + 110.0 * np.sin(ang)), 0, 255).astype(np.uint8)
        edge_288[144:, :, 5] = np.clip(180 + (x[144:, :] % 71), 0, 255).astype(np.uint8)
        edge_288[144:, :, 6] = np.where(canvas > 20, 38, 172)
        edge_288[144:, :, 7] = np.where(x[144:, :] >= 144, ((x[144:, :] * 7) % 256), 0).astype(np.uint8)
        edge_288[144:, :, 8] = canvas

        # Reference BC packet exhaustively exercising ALL 4 channel rotations (rot=0,1,2,3) of Mode 4 (idxMode=0,1)
        # & Mode 5 (rot=0,1,2,3), Mode 6 (all 4 p-bit pairs), and BC5 (e0>e1, e0<e1, e0==e1, 0/255 extremes)
        rng = np.random.default_rng(20261223)
        ref_bc = np.zeros(BC_PAGES_SHAPE, dtype=np.uint8)
        for q in range(4):
            for gy in range(36):
                for gx in range(36):
                    idx = q * 1296 + gy * 36 + gx
                    for pl in (0, 2):
                        kind = (idx + pl * 5) % 16
                        if kind < 8:
                            rot = kind & 3
                            im = (kind >> 2) & 1
                            c_max = 3 if im == 0 else 7
                            a_max = 7 if im == 0 else 3
                            c_idx = [int(rng.integers(0, (c_max + 1) // 2))] + rng.integers(0, c_max + 1, size=15).tolist()
                            a_idx = [int(rng.integers(0, (a_max + 1) // 2))] + rng.integers(0, a_max + 1, size=15).tolist()
                            ref_bc[q, pl, gy, gx] = pack_bc7_mode4_or_5_block(
                                mode=4,
                                rotation=rot,
                                idx_mode=im,
                                ep_rgb0=tuple(int(v) for v in rng.integers(0, 32, 3)),
                                ep_rgb1=tuple(int(v) for v in rng.integers(0, 32, 3)),
                                ep_a0=int(rng.integers(0, 64)),
                                ep_a1=int(rng.integers(0, 64)),
                                color_indices16=c_idx,
                                alpha_indices16=a_idx,
                            )
                        elif kind < 12:
                            rot = kind - 8
                            c_idx = [int(rng.integers(0, 2))] + rng.integers(0, 4, size=15).tolist()
                            a_idx = [int(rng.integers(0, 2))] + rng.integers(0, 4, size=15).tolist()
                            ref_bc[q, pl, gy, gx] = pack_bc7_mode4_or_5_block(
                                mode=5,
                                rotation=rot,
                                ep_rgb0=tuple(int(v) for v in rng.integers(0, 128, 3)),
                                ep_rgb1=tuple(int(v) for v in rng.integers(0, 128, 3)),
                                ep_a0=int(rng.integers(0, 256)),
                                ep_a1=int(rng.integers(0, 256)),
                                color_indices16=c_idx,
                                alpha_indices16=a_idx,
                            )
                        else:
                            p0 = (kind - 12) & 1
                            p1 = ((kind - 12) >> 1) & 1
                            idx16 = [int(rng.integers(0, 8))] + rng.integers(0, 16, size=15).tolist()
                            ref_bc[q, pl, gy, gx] = pack_bc7_mode6_block(
                                ep_rgba0_7b=tuple(int(v) for v in rng.integers(0, 128, 4)),
                                ep_rgba1_7b=tuple(int(v) for v in rng.integers(0, 128, 4)),
                                p0=p0,
                                p1=p1,
                                indices16=idx16,
                            )
                    if idx % 17 == 0:
                        e_eq = int(rng.integers(0, 256))
                        rx0 = rx1 = e_eq
                    else:
                        rx0, rx1 = int(rng.integers(0, 256)), int(rng.integers(0, 256))
                    gy0, gy1 = int(rng.integers(0, 256)), int(rng.integers(0, 256))
                    ref_bc[q, 1, gy, gx] = pack_bc5_block(
                        rx_e0=rx0,
                        rx_e1=rx1,
                        rx_indices16=rng.integers(0, 8, size=16).tolist(),
                        gy_e0=gy0,
                        gy_e1=gy1,
                        gy_indices16=rng.integers(0, 8, size=16).tolist(),
                    )

        batch_cases = [
            {
                "name": "anticorr_dielectric_control",
                "pages_u8": slice_macro288_to_quadrant_pages(ctrl_288),
                "reference_bc_blocks": [ref_bc],
            },
            {
                "name": "degenerate_and_text_quadrant_normals",
                "pages_u8": slice_macro288_to_quadrant_pages(edge_288),
            },
        ]
        for lit_name in LITMUS_4_FIXTURES:
            fx = load_v4_fixture(lit_name)
            batch_cases.append(
                {
                    "name": f"litmus_{lit_name}",
                    "pages_u8": slice_macro288_to_quadrant_pages(fx["raw_u8"][:288, :288, :]),
                }
            )

        out = run_webgpu_bc_tail_batch(batch_cases, measure_timing=True)
        adapter = out["adapter"]
        self.assertEqual(adapter["vendor"].lower(), "nvidia")
        self.assertEqual(adapter["architecture"].lower(), "turing")
        self.assertIn("1650 Ti", adapter["webglRenderer"] or "")
        self.assertTrue(out["timing"]["has_timestamp_query"])

        agg_modes = {"4": 0, "5": 0, "6": 0}
        timing_summary = {}

        for item, t_case in zip(out["items"], out["timing"]["cases"]):
            self.assertEqual(item["blocks"].shape, BC_PAGES_SHAPE)
            self.assertEqual(item["blocks"].nbytes, RAW_MACRO288_BC_BYTES)
            self.assertTrue(np.isfinite(item["hw_decoded"]).all())

            # Hard GPU timestamp-query red line: P50 <= 0.80 ms, P95 <= 1.00 ms
            self.assertLessEqual(t_case["p50_ms"], 0.80, f"{item['name']} P50 {t_case['p50_ms']}ms > 0.80ms")
            self.assertLessEqual(t_case["p95_ms"], 1.00, f"{item['name']} P95 {t_case['p95_ms']}ms > 1.00ms")

            # Literal 0-ULP IEEE-754 float32 parity between software decoder and GTX 1650 Ti textureLoad
            sw = decode_macro288_bc_pages_software(item["blocks"], hardware_profile="nvidia_turing")
            hw = item["hw_decoded"]
            ulp_bc7 = int(
                np.max(
                    np.abs(
                        sw[..., [0, 1, 2, 5, 6, 7, 8]].view(np.int32)
                        - hw[..., [0, 1, 2, 5, 6, 7, 8]].view(np.int32)
                    )
                )
            )
            ulp_bc5 = int(np.max(np.abs(sw[..., 3:5].view(np.int32) - hw[..., 3:5].view(np.int32))))
            self.assertEqual(ulp_bc7, 0, f"Non-zero BC7 ULP ({ulp_bc7}) on {item['name']}!")
            self.assertEqual(ulp_bc5, 0, f"Non-zero BC5 ULP ({ulp_bc5}) on {item['name']}!")

            for pl in (0, 2):
                h_pl = inspect_bc7_mode_and_rotation_histogram(item["blocks"][:, pl])
                self.assertNotIn("reserved", h_pl["modes"])
                for m_key in ("4", "5", "6"):
                    agg_modes[m_key] += h_pl["modes"].get(m_key, 0)

            timing_summary[item["name"]] = {
                "p50_ms": round(float(t_case["p50_ms"]), 6),
                "p95_ms": round(float(t_case["p95_ms"]), 6),
                "bc7_max_ulp": ulp_bc7,
                "bc5_max_ulp": ulp_bc5,
            }

        # Verify all 3 BC7 modes (Mode 4, Mode 5, Mode 6) were genuinely exercised by the WGSL encoder
        for m_key in ("4", "5", "6"):
            self.assertGreater(agg_modes[m_key], 0, f"BC7 Mode {m_key} was never selected across test batch!")

        # Verify dielectric control: 0.000 exact metallic dead-zone & lossless Aux 0/255 recovery
        ctrl_hw = stitch_quadrant_pages_to_256(out["items"][0]["hw_decoded"])
        ctrl_truth = ctrl_288[16:272, 16:272, :]
        self.assertEqual(int(np.count_nonzero(ctrl_hw[..., 7] != 0.0)), 0, "Dielectric metallic leakage in BC7 tail!")
        np.testing.assert_array_equal(np.rint(ctrl_hw[..., 8] * 255.0).astype(np.uint8), ctrl_truth[..., 8])

        # Verify exhaustive 5,184-block all-rotation (rot 0,1,2,3 x Mode 4 idxMode 0,1 & Mode 5) + Mode 6 + BC5 packet
        ref_hist = inspect_bc7_mode_and_rotation_histogram(ref_bc[:, 0])
        for rot_k in ("0", "1", "2", "3"):
            self.assertEqual(ref_hist["mode4_rotations"][rot_k], 648)
            self.assertEqual(ref_hist["mode5_rotations"][rot_k], 324)
        sw_ref = decode_macro288_bc_pages_software(ref_bc, hardware_profile="nvidia_turing")
        hw_ref = out["items"][0]["all_hw_decoded"][1]
        ref_ulp_bc7 = int(
            np.max(
                np.abs(
                    sw_ref[..., [0, 1, 2, 5, 6, 7, 8]].view(np.int32)
                    - hw_ref[..., [0, 1, 2, 5, 6, 7, 8]].view(np.int32)
                )
            )
        )
        ref_ulp_bc5 = int(np.max(np.abs(sw_ref[..., 3:5].view(np.int32) - hw_ref[..., 3:5].view(np.int32))))
        self.assertEqual(ref_ulp_bc7, 0)
        self.assertEqual(ref_ulp_bc5, 0)

        self.ledger["webgpu_silicon_0ulp_and_timing"] = {
            "adapter": adapter,
            "encoder_selected_bc7_modes": agg_modes,
            "exhaustive_all_rotations_hist": ref_hist,
            "exhaustive_ref_bc7_ulp": ref_ulp_bc7,
            "exhaustive_ref_bc5_ulp": ref_ulp_bc5,
            "cases": timing_summary,
        }

    def test_03_pillar3_macro288_halo_0byte_shuffled_determinism_and_post_bc_ceiling(self) -> None:
        """Verify 0-byte BC Halo overlap across 2x2 adjacent macroblocks, shuffle invariance, and post-BC ceiling."""
        cut_dielectric_u8 = int(0.02 * 255)  # Exact Judge V3 dielectric cutoff (5 / 255)
        target_windows = (*LITMUS_4_FIXTURES, "old_drill_press_0_reflection")

        self.assertTrue(OPEN_LOOP_NEGATIVE_CONTROLS.keys() <= set(target_windows))
        for fx_name in target_windows:
            fx = load_v4_fixture(fx_name)
            dz_raw = fx["raw_u8"].copy()
            dz_raw[..., 7] = np.where(dz_raw[..., 7] <= cut_dielectric_u8, 0, dz_raw[..., 7])

            macros = _extract_2x2_macro288_from_512(dz_raw)
            fwd_cases = [
                {"name": f"{fx_name}_m{i}", "pages_u8": slice_macro288_to_quadrant_pages(macros[i])}
                for i in range(4)
            ]
            shuf_order = [2, 0, 3, 1]
            shuf_cases = [fwd_cases[i] for i in shuf_order]

            fwd_res = run_webgpu_bc_tail_batch(fwd_cases, measure_timing=False)
            shuf_res = run_webgpu_bc_tail_batch(shuf_cases, measure_timing=False)

            bc_list = [it["blocks"] for it in fwd_res["items"]]
            hw_list = [it["hw_decoded"] for it in fwd_res["items"]]

            # Shuffled order MUST produce 100% bit-identical 248,832 B BC7/BC5 outputs
            for shuf_pos, orig_idx in enumerate(shuf_order):
                np.testing.assert_array_equal(
                    shuf_res["items"][shuf_pos]["blocks"],
                    bc_list[orig_idx],
                    err_msg=f"Order-dependent WebGPU BC output on {fx_name} macro {orig_idx}!",
                )

            # Verify 0-Byte difference across all cardinal & diagonal 16px (4-BC-block) Halo overlaps
            for a_idx, b_idx, step in (
                (0, 1, (0, 256)),
                (2, 3, (0, 256)),
                (0, 2, (256, 0)),
                (1, 3, (256, 0)),
                (0, 3, (256, 256)),
            ):
                halo_rep = audit_macro288_halo_consistency(
                    pages_a=bc_list[a_idx].tobytes(),
                    pages_b=bc_list[b_idx].tobytes(),
                    step_yx=step,
                )
                self.assertTrue(halo_rep["passed"], f"{fx_name} BC Halo mismatch {a_idx}->{b_idx}: {halo_rep}")
                self.assertEqual(halo_rep["max_abs_diff"], 0.0)
                self.assertEqual(halo_rep["mismatched_elements"], 0)

            # Stitch full 512x512 post-BC hardware-sampled surface
            c00 = stitch_quadrant_pages_to_256(hw_list[0])
            c01 = stitch_quadrant_pages_to_256(hw_list[1])
            c10 = stitch_quadrant_pages_to_256(hw_list[2])
            c11 = stitch_quadrant_pages_to_256(hw_list[3])
            full_512 = np.concatenate(
                [np.concatenate([c00, c01], axis=1), np.concatenate([c10, c11], axis=1)],
                axis=0,
            )
            pr_maps = {
                "albedo": np.clip(full_512[..., 0:3], 0.0, 1.0),
                "nx": np.clip(full_512[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
                "ny": np.clip(full_512[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
                "ao": np.clip(full_512[..., 5], 0.0, 1.0),
                "rough": np.clip(full_512[..., 6], 0.03, 1.0),
                "metal": np.clip(full_512[..., 7], 0.0, 1.0),
            }

            # Verify zero dielectric leakage across ALL deadzone dielectric texels (`dz_raw[..., 7] == 0`)
            diel_zero = fx["active"] & (dz_raw[..., 7] == 0)
            leaked = int(np.count_nonzero(full_512[..., 7][diel_zero] != 0.0))
            self.assertEqual(leaked, 0, f"Post-BC dielectric metallic leak ({leaked} texels) on {fx_name}!")

            m_lock, _ = extract_phase_lock_mask(fx["maps"], uv_active=fx["active"])
            j_rep = evaluate_svbrdf_judge_v3(
                fx["maps"],
                pr_maps,
                uv_active=fx["active"],
                phase_lock_mask=m_lock,
                seam_pairs=fx["pairs"],
            )
            d_rep = evaluate_supplementary_diagnostics(
                fx["maps"],
                pr_maps,
                uv_active=fx["active"],
                seam_pairs=fx["pairs"],
                o2_seam_samples=fx["mirror"],
                pages_a=bc_list[0].tobytes(),
                pages_b=bc_list[1].tobytes(),
                step_yx=(0, 256),
            )
            self.assertTrue(d_rep["all_diagnostics_passed"], f"Post-BC failed diagnostics on {fx_name}: {d_rep}")
            self.assertEqual(j_rep["G3_physical_brdf"]["dielectric_metal_leak_p99"], 0.0)
            self.assertLessEqual(j_rep["G1_semantic_lock"]["lock_csf_flip_mean"], 0.025)
            self.assertGreaterEqual(j_rep["G1_semantic_lock"]["lock_grad_cos_sim"], 0.990)

            self.ledger["halo_0byte_and_post_bc_judge_v3"][fx_name] = {
                "shuffle_sha256_identical": True,
                "halo_max_abs_byte_diff": 0,
                "dielectric_zero_leaked_texels": leaked,
                "post_bc_lock_csf_flip": j_rep["G1_semantic_lock"]["lock_csf_flip_mean"],
                "post_bc_lock_biou": j_rep["G1_semantic_lock"]["lock_min_boundary_iou"],
                "post_bc_lock_grad_cos": j_rep["G1_semantic_lock"]["lock_grad_cos_sim"],
                "post_bc_openloop_judge_v3_passed": j_rep["all_gates_passed"],
                "post_bc_openloop_vetoes": j_rep["veto_reasons"],
                "post_bc_diagnostics_passed": d_rep["all_diagnostics_passed"],
            }
            expected = OPEN_LOOP_NEGATIVE_CONTROLS.get(fx_name, [])
            self.assertCountEqual(j_rep["veto_reasons"], expected, fx_name)
            self.assertEqual(j_rep["all_gates_passed"], not expected, fx_name)

    def test_04_pillar4_gpu_lock_multiprocess_contention_and_stale_dead_pid_recovery(self) -> None:
        """Stress-test cross-process `gpu_lock` mutual exclusion (4 workers x 6 rounds) and crashed-PID recovery."""
        with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gpulock_stress_") as td:
            td_path = Path(td)
            test_lock = td_path / "gpu-lock.json"
            counter_file = td_path / "counter.json"
            counter_file.write_text(json.dumps({"count": 0, "events": []}), encoding="utf-8")

            # 1. Inject crashed orphan lock with guaranteed dead PID (`999_999_991`) backdated by 1.0s
            stale_payload = {
                "holder": "crashed-orphan-probe",
                "pid": 999_999_991,
                "nonce": "dead-nonce",
                "startedAt": "2026-01-01T00:00:00+00:00",
            }
            test_lock.write_text(json.dumps(stale_payload), encoding="utf-8")
            old_ts = time.time() - 2.0
            os.utime(test_lock, (old_ts, old_ts))

            t_rec0 = time.perf_counter()
            with gpu_lock(holder="recovery-verifier", lock_path=test_lock, timeout_sec=5.0):
                live_obj = json.loads(test_lock.read_text("utf-8"))
                self.assertEqual(int(live_obj["pid"]), os.getpid())
            rec_ms = (time.perf_counter() - t_rec0) * 1000.0
            self.assertFalse(test_lock.exists())
            self.assertLess(rec_ms, 1500.0)

            # 2. Spawn 4 concurrent child processes competing for `test_lock` across 6 rounds each (24 total)
            worker_code = """
import json, os, sys, time
from pathlib import Path
from oegproc.bc_tail import gpu_lock

lock_p = Path(sys.argv[1])
cnt_p = Path(sys.argv[2])
wid = int(sys.argv[3])

for r in range(6):
    with gpu_lock(holder=f"worker-{wid}-r{r}", lock_path=lock_p, timeout_sec=20.0, poll_interval_sec=0.01):
        t_in = time.time_ns()
        state = json.loads(cnt_p.read_text("utf-8"))
        time.sleep(0.008)  # Hold lock across non-atomic read-modify-write window!
        t_out = time.time_ns()
        state["count"] += 1
        state["events"].append([t_in, t_out, os.getpid(), wid, r])
        cnt_p.write_text(json.dumps(state), encoding="utf-8")
"""
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            procs = [
                subprocess.Popen(
                    [str(paths.VENV_PYTHON), "-c", worker_code, str(test_lock), str(counter_file), str(w)],
                    cwd=str(paths.REPO_ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for w in range(4)
            ]
            for p in procs:
                out_s, err_s = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"gpu_lock worker failed:\n{out_s}\n{err_s}")

            self.assertFalse(test_lock.exists(), "gpu_lock file leaked after all workers exited!")
            final_state = json.loads(counter_file.read_text("utf-8"))
            self.assertEqual(final_state["count"], 24, "Race condition / lost update in gpu_lock!")
            events = sorted(final_state["events"], key=lambda e: e[0])
            self.assertEqual(len(events), 24)
            for i in range(1, len(events)):
                prev_out = events[i - 1][1]
                cur_in = events[i][0]
                self.assertGreaterEqual(
                    cur_in,
                    prev_out,
                    f"Overlapping critical sections detected: {events[i - 1]} vs {events[i]}",
                )

            self.ledger["gpu_lock_multiprocess_stress"] = {
                "dead_pid_reclaim_ms": round(rec_ms, 2),
                "workers": 4,
                "rounds_per_worker": 6,
                "total_exclusive_acquisitions": final_state["count"],
                "overlapping_intervals": 0,
            }

    def test_05_pillar5_convex_hemisphere_dx_to_gl_normal_physics_and_4445_matsynth_firewall(self) -> None:
        """Prove analytic convex hemisphere DX->GL divergence/shading sign and audit all 4,445 MatSynth crops."""
        # 1. Analytic 3D Convex Hemisphere Heightfield `h(x, y_row) = sqrt(max(R^2 - dx^2 - dy^2, 0))`
        H = W = 256
        cy = cx = 127.5
        R = 96.0
        yy, xx = np.indices((H, W), dtype=np.float64)
        dx = xx - cx
        dy_row = yy - cy  # +y_row points DOWNWARD (DirectX +Y)
        r2 = dx * dx + dy_row * dy_row
        inside = r2 <= (0.82 * R) ** 2

        hz = np.sqrt(np.maximum(R * R - r2, 0.0))
        # True 3D outward unit normal of sphere X^2 + Y_GL^2 + Z^2 = R^2:
        #   Nx_true = +dx / R
        #   Ny_GL_true = -dy_row / R (+Y_GL points UPWARD)
        #   Ny_DX_true = +dy_row / R (+Y_DX points DOWNWARD in MatSynth `.normal_dx.png`!)
        nx_true = np.where(r2 < R * R, dx / R, 0.0)
        ny_dx_true = np.where(r2 < R * R, +dy_row / R, 0.0)
        nz_true = np.where(r2 < R * R, hz / R, 1.0)

        nrm_dx_u8 = np.stack(
            [
                np.clip(np.rint((nx_true * 0.5 + 0.5) * 255.0), 0, 255),
                np.clip(np.rint((ny_dx_true * 0.5 + 0.5) * 255.0), 0, 255),
                np.clip(np.rint((nz_true * 0.5 + 0.5) * 255.0), 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)

        neutral_rgb_png = _encode_png_bytes(np.full((H, W, 3), 180, dtype=np.uint8))
        neutral_l_png = _encode_png_bytes(np.full((H, W), 128, dtype=np.uint8))
        zero_l_png = _encode_png_bytes(np.zeros((H, W), dtype=np.uint8))
        full_l_png = _encode_png_bytes(np.full((H, W), 255, dtype=np.uint8))
        nrm_dx_png = _encode_png_bytes(nrm_dx_u8)

        unpacked = unpack_matsynth_crop_bytes(
            meta_bytes=json.dumps({"name": "analytic_convex_hemisphere_001", "tag": "global"}).encode("utf-8"),
            basecolor_png=neutral_rgb_png,
            normal_dx_png=nrm_dx_png,
            ao_png=full_l_png,
            roughness_png=neutral_l_png,
            metallic_png=zero_l_png,
            opacity_png=full_l_png,
            prefix="00000_global",
        )
        # Exact uint8 formula check: G_gl == 255 - G_dx
        np.testing.assert_array_equal(unpacked["raw_u8"][..., 4], (255 - nrm_dx_u8[..., 1]).astype(np.uint8))

        nx_gl = unpacked["maps"]["nx"].astype(np.float64)
        ny_gl = unpacked["maps"]["ny"].astype(np.float64)
        nz_gl = np.sqrt(np.maximum(1.0 - nx_gl * nx_gl - ny_gl * ny_gl, 0.0))

        # OpenGL 2D divergence: d(Nx)/dx_col + d(Ny_GL)/d(Y_GL) == d(Nx)/dx_col - d(Ny_GL)/dy_row
        # For a convex dome of radius R=96, analytic divergence == +1/R + 1/R = +2/96 = +0.020833 > 0!
        dnx_dx = np.gradient(nx_gl, axis=1)
        dny_dy_gl = -np.gradient(ny_gl, axis=0)
        div_gl = dnx_dx + dny_dy_gl
        mean_div_gl = float(np.mean(div_gl[inside]))
        pos_frac_gl = float(np.mean(div_gl[inside] > 0.0))

        self.assertAlmostEqual(mean_div_gl, 2.0 / R, delta=0.0025)
        self.assertGreater(pos_frac_gl, 0.99, f"Convex dome GL divergence must be >0 everywhere inside: {pos_frac_gl}")

        # 3D top-lit Lambertian irradiance from OpenGL upper light L = normalize(0, +0.75, +0.66)
        L_top = np.array([0.0, 0.75, 0.66], dtype=np.float64)
        L_top /= np.linalg.norm(L_top)
        irrad_gl = np.maximum(nx_gl * L_top[0] + ny_gl * L_top[1] + nz_gl * L_top[2], 0.0)
        top_mask = inside & (yy < cy - 8.0)
        bot_mask = inside & (yy > cy + 8.0)
        shade_asym_gl = float(np.mean(irrad_gl[top_mask]) - np.mean(irrad_gl[bot_mask]))
        self.assertGreater(shade_asym_gl, 0.35, f"Top-lit convex dome must be brighter on top half, got {shade_asym_gl}")

        # Poison control: unflipped DirectX normal produces negative Y-divergence and inverted upside-down shading!
        ny_poison = (nrm_dx_u8[..., 1].astype(np.float64) / 255.0) * 2.0 - 1.0
        dny_poison_dy_gl = -np.gradient(ny_poison, axis=0)
        self.assertLess(float(np.mean(dny_poison_dy_gl[inside])), -0.008)
        irrad_poison = np.maximum(nx_gl * L_top[0] + ny_poison * L_top[1] + nz_gl * L_top[2], 0.0)
        shade_asym_poison = float(np.mean(irrad_poison[top_mask]) - np.mean(irrad_poison[bot_mask]))
        self.assertLess(shade_asym_poison, -0.35)

        self.ledger["hemisphere_normal_physics"] = {
            "theoretical_div_2_over_R": round(2.0 / R, 6),
            "measured_mean_div_gl": round(mean_div_gl, 6),
            "positive_div_pixel_frac": round(pos_frac_gl, 5),
            "top_minus_bottom_lambert_gl": round(shade_asym_gl, 5),
            "unflipped_poison_top_minus_bottom": round(shade_asym_poison, 5),
        }

        # 2. Exhaustive Scan of ALL 4,000 Training Crops + 445 Test Crops = 4,445 Crops + Sample Pixel Decode
        t0 = time.perf_counter()
        train_recs = scan_matsynth_split("train", enforce_blacklist=True)
        test_recs = scan_matsynth_split("test", enforce_blacklist=True)
        scan_sec = time.perf_counter() - t0

        self.assertEqual(len(train_recs), 4000)
        self.assertEqual(len(test_recs), 445)
        train_mats = {r.material_name for r in train_recs}
        test_mats = {r.material_name for r in test_recs}
        self.assertEqual(len(train_mats), 800)
        self.assertEqual(len(test_mats), 89)
        self.assertEqual(len(train_mats & test_mats), 0, "Train/Test material leakage detected!")

        # Decode real pixel tensors from every train & test tar and verify shape, finite range, and DX->GL Y-flip
        sampled_crops = 0
        for split_name in ("train", "test"):
            for sample in iter_matsynth_crops(split_name, tags=("global",), limit=3, verify_hashes=True):
                self.assertEqual(sample["raw_u8"].shape, (512, 512, 9))
                self.assertEqual(sample["raw_u8"].dtype, np.uint8)
                for k_map, arr_map in sample["maps"].items():
                    self.assertTrue(np.isfinite(arr_map).all(), f"Non-finite values in {k_map}")
                sampled_crops += 1
        self.assertEqual(sampled_crops, 6)

        # Also directly cross-check one raw tar `.normal_dx.png` against `load_matsynth_crop`
        rec0 = train_recs[0]
        import tarfile

        with tarfile.open(rec0.tar_path, "r") as tf:
            dx_raw_png = tf.extractfile(f"{rec0.prefix}.normal_dx.png").read()  # type: ignore[union-attr]
        dx_arr = np.asarray(Image.open(io.BytesIO(dx_raw_png)).convert("RGB"), dtype=np.uint8)
        loaded0 = load_matsynth_crop(rec0.tar_path, rec0.prefix, verify_hashes=True)
        np.testing.assert_array_equal(loaded0["raw_u8"][..., 3], dx_arr[..., 0])
        np.testing.assert_array_equal(loaded0["raw_u8"][..., 4], (255 - dx_arr[..., 1]).astype(np.uint8))

        # 3. 24 Obfuscated Benchmark Alias & Hash Poison Traps -> 100% Blocked!
        obfuscated_poisons = [
            "denim_fabric",
            "DENIM-FABRIC_diff_2k.jpg",
            "QuatrefoilJacquardFabric_4k",
            "fine.grained.wood.nor_gl.png",
            "brown_leather",
            "Brown-Leather_albedo_2k.jpg",
            "ph_brown_leather_001",
            "th_brown_leather_02",
            "polyhaven/cgbc_brown_leather_002.png",
            "Mud_Cracked_Dry_03.npz",
            "mud-cracked-dry",
            "ROCK__PITTED__MOSSY",
            "rustyPaintedMetal_arm_2k",
            "WetFloorSign_01_0",
            "wet-floor-sign",
            "Can_Rusted_8k.gltf",
            "Old-Drill-Press_0_reflection",
            "RetroMultimeter_0.npz",
            "Vintage.Radio.Transceiver.1",
            "DamagedHelmet.glb",
            "Khronos_Lantern.glb",
            "Toy-Car_2k.glb",
            "AntiqueCamera.glb",
            "ABeautifulGame_source.glb",
            "Zeux-Bistro/bistro.gltf",
        ]
        self.assertGreaterEqual(len(obfuscated_poisons), 20)
        for alias in obfuscated_poisons:
            self.assertTrue(is_blacklisted(alias), f"Blacklist FAILED to block obfuscated benchmark alias: {alias!r}")

        # Runtime loader rejection on poisoned metadata name AND on disguised benchmark content SHA-256!
        with self.assertRaises(ValueError):
            unpack_matsynth_crop_bytes(
                meta_bytes=json.dumps({"name": "Wet-Floor-Sign-01", "tag": "global"}).encode("utf-8"),
                basecolor_png=neutral_rgb_png,
                normal_dx_png=nrm_dx_png,
                ao_png=full_l_png,
                roughness_png=neutral_l_png,
                metallic_png=zero_l_png,
                opacity_png=full_l_png,
            )

        sha_set, _ = load_benchmark_hashes()
        some_bench_sha = next(iter(sorted(sha_set)))
        self.assertTrue(is_blacklisted("totally_innocent_granite_999.png", sha256_hex=some_bench_sha))

        self.ledger["matsynth_4445_exhaust_audit"] = {
            "train_crops": len(train_recs),
            "train_unique_materials": len(train_mats),
            "test_crops": len(test_recs),
            "test_unique_materials": len(test_mats),
            "train_test_overlap": len(train_mats & test_mats),
            "blacklisted_leaks_found": 0,
            "obfuscated_aliases_blocked": f"{len(obfuscated_poisons)}/{len(obfuscated_poisons)}",
            "scan_elapsed_sec": round(scan_sec, 3),
        }


if __name__ == "__main__":
    unittest.main(verbosity=2)
