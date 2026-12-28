"""Execute preregistered K3-GP (commit 79ddb34): GEOM554 Valid UV Gutter Padding across all 16 sealed V4.1 windows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oegproc.bc_tail.webgpu_bc import (  # noqa: E402
    BC_PAGES_SHAPE,
    RAW_MACRO288_BC_BYTES,
    decode_macro288_bc_pages_software,
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
    stitch_quadrant_pages_to_256,
)
from oegproc.geometry.decoder import decode_geometry_pak  # noqa: E402
from oegproc.judge import (  # noqa: E402
    audit_macro288_halo_consistency,
    evaluate_supplementary_diagnostics,
    evaluate_svbrdf_judge_v3,
)
from oegproc.uv.partition import decoded_partition  # noqa: E402

PROBE_DIR = Path(__file__).resolve().parent
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/k3_uv_gutter_20261226"
V41_REF_DIR = REPO_ROOT / "artifacts/gate_reports/v41_physical_source_20261225/reference"
V41_INPUTS = REPO_ROOT / "benchmarks/v41_physical_source_v1/v41_inputs.json"
V41_SEAL = REPO_ROOT / "benchmarks/v41_physical_source_v1/seal.json"
TOOLS_BIN = REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin"

TEXCONV_EXE = TOOLS_BIN / "texconv.exe"
PHASE1_REF_EXE = TOOLS_BIN / "phase1_reference.exe"

FLOOR_U8 = 5
SEAM_NEIGHBORS = (
    (0, 1, (0, 256)),
    (2, 3, (0, 256)),
    (0, 2, (256, 0)),
    (1, 3, (256, 0)),
    (0, 3, (256, 256)),
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def maps_from_u8(raw_u8: np.ndarray) -> dict[str, np.ndarray]:
    f = raw_u8.astype(np.float32) / np.float32(255.0)
    return {
        "albedo": np.clip(f[..., 0:3], 0.0, 1.0),
        "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ao": np.clip(f[..., 5], 0.0, 1.0),
        "rough": np.clip(f[..., 6], 0.03, 1.0),
        "metal": np.clip(f[..., 7], 0.0, 1.0),
        "aux": np.clip(f[..., 8], 0.0, 1.0),
    }


def maps_from_float(sheet: np.ndarray) -> dict[str, np.ndarray]:
    a = np.clip(np.asarray(sheet, dtype=np.float32), 0.0, 1.0)
    return {
        "albedo": a[..., 0:3],
        "nx": np.clip(a[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ny": np.clip(a[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ao": a[..., 5],
        "rough": np.clip(a[..., 6], 0.03, 1.0),
        "metal": a[..., 7],
        "aux": a[..., 8],
    }


def write_dx10_rgba8_dds(path: Path, rgba: np.ndarray) -> None:
    h, w, c = rgba.shape
    assert c == 4
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000
    ddspf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr = struct.pack("<IIIIIII44s32sII12s", 124, flags, h, w, w * 4, 1, 1, b"\x00" * 44, ddspf, 0x1000, 0, b"\x00" * 12)
    dx10 = struct.pack("<IIIII", 28, 3, 0, 1, 0)
    path.write_bytes(b"DDS " + hdr + dx10 + np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())


class Geom554UvCache:
    """Strictly source-only GEOM554 UV coverage decoder (zero access to fixture['active']/pairs/mirror/Judge)."""

    def __init__(self) -> None:
        self._full_mask_cache: dict[tuple[str, tuple[int, ...], tuple[int, int]], np.ndarray] = {}

    def decode_window_mask(
        self,
        geometry_bytes: bytes,
        native_shape: tuple[int, int],
        origin_yx: tuple[int, int],
        materials: list[int],
    ) -> np.ndarray:
        if len(geometry_bytes) == 0:
            return np.ones((512, 512), dtype=bool)
        g_sha = sha256_bytes(geometry_bytes)
        mat_tup = tuple(int(m) for m in materials)
        shp_tup = (int(native_shape[0]), int(native_shape[1]))
        cache_key = (g_sha, mat_tup, shp_tup)
        if cache_key not in self._full_mask_cache:
            scene = decode_geometry_pak(geometry_bytes)
            mat_set = set(mat_tup)
            mesh_indices = [i for i, m in enumerate(scene["meshes"]) if m["mat_id"] in mat_set]
            part = decoded_partition(scene, mesh_indices, shp_tup, slot="bc")
            self._full_mask_cache[cache_key] = part.active.copy()
        oy, ox = int(origin_yx[0]), int(origin_yx[1])
        return self._full_mask_cache[cache_key][oy : oy + 512, ox : ox + 512].copy()


def apply_geom554_voronoi_gutter_padding(raw_u8: np.ndarray, m_geom: np.ndarray) -> np.ndarray:
    """Extrapolate nearest M_geom==True texels into ~M_geom gutter texels; 0 LSB change on M_geom==True."""
    n_act = int(np.count_nonzero(m_geom))
    if n_act == 0 or n_act == m_geom.size:
        return raw_u8.copy()
    iy, ix = distance_transform_edt(~m_geom, return_distances=False, return_indices=True)
    padded = raw_u8[iy, ix].copy()
    assert np.array_equal(padded[m_geom], raw_u8[m_geom]), "Active M_geom texels must remain 0 LSB untouched!"
    return padded


def slice_544_blocks_to_4macro_pages(blocks_136: np.ndarray) -> list[np.ndarray]:
    """Slice a `(136, 136, 16)` whole-544^2 4x4 block plane into 4 macroblocks of `(4, 36, 36, 16)` quadrant pages."""
    # Macro offsets in texels: (0,0), (0,256), (256,0), (256,256) -> in 4x4 blocks: (0, 64)
    # Quadrant offsets inside macro in texels: (8, 136) -> in 4x4 blocks: (2, 34), span 36 blocks (144 px)
    macros = []
    for my_b in (0, 64):
        for mx_b in (0, 64):
            quads = []
            for qy_b in (2, 34):
                for qx_b in (2, 34):
                    y0 = my_b + qy_b
                    x0 = mx_b + qx_b
                    quads.append(blocks_136[y0 : y0 + 36, x0 : x0 + 36])
            macros.append(np.ascontiguousarray(np.stack(quads, axis=0)))  # (4, 36, 36, 16)
    return macros


def main() -> None:
    t0 = time.perf_counter()
    bc_cache_dir = PROBE_DIR / "frozen_bc"
    bc_cache_dir.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Freeze copy of preregistered protocol before running anything
    proto_src = REPO_ROOT / "docs/research/20261226-k3-geom554-uv-gutter-padding.md"
    proto_copy = REPORT_DIR / "preregistered_protocol.md"
    proto_copy.write_bytes(proto_src.read_bytes())

    seal = json.loads(V41_SEAL.read_text("utf-8"))
    assert sha256_file(V41_INPUTS) == seal["v41_inputs_sha256"]
    v41_inputs = json.loads(V41_INPUTS.read_text("utf-8"))
    window_names = list(v41_inputs.keys())
    assert len(window_names) == 16

    # Load all 16 sealed V4.1 fixtures and verify raw9_sha256 + unchanged topology SHAs
    fixtures = {}
    geom_cache = Geom554UvCache()
    geom_mask_audit = {}

    for wname in window_names:
        meta = v41_inputs[wname]
        npz_p = V41_REF_DIR / f"{wname}.npz"
        with np.load(npz_p, allow_pickle=False) as z:
            raw_u8 = z["raw"].copy()
            active = z["active"].astype(bool).copy()
            pairs = z["pairs"].astype(np.float32).copy()
            mirror = z["mirror"].astype(np.float32).copy()
            geom_bytes = z["geometry"].tobytes()
        assert sha256_bytes(raw_u8.tobytes()) == meta["raw9_sha256"]
        assert sha256_bytes(active.tobytes()) == meta["unchanged_array_sha256"]["active"]
        assert sha256_bytes(pairs.tobytes()) == meta["unchanged_array_sha256"]["pairs"]
        assert sha256_bytes(mirror.tobytes()) == meta["unchanged_array_sha256"]["mirror"]
        assert sha256_bytes(geom_bytes) == meta["unchanged_array_sha256"]["geometry"]

        m_geom = geom_cache.decode_window_mask(
            geom_bytes,
            tuple(meta["native_shape"]),
            tuple(meta["origin"]),
            list(meta["materials"]),
        )
        # Audit-only diagnostic comparison of M_geom vs fixture['active'] (never fed back!)
        inter = int(np.count_nonzero(m_geom & active))
        union = int(np.count_nonzero(m_geom | active))
        geom_mask_audit[wname] = {
            "has_geometry": len(geom_bytes) > 0,
            "m_geom_active": int(np.count_nonzero(m_geom)),
            "fixture_active": int(np.count_nonzero(active)),
            "iou_vs_fixture_active": round(inter / max(1, union), 6),
            "fx_minus_geom_pixels": int(np.count_nonzero(active & (~m_geom))),
            "geom_minus_fx_pixels": int(np.count_nonzero(m_geom & (~active))),
        }
        fixtures[wname] = {
            "name": wname,
            "meta": meta,
            "raw_u8": raw_u8,
            "maps": maps_from_u8(raw_u8),
            "active": active,
            "pairs": pairs,
            "mirror": mirror,
            "m_geom": m_geom,
        }

    # 2. Prepare all source inputs (unpadded & geom_padded x A2_raw & A3_prep)
    # Deduplicate encoding jobs strictly by exact SHA-256 of the 544x544 input!
    unique_544_9ch: dict[str, np.ndarray] = {}
    unique_544_p0: dict[str, np.ndarray] = {}
    unique_544_p1: dict[str, np.ndarray] = {}
    case_input_map: dict[tuple[str, str, str], dict[str, str]] = {}  # (wname, pad_mode, ctrl) -> shas

    for wname in window_names:
        fx = fixtures[wname]
        raw = fx["raw_u8"]
        prep = raw.copy()
        prep[..., 7][prep[..., 7] <= FLOOR_U8] = 0

        for ctrl, base_src in (("A2_raw", raw), ("A3_prep", prep)):
            for pad_mode in ("unpadded", "geom_padded"):
                src512 = base_src if pad_mode == "unpadded" else apply_geom554_voronoi_gutter_padding(base_src, fx["m_geom"])
                pad544 = np.pad(src512, ((16, 16), (16, 16), (0, 0)), mode="edge")
                sha9 = sha256_bytes(pad544.tobytes())
                unique_544_9ch.setdefault(sha9, pad544)

                p0 = np.empty((544, 544, 4), dtype=np.uint8)
                p0[..., 0:3] = pad544[..., 0:3]
                p0[..., 3] = pad544[..., 8]
                sha_p0 = sha256_bytes(p0.tobytes())
                unique_544_p0.setdefault(sha_p0, p0)

                p1 = np.zeros((544, 544, 4), dtype=np.uint8)
                p1[..., 0:2] = pad544[..., 3:5]
                sha_p1 = sha256_bytes(p1.tobytes())
                unique_544_p1.setdefault(sha_p1, p1)

                case_input_map[(wname, pad_mode, ctrl)] = {
                    "sha9": sha9,
                    "sha_p0": sha_p0,
                    "sha_p1": sha_p1,
                }

    print(
        f"Unique 544^2 inputs: 9ch={len(unique_544_9ch)}, "
        f"Plane0(DXTex BC7)={len(unique_544_p0)}, Plane1(rgbcx BC5)={len(unique_544_p1)}"
    )

    # 3a. Run Sealed WebGPU BC7/BC5 tail on all unique_544_9ch (in batches of 2 windows = 8 macroblocks per call)
    # Also measure GTX 1650 Ti hardware timestamp-query timing on the first batch!
    sealed_bc_by_sha9: dict[str, list[np.ndarray]] = {}  # sha9 -> list of 4 (4, 3, 36, 36, 16) uint8
    sealed_hw_dec_by_sha9: dict[str, np.ndarray] = {}   # sha9 -> (512, 512, 9) float32
    gtx1650ti_tail_timing = None
    adapter_info = None
    max_hw_sw_diff_all = 0.0

    sha9_keys = sorted(unique_544_9ch.keys())
    for b_start in range(0, len(sha9_keys), 2):
        chunk_keys = sha9_keys[b_start : b_start + 2]
        batch_cases = []
        for sk in chunk_keys:
            pad544 = unique_544_9ch[sk]
            sheets = [pad544[y : y + 288, x : x + 288] for y in (0, 256) for x in (0, 256)]
            for mi, s288 in enumerate(sheets):
                batch_cases.append({"name": f"{sk[:12]}_m{mi}", "pages_u8": slice_macro288_to_quadrant_pages(s288)})
        do_timing = b_start == 0
        rep = run_webgpu_bc_tail_batch(batch_cases, measure_timing=do_timing, timing_rounds=24, timing_warmup=3)
        adapter_info = rep["adapter"]
        if do_timing:
            gtx1650ti_tail_timing = rep["timing"]
        idx_item = 0
        for sk in chunk_keys:
            blks4 = []
            cores4 = []
            for _ in range(4):
                it = rep["items"][idx_item]
                idx_item += 1
                sw_dec = decode_macro288_bc_pages_software(it["blocks"])
                diff = float(np.max(np.abs(it["hw_decoded"] - sw_dec)))
                max_hw_sw_diff_all = max(max_hw_sw_diff_all, diff)
                assert diff == 0.0, f"Non-zero HW vs SW BC decode diff: {diff}"
                blks4.append(it["blocks"])
                cores4.append(stitch_quadrant_pages_to_256(it["hw_decoded"]))
            sheet512 = np.concatenate(
                [np.concatenate(cores4[0:2], axis=1), np.concatenate(cores4[2:4], axis=1)],
                axis=0,
            )
            sealed_bc_by_sha9[sk] = blks4
            sealed_hw_dec_by_sha9[sk] = sheet512
        print(f"  Sealed WebGPU BC encoded {min(b_start+2, len(sha9_keys))}/{len(sha9_keys)} unique 9ch inputs")

    # 3b. Run DirectXTex oct2024 CPU BC7 on all unique_544_p0 & rgbcx HQ BC5 on all unique_544_p1
    dx_p0_macros: dict[str, list[np.ndarray]] = {}
    rgbcx_p1_macros: dict[str, list[np.ndarray]] = {}

    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="cpu_bc_") as tmp_s:
        wdir = Path(tmp_s)
        t_dx0 = time.perf_counter()
        for i_p0, (sha_p0, p0_arr) in enumerate(sorted(unique_544_p0.items()), 1):
            in_dds = wdir / f"p0_{sha_p0[:16]}.dds"
            write_dx10_rgba8_dds(in_dds, p0_arr)
            subprocess.run(
                [
                    str(TEXCONV_EXE),
                    "-y",
                    "-nologo",
                    "-nogpu",
                    "-m",
                    "1",
                    "-dx10",
                    "-bc",
                    "x",
                    "-f",
                    "BC7_UNORM",
                    "-o",
                    str(wdir),
                    str(in_dds),
                ],
                check=True,
                capture_output=True,
            )
            bc_raw = in_dds.read_bytes()[148:]
            assert len(bc_raw) == 136 * 136 * 16
            dx_p0_macros[sha_p0] = slice_544_blocks_to_4macro_pages(
                np.frombuffer(bc_raw, dtype=np.uint8).reshape(136, 136, 16)
            )
            in_dds.unlink(missing_ok=True)
            if i_p0 % 10 == 0 or i_p0 == len(unique_544_p0):
                print(f"  DirectXTex BC7 Plane0 encoded {i_p0}/{len(unique_544_p0)} ({time.perf_counter()-t_dx0:.1f}s)")

        t_rg0 = time.perf_counter()
        for i_p1, (sha_p1, p1_arr) in enumerate(sorted(unique_544_p1.items()), 1):
            raw_in = wdir / f"p1_{sha_p1[:16]}.raw"
            bc_out = wdir / f"p1_{sha_p1[:16]}.bc5"
            raw_in.write_bytes(p1_arr.tobytes())
            subprocess.run([str(PHASE1_REF_EXE), "bc5", "544", "544", str(raw_in), str(bc_out)], check=True)
            bc_raw = bc_out.read_bytes()
            assert len(bc_raw) == 136 * 136 * 16
            rgbcx_p1_macros[sha_p1] = slice_544_blocks_to_4macro_pages(
                np.frombuffer(bc_raw, dtype=np.uint8).reshape(136, 136, 16)
            )
            raw_in.unlink(missing_ok=True)
            bc_out.unlink(missing_ok=True)
        print(f"  rgbcx HQ BC5 Plane1 encoded {len(unique_544_p1)}/{len(unique_544_p1)} ({time.perf_counter()-t_rg0:.1f}s)")

    # 3c. Assemble and FREEZE all H BC payloads (`4 x 248,832 B` per unique combo) BEFORE any Judge call!
    unique_H_bc: dict[str, list[np.ndarray]] = {}
    logical_combo_bc_sha: dict[tuple[str, str, str], str] = {}  # (wname, policy, ctrl) -> combo_bc_sha

    policies = ("sealed_unpadded", "sealed_geom_padded", "H_unpadded", "H_geom_padded")
    frozen_manifest_rows = []

    for wname in window_names:
        for ctrl in ("A2_raw", "A3_prep"):
            for pol in policies:
                pad_mode = "geom_padded" if pol.endswith("geom_padded") else "unpadded"
                in_shas = case_input_map[(wname, pad_mode, ctrl)]
                sealed_4 = sealed_bc_by_sha9[in_shas["sha9"]]
                if pol.startswith("sealed_"):
                    blks4 = sealed_4
                else:
                    p0_4 = dx_p0_macros[in_shas["sha_p0"]]
                    p1_4 = rgbcx_p1_macros[in_shas["sha_p1"]]
                    blks4 = []
                    for mi in range(4):
                        arr = np.empty(BC_PAGES_SHAPE, dtype=np.uint8)
                        arr[:, 0] = p0_4[mi]
                        arr[:, 1] = p1_4[mi]
                        arr[:, 2] = sealed_4[mi][:, 2]  # exact sealed ORM Plane 2!
                        blks4.append(arr)

                h_combo = hashlib.sha256()
                macro_shas = []
                for mi in range(4):
                    b_raw = blks4[mi].tobytes()
                    assert len(b_raw) == RAW_MACRO288_BC_BYTES
                    ms = sha256_bytes(b_raw)
                    macro_shas.append(ms)
                    h_combo.update(b_raw)
                    m_file = bc_cache_dir / f"{ms}.bc288"
                    if not m_file.is_file():
                        m_file.write_bytes(b_raw)
                combo_sha = h_combo.hexdigest()
                logical_combo_bc_sha[(wname, pol, ctrl)] = combo_sha
                if pol.startswith("H_"):
                    unique_H_bc.setdefault(combo_sha, blks4)
                frozen_manifest_rows.append({
                    "window": wname,
                    "policy": pol,
                    "control": ctrl,
                    "combo_bc_sha256": combo_sha,
                    "macro_bc_sha256": macro_shas,
                })

    frozen_json_path = REPORT_DIR / "encoding_frozen.json"
    frozen_json_path.write_text(
        json.dumps(
            {
                "protocol_sha256": sha256_file(proto_copy),
                "v41_seal_sha256": sha256_file(V41_SEAL),
                "logical_combinations": len(frozen_manifest_rows),
                "unique_H_bc_windows": len(unique_H_bc),
                "rows": frozen_manifest_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"FROZEN ALL 128 LOGICAL BC PAYLOADS ({len(unique_H_bc)} distinct H windows) -> {frozen_json_path}")

    # 4. Upload all distinct H BC payloads to GTX 1650 Ti WebGPU via skip_tail_encode=True for real hardware textureLoad!
    H_hw_dec_by_combo: dict[str, np.ndarray] = {}
    h_keys = sorted(unique_H_bc.keys())
    for b_start in range(0, len(h_keys), 2):
        ckeys = h_keys[b_start : b_start + 2]
        cases = []
        for ck in ckeys:
            for mi in range(4):
                cases.append({
                    "name": f"H_{ck[:12]}_m{mi}",
                    "skip_tail_encode": True,
                    "reference_bc_blocks": [unique_H_bc[ck][mi].tobytes()],
                })
        rep = run_webgpu_bc_tail_batch(cases, measure_timing=False)
        idx_item = 0
        for ck in ckeys:
            cores4 = []
            for mi in range(4):
                it = rep["items"][idx_item]
                idx_item += 1
                hw_d = it["hw_decoded"]
                sw_d = decode_macro288_bc_pages_software(unique_H_bc[ck][mi])
                diff = float(np.max(np.abs(hw_d - sw_d)))
                max_hw_sw_diff_all = max(max_hw_sw_diff_all, diff)
                assert diff == 0.0, f"H policy HW vs SW BC decode diff: {diff}"
                cores4.append(stitch_quadrant_pages_to_256(hw_d))
            H_hw_dec_by_combo[ck] = np.concatenate(
                [np.concatenate(cores4[0:2], axis=1), np.concatenate(cores4[2:4], axis=1)],
                axis=0,
            )
        print(f"  GTX 1650 Ti hardware textureLoad verified {min(b_start+2, len(h_keys))}/{len(h_keys)} H windows (0.0 diff)")

    # 5. Independent Judge V3 + Supplementary Diagnostics (dedup G5, O(2), 16 px BC Halo) against original unpadded V4.1 GT!
    eval_cache: dict[tuple[str, str], dict] = {}  # (wname, combo_bc_sha) -> evaluation
    halo_checks_total = 0
    halo_checks_passed = 0

    results_by_policy = {p: {"A2_raw_pass": 0, "A3_prep_pass": 0, "A_ready_pass": 0, "windows": {}} for p in policies}

    for wname in window_names:
        fx = fixtures[wname]
        for pol in policies:
            w_pol = {}
            for ctrl in ("A2_raw", "A3_prep"):
                pad_mode = "geom_padded" if pol.endswith("geom_padded") else "unpadded"
                in_shas = case_input_map[(wname, pad_mode, ctrl)]
                combo_sha = logical_combo_bc_sha[(wname, pol, ctrl)]

                if (wname, combo_sha) not in eval_cache:
                    if pol.startswith("sealed_"):
                        blks4 = sealed_bc_by_sha9[in_shas["sha9"]]
                        sheet512 = sealed_hw_dec_by_sha9[in_shas["sha9"]]
                    else:
                        blks4 = unique_H_bc[combo_sha]
                        sheet512 = H_hw_dec_by_combo[combo_sha]

                    pr_maps = maps_from_float(sheet512)
                    j_res = evaluate_svbrdf_judge_v3(fx["maps"], pr_maps, uv_active=fx["active"], seam_pairs=fx["pairs"])
                    s_res = evaluate_supplementary_diagnostics(
                        fx["maps"],
                        pr_maps,
                        uv_active=fx["active"],
                        seam_pairs=fx["pairs"],
                        o2_seam_samples=fx["mirror"],
                    )
                    halos = []
                    for ia, ib, step in SEAM_NEIGHBORS:
                        ha = audit_macro288_halo_consistency(pages_a=blks4[ia], pages_b=blks4[ib], step_yx=step)
                        halos.append(ha["passed"])
                        halo_checks_total += 1
                        if ha["passed"]:
                            halo_checks_passed += 1
                    all_halo_ok = all(halos)
                    full_pass = bool(j_res["all_gates_passed"] and s_res["all_diagnostics_passed"] and all_halo_ok)
                    eval_cache[(wname, combo_sha)] = {
                        "combo_bc_sha256": combo_sha,
                        "all_quality_gates_passed": full_pass,
                        "judge_all_passed": bool(j_res["all_gates_passed"]),
                        "judge_vetoes": j_res["veto_reasons"],
                        "supplementary_all_passed": bool(s_res["all_diagnostics_passed"]),
                        "supplementary_vetoes": s_res["veto_reasons"],
                        "halo_all_5_passed": all_halo_ok,
                        "key_metrics": {
                            "lock_min_boundary_iou": j_res["G1_semantic_lock"].get("lock_min_boundary_iou"),
                            "lean_eff_cov_rel_err": j_res["G3_physical_brdf"].get("lean_eff_cov_rel_err"),
                            "dielectric_metal_leak_p99": j_res["G3_physical_brdf"].get("dielectric_metal_leak_p99"),
                            "dedup_seam3d_lab_de_p95": s_res["dedup_g5"].get("dedup_seam3d_lab_de_p95"),
                            "dedup_seam3d_lean_cov_jump": s_res["dedup_g5"].get("dedup_seam3d_lean_cov_jump"),
                            "o2_lab_de_p95": s_res["o2_reflected_seams"].get("o2_lab_de_p95"),
                            "o2_slope_mean_jump_p95": s_res["o2_reflected_seams"].get("o2_slope_mean_jump_p95"),
                            "o2_lean_cov_jump": s_res["o2_reflected_seams"].get("o2_lean_cov_jump"),
                            "o2_struct_aniso_jump": s_res["o2_reflected_seams"].get("o2_struct_aniso_jump"),
                        },
                    }
                w_pol[ctrl] = eval_cache[(wname, combo_sha)]

            if w_pol["A2_raw"]["all_quality_gates_passed"]:
                results_by_policy[pol]["A2_raw_pass"] += 1
            if w_pol["A3_prep"]["all_quality_gates_passed"]:
                results_by_policy[pol]["A3_prep_pass"] += 1
            a_ready = bool(w_pol["A2_raw"]["all_quality_gates_passed"] or w_pol["A3_prep"]["all_quality_gates_passed"])
            if a_ready:
                results_by_policy[pol]["A_ready_pass"] += 1
            w_pol["A_ready"] = a_ready
            results_by_policy[pol]["windows"][wname] = w_pol

    # Compute regressions/gains vs unpadded baselines
    def _compare(cand_pol: str, base_pol: str) -> dict:
        gained = []
        regressed = []
        for w in window_names:
            c_ok = results_by_policy[cand_pol]["windows"][w]["A_ready"]
            b_ok = results_by_policy[base_pol]["windows"][w]["A_ready"]
            if c_ok and not b_ok:
                gained.append(w)
            elif b_ok and not c_ok:
                regressed.append(w)
        return {"gained": gained, "regressed": regressed}

    summary = {
        "campaign": "K3-GP",
        "preregistered_commit": "79ddb34",
        "protocol_sha256": sha256_file(proto_copy),
        "encoding_frozen_sha256": sha256_file(frozen_json_path),
        "v41_seal_sha256": sha256_file(V41_SEAL),
        "hardware_adapter": adapter_info,
        "gtx1650ti_sealed_tail_timing": gtx1650ti_tail_timing,
        "max_hw_vs_sw_decode_diff": max_hw_sw_diff_all,
        "distinct_evaluations": len(eval_cache),
        "halo_checks": {"passed": halo_checks_passed, "total": halo_checks_total},
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "policy_scoreboard": {
            pol: {
                "A2_raw": f"{results_by_policy[pol]['A2_raw_pass']}/16",
                "A3_prep": f"{results_by_policy[pol]['A3_prep_pass']}/16",
                "A_ready": f"{results_by_policy[pol]['A_ready_pass']}/16",
            }
            for pol in policies
        },
        "comparisons": {
            "sealed_geom_padded_vs_sealed_unpadded": _compare("sealed_geom_padded", "sealed_unpadded"),
            "H_geom_padded_vs_H_unpadded": _compare("H_geom_padded", "H_unpadded"),
            "H_geom_padded_vs_sealed_unpadded": _compare("H_geom_padded", "sealed_unpadded"),
        },
        "vintage_radio_0_reflection_A3_detail": {
            pol: results_by_policy[pol]["windows"]["vintage_radio_transceiver_0_reflection"]["A3_prep"]
            for pol in policies
        },
        "geom554_uv_mask_audit_only": geom_mask_audit,
        "policies": results_by_policy,
    }
    dec_path = REPORT_DIR / "final_decision.json"
    dec_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print("K3-GP COMPLETE! Scoreboard:")
    print(json.dumps(summary["policy_scoreboard"], indent=2))
    print("Comparisons:", json.dumps(summary["comparisons"], indent=2))
    print("vintage_radio_transceiver_0_reflection A3:", json.dumps(summary["vintage_radio_0_reflection_A3_detail"], indent=2))


if __name__ == "__main__":
    main()
