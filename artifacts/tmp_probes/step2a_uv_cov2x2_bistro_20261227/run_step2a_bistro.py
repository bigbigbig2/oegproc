"""Execute Preregistered Stage-2A (K2-S2A, master commit 3d816de20497450f24c8ab4e2b96105ef1bd4c3b):

Part 0: NREF-1 Full-Occupancy (occ_uv=1.0) Non-Regression Verification + Bistro glTF <-> GEOM554 UV Quantization Parity.
Part 1: Conservative Mesh-Active UV Mask Rasterization across ALL 329 Unique Bistro SVBRDF Source Slots +
        100% Real On-Disk `.oegbs2a` Packet Generation & `.oegidx` Indexing across 4 Ablation Configurations:
          - `s2a_uv_only_target`   (Mechanism 1 ONLY, d_direct=5.5)
          - `s2a_cov_only_target`  (Mechanism 2 ONLY, d_direct=5.5)
          - `s2a_joint_target`     (Mechanism 1 + Mechanism 2 Joint Primary, d_direct=5.5)
          - `s2a_joint_hq`         (Mechanism 1 + Mechanism 2 High-Quality, d_direct=3.5)
Part 2: 15-Window (12 Frozen Primary + 3 Edge-Case) Zero-Source Dual-Aperture (Unmasked [0:512, 0:512] + Active-M_uv)
        Online Multi-Workflow Rendering, FLIP 1.7, Judge V3 & Bounded 288x288 0.0-Halo Audit (+ mat 75 Active-UV Tile).
Part 3: `mat 202` (`4K` Cobblestone) `Mip 1..3` (`2048^2, 1024^2, 512^2`) `Mapsynth` `trace_mips.wgsl` Grazing82 & Roughness Audit.
Part 4: Strict Preregistered Pass (`<= 32,843,392 B = 0.2500 bpp` & `mat 202` `Grazing82 FLIP` delta `<= +0.015`) /
        Falsification Stop-Loss Automated Verdict.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import flip_evaluator
import numpy as np
from PIL import Image

PROBE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROBE_DIR.parents[2]
STEP1_PROBE_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
STEP1_REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/step1_purified_bistro_20261227"
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227"

for _p in (
    REPO_ROOT / "src",
    PROBE_DIR,
    STEP1_PROBE_DIR,
    REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226",
    REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_k2b2_20261226",
    REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import codec_k2b3 as c3  # noqa: E402
import codec_s2a as s2a  # noqa: E402
from oegproc import paths  # noqa: E402
from oegproc.geometry.attributes import uv_shift as choose_geom554_uv_shift  # noqa: E402
from oegproc.gltf_io import UniversalGltfScene, _linear_to_srgb, _srgb_to_linear  # noqa: E402
from oegproc.judge.judge_v3 import (  # noqa: E402
    _build_log_gabor_bank,
    _eval_2d_psd_diagnostics,
    _eval_macro_tile_w1,
    _extract_multiscale_texture_features,
    _sliced_wasserstein_with_spatial_tags,
    evaluate_svbrdf_judge_v3,
    extract_phase_lock_mask,
)
from run_bistro_sg2mr import (  # noqa: E402
    decode_bistro_material_bindings_independent,
    eval_strip_sg2mr_f32,
    resize_slot_strip_u8,
)
from run_k2b import render_10probe_ldr, save_k2b_contact_sheet  # noqa: E402

PREREG_COMMIT = "3d816de20497450f24c8ab4e2b96105ef1bd4c3b"
K1SG_DECISION_PATH = REPO_ROOT / "artifacts/gate_reports/bistro_slot_sg2mr_20261226/final_decision.json"
K1SG_BINDINGS_PATH = REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg"
STEP1_DECISION_PATH = STEP1_REPORT_DIR / "final_decision.json"

S2A_CONFIG_SPECS = {
    "s2a_uv_only_target": {
        "tier": "target",
        "d_direct": 5.5,
        "d_meso": 7.0,
        "d_stat": 3.0,
        "d_hair": 4.5,
        "enable_uv_purification": True,
        "enable_slope_cov2x2": False,
        "step1_direct_dir": "direct_target",
    },
    "s2a_cov_only_target": {
        "tier": "target",
        "d_direct": 5.5,
        "d_meso": 7.0,
        "d_stat": 3.0,
        "d_hair": 4.5,
        "enable_uv_purification": False,
        "enable_slope_cov2x2": True,
        "step1_direct_dir": "direct_target",
    },
    "s2a_joint_target": {
        "tier": "target",
        "d_direct": 5.5,
        "d_meso": 7.0,
        "d_stat": 3.0,
        "d_hair": 4.5,
        "enable_uv_purification": True,
        "enable_slope_cov2x2": True,
        "step1_direct_dir": "direct_target",
    },
    "s2a_uv_only_hq": {
        "tier": "hq",
        "d_direct": 3.5,
        "d_meso": 5.0,
        "d_stat": 2.2,
        "d_hair": 4.0,
        "enable_uv_purification": True,
        "enable_slope_cov2x2": False,
        "step1_direct_dir": "direct_hq",
    },
    "s2a_joint_hq": {
        "tier": "hq",
        "d_direct": 3.5,
        "d_meso": 5.0,
        "d_stat": 2.2,
        "d_hair": 4.0,
        "enable_uv_purification": True,
        "enable_slope_cov2x2": True,
        "step1_direct_dir": "direct_hq",
    },
}


def verify_part0_nref1_and_geom554_uv_parity(
    scene: UniversalGltfScene,
    mat_meshes: dict[int, list],
    im_bindings: dict[int, list],
) -> dict:
    """Verify Step-1 NREF-1 full-occupancy non-regression & Bistro glTF <-> GEOM554 UV quantization parity."""
    step1_dec = json.loads(STEP1_DECISION_PATH.read_text("utf-8"))
    pa = step1_dec["part_a_nref1_k2b3"]
    nref_verified = 0
    for _aid, m_data in pa["materials"].items():
        for _cname, c_info in m_data["paid_candidates"].items():
            pk_file = REPO_ROOT / c_info["packet_path"]
            raw = pk_file.read_bytes()
            assert len(raw) == c_info["ledger"]["total_bytes"]
            assert s2a.sha256_bytes(raw) == c_info["packet_sha256"]
            nref_verified += 1

    # Bistro glTF float32 UVs vs GEOM554 adaptive fixed-point quantized UVs (`attributes.uv_shift` <= 0.5 px bound)
    geom554_parity_rows = []
    for label, mi, im_i, H, W in (
        ("mat8_balcony_4K", 8, 49, 4096, 4096),
        ("mat19_doors_4K", 19, 93, 4096, 4096),
        ("mat0_ceilingfan_1K", 0, 5, 1024, 1024),
    ):
        m_gltf = s2a.rasterize_slot_uv_mask_from_gltf(im_i, H, W, mat_meshes, im_bindings)
        mat_obj = scene.material(mi)
        bindings_list = list(mat_obj.bindings.values())
        shift = choose_geom554_uv_shift(bindings_list, primary=0, minimum=10)
        q_step = 1.0 / float(1 << shift)

        # Quantize all primitives referencing `im_i` at GEOM554's legal `2^-shift` step and rasterize
        mask_q = np.zeros((H, W), dtype=np.uint8)
        for mi_b, _role, b in im_bindings[im_i]:
            for pr in mat_meshes.get(mi_b, []):
                if len(pr.triangles) == 0:
                    continue
                uv_f = b.sampled_uv(pr.uv_sets)
                uv_q = np.rint(uv_f / q_step).astype(np.float32) * np.float32(q_step)
                s2a._rasterize_uv_triangles_conservative(mask_q, uv_q, pr.triangles, b.sampler.wrap_s, b.sampler.wrap_t)
        m_q = mask_q > 0
        inter = int(np.count_nonzero(m_gltf & m_q))
        union = int(np.count_nonzero(m_gltf | m_q))
        _, m_safe = s2a.condition_dead_uv_gutters(np.zeros((H, W), dtype=np.uint8), m_q, safe_radius_px=6)
        safe_covers_gltf = float(np.count_nonzero(m_safe & m_gltf)) / float(max(1, np.count_nonzero(m_gltf)))
        geom554_parity_rows.append({
            "slot": label,
            "im_i": im_i,
            "resolution": [H, W],
            "geom554_uv_shift_bits": int(shift),
            "gltf_active_frac": round(float(m_gltf.mean()), 6),
            "geom554_quantized_active_frac": round(float(m_q.mean()), 6),
            "exact_mask_iou": round(inter / float(max(1, union)), 6),
            "m_safe_6px_covers_gltf_active_ratio": round(safe_covers_gltf, 6),
        })

    return {
        "nref1_packets_verified_on_disk": nref_verified,
        "nref1_primary_5_non_inferior": pa["aggregate_primary_5_k2b2_materials"]["router_non_inferior_rswd_count"],
        "nref1_all_8_non_inferior": pa["aggregate_all_8_nref1_materials"]["router_non_inferior_rswd_count"],
        "nref1_primary_5_router_mean_bpp": pa["aggregate_primary_5_k2b2_materials"]["b3_router_mean_bpp"],
        "bistro_gltf_vs_geom554_uv_mask_parity": geom554_parity_rows,
    }


def _eval_bistro_crop_maps(
    md_dec: dict,
    slot_dicts_by_img: dict[int, dict[str, np.ndarray]],
    y0: int,
    x0: int,
    win_h: int = 512,
    win_w: int = 512,
    *,
    apply_metal_deadzone: bool = True,
    apply_f0_ringing_guard: bool = True,
) -> dict[str, np.ndarray]:
    sl = md_dec["slots"]
    He, We = md_dec["display_hw_svbrdf"]
    wf = md_dec["workflow"]
    s_bc = slot_dicts_by_img[sl["bc"]] if "bc" in sl else {}
    s_nm = slot_dicts_by_img[sl["nm"]] if "nm" in sl else {}
    s_mr = slot_dicts_by_img[sl["mr"]] if "mr" in sl else {}
    s_oc = slot_dicts_by_img[sl["oc"]] if "oc" in sl else {}
    g_src = s_nm.get("gloss") if wf == "ddna" else (s_mr.get("spec_gloss") if wf == "specular_glossiness" else None)

    y1 = y0 + win_h
    x1 = x0 + win_w
    diff_u8 = resize_slot_strip_u8(s_bc["diff"], (He, We), y0, y1, wf)[:, x0:x1] if "diff" in s_bc else None
    spec_u8 = resize_slot_strip_u8(s_mr["spec"], (He, We), y0, y1, wf)[:, x0:x1] if "spec" in s_mr else None

    maps = eval_strip_sg2mr_f32(
        diff_u8,
        resize_slot_strip_u8(s_bc["alpha"], (He, We), y0, y1, wf)[:, x0:x1] if "alpha" in s_bc else None,
        resize_slot_strip_u8(s_nm["nx"], (He, We), y0, y1, wf)[:, x0:x1] if "nx" in s_nm else None,
        resize_slot_strip_u8(s_nm["ny"], (He, We), y0, y1, wf)[:, x0:x1] if "ny" in s_nm else None,
        resize_slot_strip_u8(g_src, (He, We), y0, y1, wf)[:, x0:x1] if g_src is not None else None,
        spec_u8,
        md_dec,
        (win_h, win_w),
        orm_rough_strip_u8=resize_slot_strip_u8(s_mr["orm_rough"], (He, We), y0, y1, wf)[:, x0:x1] if "orm_rough" in s_mr else None,
        orm_metal_strip_u8=resize_slot_strip_u8(s_mr["orm_metal"], (He, We), y0, y1, wf)[:, x0:x1] if "orm_metal" in s_mr else None,
        ao_strip_u8=resize_slot_strip_u8(s_oc["ao"], (He, We), y0, y1, wf)[:, x0:x1] if "ao" in s_oc else None,
    )
    met = maps["metal"]
    if apply_metal_deadzone:
        met = np.where(met < np.float32(0.02), np.float32(0.0), met)
    if apply_f0_ringing_guard and wf != "metallic_roughness":
        df3 = np.asarray(md_dec["diffuse_factor"][:3], dtype=np.float32)
        sf3 = np.asarray(md_dec["specular_factor"][:3], dtype=np.float32)
        if diff_u8 is not None:
            d_arr = diff_u8 if diff_u8.ndim == 3 else np.stack([diff_u8, diff_u8, diff_u8], axis=-1)
            diff_lin = _srgb_to_linear(d_arr.astype(np.float32) * np.float32(1.0 / 255.0)) * df3
        else:
            diff_lin = np.broadcast_to(df3, (win_h, win_w, 3))
        if spec_u8 is not None:
            s_arr = spec_u8 if spec_u8.ndim == 3 else np.stack([spec_u8, spec_u8, spec_u8], axis=-1)
            spec_lin = np.clip(_srgb_to_linear(s_arr.astype(np.float32) * np.float32(1.0 / 255.0)) * sf3, 0.0, 1.0)
        else:
            spec_lin = np.broadcast_to(sf3, (win_h, win_w, 3))
        lum_w = np.array([0.3, 0.59, 0.11], dtype=np.float32)
        diff_br = np.sum(diff_lin * lum_w, axis=-1)
        spec_max = np.max(spec_lin, axis=-1)
        met = np.where((diff_br >= np.float32(0.004)) & (spec_max < np.float32(0.048)), np.float32(0.0), met)
    if met is not maps["metal"]:
        maps = {**maps, "metal": met}
    return maps


def _load_bistro_canonical_gt_crop(
    scene: UniversalGltfScene,
    md_dec: dict,
    y0: int = 0,
    x0: int = 0,
    win_h: int = 512,
    win_w: int = 512,
) -> dict[str, np.ndarray]:
    """Load exact canonical float32 PBR ground-truth crop `[y0:y0+win_h, x0:x0+win_w]` via strip evaluation (<50 MB peak RAM)."""
    wf = md_dec["workflow"]
    sl = md_dec["slots"]
    sdicts: dict[int, dict[str, np.ndarray]] = {}
    for role, im_i in sl.items():
        if role not in ("bc", "nm", "mr", "oc"):
            continue
        with Image.open(scene.base_dir / scene.gltf["images"][int(im_i)]["uri"]) as pim:
            rgba = np.asarray(pim.convert("RGBA"))
        d: dict[str, np.ndarray] = {}
        if role == "bc":
            d["diff"] = rgba[..., :3].copy()
            if md_dec["alpha_mode"] in ("MASK", "BLEND") and int(rgba[..., 3].min()) < 255:
                d["alpha"] = rgba[..., 3].copy()
        elif role == "nm":
            d["nx"] = rgba[..., 0].copy()
            d["ny"] = rgba[..., 1].copy()
            if wf == "ddna":
                d["gloss"] = rgba[..., 3].copy()
        elif role == "mr":
            if wf == "metallic_roughness":
                d["orm_rough"] = rgba[..., 1].copy()
                d["orm_metal"] = rgba[..., 2].copy()
            else:
                d["spec"] = rgba[..., :3].copy()
                if wf == "specular_glossiness":
                    d["spec_gloss"] = rgba[..., 3].copy()
        elif role == "oc":
            d["ao"] = rgba[..., 0].copy()
        del rgba
        sdicts[int(im_i)] = d

    out = _eval_bistro_crop_maps(
        md_dec, sdicts, y0, x0, win_h, win_w, apply_metal_deadzone=False, apply_f0_ringing_guard=False
    )
    del sdicts
    gc.collect()
    return out


def run_cobblestone_mip_chain_audit(
    scene: UniversalGltfScene,
    md_cobble: dict,
    bistro_s2a_dir: Path,
    work_dir: Path,
) -> dict:
    """Audit `mat 202` (`4K` Cobblestone) at `Mip 1..3` (`2048^2, 1024^2, 512^2`) comparing GT `trace_mips.wgsl`
    vs `mode=4` WITH `DeltaSigma` roughness folding vs `mode=4` WITHOUT `DeltaSigma` roughness folding.
    Computes `4096^2 -> 2048^2` (`Mip 1`) in 512-row strips to keep peak RAM < 60 MB.
    """
    im_bc = int(md_cobble["slots"]["bc"])
    im_nm = int(md_cobble["slots"]["nm"])
    gf = float(md_cobble["glossiness_factor"])
    bf3 = np.asarray(md_cobble["diffuse_factor"][:3], dtype=np.float32)
    has_bf = list(md_cobble["diffuse_factor"][:3]) != [1.0, 1.0, 1.0]

    with Image.open(scene.base_dir / scene.gltf["images"][im_bc]["uri"]) as pim_bc:
        bc_4k_u8 = np.asarray(pim_bc.convert("RGBA"))[..., :3].copy()
    cur_gt_bc = np.empty((2048, 2048, 3), dtype=np.float32)
    for y0 in range(0, 4096, 512):
        st = bc_4k_u8[y0 : y0 + 512].astype(np.float32) * np.float32(1.0 / 255.0)
        if has_bf:
            st = _linear_to_srgb(np.clip(_srgb_to_linear(st) * bf3, 0.0, 1.0))
        cur_gt_bc[y0 // 2 : (y0 + 512) // 2] = st.reshape(256, 2, 2048, 2, 3).mean(axis=(1, 3))
    del bc_4k_u8

    with Image.open(scene.base_dir / scene.gltf["images"][im_nm]["uri"]) as pim_nm:
        nm_rgba = np.asarray(pim_nm.convert("RGBA"))
    cur_gt_n = np.empty((2048, 2048, 2), dtype=np.float32)
    cur_gt_r = np.empty((2048, 2048), dtype=np.float32)
    for y0 in range(0, 4096, 512):
        ns = nm_rgba[y0 : y0 + 512, :, :2].astype(np.float32) * np.float32(1.0 / 255.0)
        rs = np.clip(1.0 - (nm_rgba[y0 : y0 + 512, :, 3].astype(np.float32) / 255.0) * gf, 0.035, 1.0).astype(np.float32)
        nh, rh = s2a.halve_maps_trace_mips_wgsl(ns, rs)
        cur_gt_n[y0 // 2 : (y0 + 512) // 2] = nh
        cur_gt_r[y0 // 2 : (y0 + 512) // 2] = rh
    del nm_rgba

    pkt_nm_m4 = (bistro_s2a_dir / "s2a_joint_target" / f"im_{im_nm:03d}.oegbs2a").read_bytes()
    ctx_nm_m4 = s2a.DecodedBs2aSlotContext(pkt_nm_m4, work_dir, "mip_audit_im571")
    assert ctx_nm_m4.mode == 4

    pkt_bc = (bistro_s2a_dir / "s2a_joint_target" / f"im_{im_bc:03d}.oegbs2a").read_bytes()
    ctx_bc = s2a.DecodedBs2aSlotContext(pkt_bc, work_dir, "mip_audit_im573")
    dec_bc_u8 = ctx_bc.decode_full_slot_dict()["diff"]
    del ctx_bc
    cur_dec_bc = np.empty((2048, 2048, 3), dtype=np.float32)
    for y0 in range(0, 4096, 512):
        st = dec_bc_u8[y0 : y0 + 512].astype(np.float32) * np.float32(1.0 / 255.0)
        if has_bf:
            st = _linear_to_srgb(np.clip(_srgb_to_linear(st) * bf3, 0.0, 1.0))
        cur_dec_bc[y0 // 2 : (y0 + 512) // 2] = st.reshape(256, 2, 2048, 2, 3).mean(axis=(1, 3))
    del dec_bc_u8
    gc.collect()

    mip_results = {}
    for mip in (1, 2, 3):
        if mip > 1:
            cur_gt_n, cur_gt_r = s2a.halve_maps_trace_mips_wgsl(cur_gt_n, cur_gt_r)
            Hm, Wm = cur_gt_r.shape
            cur_gt_bc = cur_gt_bc.reshape(Hm, 2, Wm, 2, 3).mean(axis=(1, 3))
            cur_dec_bc = cur_dec_bc.reshape(Hm, 2, Wm, 2, 3).mean(axis=(1, 3))
        else:
            Hm, Wm = cur_gt_r.shape

        m4_n_fold, m4_r_fold = ctx_nm_m4.eval_mip_normal_and_roughness(mip, gloss_factor=gf, fold_cov2x2=True)
        m4_n_nofold, m4_r_nofold = ctx_nm_m4.eval_mip_normal_and_roughness(mip, gloss_factor=gf, fold_cov2x2=False)

        ch, cw = min(512, Hm), min(512, Wm)
        ones = np.ones((ch, cw), dtype=np.float32)
        zeros = np.zeros((ch, cw), dtype=np.float32)
        act = np.ones((ch, cw), dtype=bool)

        def _mk_maps(alb: np.ndarray, n01: np.ndarray, rgh: np.ndarray) -> dict[str, np.ndarray]:
            return {
                "albedo": np.clip(alb[:ch, :cw], 0.0, 1.0).astype(np.float32),
                "nx": np.clip(n01[:ch, :cw, 0] * 2.0 - 1.0, -0.98, 0.98).astype(np.float32),
                "ny": np.clip(n01[:ch, :cw, 1] * 2.0 - 1.0, -0.98, 0.98).astype(np.float32),
                "ao": ones,
                "rough": np.clip(rgh[:ch, :cw], 0.035, 1.0).astype(np.float32),
                "metal": zeros,
                "aux": ones,
            }

        gt_m = _mk_maps(cur_gt_bc, cur_gt_n, cur_gt_r)
        gt_ldr, gt_tm, _ = render_10probe_ldr(gt_m, ones)

        row_m = {"mip_resolution": [Hm, Wm], "eval_crop": [ch, cw]}
        for key_v, (nv, rv) in (("with_cov2x2_fold", (m4_n_fold, m4_r_fold)), ("without_cov2x2_fold", (m4_n_nofold, m4_r_nofold))):
            cm = _mk_maps(cur_dec_bc, nv, rv)
            cldr, ctm, _ = render_10probe_ldr(cm, ones)
            _, g82_e, _ = flip_evaluator.evaluate(
                gt_ldr[9], cldr[9], "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True, parameters={"ppd": 67.0}
            )
            ord_es = []
            for pi in (6, 7, 8):
                _, oe, _ = flip_evaluator.evaluate(
                    gt_ldr[pi], cldr[pi], "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True, parameters={"ppd": 67.0}
                )
                ord_es.append(float(oe))
            rswd = float(_sliced_wasserstein_with_spatial_tags(gt_tm, ctm, act, macro_tile=128))
            row_m[key_v] = {
                "roughness_mae_full_mip": round(float(np.mean(np.abs(rv - cur_gt_r))), 6),
                "roughness_mean_bias": round(float(np.mean(rv - cur_gt_r)), 6),
                "flip_grazing82": round(float(g82_e), 6),
                "flip_ordinary_mean": round(float(np.mean(ord_es)), 6),
                "render_10probe_swd": round(rswd, 6),
            }
        mip_results[f"mip_{mip}"] = row_m

    del cur_gt_n, cur_gt_r, cur_gt_bc, cur_dec_bc, ctx_nm_m4
    gc.collect()
    return mip_results


def main() -> None:
    t_all = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    proto_src = REPO_ROOT / "docs/research/20261227-k2s2a-uv-mask-and-slope-covariance-bistro.md"
    proto_snap = REPORT_DIR / "preregistered_protocol.md"
    if not proto_snap.is_file():
        proto_snap.write_bytes(proto_src.read_bytes())

    bistro_s2a_dir = PROBE_DIR / "bistro_slots_s2a"
    uv_cache_dir = bistro_s2a_dir / "uv_masks"
    meta_dir = bistro_s2a_dir / "meta"
    sheets_dir = REPORT_DIR / "contact_sheets_bistro_s2a"
    for cfg_k in S2A_CONFIG_SPECS:
        (bistro_s2a_dir / cfg_k).mkdir(parents=True, exist_ok=True)
    for d in (uv_cache_dir, meta_dir, sheets_dir):
        d.mkdir(parents=True, exist_ok=True)

    scene = UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    gltf_sha = s2a.sha256_file(paths.BISTRO_GLTF_PATH)
    mat_meshes, im_bindings = s2a.build_gltf_uv_raster_index(scene)

    print("[Part 0] Verifying NREF-1 non-regression & Bistro glTF <-> GEOM554 UV parity...", flush=True)
    part0 = verify_part0_nref1_and_geom554_uv_parity(scene, mat_meshes, im_bindings)

    k1sg_prev = json.loads(K1SG_DECISION_PATH.read_text("utf-8"))
    step1_dec = json.loads(STEP1_DECISION_PATH.read_text("utf-8"))
    step1_pb = step1_dec["part_b_bistro_whole_scene_k1sg2"]
    step1_bistro_dir = STEP1_PROBE_DIR / "bistro_slots"

    mat_table_blob = K1SG_BINDINGS_PATH.read_bytes()
    mat_descriptors = decode_bistro_material_bindings_independent(mat_table_blob)
    md_by_idx = {int(d["mat_index"]): d for d in mat_descriptors}
    assert len(md_by_idx) == 254

    # 1. Exact K1-SG multi-workflow slot liveness + paired cutout alpha propagation
    img_roles: dict[int, set[str]] = {}
    img_needs_alpha: dict[int, bool] = {}
    img_nm_needs_gloss: dict[int, bool] = {}
    img_mr_needs_gloss_a: dict[int, bool] = {}
    img_mr_needs_orm_gb: dict[int, bool] = {}
    img_paired_cutout_bc: dict[int, int] = {}

    for md in mat_descriptors:
        sl = md["slots"]
        wf = md["workflow"]
        is_cut = md["alpha_mode"] in ("MASK", "BLEND") and "bc" in sl
        for slot_k, im_i in sl.items():
            if slot_k not in ("bc", "nm", "mr", "oc"):
                continue
            img_roles.setdefault(im_i, set()).add(slot_k)
            if slot_k == "bc" and is_cut:
                img_needs_alpha[im_i] = True
            if slot_k == "nm" and wf == "ddna":
                img_nm_needs_gloss[im_i] = True
            if slot_k == "mr" and wf == "specular_glossiness":
                img_mr_needs_gloss_a[im_i] = True
            if slot_k == "mr" and wf == "metallic_roughness":
                img_mr_needs_orm_gb[im_i] = True
            if is_cut and slot_k != "bc":
                img_paired_cutout_bc[im_i] = int(sl["bc"])

    svbrdf_img_ids = sorted(img_roles.keys())
    assert len(svbrdf_img_ids) == 329

    cutout_bc_alphas: dict[int, np.ndarray] = {}
    for bc_im_i in sorted(set(img_paired_cutout_bc.values())):
        fpath = scene.base_dir / scene.gltf["images"][bc_im_i]["uri"]
        with Image.open(fpath) as im:
            a_ch = np.asarray(im.convert("RGBA"))[..., 3]
        if int(a_ch.min()) < 245:
            sh, sw = a_ch.shape
            if max(sh, sw) > 1024:
                sc = 1024.0 / float(max(sh, sw))
                a_ch = cv2.resize(a_ch, (int(round(sw * sc)), int(round(sh * sc))), interpolation=cv2.INTER_NEAREST)
            cutout_bc_alphas[bc_im_i] = a_ch.copy()

    # Load Step-1 per-slot metadata so we can verify & reuse precomputed Direct-JXL packets byte-for-byte
    step1_slot_meta: dict[int, dict] = {
        im_i: json.loads((step1_bistro_dir / "meta" / f"im_{im_i:03d}.json").read_text("utf-8"))
        for im_i in svbrdf_img_ids
    }

    # 2. Rasterize & cache all 329 conservative mesh-active UV masks `M_uv`
    t_uv0 = time.perf_counter()
    print("[Part 1A] Rasterizing conservative mesh-active UV occupancy masks for all 329 SVBRDF slots...", flush=True)
    uv_occ_by_im: dict[int, float] = {}
    for idx_u, im_i in enumerate(svbrdf_img_ids, 1):
        s1m = step1_slot_meta[im_i]
        H, W = int(s1m["H"]), int(s1m["W"])
        uv_p = uv_cache_dir / f"uv_{im_i:03d}.npz"
        need_build = True
        if uv_p.is_file():
            with np.load(uv_p) as z:
                if (
                    "uv_raster_ver" in z
                    and int(z["uv_raster_ver"]) == s2a.UV_RASTERIZER_VERSION
                    and str(z["gltf_sha"]) == gltf_sha
                    and tuple(z["shape"]) == (H, W)
                ):
                    uv_occ_by_im[im_i] = float(z["occ"])
                    need_build = False
        if need_build:
            m_uv = s2a.rasterize_slot_uv_mask_from_gltf(im_i, H, W, mat_meshes, im_bindings)
            occ = float(m_uv.mean())
            uv_occ_by_im[im_i] = occ
            np.savez_compressed(
                uv_p,
                uv_raster_ver=np.int32(s2a.UV_RASTERIZER_VERSION),
                gltf_sha=gltf_sha,
                shape=np.array([H, W], dtype=np.int32),
                occ=np.float64(occ),
                packed_bits=np.packbits(m_uv),
            )
    n_partial_uv = sum(1 for v in uv_occ_by_im.values() if v < 0.98)
    print(
        f"  UV masks ready in {time.perf_counter()-t_uv0:.1f}s: {n_partial_uv}/329 partial-UV slots (<98% occupancy), "
        f"mean partial occupancy = {np.mean([v for v in uv_occ_by_im.values() if v < 0.98])*100:.1f}%",
        flush=True,
    )

    def _load_cached_uv_mask(im_i: int, H: int, W: int) -> np.ndarray:
        with np.load(uv_cache_dir / f"uv_{im_i:03d}.npz") as z:
            bits = np.unpackbits(z["packed_bits"])[: H * W]
        return bits.reshape(H, W).astype(bool)

    # Pre-rasterize bit-packed per-material active UV masks for all 15 audited materials, then release mesh buffers!
    mat_uv_packed_cache: dict[int, tuple[int, int, np.ndarray]] = {}
    for w_list in (step1_pb["evaluated_12_windows"], step1_pb["additional_edge_case_windows"]):
        for row in w_list:
            mi_w = int(row["mat_index"])
            if mi_w not in mat_uv_packed_cache:
                He_w, We_w = md_by_idx[mi_w]["display_hw_svbrdf"]
                m_raw = s2a.rasterize_material_uv_mask_from_gltf(mi_w, He_w, We_w, mat_meshes, scene)
                mat_uv_packed_cache[mi_w] = (He_w, We_w, np.packbits(m_raw))
                del m_raw
    del mat_meshes, im_bindings
    if hasattr(scene, "buffers") and isinstance(scene.buffers, list):
        scene.buffers.clear()
    gc.collect()

    # 3. Compress ALL 329 unique SVBRDF slots across all 4 Stage-2A ablation configurations!
    codec_sha = s2a.sha256_file(PROBE_DIR / "codec_s2a.py")
    t_enc0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="wk_s2a_") as tmp_b:
        wdir = Path(tmp_b)

        def _compress_slot_s2a(im_i: int) -> dict:
            meta_p = meta_dir / f"im_{im_i:03d}.json"
            pkt_paths = {cfg_k: bistro_s2a_dir / cfg_k / f"im_{im_i:03d}.oegbs2a" for cfg_k in S2A_CONFIG_SPECS}
            prev_mc = json.loads(meta_p.read_text("utf-8")) if meta_p.is_file() else {}
            if (
                prev_mc.get("codec_s2a_sha256") == codec_sha
                and prev_mc.get("uv_raster_ver") == s2a.UV_RASTERIZER_VERSION
                and prev_mc.get("gltf_sha256") == gltf_sha
                and all(
                    k in prev_mc.get("packets", {})
                    and pkt_paths[k].is_file()
                    and prev_mc["packets"][k]["total_bytes"] == pkt_paths[k].stat().st_size
                    for k in S2A_CONFIG_SPECS
                )
            ):
                return prev_mc

            s1m = step1_slot_meta[im_i]
            uri = s1m["uri"]
            with Image.open(scene.base_dir / uri) as pil_im:
                rgba = np.asarray(pil_im.convert("RGBA"))
            H, W, _ = rgba.shape
            roles = img_roles[im_i]

            if "nm" in roles:
                role_code = s2a.ROLE_NM
                primary = rgba[..., 0:2].copy()
                aux = rgba[..., 3].copy() if img_nm_needs_gloss.get(im_i, False) else None
            elif "mr" in roles and "bc" not in roles:
                if img_mr_needs_orm_gb.get(im_i, False):
                    role_code = s2a.ROLE_MR_ORM
                    primary = rgba[..., 1:3].copy()
                    aux = None
                else:
                    is_grey = bool(np.array_equal(rgba[..., 0], rgba[..., 1]) and np.array_equal(rgba[..., 0], rgba[..., 2]))
                    if is_grey:
                        role_code = s2a.ROLE_MR_GREY
                        primary = rgba[..., 0:1].copy()
                    else:
                        role_code = s2a.ROLE_MR_RGB
                        primary = rgba[..., 0:3].copy()
                    aux = rgba[..., 3].copy() if img_mr_needs_gloss_a.get(im_i, False) else None
            else:
                role_code = s2a.ROLE_BC
                primary = rgba[..., 0:3].copy()
                need_a = bool(img_needs_alpha.get(im_i, False) and int(rgba[..., 3].min()) < 255)
                aux = rgba[..., 3].copy() if need_a else None

            m_uv = _load_cached_uv_mask(im_i, H, W)
            paired_cut_a = cutout_bc_alphas.get(img_paired_cutout_bc.get(im_i, -1))

            # Load & verify Step-1 Direct-JXL reference packets (`direct_target` & `direct_hq`)
            s1_dir_pkts: dict[str, tuple[bytes, dict]] = {}
            for s1_dk in ("direct_target", "direct_hq"):
                raw_d = (step1_bistro_dir / s1_dk / f"im_{im_i:03d}.oegbs3").read_bytes()
                info_d = s1m["packets"][s1_dk]
                assert len(raw_d) == info_d["total_bytes"] and s2a.sha256_bytes(raw_d) == info_d["sha256"]
                s1_dir_pkts[s1_dk] = (raw_d, {k: v for k, v in info_d.items() if k not in ("crc32", "sha256")})

            prev_pkts = (
                prev_mc.get("packets", {})
                if (
                    prev_mc.get("gltf_sha256") == gltf_sha
                    and prev_mc.get("codec_s2a_sha256") == codec_sha
                    and prev_mc.get("uv_raster_ver") == s2a.UV_RASTERIZER_VERSION
                )
                else {}
            )
            packets_out = {}
            for cfg_k, spec in S2A_CONFIG_SPECS.items():
                if (
                    cfg_k in prev_pkts
                    and pkt_paths[cfg_k].is_file()
                    and pkt_paths[cfg_k].stat().st_size == prev_pkts[cfg_k]["total_bytes"]
                    and s2a.sha256_file(pkt_paths[cfg_k]) == prev_pkts[cfg_k]["sha256"]
                ):
                    packets_out[cfg_k] = prev_pkts[cfg_k]
                    continue
                if (
                    cfg_k == "s2a_uv_only_hq"
                    and "s2a_joint_hq" in prev_pkts
                    and prev_pkts["s2a_joint_hq"]["mode"] != 4
                    and pkt_paths["s2a_joint_hq"].is_file()
                ):
                    jb = pkt_paths["s2a_joint_hq"].read_bytes()
                    assert s2a.sha256_bytes(jb) == prev_pkts["s2a_joint_hq"]["sha256"]
                    pkt_paths[cfg_k].write_bytes(jb)
                    packets_out[cfg_k] = dict(prev_pkts["s2a_joint_hq"])
                    continue

                pkt_b, led_b = s2a.encode_bs2a_multimodal_slot_packet(
                    primary,
                    aux,
                    paired_cut_a,
                    role_code,
                    wdir,
                    f"im{im_i:03d}_{cfg_k}",
                    d_direct=spec["d_direct"],
                    d_meso=spec["d_meso"],
                    d_stat=spec["d_stat"],
                    d_hair=spec["d_hair"],
                    m_uv=m_uv,
                    enable_uv_purification=spec["enable_uv_purification"],
                    enable_slope_cov2x2=spec["enable_slope_cov2x2"],
                    direct_packet_precomputed=s1_dir_pkts[spec["step1_direct_dir"]],
                )
                pkt_paths[cfg_k].write_bytes(pkt_b)
                packets_out[cfg_k] = {
                    **led_b,
                    "crc32": s2a.crc32_u32(pkt_b),
                    "sha256": s2a.sha256_bytes(pkt_b),
                }

            rec = {
                "codec_s2a_sha256": codec_sha,
                "uv_raster_ver": s2a.UV_RASTERIZER_VERSION,
                "gltf_sha256": gltf_sha,
                "im_i": im_i,
                "uri": uri,
                "category": s1m["category"],
                "slot_role": s1m["slot_role"],
                "role_code": int(role_code),
                "H": H,
                "W": W,
                "mesh_uv_occupancy": round(float(m_uv.mean()), 6),
                "step1_reference_bytes": {
                    "direct_hq": s1m["packets"]["direct_hq"]["total_bytes"],
                    "mm_hq": s1m["packets"]["mm_hq"]["total_bytes"],
                    "direct_target": s1m["packets"]["direct_target"]["total_bytes"],
                    "mm_target": s1m["packets"]["mm_target"]["total_bytes"],
                },
                "packets": packets_out,
            }
            meta_p.write_text(json.dumps(rec, indent=2), encoding="utf-8", newline="\n")
            del rgba, primary, aux, m_uv
            return rec

        slot_records: list[dict] = []
        with ThreadPoolExecutor(max_workers=2) as ex:
            for done_i, r in enumerate(ex.map(_compress_slot_s2a, svbrdf_img_ids), 1):
                slot_records.append(r)
                if done_i % 25 == 0:
                    gc.collect()
                if done_i % 35 == 0 or done_i == len(svbrdf_img_ids):
                    print(
                        f"  [Part 1B] Compressed {done_i}/{len(svbrdf_img_ids)} Bistro slots across 5 S2A configs ({time.perf_counter()-t_enc0:.1f}s)",
                        flush=True,
                    )

    slot_by_id = {r["im_i"]: r for r in slot_records}
    cutout_bc_alphas.clear()
    gc.collect()

    # 4. Build & verify `.oegidx` whole-scene slot directories & byte ledgers across all 4 Stage-2A configs!
    denom_sv64 = int(k1sg_prev["scene_scope"]["logical_display_texels_svbrdf_default64"])
    denom_sv1 = int(k1sg_prev["scene_scope"]["logical_display_texels_svbrdf_min1"])
    denom_all = int(k1sg_prev["scene_scope"]["logical_display_texels_all_default64"])
    target_0p25_bytes = int(round(0.25 * denom_sv64 / 8.0))  # 32,843,392 B
    k1sg_zstd_b = int(k1sg_prev["whole_scene_svbrdf_base_byte_ledgers"]["Slot_Online_SG2MR_Zstd3"]["B_total_bytes"])
    k1sg_jxl1_b = int(k1sg_prev["whole_scene_svbrdf_base_byte_ledgers"]["Slot_Online_SG2MR_LibJXL_d1"]["B_total_bytes"])
    m9_exp_b = int(k1sg_prev["whole_scene_svbrdf_base_byte_ledgers"]["M9_Expanded_Zstd3"]["B_total_bytes"])

    configs_summary = {}
    for cfg_k, spec in S2A_CONFIG_SPECS.items():
        offset = 0
        idx_entries = []
        by_cat = Counter()
        by_role = Counter()
        by_mode = Counter()
        by_mode_bytes = Counter()
        by_reason = Counter()
        for im_i in svbrdf_img_ids:
            r = slot_by_id[im_i]
            pk_info = r["packets"][cfg_k]
            disk_p = bistro_s2a_dir / cfg_k / f"im_{im_i:03d}.oegbs2a"
            disk_sz = disk_p.stat().st_size
            assert disk_sz == pk_info["total_bytes"]
            # Enforce slot-wise byte non-inferiority vs same-tier Direct-JXL!
            dir_ref_sz = r["step1_reference_bytes"][spec["step1_direct_dir"]]
            assert disk_sz <= dir_ref_sz, f"Slot {im_i} {cfg_k} exceeded Direct-JXL ({disk_sz} > {dir_ref_sz})"
            idx_entries.append((im_i, offset, disk_sz, pk_info["crc32"]))
            offset += disk_sz
            by_cat[r["category"]] += disk_sz
            by_role[r["slot_role"]] += disk_sz
            m_lbl = f"mode{pk_info['mode']}_{pk_info['mode_name']}"
            by_mode[m_lbl] += 1
            by_mode_bytes[m_lbl] += disk_sz
            by_reason[pk_info.get("reason", "direct")] += 1

        idx_blob = s2a.pack_bistro_slot_index(idx_entries)
        idx_path = bistro_s2a_dir / f"bistro_{cfg_k}.oegidx"
        idx_path.write_bytes(idx_blob)
        parsed_idx = s2a.unpack_bistro_slot_index(idx_path.read_bytes())
        assert len(parsed_idx) == 329

        slot_payload_b = offset
        header_index_b = len(mat_table_blob) + len(idx_blob)
        total_b = header_index_b + slot_payload_b
        s1_dir_total = step1_pb["whole_scene_configurations"][spec["step1_direct_dir"]]["B_total_bytes"]
        s1_mm_key = "mm_target" if spec["tier"] == "target" else "mm_hq"
        s1_mm_total = step1_pb["whole_scene_configurations"][s1_mm_key]["B_total_bytes"]

        per_mat_cold_b = [
            sum(slot_by_id[im_i]["packets"][cfg_k]["total_bytes"] for k, im_i in md["slots"].items() if k in ("bc", "nm", "mr", "oc"))
            for md in mat_descriptors
        ]
        configs_summary[cfg_k] = {
            "B_material_bindings_oegbsg_bytes": len(mat_table_blob),
            "B_slot_directory_oegidx_bytes": len(idx_blob),
            "B_index_and_header_total_bytes": header_index_b,
            "B_slot_packets_total_bytes": slot_payload_b,
            "B_total_bytes": total_b,
            "B_total_megabytes": round(total_b / 1e6, 3),
            "bpp_vs_svbrdf_display_1051M": round(8.0 * total_b / denom_sv64, 6),
            "bpp_vs_svbrdf_min1_1051M": round(8.0 * total_b / denom_sv1, 6),
            "bpp_vs_all_display_1058M": round(8.0 * total_b / denom_all, 6),
            "meets_le_0p50_bpp_svbrdf": bool(total_b <= int(round(0.50 * denom_sv64 / 8.0))),
            "meets_le_0p25_bpp_svbrdf": bool(total_b <= target_0p25_bytes),
            "margin_below_0p25_bpp_bytes": target_0p25_bytes - total_b,
            "net_savings_vs_same_tier_direct_bytes": s1_dir_total - total_b,
            "net_savings_vs_step1_mm_bytes": s1_mm_total - total_b,
            "reduction_ratio_vs_K1SG_JXL_d1": round(k1sg_jxl1_b / total_b, 4),
            "reduction_ratio_vs_K1SG_Slot_Zstd3": round(k1sg_zstd_b / total_b, 4),
            "reduction_ratio_vs_M9_Expanded_Zstd3": round(m9_exp_b / total_b, 4),
            "bytes_by_category": dict(by_cat),
            "bytes_by_slot_role": dict(by_role),
            "slot_count_by_router_mode": dict(by_mode),
            "slot_bytes_by_router_mode": dict(by_mode_bytes),
            "router_reason_counts": dict(by_reason),
            "material_whole_slot_cold_read_bytes": {
                "p50": int(np.median(per_mat_cold_b)),
                "p95": int(np.percentile(per_mat_cold_b, 95.0)),
                "max": int(np.max(per_mat_cold_b)),
            },
        }
        print(
            f"  [Whole-Scene {cfg_k:20s}] B_total = {total_b:,} B ({total_b/1e6:.3f} MB) | "
            f"SVBRDF bpp = {configs_summary[cfg_k]['bpp_vs_svbrdf_display_1051M']:.6f} | "
            f"All-display bpp = {configs_summary[cfg_k]['bpp_vs_all_display_1058M']:.6f} | "
            f"<=0.25bpp: {configs_summary[cfg_k]['meets_le_0p25_bpp_svbrdf']} "
            f"(saved {(s1_mm_total-total_b)/1e6:+.3f} MB vs Step1 MM)",
            flush=True,
        )

    # 5. Full 15-Window Zero-Source Dual-Aperture Rendering & Physical Audit!
    eval_windows: list[tuple[str, int]] = [
        (row["stratum"], int(row["mat_index"])) for row in step1_pb["evaluated_12_windows"]
    ]
    extra_edge_windows: list[tuple[str, int]] = [
        (row["stratum"], int(row["mat_index"])) for row in step1_pb["additional_edge_case_windows"]
    ]
    all_audit_windows = eval_windows + extra_edge_windows
    assert len(eval_windows) == 12 and len(all_audit_windows) == 15

    # Carry forward Step-1 audited window metrics for `direct_hq`, `mm_hq`, `direct_target`, `mm_target`
    s1_win_by_mi = {
        int(w["mat_index"]): w
        for w in (step1_pb["evaluated_12_windows"] + step1_pb["additional_edge_case_windows"])
    }

    eval_img_ids = sorted({
        im_i
        for _, mi in all_audit_windows
        for k, im_i in md_by_idx[mi]["slots"].items()
        if k in ("bc", "nm", "mr", "oc")
    })

    gabor_bank = _build_log_gabor_bank(512, 512, n_scales=4, n_orient=4)
    act_all = np.ones((512, 512), dtype=bool)
    halo_seams_passed = 0
    halo_seams_total = 0

    idx_maps_s2a: dict[str, dict[int, dict]] = {}
    halo_checked_shas: dict[str, int] = {}
    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="wk_s2adec_") as tmp_d:
        ddir = Path(tmp_d)
        for cfg_k in S2A_CONFIG_SPECS:
            idx_list = s2a.unpack_bistro_slot_index((bistro_s2a_dir / f"bistro_{cfg_k}.oegidx").read_bytes())
            idx_maps_s2a[cfg_k] = {e["im_id"]: e for e in idx_list}
            for im_i in svbrdf_img_ids:
                pk_meta = slot_by_id[im_i]["packets"][cfg_k]
                if pk_meta["mode"] not in (0, 2, 4):
                    continue
                pkt_b = (bistro_s2a_dir / cfg_k / f"im_{im_i:03d}.oegbs2a").read_bytes()
                assert len(pkt_b) == idx_maps_s2a[cfg_k][im_i]["length"]
                assert s2a.crc32_u32(pkt_b) == idx_maps_s2a[cfg_k][im_i]["crc32"]
                pk_sha = pk_meta["sha256"]
                if pk_sha in halo_checked_shas:
                    sc = halo_checked_shas[pk_sha]
                    halo_seams_total += sc
                    halo_seams_passed += sc
                    del pkt_b
                    continue
                ctx = s2a.DecodedBs2aSlotContext(pkt_b, ddir, f"{cfg_k}_halo_im{im_i}")
                del pkt_b
                if ctx.mode in (0, 2, 4) and ctx.H >= 512 and ctx.W >= 512:
                    macros = []
                    for ox, oy in s2a.MACRO_ORIGINS_512:
                        pm, am = ctx.eval_window_u8(ox - 16, oy - 16, 288, 288)
                        macros.append(pm if am is None else np.concatenate([pm, am[..., None]], axis=-1))
                    _, ha = s2a.verify_and_stitch_4macro288(macros)
                    assert ha["passed"], f"Halo seam failure on slot {im_i} ({cfg_k}): {ha}"
                    halo_checked_shas[pk_sha] = ha["seams_checked"]
                    halo_seams_total += ha["seams_checked"]
                    halo_seams_passed += ha["seams_checked"]
                    del macros
                else:
                    halo_checked_shas[pk_sha] = 0
                del ctx
                if len(halo_checked_shas) % 16 == 0:
                    gc.collect()
        gc.collect()

        def _get_material_uv_mask(mi: int, He: int, We: int) -> np.ndarray:
            ch_h, ch_w, pbits = mat_uv_packed_cache[mi]
            assert (ch_h, ch_w) == (He, We)
            return np.unpackbits(pbits)[: He * We].reshape(He, We).astype(bool)

        def _audit_material_crop(
            stratum: str,
            mi: int,
            y0: int,
            x0: int,
            save_sheet: bool,
            sheet_tag: str,
        ) -> dict:
            md_dec = md_by_idx[mi]
            He, We = md_dec["display_hw_svbrdf"]
            # Build true per-material active UV mask strictly from material `mi`'s own 3D mesh primitives!
            m_uv_disp = _get_material_uv_mask(mi, He, We)
            bc_or_first_im = md_dec["slots"].get("bc") or next(
                im_k for k, im_k in md_dec["slots"].items() if k in ("bc", "nm", "mr", "oc")
            )
            s_meta = slot_by_id[bc_or_first_im]
            m_uv_slot = _load_cached_uv_mask(bc_or_first_im, s_meta["H"], s_meta["W"])
            if (s_meta["H"], s_meta["W"]) != (He, We):
                m_uv_slot_disp = cv2.resize(m_uv_slot.astype(np.uint8), (We, He), interpolation=cv2.INTER_NEAREST) > 0
            else:
                m_uv_slot_disp = m_uv_slot
            slot_union_win_frac = float(np.mean(m_uv_slot_disp[y0 : y0 + 512, x0 : x0 + 512]))
            m_uv_win = m_uv_disp[y0 : y0 + 512, x0 : x0 + 512].copy()
            del m_uv_disp, m_uv_slot, m_uv_slot_disp
            gc.collect()
            if m_uv_win.shape != (512, 512):
                pad_m = np.ones((512, 512), dtype=bool)
                pad_m[: m_uv_win.shape[0], : m_uv_win.shape[1]] = m_uv_win
                m_uv_win = pad_m
            uv_win_frac = float(np.mean(m_uv_win))
            has_active_uv_in_win = int(np.count_nonzero(m_uv_win)) >= 64

            gt_maps = _load_bistro_canonical_gt_crop(scene, md_dec, y0=y0, x0=x0)
            gt_ldr, gt_tm30, gt_graz = render_10probe_ldr(gt_maps, gt_maps["aux"])
            gt_lock, _ = extract_phase_lock_mask(gt_maps, uv_active=act_all)
            gt_stoch = act_all & (~gt_lock)
            if int(np.count_nonzero(gt_stoch)) < 64:
                gt_stoch = act_all
            gt_feats = _extract_multiscale_texture_features(gt_maps, gabor_bank)

            mat_im_ids = sorted({im_i for k, im_i in md_dec["slots"].items() if k in ("bc", "nm", "mr", "oc")})
            per_cfg = {}
            ldrs = {"GT Canonical f32": gt_ldr}

            # Always decode BOTH Direct_Target (`d=5.5`) and Step-1 `mm_target` so all 15+3 windows have complete side-by-side baselines!
            ref_cfgs_to_decode = [
                ("direct_target", step1_bistro_dir / "direct_target", ".oegbs3"),
                ("step1_mm_target", step1_bistro_dir / "mm_target", ".oegbs3"),
            ]

            for ref_name, ref_folder, ext_s in ref_cfgs_to_decode:
                mat_slots_r: dict[int, dict[str, np.ndarray]] = {}
                for im_i in mat_im_ids:
                    pkt_r = (ref_folder / f"im_{im_i:03d}{ext_s}").read_bytes()
                    ctx_r = c3.DecodedBs3SlotContext(pkt_r, ddir, f"ref_{ref_name}_{mi}_{im_i}_{y0}_{x0}")
                    mat_slots_r[im_i] = ctx_r.decode_full_slot_dict()
                    del ctx_r
                c_maps_r = _eval_bistro_crop_maps(
                    md_dec, mat_slots_r, y0, x0, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                del mat_slots_r
                c_ldr_r, c_tm30_r, c_graz_r = render_10probe_ldr(c_maps_r, c_maps_r["aux"])
                p_all = []
                p_uv = []
                for p_i in range(10):
                    emap, m_e, _ = flip_evaluator.evaluate(
                        gt_ldr[p_i], c_ldr_r[p_i], "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True, parameters={"ppd": 67.0}
                    )
                    p_all.append(float(m_e))
                    p_uv.append(float(np.mean(emap[m_uv_win])) if has_active_uv_in_win else None)
                r_swd = float(_sliced_wasserstein_with_spatial_tags(gt_tm30, c_tm30_r, act_all, macro_tile=128))
                r_swd_uv = (
                    float(_sliced_wasserstein_with_spatial_tags(gt_tm30, c_tm30_r, m_uv_win, macro_tile=128))
                    if has_active_uv_in_win
                    else None
                )
                g_w1 = float(_eval_macro_tile_w1(gt_graz, c_graz_r, act_all, macro_tile=128, percentile=95.0))
                s1_key = "direct_target" if ref_name == "direct_target" else "mm_target"
                slot_b_r = sum(
                    slot_by_id[im_i]["step1_reference_bytes"][s1_key]
                    for k, im_i in md_dec["slots"].items()
                    if k in ("bc", "nm", "mr", "oc")
                )
                eq_bpp_r = round(8.0 * slot_b_r / float(He * We), 6)
                ldrs[f"{ref_name} ({eq_bpp_r:.3f}bpp)"] = c_ldr_r
                per_cfg[ref_name] = {
                    "bound_slot_packets_bytes": slot_b_r,
                    "material_unshared_bpp": eq_bpp_r,
                    "flip_ordinary_mean": round(float(np.mean([p_all[i] for i in (6, 7, 8)])), 6),
                    "flip_specular_mean": round(float(np.mean([p_all[i] for i in range(6)])), 6),
                    "flip_grazing82": round(p_all[9], 6),
                    "flip_all10_mean": round(float(np.mean(p_all)), 6),
                    "render_10probe_swd": round(r_swd, 6),
                    "grazing_82_spec_w1": round(g_w1, 6),
                    "active_uv_flip_ordinary_mean": round(float(np.mean([p_uv[i] for i in (6, 7, 8)])), 6) if has_active_uv_in_win else None,
                    "active_uv_flip_grazing82": round(float(p_uv[9]), 6) if has_active_uv_in_win else None,
                    "active_uv_render_10probe_swd": round(r_swd_uv, 6) if r_swd_uv is not None else None,
                }
                del c_maps_r, c_tm30_r, c_graz_r

            for cfg_k in S2A_CONFIG_SPECS:
                idx_map = idx_maps_s2a[cfg_k]
                mat_slots_cfg: dict[int, dict[str, np.ndarray]] = {}
                for im_i in mat_im_ids:
                    pkt_b = (bistro_s2a_dir / cfg_k / f"im_{im_i:03d}.oegbs2a").read_bytes()
                    assert len(pkt_b) == idx_map[im_i]["length"] and s2a.crc32_u32(pkt_b) == idx_map[im_i]["crc32"]
                    ctx = s2a.DecodedBs2aSlotContext(pkt_b, ddir, f"w_{mi}_{cfg_k}_im{im_i}_{y0}_{x0}")
                    mat_slots_cfg[im_i] = ctx.decode_full_slot_dict()
                    del ctx

                c_maps = _eval_bistro_crop_maps(
                    md_dec, mat_slots_cfg, y0, x0, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                del mat_slots_cfg
                gc.collect()
                c_ldr, c_tm30, c_graz = render_10probe_ldr(c_maps, c_maps["aux"])

                p_means = []
                p_uv_means = []
                for p_i in range(10):
                    emap, m_e, _ = flip_evaluator.evaluate(
                        gt_ldr[p_i], c_ldr[p_i], "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True, parameters={"ppd": 67.0}
                    )
                    p_means.append(float(m_e))
                    p_uv_means.append(float(np.mean(emap[m_uv_win])) if has_active_uv_in_win else None)

                r_swd = float(_sliced_wasserstein_with_spatial_tags(gt_tm30, c_tm30, act_all, macro_tile=128))
                r_swd_uv = (
                    float(_sliced_wasserstein_with_spatial_tags(gt_tm30, c_tm30, m_uv_win, macro_tile=128))
                    if has_active_uv_in_win
                    else None
                )
                g_w1 = float(_eval_macro_tile_w1(gt_graz, c_graz, act_all, macro_tile=128, percentile=95.0))
                c_feats = _extract_multiscale_texture_features(c_maps, gabor_bank)
                p_swd = float(_sliced_wasserstein_with_spatial_tags(gt_feats, c_feats, gt_stoch, macro_tile=128))
                psd = _eval_2d_psd_diagnostics(gt_maps, c_maps, gt_stoch)
                jv3 = evaluate_svbrdf_judge_v3(gt_maps, c_maps, uv_active=m_uv_win if has_active_uv_in_win else None)
                del c_maps, c_tm30, c_graz, c_feats

                slot_b = sum(
                    slot_by_id[im_i]["packets"][cfg_k]["total_bytes"]
                    for k, im_i in md_dec["slots"].items()
                    if k in ("bc", "nm", "mr", "oc")
                )
                slot_modes = {
                    k: slot_by_id[im_i]["packets"][cfg_k]["mode_name"]
                    for k, im_i in md_dec["slots"].items()
                    if k in ("bc", "nm", "mr", "oc")
                }
                mat_equiv_bpp = round(8.0 * slot_b / float(He * We), 6)
                if cfg_k in ("s2a_uv_only_target", "s2a_cov_only_target", "s2a_joint_target"):
                    ldrs[f"{cfg_k} ({mat_equiv_bpp:.3f}bpp)"] = c_ldr
                per_cfg[cfg_k] = {
                    "bound_slot_packets_bytes": slot_b,
                    "material_unshared_bpp": mat_equiv_bpp,
                    "slot_modes": slot_modes,
                    "flip_ordinary_mean": round(float(np.mean([p_means[i] for i in (6, 7, 8)])), 6),
                    "flip_specular_mean": round(float(np.mean([p_means[i] for i in range(6)])), 6),
                    "flip_grazing82": round(p_means[9], 6),
                    "flip_all10_mean": round(float(np.mean(p_means)), 6),
                    "render_10probe_swd": round(r_swd, 6),
                    "grazing_82_spec_w1": round(g_w1, 6),
                    "stoch_multiscale_swd": round(p_swd, 6),
                    "psd_radial_hf_rolloff_db": psd["psd_radial_hf_rolloff_db"],
                    "psd_checkerboard_spike_ratio": psd["psd_checkerboard_spike_ratio"],
                    "lean_eff_cov_rel_err": jv3["G3_physical_brdf"]["lean_eff_cov_rel_err"],
                    "dielectric_metal_leak_p99_f0_guard": jv3["G3_physical_brdf"]["dielectric_metal_leak_p99"],
                    "active_uv_flip_ordinary_mean": round(float(np.mean([p_uv_means[i] for i in (6, 7, 8)])), 6) if has_active_uv_in_win else None,
                    "active_uv_flip_grazing82": round(float(p_uv_means[9]), 6) if has_active_uv_in_win else None,
                    "active_uv_render_10probe_swd": round(r_swd_uv, 6) if r_swd_uv is not None else None,
                }

            sheet_rel = None
            if save_sheet:
                sp = sheets_dir / f"bistro_s2a_mat{mi:03d}_{sheet_tag}_comparison.png"
                save_k2b_contact_sheet(sp, f"S2A_mat{mi}_{md_dec['name']}_{sheet_tag}", list(ldrs.items()))
                sheet_rel = sp.relative_to(REPO_ROOT).as_posix()

            del gt_maps, gt_ldr, gt_tm30, gt_graz, gt_feats, ldrs
            gc.collect()
            return {
                "stratum": stratum,
                "mat_index": mi,
                "name": md_dec["name"],
                "workflow": md_dec["workflow"],
                "display_hw": md_dec["display_hw_svbrdf"],
                "crop_origin_yx": [y0, x0],
                "window_active_uv_frac": round(uv_win_frac, 4),
                "slot_union_window_active_uv_frac": round(slot_union_win_frac, 4),
                "slots": md_dec["slots"],
                "contact_sheet": sheet_rel,
                "evaluations": per_cfg,
            }

        window_rows = []
        extra_window_rows = []
        active_uv_tile_supplements = []
        sheet_mats = {202, 8, 19, 5, 129, 75, 32, 28, 0}

        for idx_w, (stratum, mi) in enumerate(all_audit_windows, 1):
            is_primary_12 = idx_w <= 12
            print(f"  [Part 2 Eval {idx_w}/15] Auditing Bistro mat {mi} ({md_by_idx[mi]['name']}, {stratum})...", flush=True)
            row_obj = _audit_material_crop(stratum, mi, 0, 0, save_sheet=(mi in sheet_mats), sheet_tag=stratum)
            if is_primary_12:
                window_rows.append(row_obj)
            else:
                extra_window_rows.append(row_obj)

            dt_e = row_obj["evaluations"]["direct_target"]
            jt_e = row_obj["evaluations"]["s2a_joint_target"]
            print(
                f"    mat {mi:3d} (uv_win={row_obj['window_active_uv_frac']*100:5.1f}%) | "
                f"Direct_Target: ord={dt_e['flip_ordinary_mean']:.4f} g82={dt_e['flip_grazing82']:.4f} rSWD={dt_e['render_10probe_swd']:.5f} | "
                f"S2A_Joint: ord={jt_e['flip_ordinary_mean']:.4f} g82={jt_e['flip_grazing82']:.4f} rSWD={jt_e['render_10probe_swd']:.5f} "
                f"modes={jt_e['slot_modes']}",
                flush=True,
            )

            # If [0:512, 0:512] happens to have < 10% active mesh UV triangles for material `mi`,
            # also evaluate material `mi`'s highest-M_uv-occupancy 512x512 active mesh tile!
            if row_obj["window_active_uv_frac"] < 0.10:
                He_m, We_m = md_by_idx[mi]["display_hw_svbrdf"]
                m_uv_full = _get_material_uv_mask(mi, He_m, We_m)
                best_tiles = s2a._select_active_uv_check_tiles(m_uv_full, He_m, We_m, max_tiles=1)
                del m_uv_full
                gc.collect()
                by0, bx0, _, _ = best_tiles[0]
                if (by0, bx0) != (0, 0):
                    print(f"    -> Supplementing mat {mi} active-UV tile at y0={by0}, x0={bx0}...", flush=True)
                    sup_row = _audit_material_crop(
                        f"{stratum}_max_active_uv_tile", mi, by0, bx0, save_sheet=True, sheet_tag=f"active_uv_y{by0}_x{bx0}"
                    )
                    active_uv_tile_supplements.append(sup_row)

        print("[Part 3] Running mat 202 (4K Cobblestone) Mip 1..3 Mapsynth trace_mips.wgsl Grazing82 & Roughness audit...", flush=True)
        cobble_mip_audit = run_cobblestone_mip_chain_audit(scene, md_by_idx[202], bistro_s2a_dir, ddir)

    # 6. Aggregate 12-window & 15-window metrics (both Unmasked [0:512, 0:512] and Active-UV)
    all_15_rows = window_rows + extra_window_rows
    agg_summary = {}
    for cfg_k in ("direct_target", "step1_mm_target", *S2A_CONFIG_SPECS.keys()):
        if cfg_k == "direct_target":
            ws_bpp = step1_pb["whole_scene_configurations"]["direct_target"]["bpp_vs_svbrdf_display_1051M"]
            ws_mb = step1_pb["whole_scene_configurations"]["direct_target"]["B_total_megabytes"]
        elif cfg_k == "step1_mm_target":
            ws_bpp = step1_pb["whole_scene_configurations"]["mm_target"]["bpp_vs_svbrdf_display_1051M"]
            ws_mb = step1_pb["whole_scene_configurations"]["mm_target"]["B_total_megabytes"]
        else:
            ws_bpp = configs_summary[cfg_k]["bpp_vs_svbrdf_display_1051M"]
            ws_mb = configs_summary[cfg_k]["B_total_megabytes"]

        # Active-UV 15-window list: replace any 0%-UV top-512 window (`mat 75`) with its active-UV tile supplement!
        sup_by_mi = {r["mat_index"]: r for r in active_uv_tile_supplements}
        act_15 = [
            sup_by_mi[w["mat_index"]] if (w["window_active_uv_frac"] < 0.10 and w["mat_index"] in sup_by_mi) else w
            for w in all_15_rows
        ]
        act_12 = act_15[:12]

        agg_summary[cfg_k] = {
            "whole_scene_bpp_svbrdf": ws_bpp,
            "whole_scene_MB": ws_mb,
            "unmasked_top512_12win_flip_ordinary_mean": round(float(np.mean([w["evaluations"][cfg_k]["flip_ordinary_mean"] for w in window_rows])), 6),
            "unmasked_top512_12win_flip_grazing82_mean": round(float(np.mean([w["evaluations"][cfg_k]["flip_grazing82"] for w in window_rows])), 6),
            "unmasked_top512_12win_flip_all10_mean": round(float(np.mean([w["evaluations"][cfg_k]["flip_all10_mean"] for w in window_rows])), 6),
            "unmasked_top512_12win_rswd_mean": round(float(np.mean([w["evaluations"][cfg_k]["render_10probe_swd"] for w in window_rows])), 6),
            "active_uv_12win_flip_ordinary_mean": round(
                float(np.mean([w["evaluations"][cfg_k]["active_uv_flip_ordinary_mean"] for w in act_12 if w["evaluations"][cfg_k]["active_uv_flip_ordinary_mean"] is not None])),
                6,
            ),
            "active_uv_12win_flip_grazing82_mean": round(
                float(np.mean([w["evaluations"][cfg_k]["active_uv_flip_grazing82"] for w in act_12 if w["evaluations"][cfg_k]["active_uv_flip_grazing82"] is not None])),
                6,
            ),
            "active_uv_12win_rswd_mean": round(
                float(np.mean([w["evaluations"][cfg_k]["active_uv_render_10probe_swd"] for w in act_12 if w["evaluations"][cfg_k]["active_uv_render_10probe_swd"] is not None])),
                6,
            ),
            "active_uv_15win_rswd_mean": round(
                float(np.mean([w["evaluations"][cfg_k]["active_uv_render_10probe_swd"] for w in act_15 if w["evaluations"][cfg_k]["active_uv_render_10probe_swd"] is not None])),
                6,
            ),
        }
        if cfg_k in S2A_CONFIG_SPECS:
            agg_summary[cfg_k]["max_metal_leak_p99_f0_guard_15win"] = round(
                float(max(w["evaluations"][cfg_k]["dielectric_metal_leak_p99_f0_guard"] for w in (all_15_rows + active_uv_tile_supplements))),
                6,
            )

    # 7. Automated Preregistered Pass / Falsification Stop-Loss Verdict!
    w202 = next(w for w in all_15_rows if w["mat_index"] == 202)
    w008 = next(w for w in all_15_rows if w["mat_index"] == 8)
    dt_g82_202 = w202["evaluations"]["direct_target"]["flip_grazing82"]
    jt_g82_202 = w202["evaluations"]["s2a_joint_target"]["flip_grazing82"]
    cov_g82_202 = w202["evaluations"]["s2a_cov_only_target"]["flip_grazing82"]
    delta_g82_202 = round(jt_g82_202 - dt_g82_202, 6)

    stop_loss_triggered_on_mode4 = bool(delta_g82_202 > 0.015)
    selected_target_config = "s2a_uv_only_target" if stop_loss_triggered_on_mode4 else "s2a_joint_target"
    sel_cfg_summary = configs_summary[selected_target_config]
    sel_agg = agg_summary[selected_target_config]
    rswd_delta_12win = round(sel_agg["active_uv_12win_rswd_mean"] - agg_summary["direct_target"]["active_uv_12win_rswd_mean"], 6)
    overall_pass_0p25 = bool(
        (not stop_loss_triggered_on_mode4)
        and sel_cfg_summary["meets_le_0p25_bpp_svbrdf"]
        and (rswd_delta_12win <= 0.0015)
    )

    selected_hq_config = "s2a_uv_only_hq" if stop_loss_triggered_on_mode4 else "s2a_joint_hq"
    sel_hq_summary = configs_summary[selected_hq_config]
    verdict = {
        "preregistered_commit": PREREG_COMMIT,
        "mat202_cobblestone_grazing82_flip_direct_target": dt_g82_202,
        "mat202_cobblestone_grazing82_flip_s2a_uv_only": w202["evaluations"]["s2a_uv_only_target"]["flip_grazing82"],
        "mat202_cobblestone_grazing82_flip_s2a_cov_only": cov_g82_202,
        "mat202_cobblestone_grazing82_flip_s2a_joint": jt_g82_202,
        "mat202_grazing82_flip_delta_joint_vs_direct_target": delta_g82_202,
        "mat202_grazing82_flip_delta_uv_only_vs_direct_target": round(
            w202["evaluations"]["s2a_uv_only_target"]["flip_grazing82"] - dt_g82_202, 6
        ),
        "mat202_stop_loss_threshold": 0.015,
        "mode4_slope_cov2x2_stop_loss_triggered": stop_loss_triggered_on_mode4,
        "mat8_balcony_active_uv_ord_flip_direct_target": w008["evaluations"]["direct_target"]["active_uv_flip_ordinary_mean"],
        "mat8_balcony_active_uv_ord_flip_s2a_uv_only": w008["evaluations"]["s2a_uv_only_target"]["active_uv_flip_ordinary_mean"],
        "mat8_balcony_active_uv_ord_flip_s2a_joint": w008["evaluations"]["s2a_joint_target"]["active_uv_flip_ordinary_mean"],
        "mat8_balcony_active_uv_rswd_direct_target": w008["evaluations"]["direct_target"]["active_uv_render_10probe_swd"],
        "mat8_balcony_active_uv_rswd_s2a_uv_only": w008["evaluations"]["s2a_uv_only_target"]["active_uv_render_10probe_swd"],
        "mat8_balcony_active_uv_rswd_s2a_joint": w008["evaluations"]["s2a_joint_target"]["active_uv_render_10probe_swd"],
        "selected_accepted_target_configuration": selected_target_config,
        "accepted_B_total_bytes": sel_cfg_summary["B_total_bytes"],
        "accepted_B_total_MB": sel_cfg_summary["B_total_megabytes"],
        "accepted_bpp_svbrdf_1051M": sel_cfg_summary["bpp_vs_svbrdf_display_1051M"],
        "accepted_bpp_all_display_1058M": sel_cfg_summary["bpp_vs_all_display_1058M"],
        "selected_accepted_hq_configuration": selected_hq_config,
        "accepted_hq_B_total_bytes": sel_hq_summary["B_total_bytes"],
        "accepted_hq_B_total_MB": sel_hq_summary["B_total_megabytes"],
        "accepted_hq_bpp_svbrdf_1051M": sel_hq_summary["bpp_vs_svbrdf_display_1051M"],
        "accepted_hq_bpp_all_display_1058M": sel_hq_summary["bpp_vs_all_display_1058M"],
        "target_0p25_cap_bytes": target_0p25_bytes,
        "meets_le_0p25_bpp_svbrdf": sel_cfg_summary["meets_le_0p25_bpp_svbrdf"],
        "active_uv_12win_rswd_delta_vs_direct_target": rswd_delta_12win,
        "max_metal_leak_p99_f0_guard_accepted_15win": sel_agg["max_metal_leak_p99_f0_guard_15win"],
        "stage_2a_joint_pass_all_criteria": overall_pass_0p25,
        "stage_2a_accepted_stop_loss_config_meets_0p25_and_visual_non_inferiority": bool(
            sel_cfg_summary["meets_le_0p25_bpp_svbrdf"]
            and (
                round(w202["evaluations"]["s2a_uv_only_target"]["flip_grazing82"] - dt_g82_202, 6) <= 0.015
            )
            and (rswd_delta_12win <= 0.0015)
            and (sel_agg["max_metal_leak_p99_f0_guard_15win"] <= 0.005)
        ),
    }

    decision = {
        "campaign": "Stage2A_K2S2A_Mesh_Active_UV_and_2x2_Slope_Covariance_Bistro_WholeScene_RD",
        "preregistered_commit": PREREG_COMMIT,
        "preregistered_protocol_sha256": s2a.sha256_file(proto_snap),
        "bistro_gltf_sha256": gltf_sha,
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "verdict": verdict,
        "part0_nref1_and_geom554_parity": part0,
        "uv_occupancy_population_summary": {
            "total_svbrdf_slots": len(svbrdf_img_ids),
            "partial_uv_slots_lt_0p98": n_partial_uv,
            "mean_uv_occupancy_all_329": round(float(np.mean(list(uv_occ_by_im.values()))), 6),
            "mean_uv_occupancy_partial_slots": round(float(np.mean([v for v in uv_occ_by_im.values() if v < 0.98])), 6),
        },
        "step1_reference_ledgers": {
            k: {
                "B_total_bytes": step1_pb["whole_scene_configurations"][k]["B_total_bytes"],
                "B_total_megabytes": step1_pb["whole_scene_configurations"][k]["B_total_megabytes"],
                "bpp_vs_svbrdf_display_1051M": step1_pb["whole_scene_configurations"][k]["bpp_vs_svbrdf_display_1051M"],
                "bpp_vs_all_display_1058M": step1_pb["whole_scene_configurations"][k]["bpp_vs_all_display_1058M"],
            }
            for k in ("direct_hq", "mm_hq", "direct_target", "mm_target")
        },
        "stage2a_whole_scene_configurations": configs_summary,
        "bistro_s2a_halo_288_audit": f"{halo_seams_passed}/{halo_seams_total} (100%, max_abs_diff = 0.0)",
        "aggregate_window_metrics": agg_summary,
        "mat202_cobblestone_mip1_to_mip3_trace_mips_audit": cobble_mip_audit,
        "evaluated_12_primary_windows": window_rows,
        "evaluated_3_edge_case_windows": extra_window_rows,
        "active_uv_tile_supplements": active_uv_tile_supplements,
    }
    dec_path = REPORT_DIR / "final_decision.json"
    dec_path.write_text(json.dumps(decision, indent=2), encoding="utf-8", newline="\n")

    manifest = {
        "campaign": decision["campaign"],
        "preregistered_commit": PREREG_COMMIT,
        "preregistered_protocol_sha256": decision["preregistered_protocol_sha256"],
        "code_files": {
            "codec_s2a.py": s2a.sha256_file(PROBE_DIR / "codec_s2a.py"),
            "run_step2a_bistro.py": s2a.sha256_file(PROBE_DIR / "run_step2a_bistro.py"),
            "test_step2a_codec.py": s2a.sha256_file(PROBE_DIR / "test_step2a_codec.py"),
        },
        "final_decision_sha256": s2a.sha256_file(dec_path),
        "bistro_s2a_slot_directories": {
            cfg_k: s2a.sha256_file(bistro_s2a_dir / f"bistro_{cfg_k}.oegidx")
            for cfg_k in S2A_CONFIG_SPECS
        },
    }
    (REPORT_DIR / "campaign_reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8", newline="\n"
    )

    print("\n=== STAGE 2A (K2-S2A) COMPLETE ===", flush=True)
    print("Verdict:", json.dumps(verdict, indent=2), flush=True)
    print("Aggregate Metrics:", json.dumps(agg_summary, indent=2), flush=True)
    print("Cobblestone Mip 1..3 Audit:", json.dumps(cobble_mip_audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
