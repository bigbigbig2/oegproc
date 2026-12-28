"""Independent GTX 1650 Ti WebGPU textureLoad & Judge V3 + Supplementary + Halo evaluator on already-frozen K3-GP BC payloads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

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
from oegproc.judge import (  # noqa: E402
    audit_macro288_halo_consistency,
    evaluate_supplementary_diagnostics,
    evaluate_svbrdf_judge_v3,
)

from run_k3_gutter_padding import (  # noqa: E402
    PROBE_DIR,
    REPORT_DIR,
    SEAM_NEIGHBORS,
    V41_INPUTS,
    V41_REF_DIR,
    V41_SEAL,
    Geom554UvCache,
    maps_from_float,
    maps_from_u8,
    sha256_bytes,
    sha256_file,
)


def main() -> None:
    t0 = time.perf_counter()
    bc_cache_dir = PROBE_DIR / "frozen_bc"
    frozen_json_path = REPORT_DIR / "encoding_frozen.json"
    proto_copy = REPORT_DIR / "preregistered_protocol.md"
    frozen = json.loads(frozen_json_path.read_text("utf-8"))

    v41_inputs = json.loads(V41_INPUTS.read_text("utf-8"))
    window_names = list(v41_inputs.keys())

    fixtures = {}
    geom_cache = Geom554UvCache()
    geom_mask_audit = {}
    for wname in window_names:
        meta = v41_inputs[wname]
        with np.load(V41_REF_DIR / f"{wname}.npz", allow_pickle=False) as z:
            raw_u8 = z["raw"].copy()
            active = z["active"].astype(bool).copy()
            pairs = z["pairs"].astype(np.float32).copy()
            mirror = z["mirror"].astype(np.float32).copy()
            geom_bytes = z["geometry"].tobytes()
        assert sha256_bytes(raw_u8.tobytes()) == meta["raw9_sha256"]
        m_geom = geom_cache.decode_window_mask(
            geom_bytes, tuple(meta["native_shape"]), tuple(meta["origin"]), list(meta["materials"])
        )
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
            "raw_u8": raw_u8,
            "maps": maps_from_u8(raw_u8),
            "active": active,
            "pairs": pairs,
            "mirror": mirror,
        }

    # Measure GTX 1650 Ti sealed tail hardware timestamp-query timing on window 0 (24 rounds, 3 warmup)
    pad0 = np.pad(fixtures[window_names[0]]["raw_u8"], ((16, 16), (16, 16), (0, 0)), mode="edge")
    timing_cases = [
        {"name": f"timing_m{mi}", "pages_u8": slice_macro288_to_quadrant_pages(pad0[y : y + 288, x : x + 288])}
        for mi, (y, x) in enumerate([(0, 0), (0, 256), (256, 0), (256, 256)])
    ]
    timing_rep = run_webgpu_bc_tail_batch(timing_cases, measure_timing=True, timing_rounds=24, timing_warmup=3)
    adapter_info = timing_rep["adapter"]
    gtx1650ti_tail_timing = timing_rep["timing"]

    # Load all unique frozen combo BC payloads from disk and verify SHA-256!
    unique_combos: dict[str, list[np.ndarray]] = {}
    logical_map: dict[tuple[str, str, str], str] = {}
    for row in frozen["rows"]:
        csha = row["combo_bc_sha256"]
        logical_map[(row["window"], row["policy"], row["control"])] = csha
        if csha not in unique_combos:
            blks4 = []
            h_chk = hashlib.sha256()
            for msha in row["macro_bc_sha256"]:
                b_raw = (bc_cache_dir / f"{msha}.bc288").read_bytes()
                assert len(b_raw) == RAW_MACRO288_BC_BYTES and sha256_bytes(b_raw) == msha
                h_chk.update(b_raw)
                blks4.append(np.frombuffer(b_raw, dtype=np.uint8).reshape(BC_PAGES_SHAPE).copy())
            assert h_chk.hexdigest() == csha
            unique_combos[csha] = blks4

    print(f"Verified {len(unique_combos)} distinct frozen 4-macroblock BC windows on disk; running GTX 1650 Ti textureLoad...")
    hw_sheet_by_combo: dict[str, np.ndarray] = {}
    max_hw_sw_diff = 0.0
    ckeys = sorted(unique_combos.keys())
    for b_start in range(0, len(ckeys), 3):
        sub = ckeys[b_start : b_start + 3]
        cases = []
        for ck in sub:
            for mi in range(4):
                cases.append({
                    "name": f"{ck[:12]}_m{mi}",
                    "skip_tail_encode": True,
                    "reference_bc_blocks": [unique_combos[ck][mi].tobytes()],
                })
        rep = run_webgpu_bc_tail_batch(cases, measure_timing=False)
        idx = 0
        for ck in sub:
            cores4 = []
            for mi in range(4):
                it = rep["items"][idx]
                idx += 1
                hw_d = it["hw_decoded"]
                sw_d = decode_macro288_bc_pages_software(unique_combos[ck][mi])
                diff = float(np.max(np.abs(hw_d - sw_d)))
                max_hw_sw_diff = max(max_hw_sw_diff, diff)
                assert diff == 0.0, f"HW vs SW diff={diff}"
                cores4.append(stitch_quadrant_pages_to_256(hw_d))
            hw_sheet_by_combo[ck] = np.concatenate(
                [np.concatenate(cores4[0:2], axis=1), np.concatenate(cores4[2:4], axis=1)],
                axis=0,
            )

    # Evaluate all 16 windows x 4 policies x 2 controls
    policies = ("sealed_unpadded", "sealed_geom_padded", "H_unpadded", "H_geom_padded")
    eval_cache: dict[tuple[str, str], dict] = {}
    halo_checks_total = 0
    halo_checks_passed = 0
    results_by_policy = {p: {"A2_raw_pass": 0, "A3_prep_pass": 0, "A_ready_pass": 0, "windows": {}} for p in policies}

    for wname in window_names:
        fx = fixtures[wname]
        for pol in policies:
            w_pol = {}
            for ctrl in ("A2_raw", "A3_prep"):
                csha = logical_map[(wname, pol, ctrl)]
                if (wname, csha) not in eval_cache:
                    blks4 = unique_combos[csha]
                    pr_maps = maps_from_float(hw_sheet_by_combo[csha])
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
                    eval_cache[(wname, csha)] = {
                        "combo_bc_sha256": csha,
                        "all_quality_gates_passed": full_pass,
                        "judge_all_passed": bool(j_res["all_gates_passed"]),
                        "judge_vetoes": j_res["veto_reasons"],
                        "supplementary_all_passed": bool(s_res["all_diagnostics_passed"]),
                        "supplementary_vetoes": s_res["veto_reasons"],
                        "halo_all_5_passed": all_halo_ok,
                        "key_metrics": {
                            "lock_min_boundary_iou": j_res["G1_semantic_lock"]["lock_min_boundary_iou"],
                            "lean_eff_cov_rel_err": j_res["G3_physical_brdf"]["lean_eff_cov_rel_err"],
                            "dielectric_metal_leak_p99": j_res["G3_physical_brdf"]["dielectric_metal_leak_p99"],
                            "dedup_seam3d_lab_de_p95": s_res["dedup_g5"]["dedup_seam3d_lab_de_p95"],
                            "dedup_seam3d_lean_cov_jump": s_res["dedup_g5"]["dedup_seam3d_lean_cov_jump"],
                            "o2_lab_de_p95": s_res["o2_reflected_seams"]["o2_lab_de_p95"],
                            "o2_slope_mean_jump_p95": s_res["o2_reflected_seams"]["o2_slope_mean_jump_p95"],
                            "o2_lean_cov_jump": s_res["o2_reflected_seams"]["o2_lean_cov_jump"],
                            "o2_struct_aniso_jump": s_res["o2_reflected_seams"]["o2_struct_aniso_jump"],
                        },
                    }
                w_pol[ctrl] = eval_cache[(wname, csha)]

            if w_pol["A2_raw"]["all_quality_gates_passed"]:
                results_by_policy[pol]["A2_raw_pass"] += 1
            if w_pol["A3_prep"]["all_quality_gates_passed"]:
                results_by_policy[pol]["A3_prep_pass"] += 1
            a_ready = bool(w_pol["A2_raw"]["all_quality_gates_passed"] or w_pol["A3_prep"]["all_quality_gates_passed"])
            if a_ready:
                results_by_policy[pol]["A_ready_pass"] += 1
            w_pol["A_ready"] = a_ready
            results_by_policy[pol]["windows"][wname] = w_pol

    def _compare(cand_pol: str, base_pol: str) -> dict:
        gained, regressed = [], []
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
        "max_hw_vs_sw_decode_diff": max_hw_sw_diff,
        "distinct_evaluations": len(eval_cache),
        "halo_checks": {"passed": halo_checks_passed, "total": halo_checks_total},
        "eval_elapsed_seconds": round(time.perf_counter() - t0, 3),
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
