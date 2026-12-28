"""Gate 2 P0 diagnostic ledger: independent A0/A1/A2/A3 and optional frozen B fits.

Evaluation-only code. The encoder gets raw source maps and source-validity UV
coverage, never a phase-lock mask, Judge verdict, or per-region diagnostic.
This creates a research ledger, NOT a stage/product certificate.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# Keep preflight available before importing NumPy, OpenCV or Torch.
from oegproc import paths

# Four cardinal edges plus the supported 0->3 diagonal audit. The
# shared central corner equality follows transitively from the cardinal pairs.
SEAM_NEIGHBORS = ((0, 1, (0, 256)), (2, 3, (0, 256)), (0, 2, (256, 0)),
                  (1, 3, (256, 0)), (0, 3, (256, 256)))
FLOOR_U8 = 5
LITMUS = ("denim_fabric", "mud_cracked_dry_03", "WetFloorSign_01_0", "old_drill_press_0")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint():
    roots = ("csrc", "src/oegproc", "runtime_wgsl", "probes", "benchmarks", "third_party", "scripts", "tests", "docs")
    files = [ROOT / "CMakeLists.txt", ROOT / "pyproject.toml", ROOT / "setup.py"]
    files.extend(p for p in (ROOT / "requirements-original.txt", ROOT / "build/oegproc_material_offline.dll") if p.is_file())
    for name in roots:
        files.extend(p for p in (ROOT / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files))}


def git_identity():
    def read(*args):
        proc = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                              capture_output=True, text=True, check=True, timeout=10)
        return proc.stdout.strip()
    return {"head": read("rev-parse", "HEAD"), "status": read("status", "--short")}


def preflight(names, with_b):
    manifest = json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))
    missing = []
    for name in names:
        f = paths.V4_FIXTURES_DIR / (name + ".npz")
        if not f.is_file():
            missing.append(str(f))
        elif sha(f) != manifest[name]["fixture_sha256"]:
            raise RuntimeError(f"Frozen fixture SHA mismatch: {name}")
    if with_b:
        prior = paths.STATIC_BUNDLES_DIR / "matsynth_micro_v2.oegprior"
        if not prior.is_file():
            missing.append(str(prior))
        elif sha(prior) != "78940c5f38b083d3dc50c145efb279d0a2b4388e7fb220a88cdf02c5ff652d7a":
            raise RuntimeError("MatSynth v2 prior differs from the frozen reference")
    if missing:
        raise FileNotFoundError("Missing original evidence inputs; do not substitute or synthesize:\n" + "\n".join(missing))
    if not paths.VENV_PYTHON.is_file() or Path(sys.executable).resolve() != paths.VENV_PYTHON.resolve():
        raise RuntimeError("Use the repository's own .venv Python")
    if paths.DATASETS_ROOT.resolve() != ROOT / "datasets" or paths.ARTIFACTS_ROOT.resolve() != ROOT / "artifacts":
        raise RuntimeError("Use local datasets and artifacts for this evidence")
    if not shutil.which("node"):
        raise RuntimeError("Node is needed for the sealed hardware BC probe")
    if shutil.disk_usage(ROOT).free < 1024 ** 3:
        raise RuntimeError("Require at least 1 GiB of free disk for temporary hardware evidence")


def regional_masks(shape):
    """Disjoint core/edge/corner zones, using the canonical 16/32-pixel weights."""
    import numpy as np
    y, x = np.indices(shape)
    # Pixel-centred distance to the nearest 256-pixel macroblock boundary.
    dx = np.minimum(x % 256 + 0.5, 255.5 - x % 256)
    dy = np.minimum(y % 256 + 0.5, 255.5 - y % 256)
    near_x, near_y = dx < 32, dy < 32
    shared_x, shared_y = dx < 16, dy < 16
    return {
        "interior": ~near_x & ~near_y,
        "edge_shared": (shared_x & ~near_y) | (shared_y & ~near_x),
        "edge_transition": ((near_x & ~shared_x) & ~near_y) | ((near_y & ~shared_y) & ~near_x),
        "corner_shared": shared_x & shared_y,
        "corner_shared_transition": near_x & near_y & (shared_x ^ shared_y),
        "corner_transition": near_x & near_y & ~shared_x & ~shared_y,
    }


def _linear_rgb(rgb):
    import numpy as np
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def _slope(maps):
    import numpy as np
    xy = np.stack((maps["nx"], maps["ny"]), -1).astype(np.float64)
    z = np.sqrt(np.maximum(1.0 - np.sum(xy * xy, axis=-1), .0324))
    return -xy / z[..., None]


def region_diagnostics(gt, pred, active):
    """Diagnostic only, never passed to the solver or interpreted as Judge gates."""
    import numpy as np
    g_rgb, p_rgb = _linear_rgb(gt["albedo"]), _linear_rgb(pred["albedo"])
    g_s, p_s = _slope(gt), _slope(pred)
    weights = np.array([.2126, .7152, .0722])
    # Full-grid gradients before masking; use only neighbor pairs within a region.
    g_struct = np.stack((g_rgb @ weights, gt["metal"], gt["rough"]), -1)
    p_struct = np.stack((p_rgb @ weights, pred["metal"], pred["rough"]), -1)
    result = {}
    for name, geom in regional_masks(active.shape).items():
        mask = geom & active
        count = int(mask.sum())
        row = {"region_pixels": int(geom.sum()), "active_pixels": count}
        if not count:
            result[name] = row
            continue
        d_rgb = p_rgb[mask] - g_rgb[mask]
        d_s = p_s[mask] - g_s[mask]
        row["linear_rgb_mae"] = float(np.abs(d_rgb).mean())
        row["slope_rmse"] = float(np.sqrt(np.mean(d_s * d_s)))
        for k in ("rough", "metal", "ao", "aux"):
            row[k + "_mae"] = float(np.abs(pred[k][mask] - gt[k][mask]).mean())
        def covariance(s, rough):
            a = s[mask]
            c = a - a.mean(axis=0)
            return c.T @ c / count + np.eye(2) * (.5 * np.mean(rough[mask].astype(np.float64) ** 4))
        gc, pc = covariance(g_s, gt["rough"]), covariance(p_s, pred["rough"])
        row["region_lean_cov_frob_abs"] = float(np.linalg.norm(pc - gc))
        denom = float(np.linalg.norm(gc))
        row["region_lean_cov_frob_rel"] = float(np.linalg.norm(pc - gc) / denom) if denom > 0 else None
        sq_g = sq_p = grad_abs = 0.0
        n_pairs = 0
        for axis, valid in ((0, mask[:-1] & mask[1:]), (1, mask[:, :-1] & mask[:, 1:])):
            g = np.diff(g_struct, axis=axis)[valid]
            p = np.diff(p_struct, axis=axis)[valid]
            sq_g += float(np.sum(g * g))
            sq_p += float(np.sum(p * p))
            grad_abs += float(np.sum(np.abs(p - g)))
            n_pairs += int(valid.sum())
        row["gradient_neighbor_pairs"] = n_pairs
        row["structure_gradient_mae"] = grad_abs / (3 * n_pairs) if n_pairs else None
        row["hf_gradient_energy_ref"] = sq_g / (3 * n_pairs) if n_pairs else None
        row["hf_gradient_energy_pred"] = sq_p / (3 * n_pairs) if n_pairs else None
        row["hf_gradient_energy_ratio"] = sq_p / sq_g if sq_g > 0 else None
        result[name] = row
    return result


def maps_from_float(sheet):
    import numpy as np
    a = np.clip(np.asarray(sheet, dtype=np.float32), 0., 1.)
    return {"albedo": a[..., :3], "nx": np.clip(a[..., 3] * 2 - 1, -.98, .98),
            "ny": np.clip(a[..., 4] * 2 - 1, -.98, .98), "ao": a[..., 5],
            "rough": np.clip(a[..., 6], .03, 1.), "metal": a[..., 7], "aux": a[..., 8]}


def a_baseline_bc(raw, label):
    import numpy as np
    from oegproc.bc_tail.webgpu_bc import (run_webgpu_bc_tail_batch, slice_macro288_to_quadrant_pages,
                                           stitch_quadrant_pages_to_256, decode_macro288_bc_pages_software)
    pad = np.pad(raw, ((16, 16), (16, 16), (0, 0)), mode="edge")
    sheets = [pad[y:y+288, x:x+288] for y in (0, 256) for x in (0, 256)]
    batch = [{"name": f"{label}_{i}", "pages_u8": slice_macro288_to_quadrant_pages(s)}
             for i, s in enumerate(sheets)]
    rep = run_webgpu_bc_tail_batch(batch, measure_timing=False)
    if len(rep["items"]) != 4:
        raise RuntimeError("Incomplete hardware output")
    blocks = [p["blocks"] for p in rep["items"]]
    core = [stitch_quadrant_pages_to_256(p["hw_decoded"]) for p in rep["items"]]
    sheet = np.concatenate((np.concatenate(core[0:2], axis=1), np.concatenate(core[2:4], axis=1)), axis=0)
    return {"maps": maps_from_float(sheet), "bc_blocks": blocks, "adapter": rep["adapter"],
            "tail_sha256": rep["tail_sha256"], "runner_sha256": rep["runner_sha256"],
            "harness_sha256": rep["harness_sha256"],
            "max_hw_vs_sw_decode_diff": max(float(np.max(np.abs(p["hw_decoded"] -
                    decode_macro288_bc_pages_software(p["blocks"])))) for p in rep["items"])}


def evaluate(fx, maps, bc=None, *, visual_review=None):
    from oegproc.judge import (evaluate_svbrdf_judge_v3, evaluate_supplementary_diagnostics,
                               audit_macro288_halo_consistency)
    gt, act = fx["maps"], fx["active"]
    # The frozen Judge independently derives its own phase-lock mask after
    # reconstruction; only raw-source UV validity is given to the fitter.
    official = evaluate_svbrdf_judge_v3(gt, maps, uv_active=act, seam_pairs=fx["pairs"])
    supplementary = evaluate_supplementary_diagnostics(gt, maps, uv_active=act, seam_pairs=fx["pairs"],
                                                       o2_seam_samples=fx["mirror"])
    halo = []
    hw_meta = None
    if bc is not None:
        blocks = bc["bc_blocks"]
        for a, b, step in SEAM_NEIGHBORS:
            halo.append({"a": a, "b": b, "step_yx": step,
                         "audit": audit_macro288_halo_consistency(pages_a=blocks[a], pages_b=blocks[b], step_yx=step)})
        hw_meta = {k: v for k, v in bc.items() if k not in {"maps", "bc_blocks", "reconstructed_512_f32"}}
        hw_meta["bc_payload_sha256"] = [hashlib.sha256(x.tobytes()).hexdigest() for x in blocks]
    import numpy as np
    state = hashlib.sha256()
    for channel in ("albedo", "nx", "ny", "ao", "rough", "metal", "aux"):
        state.update(channel.encode("ascii"))
        state.update(np.ascontiguousarray(maps[channel], dtype="<f4").tobytes())
    from oegproc.judge.visual_quality import assess_quality
    halo_exact = None if bc is None else all(row["audit"]["passed"] for row in halo)
    measured_hardware_diff = None if hw_meta is None else hw_meta.get("max_hw_vs_sw_decode_diff")
    quality = assess_quality(
        legacy_judge=official, legacy_supplementary=supplementary,
        visual_review=visual_review, halo_exact=halo_exact,
        hardware_exact=None if measured_hardware_diff is None else measured_hardware_diff == 0,
    )
    return {"maps_sha256": state.hexdigest(),
            "judge": official, "supplementary": supplementary, "halo_audits": halo,
            "halo_applicable": bc is not None, "hardware": hw_meta,
            "regional": region_diagnostics(gt, maps, act),
            "quality": quality,
            "legacy_quality_gates_passed": bool(official["all_gates_passed"]
                and supplementary["all_diagnostics_passed"] and halo_exact is not False)}


def iter_a(fx):
    raw = fx["raw_u8"]
    prepared = raw.copy()
    prepared[..., 7][prepared[..., 7] <= FLOOR_U8] = 0
    yield "A0_raw_self", evaluate(fx, fx["maps"])
    yield "A1_prep_only", evaluate(fx, maps_from_float(prepared.astype("float32") / 255.0))
    for label, src in (("A2_raw_bc", raw), ("A3_prep_bc", prepared)):
        bc = a_baseline_bc(src, label)
        yield label, evaluate(fx, bc["maps"], bc)


def evaluate_b(fx, prior, shared_micro=False, s0_native_search=False):
    from dataclasses import replace
    from oegproc.codec.gate2_ab_fitter import DEFAULT_GATE2_FIT_CONFIG, fit_window512_gate2_group_b
    cfg = replace(DEFAULT_GATE2_FIT_CONFIG, enable_s3_shared_micro=shared_micro,
                  enable_s0_native_search=s0_native_search)
    from oegproc.bc_tail.webgpu_bc import gpu_lock
    # Hold the same cross-process lock over CUDA fitting and nested WebGPU evaluation.
    with gpu_lock(holder="oegproc-gate2-p0-b"):
        tag = "p1_shared_micro" if shared_micro else ("p2_native_s0" if s0_native_search else "p0")
        fit = fit_window512_gate2_group_b(fx["raw_u8"], fx["active"], prior, cfg=cfg, tag_prefix=tag)
    result = {k: v for k, v in fit.items() if k not in {"B_open", "B_postbc"}}
    result["quota_kind"] = "nominal continuous Group B; no actual material bitstream"
    for name in ("B_open", "B_postbc"):
        b = fit[name]
        row = {k: v for k, v in b.items() if k not in {"sheets_288_f32", "prebc_512_f32", "prebc_maps", "postbc"}}
        row["prebc"] = evaluate(fx, b["prebc_maps"])
        row["postbc"] = evaluate(fx, b["postbc"]["maps"], b["postbc"])
        result[name] = row
    return result


def save(path, ledger):
    # Preserve the existing ledger until the complete next snapshot is ready.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-b", action="store_true", help="also run full fixed Group B fits (not C, not a certificate)")
    hypotheses = parser.add_mutually_exclusive_group()
    hypotheses.add_argument("--shared-micro", action="store_true", help="P1 controlled S3 shared prior hypothesis")
    hypotheses.add_argument("--s0-native-search", action="store_true", help="P2 source-only native S0 structure candidate hypothesis")
    parser.add_argument("--window", action="append", help="point diagnostic only; default covers all four litmus windows")
    args = parser.parse_args()
    if (args.shared_micro or args.s0_native_search) and not args.with_b:
        parser.error("A candidate hypothesis requires --with-b")
    names = tuple(args.window or LITMUS)
    if len(set(names)) != len(names) or not set(names).issubset(LITMUS):
        parser.error("choose distinct frozen litmus windows only")
    preflight(names, args.with_b)
    from oegproc.data.v4_fixtures import LITMUS_4_FIXTURES, load_v4_fixture
    if tuple(LITMUS_4_FIXTURES) != LITMUS:
        raise RuntimeError("Diagnostic and official litmus lists differ")
    from scripts.verify_guardrails import verify_seals, verify_static_production_paths
    seals = verify_seals()
    if not all(x["passed"] for x in seals.values()) or not verify_static_production_paths()["passed"]:
        raise RuntimeError("Found a sealed input change or production path violation")
    import numpy as np
    import cv2
    versions = {"python": sys.version, "numpy": np.__version__, "opencv": cv2.__version__}
    prior = None
    prior_sha = None
    if args.with_b:
        import torch
        from oegproc.material import MicroPriorV2
        prior_path = paths.STATIC_BUNDLES_DIR / "matsynth_micro_v2.oegprior"
        prior_sha = sha(prior_path)
        prior = MicroPriorV2(prior_path.read_bytes())
        versions["torch"] = torch.__version__
        versions["cuda"] = torch.version.cuda
        versions["cuda_available"] = torch.cuda.is_available()
        versions["cuda_arch_list"] = torch.cuda.get_arch_list()
        versions["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        versions["native_offline_sha256"] = sha(ROOT / "build/oegproc_material_offline.dll") if (ROOT / "build/oegproc_material_offline.dll").is_file() else None
    start = dt.datetime.now(dt.timezone.utc)
    paths.ensure_artifacts_dirs()
    label = "gate2_p1_shared_micro" if args.shared_micro else ("gate2_p2_native_s0" if args.s0_native_search else "gate2_p0")
    output = paths.GATE_REPORTS_DIR / f"{label}_{start:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}.json"
    ledger = {"schema": 2, "kind": "Historical Gate 2 diagnostics; current visual review separate; NOT a product certificate",
              "status": "incomplete", "started_at": start.isoformat(), "scope": list(names),
              "with_b": args.with_b, "git": git_identity(), "versions": versions,
              "fit_input": "original raw source + source UV validity; internal physical proxy retains configured preprocessing" if args.with_b else None,
              "input_sha256": fingerprint(), "seals": seals, "micro_prior_sha256": prior_sha,
              "preprocess_floor_u8": FLOOR_U8, "units_version": 5 if args.with_b else None,
              "experiment": "P1_shared_s3_trained_micro" if args.shared_micro else ("P2_native_s0_structure_search" if args.s0_native_search else "P0_baseline"),
              "regions": "disjoint 16 px shared, 16 px transition, and interior; per-region HF gradient proxy, not Judge PSD",
              "windows": {}}
    save(output, ledger)
    try:
        for name in names:
            fx = load_v4_fixture(name)
            t = time.perf_counter()
            row = {"fixture_sha256": fx["sha256"], "A": {}}
            ledger["windows"][name] = row
            for label, result in iter_a(fx):
                row["A"][label] = result
                save(output, ledger)
            if args.with_b:
                row["B"] = evaluate_b(fx, prior, args.shared_micro, args.s0_native_search)
            row["elapsed_seconds"] = round(time.perf_counter() - t, 3)
            save(output, ledger)
        if fingerprint() != ledger["input_sha256"]:
            raise RuntimeError("Tracked implementation inputs changed during the run")
        ledger["status"] = "recorded"
    except BaseException as exc:
        ledger["status"] = "incomplete"
        ledger["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ledger["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        save(output, ledger)
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
