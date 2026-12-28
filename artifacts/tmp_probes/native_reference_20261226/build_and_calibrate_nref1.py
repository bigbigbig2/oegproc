"""Build NREF-1 physical P (8x 1024^2x10 f32) & C (8x 1024^2x9 u8) references and run 1,280-call FLIP 1.7 calibration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import flip_evaluator
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oegproc.judge.judge_v3 import _render_10probe_ggx  # noqa: E402

PROBE_DIR = Path(__file__).resolve().parent
R0_DIR = PROBE_DIR / "r0"
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/native_reference_20261226"

ASSET_ORDER = [
    "Tiles089",
    "MetalPlates011",
    "WoodFloor014",
    "Plastic015A",
    "MetalWalkway004",
    "Rooftop0001",
    "Fabrics0039",
    "GreyPlaster",
]

WINDOW_ORIGINS = [(0, 0), (0, 512), (512, 0), (512, 512)]  # (y, x)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def srgb_to_linear_scalar(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


# Neutral middle-gray sRGB 0.5 -> linear ~0.21404114
BG_LINEAR = np.float32(srgb_to_linear_scalar(0.5))


def read_norm_rgb(p: Path) -> tuple[np.ndarray, str]:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Cannot decode {p}")
    if im.ndim == 2:
        im = np.stack([im, im, im], axis=-1)
    elif im.shape[2] == 4:
        im = im[..., :3]
    rgb = im[..., ::-1]  # BGR -> RGB
    scale = 65535.0 if rgb.dtype == np.uint16 else 255.0
    return (rgb.astype(np.float32) / np.float32(scale)), str(rgb.dtype)


def read_norm_scalar(p: Path) -> tuple[np.ndarray, str]:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Cannot decode {p}")
    if im.ndim == 3:
        im = im[..., 0]
    scale = 65535.0 if im.dtype == np.uint16 else 255.0
    return (im.astype(np.float32) / np.float32(scale)), str(im.dtype)


def resolve_asset_maps(aid: str) -> dict:
    ext = R0_DIR / aid / "extracted"
    if aid in ("Tiles089", "MetalPlates011", "WoodFloor014", "Plastic015A", "MetalWalkway004"):
        color_p = ext / f"{aid}_1K-PNG_Color.png"
        ngl_p = ext / f"{aid}_1K-PNG_NormalGL.png"
        ndx_p = ext / f"{aid}_1K-PNG_NormalDX.png"
        rgh_p = ext / f"{aid}_1K-PNG_Roughness.png"
        ao_p = ext / f"{aid}_1K-PNG_AmbientOcclusion.png"
        met_p = ext / f"{aid}_1K-PNG_Metalness.png"
        opa_p = ext / f"{aid}_1K-PNG_Opacity.png"
        disp_p = ext / f"{aid}_1K-PNG_Displacement.png"
        provider, lic = "ambientCG", "CC0-1.0"
    elif aid == "Rooftop0001":
        color_p = ext / "rooftop_0001_color_1k.jpg"
        ngl_p = ext / "rooftop_0001_normal_opengl_1k.png"
        ndx_p = ext / "rooftop_0001_normal_directx_1k.png"
        rgh_p = ext / "rooftop_0001_roughness_1k.jpg"
        ao_p = ext / "rooftop_0001_ao_1k.jpg"
        met_p = ext / "_none_"
        opa_p = ext / "_none_"
        disp_p = ext / "rooftop_0001_height_1k.png"
        provider, lic = "TextureCan", "CC0-1.0"
    elif aid == "Fabrics0039":
        color_p = ext / "fabrics_0039_color_1k.jpg"
        ngl_p = ext / "fabrics_0039_normal_opengl_1k.png"
        ndx_p = ext / "fabrics_0039_normal_directx_1k.png"
        rgh_p = ext / "fabrics_0039_roughness_1k.jpg"
        ao_p = ext / "fabrics_0039_ao_1k.jpg"
        met_p = ext / "_none_"
        opa_p = ext / "fabrics_0039_opacity_1k.jpg"
        disp_p = ext / "fabrics_0039_height_1k.png"
        provider, lic = "TextureCan", "CC0-1.0"
    elif aid == "GreyPlaster":
        color_p = ext / "grey_plaster_diff_1k.png"
        ngl_p = ext / "grey_plaster_nor_gl_1k.png"
        ndx_p = ext / "grey_plaster_nor_dx_1k.png"
        rgh_p = ext / "grey_plaster_rough_1k.png"
        ao_p = ext / "grey_plaster_ao_1k.png"
        met_p = ext / "_none_"
        opa_p = ext / "_none_"
        disp_p = ext / "grey_plaster_disp_1k.png"
        provider, lic = "PolyHaven", "CC0-1.0"
    else:
        raise KeyError(aid)

    # Verify GL vs DX normal complementarity (R/B match, G complementary)
    ngl_f, ngl_dt = read_norm_rgb(ngl_p)
    ndx_f, _ = read_norm_rgb(ndx_p)
    g_comp_err = float(np.max(np.abs((ngl_f[..., 1] + ndx_f[..., 1]) - 1.0)))
    rb_diff = float(max(np.max(np.abs(ngl_f[..., 0] - ndx_f[..., 0])), np.max(np.abs(ngl_f[..., 2] - ndx_f[..., 2]))))

    alb, alb_dt = read_norm_rgb(color_p)
    rgh, rgh_dt = read_norm_scalar(rgh_p)
    defaults = {}
    if ao_p.is_file():
        ao, ao_dt = read_norm_scalar(ao_p)
    else:
        ao, ao_dt = np.ones((1024, 1024), dtype=np.float32), "default_1.0"
        defaults["ao"] = 1.0
    if met_p.is_file():
        met, met_dt = read_norm_scalar(met_p)
    else:
        met, met_dt = np.zeros((1024, 1024), dtype=np.float32), "default_0.0"
        defaults["metal"] = 0.0
    if opa_p.is_file():
        aux, aux_dt = read_norm_scalar(opa_p)
    else:
        aux, aux_dt = np.ones((1024, 1024), dtype=np.float32), "default_1.0"
        defaults["aux"] = 1.0

    # Unit normal in OpenGL (+Y up) tangent space
    n_raw = ngl_f * np.float32(2.0) - np.float32(1.0)
    n_len = np.sqrt(np.maximum(np.sum(n_raw * n_raw, axis=-1, keepdims=True), np.float32(1e-12)))
    n_unit = (n_raw / n_len).astype(np.float32)

    # P: (1024, 1024, 10) float32 [R_srgb, G_srgb, B_srgb, NX_gl, NY_gl, NZ_gl, AO, Rough, Metal, Aux]
    P = np.empty((1024, 1024, 10), dtype=np.float32)
    P[..., 0:3] = np.clip(alb, 0.0, 1.0)
    P[..., 3:6] = np.clip(n_unit, -1.0, 1.0)
    P[..., 6] = np.clip(ao, 0.0, 1.0)
    P[..., 7] = np.clip(rgh, 0.0, 1.0)
    P[..., 8] = np.clip(met, 0.0, 1.0)
    P[..., 9] = np.clip(aux, 0.0, 1.0)

    # C: (1024, 1024, 9) uint8 [R, G, B, NX_u8, NY_u8, AO_u8, Rough_u8, Metal_u8, Aux_u8]
    C = np.empty((1024, 1024, 9), dtype=np.uint8)
    C[..., 0:3] = np.clip(np.rint(P[..., 0:3] * 255.0), 0, 255).astype(np.uint8)
    C[..., 3:5] = np.clip(np.rint((P[..., 3:5] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    C[..., 5] = np.clip(np.rint(P[..., 6] * 255.0), 0, 255).astype(np.uint8)
    C[..., 6] = np.clip(np.rint(P[..., 7] * 255.0), 0, 255).astype(np.uint8)
    C[..., 7] = np.clip(np.rint(P[..., 8] * 255.0), 0, 255).astype(np.uint8)
    C[..., 8] = np.clip(np.rint(P[..., 9] * 255.0), 0, 255).astype(np.uint8)

    used_files = {}
    for role, fp in [
        ("color", color_p),
        ("normal_gl", ngl_p),
        ("normal_dx", ndx_p),
        ("roughness", rgh_p),
        ("ao", ao_p),
        ("metalness", met_p),
        ("opacity", opa_p),
        ("displacement_sidecar", disp_p),
    ]:
        if fp.is_file():
            used_files[role] = {"filename": fp.name, "bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

    return {
        "asset_id": aid,
        "provider": provider,
        "license": lic,
        "P": P,
        "C": C,
        "dtypes": {
            "color": alb_dt,
            "normal_gl": ngl_dt,
            "ao": ao_dt,
            "rough": rgh_dt,
            "metal": met_dt,
            "aux": aux_dt,
        },
        "defaults": defaults,
        "gl_dx_check": {"g_complement_max_err": round(g_comp_err, 6), "rb_max_diff": round(rb_diff, 6)},
        "r0_files": used_files,
    }


def p10_to_maps(P_win: np.ndarray) -> tuple[dict, np.ndarray]:
    return (
        {
            "albedo": P_win[..., 0:3],
            "nx": np.clip(P_win[..., 3], -0.99, 0.99),
            "ny": np.clip(P_win[..., 4], -0.99, 0.99),
            "ao": P_win[..., 6],
            "rough": np.clip(P_win[..., 7], 0.035, 1.0),
            "metal": P_win[..., 8],
        },
        np.clip(P_win[..., 9], 0.0, 1.0),
    )


def c9_u8_to_maps(C_win: np.ndarray) -> tuple[dict, np.ndarray]:
    f = C_win.astype(np.float32) / np.float32(255.0)
    return (
        {
            "albedo": f[..., 0:3],
            "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.99, 0.99),
            "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.99, 0.99),
            "ao": f[..., 5],
            "rough": np.clip(f[..., 6], 0.035, 1.0),
            "metal": f[..., 7],
        },
        np.clip(f[..., 8], 0.0, 1.0),
    )


def render_10probe_ldr_srgb(maps: dict, alpha: np.ndarray) -> np.ndarray:
    """Render 10 frozen GGX probes, invert sqrt(Reinhard) -> display-linear, alpha-over neutral gray, -> sRGB [10, H, W, 3]."""
    tm30, _ = _render_10probe_ggx(maps)  # (H, W, 30), tm = sqrt(Reinhard)
    H, W = alpha.shape
    tm = tm30.reshape(H, W, 10, 3).transpose(2, 0, 1, 3)  # (10, H, W, 3)
    disp_lin = np.clip(tm * tm, 0.0, 1.0)
    a = alpha[None, :, :, None]
    comp_lin = a * disp_lin + (np.float32(1.0) - a) * BG_LINEAR
    return np.ascontiguousarray(linear_to_srgb(comp_lin), dtype=np.float32)


def make_half_scale_c9(C_win: np.ndarray) -> np.ndarray:
    """0.5x OpenCV INTER_AREA downsample -> INTER_LINEAR restore (normal XY re-normalized to unit disk)."""
    # sRGB RGB, AO, Rough, Metal, Aux via INTER_AREA -> INTER_LINEAR
    down = cv2.resize(C_win, (256, 256), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (512, 512), interpolation=cv2.INTER_LINEAR)
    # Normal XY: if signed XY exceeds unit circle, renormalize
    nxy = (up[..., 3:5].astype(np.float32) - 127.5) / 127.5
    r2 = nxy[..., 0] ** 2 + nxy[..., 1] ** 2
    over = r2 > 1.0
    if np.any(over):
        nxy[over] /= np.sqrt(r2[over])[..., None]
        up[..., 3:5] = np.clip(np.rint(nxy * 127.5 + 127.5), 0, 255).astype(np.uint8)
    return up


def main() -> None:
    t0 = time.perf_counter()
    src_dir = REPORT_DIR / "source"
    p_dir = src_dir / "P_f32"
    c_dir = src_dir / "C_u8"
    sheets_dir = REPORT_DIR / "contact_sheets"
    for d in (src_dir, p_dir, c_dir, sheets_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_assets = {}
    p_total_bytes = 0
    c_total_bytes = 0

    built = {}
    for aid in ASSET_ORDER:
        info = resolve_asset_maps(aid)
        p_path = p_dir / f"{aid}_P10_f32.npy"
        c_path = c_dir / f"{aid}_C9_u8.npy"
        np.save(p_path, info["P"])
        np.save(c_path, info["C"])
        p_bytes = p_path.stat().st_size
        c_bytes = c_path.stat().st_size
        p_total_bytes += p_bytes
        c_total_bytes += c_bytes
        built[aid] = info
        manifest_assets[aid] = {
            "asset_id": aid,
            "provider": info["provider"],
            "license": info["license"],
            "native_shape": [1024, 1024],
            "windows_512": [{"index": wi, "origin_yx": [wy, wx]} for wi, (wy, wx) in enumerate(WINDOW_ORIGINS)],
            "dtypes": info["dtypes"],
            "defaults": info["defaults"],
            "gl_dx_check": info["gl_dx_check"],
            "r0_files": info["r0_files"],
            "P_f32": {
                "path": p_path.relative_to(REPO_ROOT).as_posix(),
                "bytes": p_bytes,
                "sha256": sha256_file(p_path),
                "channels": ["R_srgb", "G_srgb", "B_srgb", "NX_gl", "NY_gl", "NZ_gl", "AO", "Roughness", "Metallic", "Aux_Opacity"],
            },
            "C_u8": {
                "path": c_path.relative_to(REPO_ROOT).as_posix(),
                "bytes": c_bytes,
                "sha256": sha256_file(c_path),
                "channels": ["R_srgb", "G_srgb", "B_srgb", "NX_gl_u8", "NY_gl_u8", "AO_u8", "Roughness_u8", "Metallic_u8", "Aux_Opacity_u8"],
            },
        }
    t_build = time.perf_counter() - t0
    manifest = {
        "schema": "NREF-1",
        "purpose": "Trusted native 1024^2 PBR physical reference (P) and canonical 9-channel U8 projection (C) for perceptual RD research; NOT a compressed bitstream.",
        "reconstructed_on_workspace": str(REPO_ROOT),
        "asset_order": ASSET_ORDER,
        "total_logical_texels": 8 * 1024 * 1024,
        "total_windows_512": 32,
        "P_total_file_bytes": p_total_bytes,
        "C_total_file_bytes": c_total_bytes,
        "build_seconds": round(t_build, 3),
        "display_contract": {
            "renderer": "oegproc.judge.judge_v3._render_10probe_ggx",
            "tone_recovery": "disp_lin = tm^2 (Reinhard l/(1+l))",
            "alpha_compositing": "alpha * disp_lin + (1 - alpha) * srgb_to_linear(0.5)",
            "transfer": "IEC 61966-2-1 linear_to_srgb",
            "metric": "flip_evaluator LDR ppd=67.0",
            "probe_groups": {"ordinary": [6, 7, 8], "specular": [0, 1, 2, 3, 4, 5], "grazing82": [9]},
        },
        "assets": manifest_assets,
    }
    manifest_path = src_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"Built NREF-1 P={p_total_bytes} B, C={c_total_bytes} B in {t_build:.2f}s (manifest SHA={sha256_file(manifest_path)})")

    # Run all 32 windows x 4 controls x 10 probes = 1,280 FLIP 1.7 evaluations
    t_flip0 = time.perf_counter()
    controls = ("identity", "C_u8", "Y_flip", "half_res")
    agg = {c: {"ordinary": [], "specular": [], "grazing": [], "all": []} for c in controls}
    per_asset = {aid: {c: {"ordinary": [], "specular": [], "grazing": []} for c in controls} for aid in ASSET_ORDER}
    rows = []

    for aid in ASSET_ORDER:
        P_full = built[aid]["P"]
        C_full = built[aid]["C"]
        for wi, (wy, wx) in enumerate(WINDOW_ORIGINS):
            P_win = P_full[wy:wy + 512, wx:wx + 512]
            C_win = C_full[wy:wy + 512, wx:wx + 512]
            ref_maps, ref_alpha = p10_to_maps(P_win)
            ref_ldr = render_10probe_ldr_srgb(ref_maps, ref_alpha)

            # Prepare 4 controls
            c_maps, c_alpha = c9_u8_to_maps(C_win)
            C_yflip = C_win.copy()
            C_yflip[..., 4] = np.uint8(255) - C_yflip[..., 4]
            yf_maps, yf_alpha = c9_u8_to_maps(C_yflip)
            C_half = make_half_scale_c9(C_win)
            hf_maps, hf_alpha = c9_u8_to_maps(C_half)

            ctrl_renders = {
                "identity": ref_ldr,
                "C_u8": render_10probe_ldr_srgb(c_maps, c_alpha),
                "Y_flip": render_10probe_ldr_srgb(yf_maps, yf_alpha),
                "half_res": render_10probe_ldr_srgb(hf_maps, hf_alpha),
            }

            if wi == 0:
                # Save visual contact sheet on top-left window (probe 6 ordinary + probe 0 specular)
                strips = []
                for p_idx in (6, 0):
                    tiles = [np.clip(np.rint(ctrl_renders[ck][p_idx] * 255.0), 0, 255).astype(np.uint8) for ck in controls]
                    strips.append(np.concatenate(tiles, axis=1))
                sheet = np.concatenate(strips, axis=0)
                Image.fromarray(sheet).save(sheets_dir / f"{aid}_w0_calibration.png")

            for ck in controls:
                test_ldr = ctrl_renders[ck]
                p_means = []
                for p_idx in range(10):
                    _, mean_err, _ = flip_evaluator.evaluate(
                        ref_ldr[p_idx],
                        test_ldr[p_idx],
                        "LDR",
                        inputsRGB=True,
                        applyMagma=False,
                        computeMeanError=True,
                        parameters={"ppd": 67.0},
                    )
                    val = float(mean_err)
                    p_means.append(val)
                    agg[ck]["all"].append(val)
                    if p_idx in (6, 7, 8):
                        agg[ck]["ordinary"].append(val)
                        per_asset[aid][ck]["ordinary"].append(val)
                    elif p_idx == 9:
                        agg[ck]["grazing"].append(val)
                        per_asset[aid][ck]["grazing"].append(val)
                    else:
                        agg[ck]["specular"].append(val)
                        per_asset[aid][ck]["specular"].append(val)
                rows.append({
                    "asset": aid,
                    "window_index": wi,
                    "origin_yx": [wy, wx],
                    "control": ck,
                    "ordinary_mean": float(np.mean([p_means[i] for i in (6, 7, 8)])),
                    "specular_mean": float(np.mean([p_means[i] for i in range(6)])),
                    "grazing_mean": p_means[9],
                    "probe_means": p_means,
                })

    t_flip = time.perf_counter() - t_flip0
    summary = {
        "manifest_sha256": sha256_file(manifest_path),
        "total_flip_calls": len(rows) * 10,
        "flip_seconds": round(t_flip, 3),
        "aggregate_32_windows": {
            ck: {
                grp: {
                    "count": len(vals),
                    "mean": round(float(np.mean(vals)), 8),
                    "p50": round(float(np.median(vals)), 8),
                    "p95": round(float(np.percentile(vals, 95)), 8),
                    "max": round(float(np.max(vals)), 8),
                }
                for grp, vals in grps.items()
            }
            for ck, grps in agg.items()
        },
        "per_asset_4_windows": {
            aid: {
                ck: {grp: round(float(np.mean(vals)), 8) for grp, vals in grps.items()}
                for ck, grps in cdict.items()
            }
            for aid, cdict in per_asset.items()
        },
        "rows": rows,
    }
    cal_path = REPORT_DIR / "perceptual_calibration.json"
    cal_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    dec_path = REPORT_DIR / "final_decision.json"
    dec_path.write_text(
        json.dumps(
            {
                "campaign": "NREF-1",
                "workspace": str(REPO_ROOT),
                "status": "completed_local_reconstruction",
                "manifest_sha256": sha256_file(manifest_path),
                "calibration_sha256": sha256_file(cal_path),
                "P_total_file_bytes": p_total_bytes,
                "C_total_file_bytes": c_total_bytes,
                "total_flip_calls": len(rows) * 10,
                "ordinary_96_means": {
                    ck: summary["aggregate_32_windows"][ck]["ordinary"]["mean"] for ck in controls
                },
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("NREF-1 CALIBRATION SUMMARY (ordinary 96-probe means):")
    for ck in controls:
        print(f"  {ck}: {summary['aggregate_32_windows'][ck]['ordinary']['mean']:.8f}")


if __name__ == "__main__":
    main()
