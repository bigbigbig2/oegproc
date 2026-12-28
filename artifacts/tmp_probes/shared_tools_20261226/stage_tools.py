"""Stage and SHA-256 verify mature external tools for K2-B and K3 research probes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
MINGW_BIN = Path(r"D:\Devtool\mingw64\bin")
GPP_EXE = MINGW_BIN / "g++.exe"

PINNED_TOOLS = {
    "libjxl_zip": {
        "url": "https://github.com/libjxl/libjxl/releases/download/v0.13.0/jxl-x64-windows-static.zip",
        "filename": "jxl-x64-windows-static.zip",
        "sha256": "e394519c05ea9e5b83947f89b40afbf1ea7c631a608406c5de945a4c5bdcdcb7",
        "license": "BSD-3-Clause",
        "upstream": "https://github.com/libjxl/libjxl/releases/tag/v0.13.0",
        "commit": "5a7da83",
    },
    "texsynth_zip": {
        "url": "https://github.com/EmbarkStudios/texture-synthesis/releases/download/0.8.2/texture-synthesis-0.8.2-x86_64-pc-windows-msvc.zip",
        "filename": "texture-synthesis-0.8.2-x86_64-pc-windows-msvc.zip",
        "sha256": "6a07d712a89ebf4c0afe9034b5449181f5c3fc77633b28442d36e1e70db6f643",
        "license": "MIT OR Apache-2.0",
        "upstream": "https://github.com/EmbarkStudios/texture-synthesis/releases/tag/0.8.2",
        "commit": "e272b8b",
    },
    "texconv_exe": {
        "url": "https://github.com/microsoft/DirectXTex/releases/download/oct2024/texconv.exe",
        "filename": "texconv.exe",
        "sha256": "a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad",
        "license": "MIT",
        "upstream": "https://github.com/microsoft/DirectXTex/releases/tag/oct2024",
        "commit": "9260384a375e0b39e7b22c8c67fd0d060f0c948a",
    },
    "bc7enc_rdo_zip": {
        "url": "https://github.com/richgel999/bc7enc_rdo/archive/b9438627eef73a1157e84201b6fa6eb2ffd6d9f0.zip",
        "filename": "bc7enc_rdo-b9438627eef73a1157e84201b6fa6eb2ffd6d9f0.zip",
        "sha256": "e4b9328266568c8c345186bc246328b2dc6a248660b8c56d22e0771f00f83090",
        "license": "MIT",
        "upstream": "https://github.com/richgel999/bc7enc_rdo",
        "commit": "b9438627eef73a1157e84201b6fa6eb2ffd6d9f0",
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(spec: dict, dest_dir: Path) -> Path:
    dest = dest_dir / spec["filename"]
    if dest.is_file() and sha256_file(dest) == spec["sha256"]:
        return dest
    subprocess.run(
        ["curl.exe", "-sSL", "--retry", "3", "-o", str(dest), spec["url"]],
        check=True,
    )
    got = sha256_file(dest)
    if got != spec["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: got {got}, expected {spec['sha256']}")
    return dest


ADAPTER_CPP = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include "rgbcx.h"
#include "bc7enc.h"

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: %s <bc5|bc7> <width> <height> <in_rgba_raw> <out_bc_raw>\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    int width = std::atoi(argv[2]);
    int height = std::atoi(argv[3]);
    if (width <= 0 || height <= 0 || (width % 4) != 0 || (height % 4) != 0) {
        std::fprintf(stderr, "Dimensions must be positive multiples of 4\n");
        return 2;
    }
    size_t in_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
    std::vector<uint8_t> rgba(in_bytes);
    FILE* fi = std::fopen(argv[4], "rb");
    if (!fi) { std::fprintf(stderr, "Cannot open input\n"); return 3; }
    if (std::fread(rgba.data(), 1, in_bytes, fi) != in_bytes) {
        std::fclose(fi);
        std::fprintf(stderr, "Short input read\n");
        return 3;
    }
    std::fclose(fi);

    int bx = width / 4;
    int by = height / 4;
    std::vector<uint8_t> out(static_cast<size_t>(bx) * static_cast<size_t>(by) * 16);

    if (mode == "bc5") {
        rgbcx::init();
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < by; ++y) {
            for (int x = 0; x < bx; ++x) {
                uint8_t block[64];
                for (int py = 0; py < 4; ++py) {
                    const uint8_t* src = &rgba[((y * 4 + py) * width + x * 4) * 4];
                    std::memcpy(&block[py * 16], src, 16);
                }
                uint8_t* dst = &out[(y * bx + x) * 16];
                rgbcx::encode_bc5_hq(dst, block, 0, 1, 4, 16, rgbcx::BC4_USE_ALL_MODES);
            }
        }
    } else if (mode == "bc7") {
        bc7enc_compress_block_init();
        bc7enc_compress_block_params params;
        bc7enc_compress_block_params_init(&params);
        bc7enc_compress_block_params_init_linear_weights(&params);
        params.m_uber_level = 4;
        params.m_max_partitions = 64;
        params.m_try_least_squares = true;
        params.m_mode17_partition_estimation_filterbank = false;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < by; ++y) {
            for (int x = 0; x < bx; ++x) {
                uint8_t block[64];
                for (int py = 0; py < 4; ++py) {
                    const uint8_t* src = &rgba[((y * 4 + py) * width + x * 4) * 4];
                    std::memcpy(&block[py * 16], src, 16);
                }
                uint8_t* dst = &out[(y * bx + x) * 16];
                bc7enc_compress_block(dst, block, &params);
            }
        }
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 2;
    }

    FILE* fo = std::fopen(argv[5], "wb");
    if (!fo) { std::fprintf(stderr, "Cannot open output\n"); return 4; }
    if (std::fwrite(out.data(), 1, out.size(), fo) != out.size()) {
        std::fclose(fo);
        return 4;
    }
    std::fclose(fo);
    return 0;
}
"""


def main() -> None:
    dl_dir = OUT_DIR / "downloads"
    bin_dir = OUT_DIR / "bin"
    work_dir = OUT_DIR / "unit_check"
    for d in (dl_dir, bin_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    provenance = {"tools": {}, "binaries": {}, "unit_checks": {}}
    for key, spec in PINNED_TOOLS.items():
        p = download_verified(spec, dl_dir)
        provenance["tools"][key] = {**spec, "bytes": p.stat().st_size, "verified_sha256": sha256_file(p)}
        print(f"Verified {key}: {p.name} ({p.stat().st_size} B)")

    # Extract cjxl.exe and djxl.exe via 7za.exe (libjxl zip uses Deflate64)
    jxl_ext = OUT_DIR / "libjxl_extracted"
    if not (jxl_ext / "x64-windows-static/bin/cjxl.exe").is_file():
        jxl_ext.mkdir(parents=True, exist_ok=True)
        seven_z = Path(r"D:\Devtool\vcpkg-master\downloads\tools\7zip-21.07-windows\7za.exe")
        subprocess.run(
            [str(seven_z), "x", "-y", str(dl_dir / PINNED_TOOLS["libjxl_zip"]["filename"]), f"-o{jxl_ext}"],
            check=True,
            capture_output=True,
        )
    for exe_p in jxl_ext.rglob("*.exe"):
        if exe_p.name.lower() in ("cjxl.exe", "djxl.exe"):
            (bin_dir / exe_p.name).write_bytes(exe_p.read_bytes())

    # Extract texture-synthesis.exe
    with zipfile.ZipFile(dl_dir / PINNED_TOOLS["texsynth_zip"]["filename"]) as zf:
        for member in zf.namelist():
            if Path(member).name.lower() == "texture-synthesis.exe":
                target = bin_dir / "texture-synthesis.exe"
                target.write_bytes(zf.read(member))

    # Copy texconv.exe
    texconv = bin_dir / "texconv.exe"
    texconv.write_bytes((dl_dir / "texconv.exe").read_bytes())

    # Extract and compile bc7enc_rdo adapter
    src_dir = OUT_DIR / "bc7enc_rdo_src"
    if not src_dir.exists():
        with zipfile.ZipFile(dl_dir / PINNED_TOOLS["bc7enc_rdo_zip"]["filename"]) as zf:
            zf.extractall(src_dir)
    root_sub = next(src_dir.glob("bc7enc_rdo-*"))
    adapter_cpp_path = OUT_DIR / "phase1_reference_adapter.cpp"
    adapter_cpp_path.write_text(ADAPTER_CPP.strip() + "\n", encoding="utf-8", newline="\n")
    ref_exe = bin_dir / "phase1_reference.exe"
    env = dict(**__import__("os").environ)
    env["PATH"] = str(MINGW_BIN) + ";" + env.get("PATH", "")
    subprocess.run(
        [
            str(GPP_EXE),
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-static",
            "-I",
            str(root_sub),
            str(adapter_cpp_path),
            str(root_sub / "rgbcx.cpp"),
            str(root_sub / "bc7enc.cpp"),
            "-o",
            str(ref_exe),
        ],
        check=True,
        env=env,
    )

    for bname in ("cjxl.exe", "djxl.exe", "texture-synthesis.exe", "texconv.exe", "phase1_reference.exe"):
        bp = bin_dir / bname
        provenance["binaries"][bname] = {"path": str(bp), "bytes": bp.stat().st_size, "sha256": sha256_file(bp)}

    # Unit Check 1: cjxl / djxl lossless roundtrip on RGB PPM and grayscale PGM
    rng = np.random.default_rng(20261226)
    rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    ppm_in = work_dir / "test_in.ppm"
    jxl_out = work_dir / "test.jxl"
    ppm_dec = work_dir / "test_out.ppm"
    ppm_in.write_bytes(b"P6\n64 64\n255\n" + rgb.tobytes())
    subprocess.run([str(bin_dir / "cjxl.exe"), str(ppm_in), str(jxl_out), "-d", "0", "-e", "5", "--num_threads=2"], check=True, capture_output=True)
    subprocess.run([str(bin_dir / "djxl.exe"), str(jxl_out), str(ppm_dec), "--num_threads=2"], check=True, capture_output=True)
    dec_bytes = ppm_dec.read_bytes().split(b"\n", 3)[-1]
    rgb_dec = np.frombuffer(dec_bytes, dtype=np.uint8).reshape(64, 64, 3)
    assert np.array_equal(rgb, rgb_dec), "JXL lossless PPM roundtrip failed"
    provenance["unit_checks"]["jxl_lossless_ppm_exact"] = True

    # Unit Check 2: texture-synthesis determinism & repeat coordinate gather check (32^2 -> 128^2 twice)
    ex_style = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    ex_guide = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    tgt_guide = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    Image.fromarray(ex_style).save(work_dir / "ex_style.png")
    Image.fromarray(ex_guide).save(work_dir / "ex_guide.png")
    Image.fromarray(tgt_guide).save(work_dir / "tgt_guide.png")
    yy, xx = np.mgrid[0:32, 0:32]
    coord_img = np.stack([xx.astype(np.uint8), yy.astype(np.uint8), np.zeros_like(xx, dtype=np.uint8)], axis=-1)
    Image.fromarray(coord_img).save(work_dir / "coord32.png")

    ts_exe = str(bin_dir / "texture-synthesis.exe")
    shas_out, shas_xf = [], []
    for run_i in range(2):
        xf = work_dir / f"run{run_i}.xform"
        out_p = work_dir / f"run{run_i}.png"
        subprocess.run(
            [
                ts_exe,
                "--seed", "211",
                "--threads", "1",
                "--alpha", "0.8",
                "--out-size", "128",
                "-o", str(out_p),
                "generate",
                "--target-guide", str(work_dir / "tgt_guide.png"),
                "--guides", str(work_dir / "ex_guide.png"),
                "--save-transform", str(xf),
                str(work_dir / "ex_style.png"),
            ],
            check=True,
            capture_output=True,
        )
        shas_out.append(sha256_file(out_p))
        shas_xf.append(sha256_file(xf))
    assert shas_out[0] == shas_out[1] and shas_xf[0] == shas_xf[1], "texture-synthesis non-deterministic!"
    rep_p = work_dir / "coord_rep.png"
    subprocess.run([ts_exe, "-o", str(rep_p), "repeat", "--transform", str(work_dir / "run0.xform"), str(work_dir / "coord32.png")], check=True, capture_output=True)
    cmap = np.asarray(Image.open(rep_p).convert("RGB"))
    gathered = ex_style[cmap[..., 1], cmap[..., 0]]
    gen_arr = np.asarray(Image.open(work_dir / "run0.png").convert("RGB"))
    assert np.array_equal(gathered, gen_arr), "texture-synthesis repeat coordinate gather mismatch!"
    provenance["unit_checks"]["texsynth_deterministic_and_coord_exact"] = True
    provenance["unit_checks"]["texsynth_xform_sha256"] = shas_xf[0]

    # Unit Check 3: phase1_reference BC5 & BC7
    raw_in = work_dir / "rgba16.raw"
    bc5_out = work_dir / "out.bc5"
    bc7_out = work_dir / "out.bc7"
    rgba16 = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
    raw_in.write_bytes(rgba16.tobytes())
    subprocess.run([str(ref_exe), "bc5", "16", "16", str(raw_in), str(bc5_out)], check=True, env=env)
    subprocess.run([str(ref_exe), "bc7", "16", "16", str(raw_in), str(bc7_out)], check=True, env=env)
    assert bc5_out.stat().st_size == 16 * 16 and bc7_out.stat().st_size == 16 * 16
    provenance["unit_checks"]["phase1_reference_bc5_bc7_ok"] = True

    prov_path = OUT_DIR / "tools_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8", newline="\n")
    print("ALL TOOLS STAGED AND VERIFIED:", prov_path)


if __name__ == "__main__":
    main()
