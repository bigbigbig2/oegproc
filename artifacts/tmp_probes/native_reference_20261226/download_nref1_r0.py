"""Download and inspect the 8 official CC0 1K PBR source assets for NREF-1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
R0_DIR = OUT_DIR / "r0"

ACG_ASSETS = ["Tiles089", "MetalPlates011", "WoodFloor014", "Plastic015A", "MetalWalkway004"]
TC_ASSETS = {
    "Rooftop0001": {
        "detail_url": "https://www.texturecan.com/details/29/",
        "zip_url": "https://www.texturecan.com/downloads/rooftop_0001/rooftop_0001_1k_jQ4mMS.zip",
        "license": "CC0 1.0 (TextureCan)",
    },
    "Fabrics0039": {
        "detail_url": "https://www.texturecan.com/details/274/",
        "zip_url": "https://www.texturecan.com/downloads/fabrics_0039/fabrics_0039_1k_ezZ29L.zip",
        "license": "CC0 1.0 (TextureCan)",
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "oegproc-nref1/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def curl_download(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl.exe",
            "-sSL",
            "--retry",
            "3",
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "-o",
            str(dest),
            url,
        ],
        check=True,
    )


def main() -> None:
    R0_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. AmbientCG 5 assets (1K-PNG)
    for aid in ACG_ASSETS:
        meta = get_json(f"https://ambientcg.com/api/v2/full_json?id={aid}&include=downloadData")
        asset = meta["foundAssets"][0]
        dl_url = None
        for cat in asset["downloadFolders"]["default"]["downloadFiletypeCategories"].values():
            for dl in cat["downloads"]:
                if dl.get("attribute") == "1K-PNG":
                    dl_url = dl["downloadLink"]
                    break
        if not dl_url:
            raise RuntimeError(f"Missing 1K-PNG for {aid}")
        adir = R0_DIR / aid
        zpath = adir / f"{aid}_1K-PNG.zip"
        curl_download(dl_url, zpath)
        ext_dir = adir / "extracted"
        if not ext_dir.exists():
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(ext_dir)
        files = []
        for f in sorted(ext_dir.rglob("*")):
            if f.is_file():
                im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                files.append({
                    "name": f.name,
                    "bytes": f.stat().st_size,
                    "sha256": sha256_bytes(f.read_bytes()),
                    "shape": list(im.shape) if im is not None else None,
                    "dtype": str(im.dtype) if im is not None else None,
                })
        summary[aid] = {"provider": "ambientCG", "url": dl_url, "zip_bytes": zpath.stat().st_size, "files": files}

    # 2. TextureCan 2 assets (1K)
    for aid, info in TC_ASSETS.items():
        adir = R0_DIR / aid
        zpath = adir / f"{aid}_1k.zip"
        curl_download(info["zip_url"], zpath)
        ext_dir = adir / "extracted"
        if not ext_dir.exists():
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(ext_dir)
        files = []
        for f in sorted(ext_dir.rglob("*")):
            if f.is_file():
                im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                files.append({
                    "name": f.name,
                    "bytes": f.stat().st_size,
                    "sha256": sha256_bytes(f.read_bytes()),
                    "shape": list(im.shape) if im is not None else None,
                    "dtype": str(im.dtype) if im is not None else None,
                })
        summary[aid] = {"provider": "TextureCan", "url": info["zip_url"], "zip_bytes": zpath.stat().st_size, "files": files}

    # 3. Poly Haven GreyPlaster (1k PNGs: Diffuse, nor_gl, nor_dx, Rough, AO, Displacement)
    ph_files = get_json("https://api.polyhaven.com/files/grey_plaster")
    gp_dir = R0_DIR / "GreyPlaster" / "extracted"
    gp_dir.mkdir(parents=True, exist_ok=True)
    gp_list = []
    for comp in ("Diffuse", "nor_gl", "nor_dx", "Rough", "AO", "Displacement"):
        if comp in ph_files and "1k" in ph_files[comp] and "png" in ph_files[comp]["1k"]:
            entry = ph_files[comp]["1k"]["png"]
            url = entry["url"]
            fname = Path(url).name
            dest = gp_dir / fname
            curl_download(url, dest)
            im = cv2.imread(str(dest), cv2.IMREAD_UNCHANGED)
            gp_list.append({
                "component": comp,
                "name": fname,
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256_bytes(dest.read_bytes()),
                "expected_md5": entry.get("md5"),
                "actual_md5": hashlib.md5(dest.read_bytes()).hexdigest(),
                "shape": list(im.shape) if im is not None else None,
                "dtype": str(im.dtype) if im is not None else None,
            })
    summary["GreyPlaster"] = {"provider": "PolyHaven", "asset_id": "grey_plaster", "files": gp_list}

    out_json = OUT_DIR / "r0_inspection.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    for aid, v in summary.items():
        print(f"=== {aid} ({v['provider']}) ===")
        for f in v["files"]:
            print(f"  {f['name']}: {f['bytes']} B, shape={f['shape']}, dtype={f['dtype']}")


if __name__ == "__main__":
    main()
