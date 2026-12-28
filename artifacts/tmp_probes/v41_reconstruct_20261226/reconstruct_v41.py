"""Reconstruct and SHA-256 verify all 16 sealed V4.1 physical source evaluation windows."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
REF_DIR = REPO_ROOT / "artifacts/gate_reports/v41_physical_source_20261225/reference"
V4_DIR = REPO_ROOT / "datasets/v4_fixtures/v4"
V41_INPUTS = REPO_ROOT / "benchmarks/v41_physical_source_v1/v41_inputs.json"
V41_SOURCES = REPO_ROOT / "benchmarks/v41_physical_source_v1/v41_sources.json"
V41_SEAL = REPO_ROOT / "benchmarks/v41_physical_source_v1/seal.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "oegproc-v41-verify/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def to_u8_rgb(im: np.ndarray) -> np.ndarray:
    if im.ndim == 2:
        im = np.stack([im, im, im], axis=-1)
    elif im.shape[2] == 4:
        im = im[..., :3]
    im = im[..., ::-1]  # BGR -> RGB
    if im.dtype == np.uint8:
        return np.ascontiguousarray(im)
    if im.dtype == np.uint16:
        return np.ascontiguousarray(((im.astype(np.uint32) + 128) // 257).astype(np.uint8))
    raise ValueError(f"Unexpected image dtype: {im.dtype}")


def main() -> None:
    seal = json.loads(V41_SEAL.read_text("utf-8"))
    assert sha256_file(V41_INPUTS) == seal["v41_inputs_sha256"]
    assert sha256_file(V41_SOURCES) == seal["v41_sources_sha256"]

    inputs = json.loads(V41_INPUTS.read_text("utf-8"))
    sources = json.loads(V41_SOURCES.read_text("utf-8"))
    files_meta = sources["files"]

    dl_root = OUT_DIR / "sources"
    dl_root.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    # Determine exact tasks needed across all 16 windows
    needed_tasks: dict[str, tuple[str, str]] = {}  # task_rel -> (asset_key, expected_md5)
    for wname, wmeta in inputs.items():
        akey = wmeta["key"]
        asset_info = sources["source_assets"][akey]
        use_acc = "accessories" in " ".join(asset_info["lossless_by_legacy"].keys()) and wmeta.get("materials") == [1]
        for leg_k, linfo in asset_info["lossless_by_legacy"].items():
            comp = linfo["component"]
            if akey == "vintage_radio_transceiver":
                if use_acc and not comp.startswith("accessories_"):
                    continue
                if (not use_acc) and comp.startswith("accessories_"):
                    continue
            needed_tasks[linfo["task"]] = (akey, linfo["png_md5"])

    # Resolve local legacy arm.png or Poly Haven URLs
    api_cache: dict[str, dict] = {}
    download_jobs: list[tuple[str, Path, str, str]] = []
    local_paths: dict[str, Path] = {}

    for task_rel, (akey, exp_md5) in sorted(needed_tasks.items()):
        exp_sha = files_meta[task_rel]["sha256"]
        if "/legacy/" in task_rel:
            # Exists locally in datasets/v4_fixtures/v4/<akey>/arm.png
            rel_after = task_rel.split("/legacy/", 1)[1]
            cand = V4_DIR / akey / rel_after
            assert cand.is_file() and sha256_file(cand) == exp_sha, f"Local legacy mismatch: {cand}"
            local_paths[task_rel] = cand
            continue
        dest = dl_root / task_rel
        local_paths[task_rel] = dest
        if dest.is_file() and sha256_file(dest) == exp_sha:
            continue
        if akey not in api_cache:
            api_cache[akey] = get_json(f"https://api.polyhaven.com/files/{akey}")
        # Find matching md5 in Poly Haven API tree
        found_url = None

        def _walk(node):
            nonlocal found_url
            if found_url is not None:
                return
            if isinstance(node, dict):
                if node.get("md5") == exp_md5 and "url" in node:
                    found_url = node["url"]
                    return
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for v in node:
                    _walk(v)

        _walk(api_cache[akey])
        if not found_url:
            raise RuntimeError(f"Could not find md5={exp_md5} in Poly Haven API for {akey} ({task_rel})")
        download_jobs.append((found_url, dest, exp_sha, task_rel))

    print(f"Downloading {len(download_jobs)} lossless Poly Haven PNGs...")

    def _dl_one(job):
        url, dest, exp_sha, task_rel = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            res = subprocess.run(
                ["curl.exe", "-sSL", "--retry", "4", "--retry-all-errors", "-o", str(dest), url]
            )
            if res.returncode == 0 and dest.is_file() and sha256_file(dest) == exp_sha:
                return task_rel
        got = sha256_file(dest) if dest.is_file() else "missing"
        raise RuntimeError(f"SHA mismatch on {task_rel}: got {got}, expected {exp_sha}")

    if download_jobs:
        with ThreadPoolExecutor(max_workers=2) as ex:
            for done_rel in ex.map(_dl_one, download_jobs):
                print(f"  Verified {done_rel}")

    # Load decoded RGB U8 per asset component and slice all 16 windows
    img_cache: dict[str, np.ndarray] = {}
    verified_windows = {}
    for wname, wmeta in inputs.items():
        akey = wmeta["key"]
        asset_info = sources["source_assets"][akey]
        use_acc = (akey == "vintage_radio_transceiver" and wmeta.get("materials") == [1])
        comp_tasks = {}
        for linfo in asset_info["lossless_by_legacy"].values():
            c = linfo["component"]
            if akey == "vintage_radio_transceiver":
                if use_acc and c.startswith("accessories_"):
                    key_c = c[len("accessories_"):]
                    comp_tasks[key_c] = linfo["task"]
                elif (not use_acc) and not c.startswith("accessories_"):
                    comp_tasks[c] = linfo["task"]
            else:
                comp_tasks[c] = linfo["task"]

        diff_task = comp_tasks["Diffuse"] if "Diffuse" in comp_tasks else comp_tasks["diff"]
        nor_task = comp_tasks["nor_gl"]
        arm_task = comp_tasks["arm"]

        for t in (diff_task, nor_task, arm_task):
            if t not in img_cache:
                raw_im = cv2.imread(str(local_paths[t]), cv2.IMREAD_UNCHANGED)
                assert raw_im is not None, f"Failed to read {local_paths[t]}"
                img_cache[t] = to_u8_rgb(raw_im)

        oy, ox = wmeta["origin"]
        diff_crop = img_cache[diff_task][oy:oy + 512, ox:ox + 512]
        nor_crop = img_cache[nor_task][oy:oy + 512, ox:ox + 512]
        arm_crop = img_cache[arm_task][oy:oy + 512, ox:ox + 512]

        with np.load(V4_DIR / f"{wname}.npz", allow_pickle=False) as old_z:
            old_raw = old_z["raw"].copy()
            active = old_z["active"].copy()
            pairs = old_z["pairs"].copy()
            mirror = old_z["mirror"].copy()
            geometry = old_z["geometry"].copy()

        assert sha256_bytes(active.tobytes()) == wmeta["unchanged_array_sha256"]["active"]
        assert sha256_bytes(pairs.tobytes()) == wmeta["unchanged_array_sha256"]["pairs"]
        assert sha256_bytes(mirror.tobytes()) == wmeta["unchanged_array_sha256"]["mirror"]
        assert sha256_bytes(geometry.tobytes()) == wmeta["unchanged_array_sha256"]["geometry"]

        is_model = bool(asset_info.get("model", False))
        new_raw = np.empty((512, 512, 9), dtype=np.uint8)
        new_raw[..., 0:3] = diff_crop
        new_raw[..., 3:5] = nor_crop[..., 0:2]
        new_raw[..., 5] = old_raw[..., 5] if is_model else arm_crop[..., 0]
        new_raw[..., 6] = arm_crop[..., 1]
        new_raw[..., 7] = arm_crop[..., 2]
        new_raw[..., 8] = old_raw[..., 8]

        got_raw_sha = sha256_bytes(new_raw.tobytes())
        assert got_raw_sha == wmeta["raw9_sha256"], (
            f"raw9_sha256 mismatch on {wname}: got {got_raw_sha}, expected {wmeta['raw9_sha256']}"
        )

        out_npz = REF_DIR / f"{wname}.npz"
        np.savez_compressed(
            out_npz,
            raw=new_raw,
            active=active,
            pairs=pairs,
            mirror=mirror,
            geometry=geometry,
        )
        verified_windows[wname] = {
            "raw9_sha256": got_raw_sha,
            "npz_path": str(out_npz),
            "npz_sha256": sha256_file(out_npz),
        }
        print(f"VERIFIED V4.1 window {wname}: raw9_sha256={got_raw_sha[:16]}... exact match!")

    manifest_out = OUT_DIR / "v41_reconstructed_manifest.json"
    manifest_out.write_text(json.dumps(verified_windows, indent=2), encoding="utf-8", newline="\n")
    print("ALL 16/16 V4.1 WINDOWS RECONSTRUCTED AND RAW9-SHA256 VERIFIED!")


if __name__ == "__main__":
    main()
