"""Clone or verify pinned third-party research reference repositories under `open_source_refs/`.

Usage on a new machine:
    python scripts/sync_open_source_refs.py --status
    python scripts/sync_open_source_refs.py
    python scripts/sync_open_source_refs.py --include-extended
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
REFS_DIR = REPO_ROOT / "open_source_refs"

# Core 7 repositories cloned locally during K2/Route-2 research (exact 40-char commit SHAs)
CORE_REPOS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Mapsynth",
        "https://github.com/xirtus/Mapsynth.git",
        "f214b8ba8571c7a2834779e0368d5d0a961302d5",
        "MPL-2.0 — 5/6-band trace.wgsl, calib.rs, masonry.rs, trace_mips.wgsl",
    ),
    (
        "nntc",
        "https://github.com/richgel999/nntc.git",
        "8e1864079ce4a768b3347b0580d7e5d4cbc5a5fe",
        "MIT — Hardware-filtering closed-loop bilinear alternating optimization",
    ),
    (
        "synth-6k",
        "https://github.com/IanCadle/synth-6k.git",
        "c3bd764e9b9a18cf568a855a601a5259a0316e6a",
        "Reference — Zero-DCT 2D-MED + rANS layered parameter planes",
    ),
    (
        "afntc",
        "https://github.com/wrong-nebula/afntc.git",
        "b59e5f8e57533a9364c2802467d243210a0dd8ee",
        "MIT — Anisotropic footprint neural texture compression & WGSL kernels",
    ),
    (
        "BC7AnalyticalEncoder",
        "https://github.com/shaderjp/BC7AnalyticalEncoder.git",
        "955f39f4ded49e5237401dc2d70a8842445dd82e",
        "MIT — Analytical BC7 mode/partition screening in HLSL",
    ),
    (
        "block_compression",
        "https://github.com/hasenbanck/block_compression.git",
        "975d5fa163373f3d91d4be95a7b7a87c3802123a",
        "MIT/Apache-2.0 — Native WebGPU WGSL BC7/BC5 bitstream encoders",
    ),
    (
        "neural_upsampler",
        "https://github.com/richgel999/neural_upsampler.git",
        "c33a4c6aba130e001eb1b442f69d46b392711653",
        "MIT — Compact shared-weight local residual upsampling kernel",
    ),
)

# Extended Round-2 surveyed repositories from docs/MASTER_EXECUTION_PLAN.md §4 (optional clone)
EXTENDED_REPOS: tuple[tuple[str, str, str, str], ...] = (
    (
        "DiffPPTBF",
        "https://github.com/ASTex-ICube/DiffPPTBF.git",
        "5a9911bf",
        "LGPL-2.1 — Differentiable point-process lattice & cellular structure inversion",
    ),
    (
        "vtracer",
        "https://github.com/visioncortex/vtracer.git",
        "959f1560",
        "MIT — Color polygon/spline & centerline vectorization with width recovery",
    ),
    (
        "ddcm-compressed-image-generation",
        "https://github.com/DDCM-2025/ddcm-compressed-image-generation.git",
        "bc98c079",
        "MIT — Deterministic noise codebook selection for ultra-low-bpp generation",
    ),
    (
        "daala",
        "https://github.com/xiph/daala.git",
        "24f889aa",
        "BSD-2-Clause — Perceptual Vector Quantization (gain-shape Householder PVQ)",
    ),
    (
        "mpeg-pcc-tmc2",
        "https://github.com/MPEGGroup/mpeg-pcc-tmc2.git",
        "f891c019fea86e46bed367532248eb25e2c49503",
        "BSD-3-Clause — Harmonic background fill & smoothed push-pull UV padding",
    ),
    (
        "tinyexr",
        "https://github.com/syoyo/tinyexr.git",
        "973cb2ca",
        "BSD/Apache-2.0 (tools/texpipe) — Alpha coverage & Toksvig normal Mip pipeline",
    ),
    (
        "bc_packed",
        "https://github.com/Geolm/bc_packed.git",
        "d54d3f14",
        "Reference — Independent 2D tile Rice-Golomb parallel GPU variable-length decode",
    ),
)


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        return None


def _sync_one(name: str, url: str, rev: str, note: str, status_only: bool) -> bool:
    dest = REFS_DIR / name
    head = _git_head(dest)
    if head is not None:
        matched = head.lower().startswith(rev.lower())
        tag = "OK" if matched else "MISMATCH"
        print(f"[{tag:8s}] {name:34s} head={head[:12]} target={rev[:12]} ({note})")
        if status_only or matched:
            return matched
        print(f"           Checking out {rev} in {dest}...")
        subprocess.run(["git", "-C", str(dest), "fetch", "--all", "--tags"], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", rev], check=True)
        return True

    if status_only:
        print(f"[MISSING ] {name:34s} target={rev[:12]} url={url}")
        return False

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[CLONING ] {name} from {url} -> {dest}")
    subprocess.run(["git", "clone", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", rev], check=True)
    new_head = _git_head(dest) or ""
    ok = new_head.lower().startswith(rev.lower())
    print(f"[{'OK' if ok else 'FAIL':8s}] {name:34s} head={new_head[:12]}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--status", action="store_true", help="Only inspect local open_source_refs/ states")
    ap.add_argument("--include-extended", action="store_true", help="Also clone/check Round-2 extended repos")
    args = ap.parse_args()

    targets = list(CORE_REPOS)
    if args.include_extended:
        targets.extend(EXTENDED_REPOS)

    all_ok = True
    for name, url, rev, note in targets:
        ok = _sync_one(name, url, rev, note, status_only=args.status)
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
