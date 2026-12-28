"""Explicitly obtain the frozen offline evaluator weights; never start CUDA.

Prerequisite: install DISTS-pytorch==0.1 with the existing .venv (uv supported).
"""
from pathlib import Path
import sys

from oegproc.judge.dists_metric import ASSETS_DIR, VGG_URL, VGG_NAME, VGG_HASH_PREFIX, VGG_SHA256, sha256, verify_assets


def main() -> int:
    import torch
    target = ASSETS_DIR / "torch/hub/checkpoints" / VGG_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        torch.hub.download_url_to_file(VGG_URL, str(target), hash_prefix=VGG_HASH_PREFIX)
    actual = sha256(target)
    if actual != VGG_SHA256:
        raise RuntimeError(f"Unexpected official checkpoint hash: {actual}")
    provenance = verify_assets()
    print(f"{target}: {target.stat().st_size} bytes; SHA256 {provenance['vgg16_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
