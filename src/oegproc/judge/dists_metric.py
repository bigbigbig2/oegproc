"""Frozen official DISTS adapter for offline rendered PBR visual comparison.

The author model/forward are unchanged: DISTS-pytorch==0.1, VGG16 ImageNet1K V1.
No hidden resize, no quality threshold, no scoring of material data channels.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import hashlib
import importlib.metadata
import importlib.util
import math
import time

from oegproc.paths import TMP_GPU_PROBES_DIR

PACKAGE_VERSION = "0.1"
UPSTREAM_REVISION = "1267d8cb626c98706db3697422701c56a85ebf2e"
WHEEL_SHA256 = "73e54ce13e7cf3ca962ee8e433d129884ec3dc75e00a27af90525e1da760ac61"
SOURCE_SHA256 = "da9162307ae51bc58ffe259e7e778973e8586286652d36c3e9885e94bc269da8"
COEFFICIENT_SHA256 = "f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218"
VGG_NAME = "vgg16-397923af.pth"
VGG_URL = "https://download.pytorch.org/models/" + VGG_NAME
# Official torchvision IMAGENET1K_V1 frozen checkpoint.
VGG_SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
VGG_HASH_PREFIX = VGG_SHA256[:8]
ASSETS_DIR = TMP_GPU_PROBES_DIR / "dists_assets"
MAX_WHOLE_PIXELS = 1024 * 1024
MAX_TILE_SIDE = 768


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(assets_dir: Path = ASSETS_DIR) -> dict:
    """Fail closed on unexpected package/source/weights; never download implicitly."""
    version = importlib.metadata.version("DISTS-pytorch")
    if version != PACKAGE_VERSION:
        raise RuntimeError(f"Expected DISTS-pytorch=={PACKAGE_VERSION}, got {version}")
    spec = importlib.util.find_spec("DISTS_pytorch")
    if spec is None or not spec.origin:
        raise RuntimeError("Install DISTS-pytorch==0.1 first")
    package = Path(spec.origin).parent
    for path, expected in ((package / "DISTS_pt.py", SOURCE_SHA256),
                           (package / "weights.pt", COEFFICIENT_SHA256)):
        if sha256(path) != expected:
            raise RuntimeError(f"Unexpected DISTS source/coefficients: {path}")
    checkpoint = Path(assets_dir) / "torch/hub/checkpoints" / VGG_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Run scripts/setup_dists.py first: missing {checkpoint}")
    vgg_hash = sha256(checkpoint)
    if vgg_hash != VGG_SHA256:
        raise RuntimeError(f"Unexpected VGG16 checkpoint: {vgg_hash}")
    return {
        "package": f"DISTS-pytorch=={version}", "upstream_revision": UPSTREAM_REVISION,
        "source_sha256": SOURCE_SHA256, "coefficients_sha256": COEFFICIENT_SHA256,
        "vgg16_checkpoint": VGG_NAME, "vgg16_sha256": vgg_hash,
        "coefficients_path": package / "weights.pt",
    }


def _tile_spans(length: int, tile_side: int) -> list[tuple[int, int]]:
    # Bound every tile, including the final strip, while preserving all pixels.
    n = math.ceil(length / tile_side)
    if length // n < 32:
        raise ValueError("DISTS tiles must be at least 32 pixels along each axis")
    return [(i * length // n, (i + 1) * length // n) for i in range(n)]


def comparison_regions(width: int, height: int, tile_side: int | None) -> list[tuple[int, int, int, int]]:
    """Return non-overlapping equal-sized-as-possible regions, never resize."""
    if min(width, height) < 32:
        raise ValueError("DISTS inputs must be at least 32 x 32 RGB pixels")
    if tile_side is None:
        if width * height > MAX_WHOLE_PIXELS:
            raise ValueError("Whole-image pixel cap exceeded; use explicit display-scale render or --tile 512")
        return [(0, 0, width, height)]
    if isinstance(tile_side, bool) or not isinstance(tile_side, int) or not 32 <= tile_side <= MAX_TILE_SIDE:
        raise ValueError(f"tile_side must be 32..{MAX_TILE_SIDE}")
    return [(x0, y0, x1, y1) for y0, y1 in _tile_spans(height, tile_side)
            for x0, x1 in _tile_spans(width, tile_side)]


class DistsEvaluator:
    """Use the official forward once per complete view or explicit native tile."""

    def __init__(self, model, torch, device: str, provenance: dict):
        self.model, self.torch, self.device = model, torch, device
        self.provenance = provenance

    def compare(self, reference, reconstruction, *, view: str, display_scale: str,
                tile_side: int | None = None) -> dict:
        from PIL import Image
        import numpy as np
        if not isinstance(reference, Image.Image) or not isinstance(reconstruction, Image.Image):
            raise TypeError("Provide same-view sRGB 8-bit RGB PIL images")
        if reference.mode != "RGB" or reconstruction.mode != "RGB":
            raise ValueError("Render RGB first; no implicit alpha/channel conversion")
        if reference.size != reconstruction.size:
            raise ValueError("Reference and reconstruction dimensions must match; no automatic resize")
        if not view.strip() or not display_scale.strip():
            raise ValueError("Declare render view and actual display/native scale")
        width, height = reference.size
        regions = comparison_regions(width, height, tile_side)
        torch = self.torch
        start = time.perf_counter()
        records = []
        with torch.inference_mode():
            for region in regions:
                def tensor(image):
                    # Identical author input range/layout; do not call resizing helper.
                    rgb = np.array(image.crop(region), dtype=np.uint8, copy=True)
                    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(
                        device=self.device, dtype=torch.float32) / 255.0
                x, y = tensor(reference), tensor(reconstruction)
                score = float(self.model(x, y).item())
                if not math.isfinite(score):
                    raise RuntimeError("Non-finite official DISTS output")
                x0, y0, x1, y1 = region
                records.append({"xyxy": list(region), "pixels": (x1-x0)*(y1-y0), "score": score})
                del x, y
        whole = tile_side is None
        total = sum(row["pixels"] for row in records)
        return {
            "metric": "DISTS", "status": "MEASURED", "lower_is_better": True,
            "view": view, "display_scale": display_scale, "size_wh": [width, height],
            "mode": "WHOLE_IMAGE" if whole else "TILE_AREA_WEIGHTED_DISTS",
            "tile_side": tile_side, "score": sum(r["score"]*r["pixels"] for r in records)/total,
            "tile_scores": [] if whole else records,
            "tile_max": None if whole else max(r["score"] for r in records),
            "seconds": time.perf_counter()-start, "device": self.device,
            "provenance": self.provenance,
            "interpretation": "Relative perceptual score, uncalibrated; not a human visual verdict",
        }


@contextmanager
def dists_evaluator(*, device: str = "cpu", cpu_threads: int = 2,
                    assets_dir: Path = ASSETS_DIR):
    """Lazy offline model; explicit CUDA only, protected by project GPU lock."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if not isinstance(cpu_threads, int) or isinstance(cpu_threads, bool) or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    provenance = verify_assets(assets_dir)
    coefficients = provenance.pop("coefficients_path")
    import torch
    import torchvision
    from torchvision.models import VGG16_Weights
    from DISTS_pytorch import DISTS
    if VGG16_Weights.IMAGENET1K_V1.url != VGG_URL:
        raise RuntimeError("Unexpected torchvision VGG16 weight mapping")
    provenance["torch"] = torch.__version__
    provenance["torchvision"] = torchvision.__version__
    if device == "cuda":
        from oegproc.bc_tail import gpu_lock
        lock = gpu_lock()
    else:
        lock = nullcontext()
    with lock:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        old_threads = torch.get_num_threads()
        old_hub = torch.hub.get_dir()
        model = evaluator = None
        try:
            torch.set_num_threads(cpu_threads)
            torch.hub.set_dir(str(Path(assets_dir) / "torch/hub"))
            # Author's implementation; explicitly load verified package coefficients,
            # avoiding sys.prefix-dependent lookup. No custom network/metric math.
            with torch.random.fork_rng(devices=[]):
                model = DISTS(load_weights=False)
            weights = torch.load(coefficients, map_location="cpu", weights_only=True)
            with torch.no_grad():
                model.alpha.copy_(weights["alpha"])
                model.beta.copy_(weights["beta"])
            model.eval().requires_grad_(False).to(device)
            evaluator = DistsEvaluator(model, torch, device, provenance)
            yield evaluator
        finally:
            if evaluator is not None:
                evaluator.model = None
            del model
            torch.hub.set_dir(old_hub)
            torch.set_num_threads(old_threads)
