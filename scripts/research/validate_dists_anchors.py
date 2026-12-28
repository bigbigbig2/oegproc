"""Re-score existing R4 paired PBR render evidence; no encoding/GPU/training.

R4 archive is retained only as a metric anchor. Full-pair previews explicitly
contain fixed 1024x1024 rendered panels, not native 2K/4K observations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageFilter

from oegproc.paths import REPO_ROOT, GATE_REPORTS_DIR, TMP_GPU_PROBES_DIR
from oegproc.judge.dists_metric import dists_evaluator, sha256
from oegproc.judge.visual_quality import assess_quality

OLD_REPORT = GATE_REPORTS_DIR / "k2_r4_synth6k_20261228"
OLD_WORK = TMP_GPU_PROBES_DIR / "k2_r4_synth6k_20261228"
OUTPUT = GATE_REPORTS_DIR / "dists_visual_20261228"
VIEW = "Archived ordinary unclamped GGX PBR material-plane render, Pre-BC"
SCOPE = "Whole 1024x1024 display preview panels from native 2K/4K render; no additional resize"


def split_pair(path: Path):
    """Crop ONLY labels/margins as defined by archived evaluate_whole.py."""
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (2*1024+36, 1024+54):
            raise ValueError(f"Unexpected archived A/B layout: {path}, {image.size}")
        return image.crop((12, 42, 1036, 1066)), image.crop((1048, 42, 2072, 1066))


def packet_receipt(case: str, conditioned: bool):
    if conditioned:
        ledger = json.loads((OLD_REPORT / f"{case}_packet_ledger.json").read_text("utf-8"))
        row = next(item for item in ledger if item["scale"] == 2)
        path = REPO_ROOT / row["packet"].replace("\\", "/")
        n, expected_sha, expected_bytes = row["native_texels"], row["packet_sha256"], row["packet_bytes"]
    else:
        ledger = json.loads((OLD_REPORT / f"{case}_decode.json").read_text("utf-8"))
        row = ledger["author_bake"]
        path = OLD_WORK / "nca_packets" / f"{case}.s6k"
        n, expected_sha, expected_bytes = row["size"]**2, row["packetSHA256"], row["packetBytes"]
    actual_bytes, actual_sha = path.stat().st_size, sha256(path)
    if (actual_bytes, actual_sha) != (expected_bytes, expected_sha):
        raise RuntimeError(f"Archived packet does not match ledger: {path}")
    return {"path": str(path), "actual_bytes": actual_bytes, "sha256": actual_sha,
            "logical_texels": n, "private_bpp": 8*actual_bytes/n,
            "scope": "R4 archived research packet only; not product rate, contains per-material weights",
            "eligible_as_product": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-threads", type=int, default=2)
    args = ap.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    controls = OUTPUT / "controls"
    controls.mkdir(exist_ok=True)
    def save():
        report = {"purpose": "Metric qualification only, uncalibrated, no codec reopened",
                  "original_protocol": "R4 archived ordinary PBR render; see original source and packet ledgers",
                  "measurements": records,
                  "visual_status": "NOT_REVIEWED", "certification": "NOT_CERTIFIED",
                  "note": "Previously liked R4 examples are informal anchors, not independent blind human calibration"}
        (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n","utf-8")
    with dists_evaluator(device="cpu", cpu_threads=args.cpu_threads) as evaluator:
        for case, file, label, cond in (
            ("r4_wood", "render_preview_AB.png", "user_liked_wood_capacity_anchor", True),
            ("r4_door_atlas", "render_preview_AB.png", "user_liked_door_capacity_anchor", True),
            ("r4_door_atlas", "author_render_AB.png", "source_free_low_rate_reconstruction_anchor", False),
        ):
            path = OLD_REPORT / "whole_ab" / case / file
            left, right = split_pair(path)
            result = evaluator.compare(left, right, view=VIEW, display_scale=SCOPE)
            result.update(anchor=label, archived_pair=str(path), archived_pair_sha256=sha256(path),
                          packet=packet_receipt(case, cond))
            records.append(result)
            save()
            print(label, result["score"], result["packet"]["private_bpp"], flush=True)
        # Fixed central crop of an existing whole render: diagnostics, NOT whole scores.
        path = OLD_REPORT / "whole_ab/r4_wood/render_preview_AB.png"
        left, _ = split_pair(path)
        ref = left.crop((256, 256, 768, 768))
        ref.save(controls / "wood_reference_512.png")
        for label, image in (
            ("self_identity", ref.copy()),
            ("phase_shift_4px_wrap_control", ImageChops.offset(ref, 4, 0)),
            ("visible_blur_radius8_control", ref.filter(ImageFilter.GaussianBlur(8))),
        ):
            image.save(controls / (label+".png"))
            result = evaluator.compare(ref, image, view=VIEW,
                display_scale="512x512 central crop from 1024 display render; no resize, diagnostic only")
            result.update(anchor=label, archived_pair=str(path),
                          reference_png=str(controls/"wood_reference_512.png"),
                          reconstruction_png=str(controls/(label+".png")), packet=None)
            records.append(result)
            save()
            print(label, result["score"], flush=True)
        # Verify adapter against direct invocation of AUTHOR forward, identical inputs.
        import numpy as np
        torch = evaluator.torch
        tiny_a, tiny_b = ref.crop((0,0,96,96)), ref.filter(ImageFilter.GaussianBlur(8)).crop((0,0,96,96))
        def author_tensor(im):
            return torch.from_numpy(np.array(im, copy=True)).permute(2,0,1).unsqueeze(0).float()/255
        with torch.inference_mode():
            direct = float(evaluator.model(author_tensor(tiny_a), author_tensor(tiny_b)).item())
        adapted = evaluator.compare(tiny_a, tiny_b, view=VIEW,
                    display_scale="96x96 fixed adapter parity crop")["score"]
        if abs(direct-adapted) > 1e-7:
            raise RuntimeError("Adapter does not match official invocation")
        parity = {"author_direct": direct, "adapter": adapted, "absolute_difference": abs(direct-adapted)}
        receipt = assess_quality(dists_measurements=records)
        summary_path = OUTPUT / "summary.json"
        summary = json.loads(summary_path.read_text("utf-8"))
        summary["adapter_parity"] = parity
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", "utf-8")
        (OUTPUT/"adapter_parity.json").write_text(json.dumps(parity,indent=2)+"\n","utf-8")
        (OUTPUT/"current_quality_report.json").write_text(json.dumps(receipt,indent=2)+"\n","utf-8")
        print("author parity", parity, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
