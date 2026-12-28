"""Current visual report: ONE primary DISTS metric plus separate visual conclusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image

from oegproc.judge.dists_metric import dists_evaluator, sha256
from oegproc.judge.visual_quality import assess_quality


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True, help="sRGB render, not a contact sheet")
    parser.add_argument("--recon", type=Path, required=True)
    parser.add_argument("--view", required=True, help="Matched camera/light/Mip/Pre-or-Post-BC")
    parser.add_argument("--display-scale", required=True, help="Actual native/render/display resolution; no implicit resize")
    parser.add_argument("--tile", type=int, help="Explicit native tile side, not an original whole-image DISTS score")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visual-review", type=Path, help="Optional observed verdict/scope/evidence JSON")
    parser.add_argument("--packet", type=Path, action="append", help="Real packet files counted once per scope")
    parser.add_argument("--logical-texels", type=int, help="Denominator for actual stored packet byte accounting")
    args = parser.parse_args()
    if (args.packet and (args.logical_texels is None or args.logical_texels <= 0)) or (not args.packet and args.logical_texels is not None):
        parser.error("--packet and positive --logical-texels must be provided together")
    paths = [p.resolve() for p in args.packet or []]
    if len(set(paths)) != len(paths):
        parser.error("Duplicate paid packet")
    with Image.open(args.ref) as ref, Image.open(args.recon) as rec:
        with dists_evaluator(device=args.device, cpu_threads=args.cpu_threads) as evaluator:
            score = evaluator.compare(ref, rec, view=args.view, display_scale=args.display_scale,
                                      tile_side=args.tile)
    score["reference"] = {"path": str(args.ref.resolve()), "sha256": sha256(args.ref)}
    score["reconstruction"] = {"path": str(args.recon.resolve()), "sha256": sha256(args.recon)}
    review = json.loads(args.visual_review.read_text("utf-8")) if args.visual_review else None
    report = assess_quality(dists_measurements=[score], visual_review=review)
    if paths:
        records = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths]
        total = sum(r["bytes"] for r in records)
        report["packet_scope"] = {"files": records, "actual_bytes": total,
                                  "logical_texels": args.logical_texels,
                                  "bpp": 8 * total / args.logical_texels,
                                  "note": "Caller must include all paid shared/private/metadata bytes in scope"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DISTS {score['mode']}: {score['score']:.8f}; visual {report['visual']['verdict']}; {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
