"""Known-answer qualification of guarded original OT and real patch ordering."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from geomloss import SamplesLoss
from geomloss.sinkhorn_divergence import max_diameter
from field_loss import BLUR, SIZES, origins, patches, physical10, transport
from g_dataset import reference, rss_bytes, write
from joint_patch_loss_qualification import closed_divergence

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR


def run(output):
    output = output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    if output.exists():
        raise FileExistsError("Use a new qualification evidence directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    started = time.monotonic()
    rng = np.random.default_rng(20261230)
    rows = []
    for dtype in (torch.float64, torch.float32):
        for name, x, y in (
            ("separated", [[-.4, .2], [.8, -.1]], [[-.1, .65], [1.1, .3]]),
            ("coincident", [[0., 0.], [0., 0.]], [[0., 0.], [0., 0.]]),
            ("below_blur", [[-.001, .002], [.002, -.001]], [[-.001, .001], [.003, .002]])):
            x = torch.tensor(x, dtype=dtype, requires_grad=True)
            y = torch.tensor(y, dtype=dtype)
            loss = transport(y, x)
            gradient, = torch.autograd.grad(loss, x)
            truth, true_gradient = closed_divergence(x.detach().double().numpy(), y.double().numpy(), BLUR ** 2)
            diameter = max_diameter(x.detach(), y)
            row = {"name": name, "dtype": str(dtype), "bbox_diameter": diameter,
                "public_diameter": max(diameter, BLUR), "value": float(loss), "truth": truth,
                "value_error": abs(float(loss) - truth),
                "gradient_error": float(np.max(np.abs(gradient.numpy() - true_gradient))),
                "finite": bool(torch.isfinite(loss) and torch.isfinite(gradient).all())}
            if diameter > 0:
                auto = SamplesLoss(loss="sinkhorn", p=2, blur=BLUR, scaling=.99, debias=True, backend="tensorized")
                row["difference_from_original_auto"] = abs(float(auto(x, y)) - float(loss))
            rows.append(row)
            if not row["finite"] or row["value_error"] > 2e-6 or row["gradient_error"] > 2e-6:
                raise ValueError("Guarded original transport differs from independent truth")
    yy, xx, cc = np.mgrid[:128, :128, :10]
    encoded = (10000 * yy + 100 * xx + cc).astype(np.float64)
    tensor = torch.from_numpy(encoded.transpose(2, 0, 1)[None])
    sampling = []
    for size in SIZES:
        xy = origins(rng, 128, 128, size)
        histogram = np.bincount((xy[:, 1] % 4) * 4 + xy[:, 0] % 4, minlength=16)
        if not np.array_equal(histogram, np.full(16, 16)) or (xy < 0).any() or (xy > 128 - size).any():
            raise ValueError("Native valid phase-balanced sampling differs")
        actual = patches(tensor, xy, size).numpy()
        expected = np.stack([encoded[y:y+size, x:x+size].ravel() for x, y in xy]) / np.sqrt(10 * size * size)
        if not np.array_equal(actual, expected):
            raise ValueError("Ordered patch vector changed native adjacency/channel order")
        sampling.append({"size": size, "phase_counts": histogram.tolist(), "xy_min": xy.min(0).tolist(),
                         "xy_max": xy.max(0).tolist(), "patch_order_bit_exact": True})
    source = torch.zeros(1, 9, 4, 4)
    source[:, :3] = .5
    source[:, 3:5] = .5
    source[:, 5:] = .75
    physical = physical10(source)
    expected_rgb = ((.5 + .055) / 1.055) ** 2.4
    if abs(float(physical[0, 0, 0, 0]) - expected_rgb) > 1e-7 or not torch.equal(physical[:, 3:6, 0, 0], torch.tensor([[0., 0., 1.]])):
        raise ValueError("Physical10 field units differ from canonical consumer")
    report = {"status": "GUARDED_ORIGINAL_OT_AND_NATIVE_PATCH_KNOWN_ANSWERS_PASS",
        "protocol": "0008a89e95accc652e17f385f4cc22085a04a0c8", "code": reference(__file__),
        "loss_code": reference(Path(__file__).with_name("field_loss.py")), "rows": rows, "sampling": sampling,
        "physical10": physical[0, :, 0, 0].tolist(), "seconds": time.monotonic() - started, "RSS_B": rss_bytes(),
        "scope": "Synthetic exact-value/operator qualification. No trained model, private view, source fit or quality claim."}
    write(output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
