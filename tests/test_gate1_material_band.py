"""Point test for the packed S1 band evaluator on native WebGPU."""

import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.material import eval_bands32


def test_band32_webgpu_reference():
    gains = (16384, -8192, 2048, 4096, -4096, 8192, 512, 256, -256)
    records = b"".join(
        struct.pack("<IhhHHBB9h", seed, kx, ky, phase, warp, exponent, 0, *gains)
        for seed, kx, ky, phase, warp, exponent in (
            (1337, 4096, -8192, 12345, 16384, 4),
            (0, 0, 16384, 0, 0, 8),
            (65535, -1234, 8192, 65535, 1337, 6),
            (0xFFFFFFFF, -16384, -16384, 16384, 8192, 5),
        )
    )
    xy = [(x, y) for y in (-28, -17, -16, -15, -1, 0, 1, 16, 29)
          for x in (240, 247, 255, 256, 257, 263, 271)]
    xy.extend([(2**27, -2**27), (-2**31, 2**31 - 1)])
    expected = np.array([eval_bands32(records, point, (0, 0)) for point in xy], dtype=np.float32)
    payload = {
        "shader": (paths.RUNTIME_WGSL_DIR / "material_band.wgsl").read_text("utf-8"),
        "records": struct.unpack("<32I", records),
        "xy": xy,
    }
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1-band-") as job:
        directory = Path(job)
        (directory / "inputs.json").write_text(json.dumps(payload), encoding="utf-8")
        with gpu_lock(holder="gate1-material-band"):
            subprocess.run(
                ["node", str(paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"), job, "--material-band"],
                cwd=paths.REPO_ROOT, timeout=95, check=True,
            )
        report = json.loads((directory / "output.json").read_text("utf-8"))
    actual = np.array(report["result"], dtype=np.float32).reshape(expected.shape)
    error = float(np.max(np.abs(actual - expected)))
    # Four carriers, each bounded by one. Allow 2e-6 per carrier for f32
    # arithmetic and implementation cosine rounding, plus the sum's rounding.
    print(f"S1 WebGPU ({report['vendor']} {report['adapter']}): {len(xy)} texels, max error {error:.9g}")
    assert error <= 9e-6
