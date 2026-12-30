"""Blender CPU qualification of exact strip-backed evaluator textures."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optics import make_texture, mip_extents, physical_strip, process_memory, validate_texture
from evaluation import output_path, ref, write


def qualify(output):
    output = output_path(output)
    if output.exists():
        raise FileExistsError("Preserve qualification evidence and choose a fresh directory")
    output.mkdir(parents=True)
    records = []
    start = time.monotonic()
    random = np.random.default_rng(30428885)
    for height, width in ((64, 64), (65, 97)):
        native = random.random((height, width, 9), dtype=np.float32)
        native[:, :, 3:5] = native[:, :, 3:5] * 2. - 1.
        native[0, :4, :3] = np.array([0., .04045, .5, 1.], np.float32)[:, None]
        path = output / f"native_{height}_{width}.npy"
        np.save(path, native, allow_pickle=False)
        metadata = {**ref(path), "native_shape": list(native.shape)}
        # Original implementation builds a complete NumPy physical field and
        # gives OIIO one ROI.All. The strip branch changes only this assembly.
        physical = np.empty((height, width, 10), np.float32)
        for first in range(0, height, 64):
            physical[first:first + 64] = physical_strip(native[first:first + 64])
        spec = oiio.ImageSpec(width, height, 10, oiio.FLOAT)
        spec.channelnames = ("R", "G", "B", "Nx", "Ny", "Nz", "AO", "Rough", "Metal", "Aux")
        spec.alpha_channel = -1
        full = oiio.ImageBuf(spec)
        if not full.set_pixels(oiio.ROI.All, physical):
            raise RuntimeError(full.geterror())
        config = oiio.ImageSpec()
        config.tile_width = config.tile_height = 64
        config.attribute("compression", "lzw")
        config.attribute("wrapmodes", "periodic,periodic")
        config.attribute("maketx:filtername", "box")
        baseline = output / f"full_{height}_{width}.tx"
        if not oiio.ImageBufAlgo.make_texture(oiio.MakeTextureMode.MakeTxTexture, full, str(baseline), config):
            raise RuntimeError(oiio.geterror())
        striped = make_texture(metadata, output / f"strip_{height}_{width}")
        if validate_texture(baseline, native.shape) != striped["levels"]:
            raise ValueError("Different all-Mip extents")
        left, right = oiio.ImageInput.open(str(baseline)), oiio.ImageInput.open(striped["path"])
        levels = []
        try:
            for level, (h, w) in enumerate(mip_extents(height, width)):
                if not left.seek_subimage(0, level) or not right.seek_subimage(0, level):
                    raise ValueError("Missing actual Mip")
                first = left.read_image(format=oiio.FLOAT)
                second = right.read_image(format=oiio.FLOAT)
                if not np.array_equal(first, second):
                    raise ValueError(f"Full/strip Mip difference {height}x{width} level{level}")
                levels.append({"level": level, "shape": [h, w, 10], "values": int(first.size), "max_abs": 0.})
        finally:
            left.close()
            right.close()
        records.append({"native": metadata, "baseline": ref(baseline), "strip": striped, "levels": levels})
    report = {"status": "PASS", "optics": ref(Path(__file__).with_name("optics.py")),
              "qualification": ref(Path(__file__)), "oiio": oiio.VERSION_STRING,
              "cases": records, "seconds": time.monotonic() - start, "memory": process_memory(),
              "scope": "Exact all-channel all-Mip original full ROI versus 64-row ROI construction, no quality verdict"}
    write(output / "qualification.json", report)
    print("QUALIFICATION_PASS", output / "qualification.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    qualify(args.output)
