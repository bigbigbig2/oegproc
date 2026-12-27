"""Post-decode measurement only. No imports from this module in the encoders."""
import math
import types
import flip_evaluator
from common import np, cv2, k2, judge, Image, REPORT


def flip(a, b):
    e, mean, _ = flip_evaluator.evaluate(
        a, b, "LDR", inputsRGB=True, applyMagma=False, computeMeanError=True, parameters={"ppd": 67.0})
    # FLIP 1.7 returns a scalar channel. Its reported mean can use a serial f32 sum.
    assert e.shape == (*a.shape[:2], 1) and np.isfinite(e).all()
    e = e[..., 0]
    # Check the API result against either accumulation order, allowing f32 rounding.
    serial = float(np.cumsum(e.ravel(), dtype=np.float32)[-1]) / e.size
    assert min(abs(serial - mean), abs(float(e.mean(dtype=np.float64)) - mean)) < 8 * np.finfo(np.float32).eps, (serial, e.mean(), mean)
    return e, float(mean)


def with_probes(probes):
    kernel = judge._render_10probe_ggx
    # Replace the input table only in a private function namespace, never in Judge.
    return types.FunctionType(kernel.__code__, dict(kernel.__globals__, _TEN_PROBES=probes))


def sweep(maps):
    # Fixed surface coords, 5 different viewpoints. The antipodal light is offset by 5 degrees.
    tilt = math.radians(75)
    offset = math.radians(5)
    light = (math.sin(tilt) * math.sin(offset), math.sin(tilt) * math.cos(offset), math.cos(tilt))
    probes = [((0., -math.sin(t), math.cos(t)), light, 3., False)
              for t in np.deg2rad(np.linspace(75, 82, 5))]
    rgb, _ = with_probes(probes)(maps)
    alpha = maps["aux"][..., None, None]
    lin = np.square(rgb.reshape(*alpha.shape[:2], 5, 3))
    return k2.linear_to_srgb(np.clip(alpha * lin + (1 - alpha) * k2.BG_LINEAR, 0, 1))


def groups(values):
    return dict(ordinary=float(np.mean(values[6:9])), grazing=float(values[9]),
                specular=float(np.mean(values[:6])))


def macro_edges(error):
    # Only pairs crossing 32-px selector boundaries, no wrap around the window.
    dx = np.abs(error[:, 32::32] - error[:, 31:-1:32])
    dy = np.abs(error[32::32] - error[31:-1:32])
    return float((dx.mean() + dy.mean()) / 2)


class Reference:
    def __init__(self, gt, active, dynamic):
        self.gt = gt
        self.active = active
        self.rgb, self.tm, _ = k2.render_10probe_ldr(gt, gt["aux"])
        self.rim = active & ~cv2.erode(active.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        self.seq = sweep(gt) if dynamic else None
        assert active.any()

    def measure(self, maps, panels=None):
        rgb, tm, _ = k2.render_10probe_ldr(maps, maps["aux"])
        if panels is not None:
            panels.append(rgb[[6, 9]].copy())
        full, valid, rim = [], [], []
        for a, b in zip(self.rgb, rgb, strict=True):
            e, avg = flip(a, b)
            full.append(avg)
            valid.append(float(e[self.active].mean()))
            if self.rim.any():
                rim.append(float(e[self.rim].mean()))
        diel = self.active & (self.gt["metal"] <= .02)
        n = int(diel.sum())
        leak = maps["metal"][diel]
        out = dict(full=groups(full), active=groups(valid), probes=valid,
                   rim=groups(rim) if rim else None, rim_texels=int(self.rim.sum()),
                   rswd=judge._sliced_wasserstein_with_spatial_tags(self.tm, tm, self.active, macro_tile=128),
                   dielectric_texels=n, metal_p99=float(np.percentile(leak, 99)) if n >= 32 else None,
                   metal_max=float(leak.max()) if n else None,
                   alpha_cross=float(np.mean((maps["aux"][self.active] >= .5) != (self.gt["aux"][self.active] >= .5))))
        if self.seq is not None:
            e_seq = sweep(maps) - self.seq
            out["motion"] = float(np.abs(np.diff(e_seq[self.active], axis=1)).mean())
            out["edge32"] = macro_edges(rgb[9] - self.rgb[9])
        return out


def sheet(name, labels, panels):
    width = 256
    out = Image.new("RGB", (len(labels) * width, width * 2 + 24), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(out)
    for col, (label, panel) in enumerate(zip(labels, panels, strict=True)):
        draw.text((col * width + 3, 3), label, fill="black")
        for idx, view in enumerate(panel):
            thumb = cv2.resize(view, (width, width), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(np.rint(np.clip(thumb, 0, 1) * 255).astype("uint8"))
            out.paste(img, (col * width, 24 + idx * width))
    directory = REPORT / "visuals"
    directory.mkdir(exist_ok=True)
    out.save(directory / (name + ".png"))


def calibration():
    y, x = np.indices((64, 64))
    data = np.zeros((64, 64, 9), np.uint8)
    data[..., :3] = 110
    data[..., 3] = 128
    data[..., 4] = np.where((y + x) % 8 < 4, 100, 156)
    data[..., 5] = data[..., 8] = 255
    data[..., 6] = 96
    maps, _ = k2.c9_to_maps(data)
    orig, _ = judge._render_10probe_ggx(maps)
    copy, _ = with_probes(judge._TEN_PROBES)(maps)
    assert np.array_equal(orig, copy)
    ref = Reference(maps, x >= 3, True)
    same = ref.measure(maps)
    assert same["motion"] == same["rswd"] == same["full"]["ordinary"] == 0
    reverse = ref.measure(dict(maps, ny=-maps["ny"]))
    assert reverse["active"]["ordinary"] > 0 and reverse["motion"] > 0
    return dict(identity=same, reversed=reverse)
