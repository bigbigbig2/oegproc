"""Direct experiments: no visibility information changes on the decoder side."""
import argparse
import subprocess
import tempfile
import time
from pathlib import Path

from common import (np, cv2, paths, Image, WORK, REPORT, SLOTS, ARM, s2, c3, previous,
                    file_hash, read, sha, save, put, original, scene_data, bound_ids,
                    source_mask, render_slots, slot_meta, started)

ARMS = ("original", "smooth", "push", "harmonic")
SAMPLE = (3, 387, 389, 391, 139, 615)
MATERIALS = (0, 229, 125, 44, 220)
PACKETS = WORK / "direct"
FILL = WORK / "tmc/fill.exe"


def fill(method, pixels, protected):
    h, w, channels = pixels.shape
    assert h == w and pixels.dtype == np.uint8 and protected.shape == (h, w)
    groups = []
    for start in range(0, channels, 3):
        src = pixels[:, :, start:start+3]
        triple = np.zeros((3, h, w), np.uint8)
        triple[:src.shape[2]] = src.transpose(2, 0, 1)
        raw = subprocess.check_output([str(FILL), method, str(h)],
            input=protected.astype(np.uint8).tobytes() + triple.tobytes(), timeout=180)
        groups.append(np.frombuffer(raw, np.uint8).reshape(3, h, w)[:src.shape[2]])
    return np.concatenate(groups).transpose(1, 2, 0).copy()


def validate_fill():
    assert file_hash(FILL) == read(REPORT / "tmc_source.json")["executable_sha256"]
    # Constant extension, edge touch, single-hole mean, all occupied and channel order.
    checks = {}
    for method in ("push", "harmonic"):
        for name in ("full", "hole", "edge"):
            data = np.full((32, 32, 4), [9, 33, 88, 247], np.uint8)
            occupied = np.ones((32, 32), bool)
            if name == "hole":
                occupied[13, 17] = False
            if name == "edge":
                occupied[:6, 10:14] = False
            altered = data.copy()
            altered[~occupied] = 0
            output = fill(method, altered, occupied)
            assert np.array_equal(output, data), (method, name, output[~occupied])
            checks[method + "_" + name] = sha(output.tobytes())
    y, x = np.indices((32, 32))
    ramp = np.stack((x * 4, y * 5, x + y), 2).astype("uint8")
    valid = x != -1
    valid[16, 16] = False
    altered = ramp.copy()
    altered[~valid] = 255
    result = fill("harmonic", altered, valid)
    assert np.array_equal(result, ramp)
    checks["harmonic_linear"] = sha(result.tobytes())
    save(REPORT / "fill_calibration.json", checks)


def input_planes(i):
    meta = slot_meta(i)
    assert meta["packets"][ARM]["mode"] == 3 and meta["H"] == meta["W"] == 1024
    path = paths.BISTRO_DIR / meta["uri"]
    with Image.open(path) as image:
        rgba = np.array(image.convert("RGBA"))
    role = meta["role_code"]
    _, w, h, rc, mode, flags, *_ = s2.HEADER_BS2A.unpack_from(original(i))
    assert (h, w, rc, mode) == (1024, 1024, role, 3)
    indices = {c3.ROLE_NM: [0, 1], c3.ROLE_BC: [0, 1, 2], c3.ROLE_MR_GREY: [0],
               c3.ROLE_MR_RGB: [0, 1, 2], c3.ROLE_MR_ORM: [1, 2]}[role]
    if flags & 4:
        indices.append(3)
    return np.ascontiguousarray(rgba[..., indices]), role, file_hash(path)


def encode(pixels, role, tmp):
    count = c3._slot_primary_channel_count(role)
    aux = pixels[..., count] if pixels.shape[-1] > count else None
    return s2.encode_bs2a_direct_slot_packet(pixels[..., :count], aux, role, 5.5, tmp, "uv", effort=7)[0]


def slot_arm(i, arm):
    return PACKETS / f"{i:03d}_{arm}.oegbs2a"


def merged(ctx):
    a = ctx.direct_primary
    return a if ctx.sep_aux is None else np.dstack((a, ctx.sep_aux))


def encode_slot(i, tmp):
    pixels, role, src_sha = input_planes(i)
    uv_path = SLOTS / "uv_masks" / f"uv_{i:03d}.npz"
    with np.load(uv_path, allow_pickle=False) as uv:
        assert int(uv["uv_raster_ver"]) == 2 and str(uv["gltf_sha"]) == file_hash(paths.BISTRO_GLTF_PATH)
        assert tuple(uv["shape"]) == pixels.shape[:2]
        active = np.unpackbits(uv["packed_bits"]).reshape(pixels.shape[:2]).astype(bool)
        assert active.mean() == float(uv["occ"])
    smooth, protected = s2.condition_dead_uv_gutters(pixels, active, 6)
    protected[:6] = protected[-6:] = True
    protected[:, :6] = protected[:, -6:] = True
    smooth = smooth.reshape(pixels.shape)
    smooth[protected] = pixels[protected]
    rows = {}
    for arm in ARMS:
        if arm == "original":
            array = pixels
        elif arm == "smooth":
            array = smooth
        else:
            array = fill(arm, pixels, protected)
        assert np.array_equal(array[protected], pixels[protected])
        data = encode(array, role, tmp)
        if arm == "original":
            assert original(i) == data, f"Baseline byte drift {i}"
        path = slot_arm(i, arm)
        put(path, data)
        decoded = merged(s2.DecodedBs2aSlotContext(path.read_bytes(), tmp, "audit"))
        if arm == "original":
            direct = decoded
        absdiff = np.abs(decoded[active].astype(float) - pixels[active])
        rows[arm] = dict(bytes=len(data), sha=sha(data), protected_input_changes=0,
                         changed_active_values=int(np.count_nonzero(decoded[active] != direct[active])),
                         active_mae_codes=float(absdiff.mean()), active_max_codes=float(absdiff.max()),
                         delta_bytes=len(data)-rows.get("original", {"bytes":len(data)})["bytes"])
    out = dict(id=i, source_sha=src_sha, uv_sha=file_hash(uv_path), active=float(active.mean()),
               locked=float(protected.mean()), role=role, arms=rows)
    save(REPORT / f"direct_slot_{i}.json", out)
    print("slot", i, [rows[a]["bytes"] for a in ARMS], flush=True)


def box(maps):
    return {k: cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA) for k, a in maps.items()}


def assess(mi, scene, meshes, md, tmp):
    from measure import Reference, sheet
    gt = previous._load_bistro_canonical_gt_crop(scene, md, 0, 0, 1024, 1024)
    active = source_mask(scene, meshes, md)
    ref = Reference(gt, active, False)
    ref_mip = Reference(box(gt), cv2.resize(active.astype(np.float32), (512, 512),
                                           interpolation=cv2.INTER_AREA) > 0, False)
    panels = [ref.rgb[[6, 9]].copy()]
    rows = {}
    affected = sorted(set(bound_ids(md)) & set(SAMPLE))
    assert affected
    for arm in ARMS:
        inputs = {}
        for i in affected:
            inputs[i] = slot_arm(i, arm).read_bytes()
            assert sha(inputs[i]) == read(REPORT / f"direct_slot_{i}.json")["arms"][arm]["sha"]
        decoded, bound = render_slots(md, tmp, inputs, 1024)
        rows[arm] = dict(bound_bytes=bound, native=ref.measure(decoded, panels),
                         box_mip1=ref_mip.measure(box(decoded)))
        print("UV", mi, arm, rows[arm]["native"]["active"], flush=True)
    sheet(f"uv_{mi}", ["GT", *ARMS], panels)
    save(REPORT / f"direct_mat_{mi}.json", dict(material=mi, slots=affected, alpha_mode=md["alpha_mode"],
         fraction=float(active.mean()), native_texels=int(active.sum()), results=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("calibrate", "first", "encode", "evaluate"))
    action = parser.parse_args().action
    begin = started()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        if action == "calibrate":
            from measure import calibration
            validate_fill()
            save(REPORT / "metrics_calibration.json", calibration())
        if action == "first":
            encode_slot(SAMPLE[0], Path(tmp))
        if action == "encode":
            assert (REPORT / f"direct_slot_{SAMPLE[0]}.json").exists()
            for i in SAMPLE[1:]:
                if not (REPORT / f"direct_slot_{i}.json").exists():
                    encode_slot(i, Path(tmp))
            save(REPORT / "direct_frozen.json",
                 {slot_arm(i, a).name:file_hash(slot_arm(i, a)) for i in SAMPLE for a in ARMS})
        if action == "evaluate":
            assert len(read(REPORT / "direct_frozen.json")) == len(SAMPLE)*len(ARMS)
            scene, materials, meshes, _ = scene_data()
            assert {mi for mi, m in materials.items() if set(bound_ids(m)) & set(SAMPLE)} == set(MATERIALS)
            for mi in MATERIALS:
                if not (REPORT / f"direct_mat_{mi}.json").exists():
                    assess(mi, scene, meshes, materials[mi], Path(tmp))
    print("completed", action, round(time.monotonic()-begin, 2), flush=True)


if __name__ == "__main__":
    main()
