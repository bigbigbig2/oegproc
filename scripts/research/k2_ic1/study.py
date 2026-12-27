"""Run only the predeclared development windows. Freeze all source choices before evaluating."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import time
import zlib

from common import (np, cv2, WORK, REPORT, ROOT, NREF, previous, k2, c3, sha, file_hash,
                    read, save, put, scene_data, render_slots, source_mask, c9, started)
import capacity as codec

NAMES = read(NREF / "manifest.json")["asset_order"]
BISTRO = [202, 28, 129, 110]
CASES = NAMES + [f"mat{i}" for i in BISTRO]
PACKS = WORK / "capacity"


def case(key, scene):
    if key in NAMES:
        entry = read(NREF / "manifest.json")["assets"][key]
        arrays = []
        for field in ("C_u8", "P_f32"):
            path = ROOT / entry[field]["path"]
            assert file_hash(path) == entry[field]["sha256"], path
            arrays.append(np.load(path, mmap_mode="r")[:512, :512].copy())
        return arrays[0], k2.p10_to_maps(arrays[1])[0], None
    md = scene[1][int(key[3:])]
    maps = previous._load_bistro_canonical_gt_crop(scene[0], md, 0, 0)
    return c9(maps), maps, md


def bc_reference(src, tmp, directory):
    # Same packing as K2-B's 1024 anchor, at the aligned 512 window. CPU only.
    rgba = np.full((512, 512, 4), 255, np.uint8)
    out = np.empty_like(src)
    hashes = {}
    readback = tmp / "readback"
    readback.mkdir(exist_ok=True)
    for p, (fmt, dxgi, indices) in enumerate((("bc7", 98, [0, 1, 2, 8]),
                                               ("bc5", 83, [3, 4]), ("bc7", 98, [5, 6, 7]))):
        rgba.fill(0 if fmt == "bc5" else 255)
        rgba[..., :len(indices)] = src[..., indices]
        raw = tmp / f"p{p}.raw"
        packed = tmp / f"p{p}.bc"
        dds = tmp / f"p{p}.dds"
        raw.write_bytes(rgba.tobytes())
        subprocess.run([str(k2.PHASE1_REF_EXE), fmt, "512", "512", str(raw), str(packed)],
                       check=True, capture_output=True, timeout=60)
        bits = packed.read_bytes()
        assert len(bits) == 512**2
        k2.write_dx10_bc_dds(dds, bits, 512, 512, dxgi)
        put(directory / dds.name, dds.read_bytes())
        hashes[dds.name] = file_hash(dds)
        dest = readback / dds.name
        dest.unlink(missing_ok=True)
        subprocess.run([str(k2.TEXCONV_EXE), "-y", "-nologo", "-nogpu", "-m", "1", "-dx10",
                        "-f", "R8G8B8A8_UNORM", "-o", str(readback), str(dds)], check=True,
                       capture_output=True, timeout=60)
        dec = np.frombuffer(dest.read_bytes()[148:], np.uint8).reshape(512, 512, 4)
        if fmt == "bc7":
            independent = k2.decode_bc7_rgba_blocks_u8(np.frombuffer(bits, np.uint8).reshape(128, 128, 16))
            assert np.array_equal(independent, dec)
        out[..., indices] = dec[..., :len(indices)]
    return out, hashes


def prior_reference(key, tmp, md):
    if md is not None:
        maps, cost = render_slots(md, tmp, {}, 512)
        return maps, dict(bound_slot_bytes=cost, scope="whole slots, excludes binding and index")
    path = previous.STEP1_PROBE_DIR / "nref_packets" / f"{key}_b3_router.oegk2b3"
    entry = read(previous.STEP1_DECISION_PATH)["part_a_nref1_k2b3"]["materials"][key]["paid_candidates"]["b3_router"]
    data = path.read_bytes()
    assert sha(data) == entry["packet_sha256"]
    array, _ = c3.decode_k2b3_packet_independent(data, None, tmp, "router")
    assert sha(array.tobytes()) == entry["decoded_sha256"]
    return k2.c9_to_maps(array)[0], dict(window_bytes=len(data), sha=sha(data))


def oracles(src, mask):
    # Only operate on whole 2x2 cells outside the shared structural region.
    grid = src[..., 3:5].copy().reshape(256, 2, 256, 2, 2)
    allowed = ~mask.reshape(256, 2, 256, 2).any(axis=(1, 3))
    valid = allowed[:, None, :, None, None]
    shuffled = np.where(valid, grid[:, :, :, ::-1], grid)
    restored = np.where(valid, shuffled[:, :, :, ::-1], shuffled)
    assert np.array_equal(grid, restored)
    # Each XY pair is a single 16-bit symbol, not two independent marginals.
    def symbols(xy):
        numbers = xy[..., 0].astype(np.uint16) * 256 + xy[..., 1]
        return np.sort(numbers.transpose(0, 2, 1, 3).reshape(-1, 4), axis=1)
    assert np.array_equal(symbols(shuffled), symbols(grid))
    means = np.rint(grid.mean(axis=(1, 3), keepdims=True)).astype(np.uint8)
    for name, xy in (("swap", shuffled), ("mean", np.where(valid, means, grid))):
        out = src.copy()
        out[..., 3:5] = xy.reshape(512, 512, 2)
        yield name, out, int(allowed.sum())


def malformed(blob):
    # CRC failure, short packet, and semantically invalid header with repaired CRC.
    invalid = bytearray(blob[:-4])
    invalid[5] = 99
    cases = [blob[:-1], blob[:3], blob[:-1] + bytes([blob[-1] ^ 1]),
             invalid + codec.TRAILER.pack(zlib.crc32(invalid))]
    for bad in cases:
        try:
            codec.unpack(bad)
        except ValueError:
            continue
        raise AssertionError("bad packet accepted")
    return len(cases)


def lookup_tests():
    masks = [np.zeros((512, 512), bool), np.ones((512, 512), bool)]
    nested = masks[0].copy()
    nested[:60, 0:50] = True
    nested[10:40, 10:40] = False
    nested[20, 20] = True
    nested[509:, 510] = True
    masks.append(nested)
    zero = np.zeros((512, 512, 9), np.uint8)
    pred = codec.ridge(zero)[0]
    for mask in masks:
        opts = codec.location_options(mask, pred)
        assert len(opts) == 3
        for idx, opt in enumerate(opts):
            assert np.array_equal(mask, codec.decode_mask(idx, opt, zero))
    assert np.array_equal(c9(k2.c9_to_maps(np.full_like(zero, 128))[0]), np.full_like(zero, 128))


def encode_case(key, src, tmp):
    directory = PACKS / key
    raw, packets, info = codec.encode(src, tmp)
    put(directory / "base.oegk2b3", raw)
    z = codec.COMPRESS.compress(src.tobytes())
    put(directory / "c9.zst", z)
    assert codec.expand(z, src.size) == src.tobytes()
    base = c3.decode_k2b3_packet_independent(raw, None, tmp, "verify")[0]
    mask = codec.locate(src, base)
    info.update(key=key, source=sha(src.tobytes()), base_bytes=len(raw), zstd_bytes=len(z),
                base_sha=sha(raw), packets={}, malformed_rejected=malformed(packets["select"]))
    for mode, data in packets.items():
        path = directory / (mode + ".ic1")
        put(path, data)
        acquired = path.read_bytes()
        decoded, actual = codec.decode(acquired, tmp)
        label, kind, fields = codec.unpack(acquired)
        assert mode == label and fields["base"] == raw
        expect = np.roll(mask, (256, 256), axis=(0, 1)) if mode == "shift" else mask
        assert np.array_equal(actual, expect) and np.array_equal(src[actual], decoded[actual])
        if mode == "exact":
            assert np.array_equal(decoded, src)
        elif mode in ("band", "shift"):
            assert np.array_equal(decoded[~actual], base[~actual])
        else:
            err = decoded[..., 3:5].astype(np.int32) - src[..., 3:5]
            assert int(np.square(err).sum()) == info["selected_sse" if mode == "select" else "fixed_sse"]
        costs = {k:len(v) for k, v in fields.items()}
        costs["frame"] = codec.HEADER.size + codec.TRAILER.size
        assert sum(costs.values()) == len(acquired)
        # Diagnostic rest bytes are excluded from partially reconstructed packet sizes.
        extra = codec.differences(src, decoded, ~actual)
        info["packets"][mode] = dict(size=len(acquired), sha=sha(acquired), costs=costs,
            locator_type=kind, decoded=sha(decoded.tobytes()), remaining_bytes={k:len(v) for k,v in extra.items()})
    assert info["selected_sse"] <= info["fixed_sse"]
    assert info["packets"]["select"]["size"] == info["packets"]["fixed"]["size"] + 128
    save(REPORT / f"capacity_{key}.json", info)
    print("packet closure", key, info["band_texels"], [info["packets"][m]["size"] for m in codec.MODES], flush=True)


def evaluate(key, scene, tmp):
    from measure import Reference, sheet
    src, gt, md = case(key, scene)
    record = read(REPORT / f"capacity_{key}.json")
    assert record["source"] == sha(src.tobytes())
    valid = (np.ones((512, 512), bool) if md is None else
             source_mask(scene[0], scene[2], md)[:512, :512])
    ref = Reference(gt, valid, True)
    directory = PACKS / key
    bc, hashes = bc_reference(src, tmp, directory)
    historical, fees = prior_reference(key, tmp, md)
    panels = [ref.rgb[[6, 9]].copy()]
    rows = {}
    for label, maps in (("C9", k2.c9_to_maps(src)[0]), ("BC", k2.c9_to_maps(bc)[0]),
                        ("router" if md is None else "S2A", historical)):
        rows[label] = ref.measure(maps, panels)
    raw = (directory / "base.oegk2b3").read_bytes()
    assert sha(raw) == record["base_sha"]
    base = c3.decode_k2b3_packet_independent(raw, None, tmp, "direct")[0]
    rows["direct"] = ref.measure(k2.c9_to_maps(base)[0], panels)
    for mode in codec.MODES:
        blob = (directory / (mode + ".ic1")).read_bytes()
        tagged = record["packets"][mode]
        assert sha(blob) == tagged["sha"]
        decoded, mask = codec.decode(blob, tmp)
        assert sha(decoded.tobytes()) == tagged["decoded"]
        if mode == "exact":
            assert np.array_equal(src, decoded)
            continue
        rows[mode] = ref.measure(k2.c9_to_maps(decoded)[0], panels)
    for mode, oracle, units in oracles(src, mask):
        rows[mode] = ref.measure(k2.c9_to_maps(oracle)[0], panels)
    sheet("main_" + key, ["GT", *rows], panels)
    meta = dict(key=key, active=int(valid.sum()), oracle_2x2=units, prior=fees, bc=hashes,
                bc_dds_bytes=sum((directory / f).stat().st_size for f in hashes), results=rows)
    save(REPORT / f"views_{key}.json", meta)
    print("views", key, "ok", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("first", "encode", "evaluate"))
    action = parser.parse_args().action
    begin = started()
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        tmp = Path(folder)
        if action == "first":
            lookup_tests()
            key = CASES[0]
            encode_case(key, case(key, None)[0], tmp)
        else:
            scene = scene_data()
            if action == "encode":
                for key in CASES[1:]:
                    if not (REPORT / f"capacity_{key}.json").exists():
                        encode_case(key, case(key, scene)[0], tmp)
                save(REPORT / "capacity_frozen.json",
                     {k:file_hash(REPORT / f"capacity_{k}.json") for k in CASES})
            else:
                frozen = read(REPORT / "capacity_frozen.json")
                for key in CASES:
                    assert file_hash(REPORT / f"capacity_{key}.json") == frozen[key]
                    if not (REPORT / f"views_{key}.json").exists():
                        evaluate(key, scene, tmp)
    print("completed", action, round(time.monotonic()-begin, 2), flush=True)


if __name__ == "__main__":
    main()
