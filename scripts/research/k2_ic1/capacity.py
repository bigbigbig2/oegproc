"""K2-IC1: accountable 512-square scientific controls. No renderer in the encoder."""
import struct
import zlib
import zstandard as zstd

from common import np, cv2, c3

EDGE = 512
SIZE = EDGE * EDGE
GROUPS = (slice(0, 3), slice(3, 5), slice(5, 7), slice(7, 9))
NAMES = ("rgb", "xy", "ao_rough", "metal_aux")
SECTIONS = (["base", "locator"] + ["band_" + n for n in NAMES] + ["example", "seeds"]
            + ["rest_" + n for n in NAMES])
HEADER = struct.Struct("<4sBBH12I")
TRAILER = struct.Struct("<I")
MODES = ("band", "shift", "fixed", "select", "exact")
COMPRESS = zstd.ZstdCompressor(level=9)


def expand(blob, length):
    if not blob:
        return bytes(length)
    if zstd.frame_content_size(blob) != length:
        raise ValueError("bad field size")
    return zstd.ZstdDecompressor().decompress(blob, max_output_size=length, allow_extra_data=False)


def pack(mode, locator, fields):
    lengths = [len(fields[name]) for name in SECTIONS]
    header = HEADER.pack(b"IC1\0", MODES.index(mode), locator, EDGE, *lengths)
    body = header + b"".join(fields[name] for name in SECTIONS)
    return body + TRAILER.pack(zlib.crc32(body))


def unpack(packet):
    if len(packet) < HEADER.size + TRAILER.size:
        raise ValueError("short")
    body = packet[:-TRAILER.size]
    if zlib.crc32(body) != TRAILER.unpack(packet[-TRAILER.size:])[0]:
        raise ValueError("CRC")
    magic, mode_id, locator, size, *lengths = HEADER.unpack_from(body)
    if (magic != b"IC1\0" or mode_id >= len(MODES) or locator > 2 or size != EDGE
            or sum(lengths) + HEADER.size != len(body) or not lengths[0] or not lengths[1]):
        raise ValueError("frame")
    fields = {}
    cursor = HEADER.size
    for name, length in zip(SECTIONS, lengths, strict=True):
        fields[name] = body[cursor:cursor + length]
        cursor += length
    mode = MODES[mode_id]
    if bool(fields["example"]) != (mode in ("fixed", "select")):
        raise ValueError("missing or unexpected exemplar")
    if len(fields["seeds"]) != (128 if mode == "select" else 0):
        raise ValueError("seed count")
    if mode != "exact" and any(fields["rest_" + n] for n in NAMES):
        raise ValueError("unexpected corrections")
    return mode, locator, fields


def ridge(a):
    _, weight, has, _ = c3.extract_meso_structure_gate(a)
    # The mask is in projected C9 space. A 3-wide filter protects one texel each side.
    alpha = cv2.morphologyEx(a[..., 8], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return (weight > 0) | (alpha > 0), has


def locate(source, base):
    mask, has = ridge(source)
    hair = c3.detect_thin_hairline_filaments(source[..., :3], base[..., :3], has)
    return mask | (hair != 0)


def contour_payload(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sizes = np.asarray([len(c) for c in contours], dtype="<u4")
    pts = b"".join(c.astype("<u2").tobytes() for c in contours)
    return COMPRESS.compress(struct.pack("<I", len(sizes)) + sizes.tobytes() + pts)


def decode_contours(blob):
    size = zstd.frame_content_size(blob)
    # Exterior and hole boundaries have at most 8 connected steps per pixel.
    if not 4 <= size <= 4 + SIZE * (4 + 8 * 4):
        raise ValueError("contour bytes")
    raw = expand(blob, size)
    count, = struct.unpack_from("<I", raw)
    if count > SIZE or len(raw) < count * 4 + 4:
        raise ValueError("bad contour count")
    lengths = np.frombuffer(raw, "<u4", count, 4)
    offset = 4 + 4 * count
    if (lengths == 0).any() or len(raw) != offset + 4 * int(lengths.sum()):
        raise ValueError("invalid path")
    points = np.frombuffer(raw, "<u2", offset=offset).reshape(-1, 1, 2).astype(np.int32)
    if (points >= EDGE).any():
        raise ValueError("invalid coordinates")
    out = np.zeros((EDGE, EDGE), np.uint8)
    if count:
        paths = np.split(points, lengths.cumsum(dtype=np.int64)[:-1])
        cv2.drawContours(out, paths, -1, 1, cv2.FILLED)
    return out.astype(bool)


def location_options(mask, predicted):
    options = [COMPRESS.compress(np.packbits(a).tobytes()) for a in (mask, mask ^ predicted)]
    contour = contour_payload(mask)
    if np.array_equal(decode_contours(contour), mask):
        options.append(contour)
    return options


def decode_mask(kind, payload, base):
    if kind == 2:
        return decode_contours(payload)
    mask = np.unpackbits(np.frombuffer(expand(payload, SIZE // 8), np.uint8)).reshape(EDGE, EDGE).astype(bool)
    if kind == 1:
        mask ^= ridge(base)[0]
    return mask


def differences(source, decoded, mask):
    # Modular residuals are exactly invertible, including 0/255 transitions.
    values = (source[mask] - decoded[mask]).T
    return {n: COMPRESS.compress(values[g].tobytes()) if values[g].any() else b""
            for n, g in zip(NAMES, GROUPS, strict=True)}


def restore(out, fields, mask, prefix):
    count = int(mask.sum())
    for name, g in zip(NAMES, GROUPS, strict=True):
        values = np.frombuffer(expand(fields[prefix + name], count * (g.stop - g.start)), np.uint8)
        out[..., g][mask] += values.reshape(g.stop - g.start, count).T


def exemplar(source, base, mask):
    # 64 is the frozen Hex sample size. The same pixels feed all 16 choices.
    r = source[..., 3:5].astype("<i2") - base[..., 3:5].astype("<i2")
    r[mask] = 0
    samples = r.reshape(8, 64, 8, 64, 2).transpose(0, 2, 1, 3, 4).reshape(64, 64, 64, 2)
    counts = (~mask).reshape(8, 64, 8, 64).sum(axis=(1, 3)).ravel()
    allowed = np.flatnonzero(counts == counts.max())
    energy = np.square(samples[allowed].astype(np.float64)).sum(axis=(1, 2, 3))
    best = allowed[np.argmin(abs(energy - np.median(energy)))]
    return COMPRESS.compress(samples[best].astype("<i2").tobytes())


def generate(example, index, xs, ys, base_xy):
    detail = c3.eval_hextile_global_coords(example, c3.SEED_FIXED + index, xs, ys)
    xy = np.clip(np.rint(base_xy.astype(np.float32) + detail), 0, 255).astype(np.uint8)
    x, y, _ = c3.clamp_unit_disk_xy_u8(xy[..., 0], xy[..., 1])
    return np.stack((x, y), axis=2)


def unpack_example(blob):
    return np.frombuffer(expand(blob, 64 * 64 * 2 * 2), "<i2").reshape(64, 64, 2).astype(np.float32)


def choose_seeds(source, base, mask, payload):
    # 512 / 32 = 16 regions per axis. Four bits select one of 16 seeds.
    example = unpack_example(payload)
    coords = np.arange(EDGE, dtype=np.int32)
    costs = []
    for j in range(16):
        xy = generate(example, j, coords, coords, base[..., 3:5])
        delta = xy.astype(np.int32) - source[..., 3:5]
        delta[mask] = 0
        costs.append(np.square(delta).reshape(16, 32, 16, 32, 2).sum(axis=(1, 3, 4)))
    choices = np.argmin(costs, axis=0).astype(np.uint8).ravel()
    ids = (choices[::2] | (choices[1::2] << 4)).tobytes()
    return ids, int(costs[0].sum()), int(np.min(costs, axis=0).sum())


def synthesize(out, mask, fields):
    example = unpack_example(fields["example"])
    codes = np.frombuffer(fields["seeds"], np.uint8)
    picks = np.zeros((16, 16), np.uint8)
    if codes.size:
        picks.flat[::2] = codes & 15
        picks.flat[1::2] = codes >> 4
    coords = np.arange(EDGE, dtype=np.int32)
    for i, j in np.ndindex(picks.shape):
        ys = slice(i*32, (i+1)*32)
        xs = slice(j*32, (j+1)*32)
        xy = out[ys, xs, 3:5]
        local = generate(example, int(picks[i, j]), coords[xs], coords[ys], xy)
        inside = ~mask[ys, xs]
        xy[inside] = local[inside]


def decode(packet, tmp):
    mode, kind, fields = unpack(packet)
    base, _ = c3.decode_k2b3_packet_independent(fields["base"], None, tmp, "base")
    mask = decode_mask(kind, fields["locator"], base)
    restore(base, fields, mask, "band_")
    if mode in ("select", "fixed"):
        synthesize(base, mask, fields)
    if mode == "exact":
        restore(base, fields, ~mask, "rest_")
    return base, mask


def encode(source, tmp):
    raw, _ = c3.encode_k2b3_direct_mode3_packet(source, 5.5, tmp, "direct")
    base, _ = c3.decode_k2b3_packet_independent(raw, None, tmp, "read")
    mask = locate(source, base)
    predicted = ridge(base)[0]
    shifted = np.roll(mask, (EDGE // 2, EDGE // 2), axis=(0, 1))
    packets = {}
    ledger = dict(band_texels=int(mask.sum()), shifted_overlap=int((mask & shifted).sum()),
                  components=cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1,
                  predicted_intersection=int((predicted & mask).sum()),
                  predicted_union=int((predicted | mask).sum()))
    for mode, use in (("shift", shifted), ("band", mask)):
        options = location_options(use, predicted)
        kind = min(range(len(options)), key=lambda j: len(options[j]))
        ledger[mode + "_locator_lengths"] = list(map(len, options))
        fields = dict.fromkeys(SECTIONS, b"")
        fields.update(base=raw, locator=options[kind])
        fields.update({"band_" + k: v for k, v in differences(source, base, use).items()})
        packets[mode] = pack(mode, kind, fields)
    rest = {"rest_" + k: v for k, v in differences(source, base, ~mask).items()}
    packets["exact"] = pack("exact", kind, {**fields, **rest})
    fields["example"] = exemplar(source, base, mask)
    packets["fixed"] = pack("fixed", kind, fields)
    fields["seeds"], ledger["fixed_sse"], ledger["selected_sse"] = choose_seeds(source, base, mask, fields["example"])
    packets["select"] = pack("select", kind, fields)
    return raw, packets, ledger
