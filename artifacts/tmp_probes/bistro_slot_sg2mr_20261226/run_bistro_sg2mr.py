"""Execute preregistered K1-SG (commit 79ddb34): Bistro Unique Live Source-Slot Compression + Shader Online SG->MR Ledger.

Streams all 254 Bistro materials in 256-row strips (<50 MB peak RAM) and caches per-slot JXL/Zstd results.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import cv2
import flip_evaluator
import numpy as np
from PIL import Image
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oegproc import paths  # noqa: E402
from oegproc.gltf_io import UniversalGltfScene, _linear_to_srgb, _srgb_to_linear  # noqa: E402
from oegproc.judge.judge_v3 import _render_10probe_ggx, evaluate_svbrdf_judge_v3  # noqa: E402
from oegproc.legacy_ddna import specgloss_to_metalrough  # noqa: E402

PROBE_DIR = Path(__file__).resolve().parent
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/bistro_slot_sg2mr_20261226"
TOOLS_BIN = REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin"
CJXL_EXE = TOOLS_BIN / "cjxl.exe"
DJXL_EXE = TOOLS_BIN / "djxl.exe"

TILE = 256
MAGIC_BISTRO_SG = b"OEGBSG01"
MAGIC_ZSTD_SLOT = b"OEGSZST1"
BG_LINEAR = np.float32(((0.5 + 0.055) / 1.055) ** 2.4)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def crc32_u32(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


class BoundedRgbaCache:
    """Bounded LRU cache (max 4 images) for decoded Bistro DDS textures."""

    def __init__(self, scene: UniversalGltfScene, max_items: int = 4) -> None:
        self.scene = scene
        self.max_items = max_items
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, img_idx: int) -> np.ndarray:
        k = int(img_idx)
        if k in self._lru:
            self._lru.move_to_end(k)
            return self._lru[k]
        fpath = self.scene.base_dir / self.scene.gltf["images"][k]["uri"]
        with Image.open(fpath) as pil_im:
            rgba = np.asarray(pil_im.convert("RGBA"))
        self._lru[k] = rgba
        while len(self._lru) > self.max_items:
            self._lru.popitem(last=False)
        return rgba


def inspect_dds_mip_accounting(dds_path: Path) -> dict:
    raw = dds_path.read_bytes()
    if len(raw) < 148 or raw[:4] != b"DDS ":
        return {"total_bytes": len(raw), "header_bytes": 0, "base_bytes": len(raw), "lower_mip_bytes": 0, "mip_levels": 1}
    h, w = struct.unpack_from("<II", raw, 12)
    mips = max(1, struct.unpack_from("<I", raw, 28)[0])
    dxgi = struct.unpack_from("<I", raw, 128)[0]
    blk_bytes = 8 if dxgi in (70, 71, 72, 79, 80, 81) else 16
    base_b = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * blk_bytes
    payload = max(0, len(raw) - 148)
    base_b = min(base_b, payload)
    return {
        "total_bytes": len(raw),
        "header_bytes": 148,
        "base_bytes": base_b,
        "lower_mip_bytes": payload - base_b,
        "mip_levels": int(mips),
        "dxgi_format": int(dxgi),
    }


def compress_channel_grid_zstd3(
    arr_2d: np.ndarray,
    cctx: zstd.ZstdCompressor,
    dedup_bank: dict[str, int] | None = None,
    *,
    return_stream: bool = False,
) -> tuple[int, int, int] | tuple[int, int, int, bytes]:
    vmin = int(arr_2d.min())
    if vmin == int(arr_2d.max()):
        if return_stream:
            return 2, 0, 0, bytes([0, vmin])
        return 2, 0, 0
    H, W = arr_2d.shape
    hdr_b = 1
    pay_b = 0
    hits = 0
    out_buf = bytearray([1]) if return_stream else None
    for y0 in range(0, H, TILE):
        y1 = min(H, y0 + TILE)
        for x0 in range(0, W, TILE):
            x1 = min(W, x0 + TILE)
            tile = np.ascontiguousarray(arr_2d[y0:y1, x0:x1], dtype=np.uint8)
            tmin = int(tile.min())
            if tmin == int(tile.max()):
                hdr_b += 2
                if out_buf is not None:
                    out_buf.extend((0, tmin))
                continue
            raw_t = tile.tobytes()
            if dedup_bank is not None:
                th = f"{tile.shape[0]}x{tile.shape[1]}:" + sha256_bytes(raw_t)
                if th in dedup_bank:
                    hdr_b += 5
                    hits += 1
                    continue
                comp = cctx.compress(raw_t)
                dedup_bank[th] = len(comp)
                hdr_b += 5
                pay_b += len(comp)
            else:
                comp = cctx.compress(raw_t)
                hdr_b += 5
                pay_b += len(comp)
                if out_buf is not None:
                    out_buf.append(1)
                    out_buf.extend(struct.pack("<I", len(comp)))
                    out_buf.extend(comp)
    if out_buf is not None:
        assert len(out_buf) == hdr_b + pay_b
        return hdr_b, pay_b, hits, bytes(out_buf)
    return hdr_b, pay_b, hits


def decode_channel_grid_zstd3(stream: bytes, H: int, W: int, dctx: zstd.ZstdDecompressor) -> np.ndarray:
    if len(stream) < 2:
        raise ValueError("Truncated Zstd-3 channel stream")
    mode = stream[0]
    if mode == 0:
        if len(stream) != 2:
            raise ValueError("Invalid constant Zstd-3 channel stream length")
        return np.full((H, W), stream[1], dtype=np.uint8)
    if mode != 1:
        raise ValueError(f"Unknown Zstd-3 channel mode {mode}")
    out = np.empty((H, W), dtype=np.uint8)
    off = 1
    for y0 in range(0, H, TILE):
        y1 = min(H, y0 + TILE)
        th = y1 - y0
        for x0 in range(0, W, TILE):
            x1 = min(W, x0 + TILE)
            tw = x1 - x0
            if off >= len(stream):
                raise ValueError("Truncated Zstd-3 tile tag")
            tmode = stream[off]
            off += 1
            if tmode == 0:
                if off >= len(stream):
                    raise ValueError("Truncated constant Zstd-3 tile value")
                out[y0:y1, x0:x1] = stream[off]
                off += 1
            elif tmode == 1:
                if off + 4 > len(stream):
                    raise ValueError("Truncated Zstd-3 tile length")
                (clen,) = struct.unpack_from("<I", stream, off)
                off += 4
                if off + clen > len(stream):
                    raise ValueError("Truncated Zstd-3 tile payload")
                try:
                    raw_t = dctx.decompress(stream[off : off + clen], max_output_size=th * tw)
                except zstd.ZstdError as exc:
                    raise ValueError(f"Corrupted Zstd-3 tile payload: {exc}") from exc
                off += clen
                if len(raw_t) != th * tw:
                    raise ValueError("Decompressed Zstd-3 tile size mismatch")
                out[y0:y1, x0:x1] = np.frombuffer(raw_t, dtype=np.uint8).reshape(th, tw)
            else:
                raise ValueError(f"Unknown Zstd-3 tile mode {tmode}")
    if off != len(stream):
        raise ValueError("Trailing bytes in Zstd-3 channel stream")
    return out


def pack_zstd3_slot_packet(H: int, W: int, ch_streams: dict[str, bytes]) -> bytes:
    items = sorted(ch_streams.items())
    hdr = bytearray(struct.pack("<8sHHB", MAGIC_ZSTD_SLOT, H, W, len(items)))
    body = bytearray()
    for name, sb in items:
        nb = name.encode("ascii")
        hdr.extend(struct.pack("<B", len(nb)))
        hdr.extend(nb)
        hdr.extend(struct.pack("<II", len(sb), crc32_u32(sb)))
        body.extend(sb)
    raw = bytes(hdr) + bytes(body)
    return raw + struct.pack("<I", crc32_u32(raw))


def decode_zstd3_slot_packet_independent(pkt: bytes) -> dict[str, np.ndarray]:
    if len(pkt) < 17:
        raise ValueError("Truncated Zstd-3 slot packet")
    raw, (crc,) = pkt[:-4], struct.unpack("<I", pkt[-4:])
    if crc32_u32(raw) != crc:
        raise ValueError("Zstd-3 slot packet outer CRC32 mismatch")
    magic, H, W, n_ch = struct.unpack_from("<8sHHB", raw, 0)
    if magic != MAGIC_ZSTD_SLOT or H <= 0 or W <= 0 or n_ch == 0 or n_ch > 4:
        raise ValueError("Invalid Zstd-3 slot packet header")
    off = 13
    meta = []
    for _ in range(n_ch):
        if off >= len(raw):
            raise ValueError("Truncated Zstd-3 slot channel name len")
        nlen = raw[off]
        off += 1
        if off + nlen + 8 > len(raw):
            raise ValueError("Truncated Zstd-3 slot channel entry")
        cname = raw[off : off + nlen].decode("ascii")
        off += nlen
        slen, scrc = struct.unpack_from("<II", raw, off)
        off += 8
        meta.append((cname, slen, scrc))
    dctx = zstd.ZstdDecompressor()
    decoded: dict[str, np.ndarray] = {}
    for cname, slen, scrc in meta:
        if off + slen > len(raw):
            raise ValueError("Truncated Zstd-3 slot channel stream")
        sb = raw[off : off + slen]
        off += slen
        if crc32_u32(sb) != scrc:
            raise ValueError("Zstd-3 slot channel CRC32 mismatch")
        decoded[cname] = decode_channel_grid_zstd3(sb, H, W, dctx)
    if off != len(raw):
        raise ValueError("Trailing bytes in Zstd-3 slot packet")
    if "diff_r" in decoded:
        decoded["diff"] = np.stack([decoded.pop("diff_r"), decoded.pop("diff_g"), decoded.pop("diff_b")], axis=-1)
    if "spec_l" in decoded:
        l_ch = decoded.pop("spec_l")
        decoded["spec"] = np.stack([l_ch, l_ch, l_ch], axis=-1)
    elif "spec_r" in decoded:
        decoded["spec"] = np.stack([decoded.pop("spec_r"), decoded.pop("spec_g"), decoded.pop("spec_b")], axis=-1)
    return decoded


def decode_bistro_material_bindings_independent(blob: bytes) -> list[dict]:
    if len(blob) < 20:
        raise ValueError("Truncated .oegbsg material binding packet")
    magic, orig_len, comp_len, exp_crc = struct.unpack_from("<8sIII", blob, 0)
    if magic != MAGIC_BISTRO_SG or orig_len <= 0 or orig_len > (8 << 20):
        raise ValueError("Invalid .oegbsg header")
    comp_slice = blob[20:]
    if len(comp_slice) != comp_len or crc32_u32(comp_slice) != exp_crc:
        raise ValueError(".oegbsg payload length or CRC32 mismatch")
    dctx = zstd.ZstdDecompressor()
    try:
        raw_json = dctx.decompress(comp_slice, max_output_size=orig_len)
    except zstd.ZstdError as exc:
        raise ValueError(f"Corrupted .oegbsg Zstd stream: {exc}") from exc
    if len(raw_json) != orig_len:
        raise ValueError(f".oegbsg decompressed length {len(raw_json)} != {orig_len}")
    try:
        data = json.loads(raw_json.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid .oegbsg JSON payload: {exc}") from exc
    if not isinstance(data, list) or len(data) != 254:
        raise ValueError("Unexpected material descriptor count in .oegbsg")
    req_keys = {"mat_index", "workflow", "base_factor", "metallic_factor", "roughness_factor", "diffuse_factor", "specular_factor", "glossiness_factor", "slots"}
    for item in data:
        if not isinstance(item, dict) or not req_keys.issubset(item.keys()):
            raise ValueError("Missing required material binding fields in .oegbsg")
    return data


def encode_jxl_image(arr: np.ndarray, is_srgb: bool, distance: float, work_dir: Path, tag: str) -> tuple[int, bytes]:
    if arr.ndim == 2:
        vmin = int(arr.min())
        if vmin == int(arr.max()):
            return 0, bytes([vmin])
        h, w = arr.shape
        pgm = work_dir / f"{tag}.pgm"
        jxl = work_dir / f"{tag}.jxl"
        pgm.write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(arr).tobytes())
        cmd = [str(CJXL_EXE), str(pgm), str(jxl), "-d", f"{distance:.6g}", "-e", "5", "--num_threads=2"]
        if not is_srgb:
            cmd.extend(["-x", "color_space=Gra_D65_Rel_Lin"])
        subprocess.run(cmd, check=True, capture_output=True)
        b = jxl.read_bytes()
        pgm.unlink(missing_ok=True)
        jxl.unlink(missing_ok=True)
        return 1, b
    else:
        assert arr.ndim == 3 and arr.shape[2] == 3
        if np.all(arr == arr[0, 0]):
            return 2, bytes(int(x) for x in arr[0, 0])
        h, w, _ = arr.shape
        ppm = work_dir / f"{tag}.ppm"
        jxl = work_dir / f"{tag}.jxl"
        ppm.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(arr).tobytes())
        cmd = [str(CJXL_EXE), str(ppm), str(jxl), "-d", f"{distance:.6g}", "-e", "5", "--num_threads=2"]
        if not is_srgb:
            cmd.extend(["-x", "color_space=RGB_D65_SRG_Rel_Lin"])
        subprocess.run(cmd, check=True, capture_output=True)
        b = jxl.read_bytes()
        ppm.unlink(missing_ok=True)
        jxl.unlink(missing_ok=True)
        return 3, b


def parse_pnm_u8(raw: bytes, expected_magic: bytes, expected_h: int, expected_w: int, expected_ch: int) -> np.ndarray:
    n = len(raw)
    i = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i >= n:
            raise ValueError("Truncated PNM header")
        if raw[i : i + 1] == b"#":
            while i < n and raw[i : i + 1] != b"\n":
                i += 1
            continue
        start = i
        while i < n and raw[i] not in b" \t\r\n#":
            i += 1
        tokens.append(raw[start:i])
    if i >= n or raw[i] not in b" \t\r\n":
        raise ValueError("Missing whitespace separator after PNM maxval")
    i += 1
    magic, w_tok, h_tok, max_tok = tokens
    if magic != expected_magic:
        raise ValueError(f"PNM magic mismatch: got {magic!r}, expected {expected_magic!r}")
    try:
        got_w, got_h, maxval = int(w_tok), int(h_tok), int(max_tok)
    except ValueError as exc:
        raise ValueError("Invalid PNM dimensions/maxval") from exc
    if (got_h, got_w) != (expected_h, expected_w) or maxval != 255:
        raise ValueError(f"PNM geometry mismatch: got {got_w}x{got_h}/{maxval}, expected {expected_w}x{expected_h}/255")
    body = raw[i:]
    exp_len = expected_h * expected_w * expected_ch
    if len(body) != exp_len:
        raise ValueError(f"PNM payload length {len(body)} != {exp_len}")
    shape = (expected_h, expected_w, expected_ch) if expected_ch > 1 else (expected_h, expected_w)
    return np.frombuffer(body, dtype=np.uint8).reshape(shape).copy()


def decode_jxl_image(mode: int, payload: bytes, h: int, w: int, work_dir: Path, tag: str) -> np.ndarray:
    if mode == 0:
        if len(payload) != 1:
            raise ValueError("Invalid constant scalar payload")
        return np.full((h, w), payload[0], dtype=np.uint8)
    if mode == 2:
        if len(payload) != 3:
            raise ValueError("Invalid constant RGB payload")
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[...] = np.frombuffer(payload, dtype=np.uint8)
        return out
    if mode not in (1, 3):
        raise ValueError(f"Unknown JXL mode {mode}")
    jxl = work_dir / f"{tag}_dec.jxl"
    ext = "pgm" if mode == 1 else "ppm"
    out_p = work_dir / f"{tag}_dec.{ext}"
    jxl.write_bytes(payload)
    try:
        subprocess.run([str(DJXL_EXE), str(jxl), str(out_p), "--num_threads=2"], check=True, capture_output=True)
        if not out_p.is_file():
            raise ValueError("djxl produced no PNM output")
        raw = out_p.read_bytes()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Corrupted JXL stream rejected by djxl (rc={exc.returncode})") from exc
    finally:
        jxl.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)
    if mode == 1:
        return parse_pnm_u8(raw, b"P5", h, w, 1)
    return parse_pnm_u8(raw, b"P6", h, w, 3)


def resize_slot_strip_u8(arr: np.ndarray | None, full_hw: tuple[int, int], y0: int, y1: int, workflow: str) -> np.ndarray | None:
    """Extract `[y0:y1, 0:We]` on the common display grid without allocating a full 4096^2 float array."""
    if arr is None:
        return None
    He, We = full_hw
    sh, sw = arr.shape[:2]
    if (sh, sw) == (He, We):
        return arr[y0:y1]
    interp = cv2.INTER_AREA if workflow == "ddna" else cv2.INTER_NEAREST_EXACT
    # Resize full U8 array once per material if needed (U8 4K RGB is only 48 MB, vs 192 MB x 6 float32!), or slice proportional rows when divisible
    if He % sh == 0 and We % sw == 0 and interp == cv2.INTER_NEAREST_EXACT:
        ry = He // sh
        rx = We // sw
        ys = np.arange(y0, y1) // ry
        xs = np.arange(We) // rx
        return arr[ys[:, None], xs[None, :]]
    full_u8 = cv2.resize(arr, (We, He), interpolation=interp)
    return full_u8[y0:y1].copy()


def eval_strip_sg2mr_f32(
    diff_strip_u8: np.ndarray | None,
    alpha_strip_u8: np.ndarray | None,
    nx_strip_u8: np.ndarray | None,
    ny_strip_u8: np.ndarray | None,
    gloss_strip_u8: np.ndarray | None,
    spec_strip_u8: np.ndarray | None,
    mat_desc: dict,
    strip_hw: tuple[int, int],
    *,
    orm_rough_strip_u8: np.ndarray | None = None,
    orm_metal_strip_u8: np.ndarray | None = None,
    ao_strip_u8: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate online f32 shader PBR (`ddna`, `specular_glossiness`, and `metallic_roughness`) on a `(hs, We)` strip."""
    hs, ws = strip_hw
    wf = mat_desc["workflow"]
    if diff_strip_u8 is None:
        diff_f = np.ones((hs, ws, 3), dtype=np.float32)
    else:
        d = diff_strip_u8
        if d.ndim == 2:
            d = np.stack([d, d, d], axis=-1)
        diff_f = d.astype(np.float32) * np.float32(1.0 / 255.0)

    is_alpha = mat_desc["alpha_mode"] in ("MASK", "BLEND")
    af_scalar = float(mat_desc["base_factor"][3] if wf == "metallic_roughness" else mat_desc["diffuse_factor"][3])
    if is_alpha and alpha_strip_u8 is not None:
        alpha_f = np.clip((alpha_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.float32(af_scalar), 0.0, 1.0)
    elif is_alpha:
        alpha_f = np.full((hs, ws), np.clip(af_scalar, 0.0, 1.0), dtype=np.float32)
    else:
        alpha_f = np.ones((hs, ws), dtype=np.float32)

    ns = np.float32(mat_desc.get("normal_scale", 1.0))
    if nx_strip_u8 is not None and ny_strip_u8 is not None:
        nx_f = ((nx_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.float32(2.0) - np.float32(1.0)) * ns
        ny_f = ((ny_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.float32(2.0) - np.float32(1.0)) * ns
    else:
        nx_f = np.zeros((hs, ws), dtype=np.float32)
        ny_f = np.zeros((hs, ws), dtype=np.float32)

    if ao_strip_u8 is not None:
        occ_str = np.float32(mat_desc.get("occlusion_strength", 1.0))
        ao_raw = ao_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        ao_f = np.clip(np.float32(1.0) + occ_str * (ao_raw - np.float32(1.0)), 0.0, 1.0)
    else:
        ao_f = np.ones((hs, ws), dtype=np.float32)

    if wf == "metallic_roughness":
        bf3 = np.asarray(mat_desc["base_factor"][:3], dtype=np.float32)
        if bf3[0] == 1.0 and bf3[1] == 1.0 and bf3[2] == 1.0:
            base_srgb = diff_f
        else:
            base_srgb = _linear_to_srgb(np.clip(_srgb_to_linear(diff_f) * bf3, 0.0, 1.0))
        rf = np.float32(mat_desc["roughness_factor"])
        mf = np.float32(mat_desc["metallic_factor"])
        if orm_rough_strip_u8 is not None:
            rough_f = (orm_rough_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * rf
        else:
            rough_f = np.full((hs, ws), float(rf), dtype=np.float32)
        if orm_metal_strip_u8 is not None:
            metal_f = (orm_metal_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * mf
        else:
            metal_f = np.full((hs, ws), float(mf), dtype=np.float32)
    else:
        df3 = np.asarray(mat_desc["diffuse_factor"][:3], dtype=np.float32)
        sf3 = np.asarray(mat_desc["specular_factor"][:3], dtype=np.float32)
        gf = np.float32(mat_desc["glossiness_factor"])

        if gloss_strip_u8 is not None:
            gloss_f = np.clip((gloss_strip_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * gf, 0.0, 1.0)
        else:
            default_g = 0.52 if wf == "ddna" else 1.0
            gloss_f = np.full((hs, ws), np.clip(default_g * float(gf), 0.0, 1.0), dtype=np.float32)

        if spec_strip_u8 is not None:
            s = spec_strip_u8
            if s.ndim == 2:
                s = np.stack([s, s, s], axis=-1)
            spec_lin = np.clip(_srgb_to_linear(s.astype(np.float32) * np.float32(1.0 / 255.0)) * sf3, 0.0, 1.0)
        else:
            spec_lin = np.broadcast_to(sf3, (hs, ws, 3)).copy()

        diff_lin = _srgb_to_linear(diff_f) * df3
        base_lin, rough_f, metal_f = specgloss_to_metalrough(diff_lin, spec_lin, gloss_f)
        base_srgb = _linear_to_srgb(base_lin)

    return {
        "albedo": np.clip(base_srgb, 0.0, 1.0).astype(np.float32),
        "nx": np.clip(nx_f, -0.98, 0.98).astype(np.float32),
        "ny": np.clip(ny_f, -0.98, 0.98).astype(np.float32),
        "ao": np.clip(ao_f, 0.0, 1.0).astype(np.float32),
        "rough": np.clip(rough_f, 0.03, 1.0).astype(np.float32),
        "metal": np.clip(metal_f, 0.0, 1.0).astype(np.float32),
        "aux": np.clip(alpha_f, 0.0, 1.0).astype(np.float32),
    }


def render_ldr_10(maps: dict) -> np.ndarray:
    tm30, _ = _render_10probe_ggx(maps)
    H, W = maps["rough"].shape
    tm = tm30.reshape(H, W, 10, 3).transpose(2, 0, 1, 3)
    disp_lin = np.clip(tm * tm, 0.0, 1.0)
    a = np.clip(maps["aux"], 0.0, 1.0)[None, :, :, None]
    comp = a * disp_lin + (np.float32(1.0) - a) * BG_LINEAR
    return np.ascontiguousarray(_linear_to_srgb(comp), dtype=np.float32)


def eval_flip_against_gt(gt_ldr: np.ndarray, test_ldr: np.ndarray) -> dict:
    p_means = []
    for p_idx in range(10):
        _, m_err, _ = flip_evaluator.evaluate(
            gt_ldr[p_idx],
            test_ldr[p_idx],
            "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": 67.0},
        )
        p_means.append(float(m_err))
    return {
        "ordinary_mean": round(float(np.mean([p_means[i] for i in (6, 7, 8)])), 6),
        "specular_mean": round(float(np.mean([p_means[i] for i in range(6)])), 6),
        "grazing82": round(p_means[9], 6),
        "all10_mean": round(float(np.mean(p_means)), 6),
    }


def main() -> None:
    t0 = time.perf_counter()
    slot_cache_dir = PROBE_DIR / "slot_cache"
    slot_cache_dir.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    proto_src = REPO_ROOT / "docs/research/20261226-k1-bistro-source-slot-online-sg2mr.md"
    proto_copy = REPORT_DIR / "preregistered_protocol.md"
    # Preserve frozen 48-line preregistration snapshot byte-for-byte
    if not proto_copy.is_file():
        proto_lines = proto_src.read_bytes().splitlines(keepends=True)
        proto_copy.write_bytes(b"".join(proto_lines[:48]))

    scene = UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    used_mats = sorted({
        int(scene.gltf["meshes"][mi]["primitives"][0]["material"])
        for mi in range(len(scene.gltf["meshes"]))
        if "material" in scene.gltf["meshes"][mi]["primitives"][0]
    })
    assert len(used_mats) == 254

    img_roles: dict[int, set[str]] = {}
    img_needs_alpha: dict[int, bool] = {}
    img_nm_needs_gloss: dict[int, bool] = {}
    img_mr_needs_gloss_a: dict[int, bool] = {}
    img_mr_needs_orm_gb: dict[int, bool] = {}
    workflow_counts: dict[str, int] = {}
    mat_descriptors = []
    denom_svbrdf_default64 = 0
    denom_with_em_default64 = 0
    denom_svbrdf_min1 = 0

    for mi in used_mats:
        raw_m = scene.gltf["materials"][mi]
        mat = scene.material(mi)
        workflow_counts[mat.workflow] = workflow_counts.get(mat.workflow, 0) + 1
        sg = raw_m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
        b_map = {k: b.image for k, b in mat.bindings.items() if k in ("bc", "nm", "mr", "oc", "em")}
        for slot_k, im_i in b_map.items():
            img_roles.setdefault(im_i, set()).add(slot_k)
            if slot_k == "bc" and mat.alpha_mode in ("MASK", "BLEND"):
                img_needs_alpha[im_i] = True
            if slot_k == "nm" and mat.workflow == "ddna":
                img_nm_needs_gloss[im_i] = True
            if slot_k == "mr" and mat.workflow == "specular_glossiness":
                img_mr_needs_gloss_a[im_i] = True
            if slot_k == "mr" and mat.workflow == "metallic_roughness":
                img_mr_needs_orm_gb[im_i] = True

        sv_dims = [mat.bindings[k].size for k in ("bc", "nm", "mr", "oc") if k in mat.bindings]
        all_dims = [mat.bindings[k].size for k in ("bc", "nm", "mr", "oc", "em") if k in mat.bindings]
        w_sv = max((d[0] for d in sv_dims), default=64)
        h_sv = max((d[1] for d in sv_dims), default=64)
        w_all = max((d[0] for d in all_dims), default=64)
        h_all = max((d[1] for d in all_dims), default=64)
        w_m1 = max((d[0] for d in sv_dims), default=1)
        h_m1 = max((d[1] for d in sv_dims), default=1)

        denom_svbrdf_default64 += w_sv * h_sv
        denom_with_em_default64 += w_all * h_all
        denom_svbrdf_min1 += w_m1 * h_m1

        if mat.workflow == "metallic_roughness":
            spec_fac = [0.04, 0.04, 0.04]
            gloss_fac = float(1.0 - mat.roughness)
        else:
            spec_fac = [float(x) for x in sg.get("specularFactor", [1.0, 1.0, 1.0])]
            gloss_fac = float(sg.get("glossinessFactor", 1.0))

        mat_descriptors.append({
            "mat_index": mi,
            "name": raw_m.get("name", f"mat_{mi}"),
            "workflow": mat.workflow,
            "alpha_mode": mat.alpha_mode,
            "alpha_cutoff": float(raw_m.get("alphaCutoff", 0.5)),
            "double_sided": bool(raw_m.get("doubleSided", False)),
            "base_factor": [float(x) for x in mat.base_factor],
            "metallic_factor": float(mat.metallic),
            "roughness_factor": float(mat.roughness),
            "occlusion_strength": float(mat.occlusion_strength),
            "diffuse_factor": [float(x) for x in sg.get("diffuseFactor", mat.base_factor)],
            "specular_factor": spec_fac,
            "glossiness_factor": gloss_fac,
            "normal_scale": float(mat.normal_scale),
            "emissive_factor": [float(x) for x in mat.emissive],
            "slots": b_map,
            "slot_sizes": {k: list(mat.bindings[k].size) for k in b_map},
            "tex_transforms": {k: mat.bindings[k].transform for k in b_map if mat.bindings[k].transform},
            "samplers": {k: mat.bindings[k].sampler.serialize() for k in b_map},
            "display_hw_svbrdf": [h_sv, w_sv],
            "display_hw_all": [h_all, w_all],
        })

    cctx3 = zstd.ZstdCompressor(level=3)
    mat_table_json = json.dumps(mat_descriptors, separators=(",", ":"), sort_keys=True).encode("utf-8")
    mat_table_comp = cctx3.compress(mat_table_json)
    mat_table_blob = struct.pack("<8sIII", MAGIC_BISTRO_SG, len(mat_table_json), len(mat_table_comp), crc32_u32(mat_table_comp)) + mat_table_comp
    mat_table_path = PROBE_DIR / "bistro_254_material_bindings.oegbsg"
    mat_table_path.write_bytes(mat_table_blob)

    # Verify zero-source independent decode of material binding table
    decoded_mds = decode_bistro_material_bindings_independent(mat_table_path.read_bytes())
    decoded_md_by_idx = {int(d["mat_index"]): d for d in decoded_mds}
    assert len(decoded_md_by_idx) == 254

    # Deterministic 8-window stratified selection (preregistered S1..S4)
    strata = {"S1_no_spec_tex_high_f0": [], "S2_full_diff_ddna_spec": [], "S3_mixed_res_slots": [], "S4_alpha_mask_blend": []}
    for md in mat_descriptors:
        h_sv, w_sv = md["display_hw_svbrdf"]
        if h_sv < 512 or w_sv < 512 or not md["slots"]:
            continue
        sl = md["slots"]
        sizes = {tuple(md["slot_sizes"][k]) for k in sl if k in ("bc", "nm", "mr")}
        key_hash = sha256_bytes(f"BISTRO-SG2MR-V1|{md['mat_index']}".encode("ascii"))
        if md["alpha_mode"] in ("MASK", "BLEND") and "bc" in sl:
            strata["S4_alpha_mask_blend"].append((key_hash, md))
        if len(sizes) > 1:
            strata["S3_mixed_res_slots"].append((key_hash, md))
        if "bc" in sl and "nm" in sl and "mr" in sl:
            strata["S2_full_diff_ddna_spec"].append((key_hash, md))
        if md["workflow"] != "metallic_roughness" and "bc" in sl and "nm" in sl and "mr" not in sl and max(md["specular_factor"]) > 0.045:
            strata["S1_no_spec_tex_high_f0"].append((key_hash, md))

    selected_8_mats: list[tuple[str, dict]] = []
    used_sel_ids: set[int] = set()
    for s_name, cands in strata.items():
        cands.sort(key=lambda x: x[0])
        picked = 0
        for _, md in cands:
            if md["mat_index"] not in used_sel_ids:
                selected_8_mats.append((s_name, md))
                used_sel_ids.add(md["mat_index"])
                picked += 1
                if picked == 2:
                    break

    # Supplemental multi-workflow edge-case audit windows covering non-DDNA SpecGloss with live mr-alpha (120, 242)
    # and native pbrMetallicRoughness metals/glasses (14, 20, 49, 167)
    edge_workflow_mat_ids = [14, 20, 49, 120, 167, 242]
    all_audited_mat_ids = used_sel_ids | set(edge_workflow_mat_ids)

    selected_slot_img_ids = {im_i for _, md in selected_8_mats for k, im_i in md["slots"].items() if k in ("bc", "nm", "mr", "oc")}
    zstslot_img_ids = {
        im_i
        for md in mat_descriptors
        if md["mat_index"] in all_audited_mat_ids
        for k, im_i in md["slots"].items()
        if k in ("bc", "nm", "mr", "oc")
    }

    # 4. Compress all 338 unique source images (keying disk cache strictly on workflow-aware liveness_spec!)
    t_slot0 = time.perf_counter()
    slot_zstd_hdr_b = len(mat_table_blob)
    slot_zstd_pay_b = 0
    slot_jxl_hdr_b = len(mat_table_blob)
    slot_jxl_pay_b = 0
    slot_bc_bytes = 0
    em_zstd_bytes = 0
    authored_dds_base_b = 0
    authored_dds_lower_mip_b = 0
    authored_dds_hdr_b = 0
    live_channel_texels_svbrdf = 0
    dead_channels_eliminated = {
        "ddna_dead_B": 0,
        "mr_only_nm_dead_A": 0,
        "opaque_diff_dead_A": 0,
        "spec_dead_A": 0,
        "spec_greyscale_RGB_to_L": 0,
    }
    per_img_zstd_bytes: dict[int, int] = {}

    def _expected_liveness_spec(im_i: int) -> str:
        roles = img_roles[im_i]
        if not (roles & {"bc", "nm", "mr", "oc"}):
            return "em_only"
        if "nm" in roles:
            return f"nm:gloss={int(img_nm_needs_gloss.get(im_i, False))}"
        if "mr" in roles and "bc" not in roles:
            return f"mr:gloss_a={int(img_mr_needs_gloss_a.get(im_i, False))}:orm_gb={int(img_mr_needs_orm_gb.get(im_i, False))}"
        return f"bc:need_a_flag={int(img_needs_alpha.get(im_i, False))}"

    def _legacy_cache_matches(im_i: int, cached: dict, exp_spec: str) -> bool:
        if cached.get("liveness_spec") == exp_spec:
            return True
        if "liveness_spec" in cached:
            return False
        # Legacy cache had no liveness_spec; it matched exp_spec ONLY for em_only, bc, nm:gloss=1, and mr:gloss_a=0:orm_gb=0
        return exp_spec in ("em_only", "nm:gloss=1", "mr:gloss_a=0:orm_gb=0") or exp_spec.startswith("bc:")

    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="jxl_slots_") as tmp_s:
        wdir = Path(tmp_s)

        def _process_unique_image(im_i: int) -> dict:
            meta_cache_p = slot_cache_dir / f"im_{im_i:03d}.json"
            need_eval_npy = im_i in selected_slot_img_ids
            eval_npz_p = slot_cache_dir / f"im_{im_i:03d}_jxl_dec.npz"
            need_zst = im_i in zstslot_img_ids
            zst_pkt_p = slot_cache_dir / f"im_{im_i:03d}.zstslot"
            exp_spec = _expected_liveness_spec(im_i)

            cached_meta = None
            if meta_cache_p.is_file():
                cand_meta = json.loads(meta_cache_p.read_text("utf-8"))
                if _legacy_cache_matches(im_i, cand_meta, exp_spec):
                    cached_meta = cand_meta
                    if (not need_eval_npy or eval_npz_p.is_file()) and (not need_zst or zst_pkt_p.is_file()):
                        return cached_meta

            local_cctx = zstd.ZstdCompressor(level=3)
            uri = scene.gltf["images"][im_i]["uri"]
            fpath = scene.base_dir / uri
            dds_info = inspect_dds_mip_accounting(fpath)
            with Image.open(fpath) as pil_im:
                rgba = np.asarray(pil_im.convert("RGBA"))
            H, W, _ = rgba.shape
            roles = img_roles[im_i]
            is_svbrdf = bool(roles & {"bc", "nm", "mr", "oc"})

            # Reuse already-verified JXL byte counts when only emitting `.zstslot` for an unchanged image!
            reuse_jxl_only = (
                cached_meta is not None
                and (not need_eval_npy or eval_npz_p.is_file())
                and need_zst
                and not zst_pkt_p.is_file()
            )

            z_hdr = 12
            z_pay = 0
            j_hdr = 12
            j_pay = 0
            bc_b = 0
            live_ch = 0
            dead_counts = {
                "ddna_dead_B": 0,
                "mr_only_nm_dead_A": 0,
                "opaque_diff_dead_A": 0,
                "spec_dead_A": 0,
                "spec_greyscale_RGB_to_L": 0,
            }
            jxl_decoded_for_eval = {}
            zst_streams: dict[str, bytes] = {}

            def _add_zstd_ch(ch_arr: np.ndarray, ch_key: str) -> None:
                nonlocal z_hdr, z_pay
                if need_zst:
                    hb, pb, _, sb = compress_channel_grid_zstd3(ch_arr, local_cctx, None, return_stream=True)
                    zst_streams[ch_key] = sb
                else:
                    hb, pb, _ = compress_channel_grid_zstd3(ch_arr, local_cctx, None)
                z_hdr += hb
                z_pay += pb

            if not is_svbrdf:
                for c, ck in ((0, "em_r"), (1, "em_g"), (2, "em_b")):
                    _add_zstd_ch(rgba[..., c], ck)
                res = {"im_i": im_i, "liveness_spec": exp_spec, "is_svbrdf": False, "dds": dds_info, "em_zstd": z_hdr + z_pay}
                meta_cache_p.write_text(json.dumps(res), encoding="utf-8")
                return res

            n_blks = max(1, (W + 3) // 4) * max(1, (H + 3) // 4)
            if "nm" in roles:
                dead_counts["ddna_dead_B"] += 1
                nm_has_gloss = bool(img_nm_needs_gloss.get(im_i, False))
                ch_list = [(0, "nx"), (1, "ny")]
                if nm_has_gloss:
                    ch_list.append((3, "gloss"))
                else:
                    dead_counts["mr_only_nm_dead_A"] += 1
                live_ch += len(ch_list)
                for c_idx, c_name in ch_list:
                    _add_zstd_ch(rgba[..., c_idx], c_name)
                    if not reuse_jxl_only:
                        jm, jpl = encode_jxl_image(rgba[..., c_idx], False, 1.0, wdir, f"im{im_i}_{c_name}")
                        j_hdr += 5
                        j_pay += len(jpl)
                        if need_eval_npy:
                            jxl_decoded_for_eval[c_name] = decode_jxl_image(jm, jpl, H, W, wdir, f"im{im_i}_{c_name}")
                g_nonconst = nm_has_gloss and (int(rgba[..., 3].min()) != int(rgba[..., 3].max()))
                bc_b += n_blks * (24 if g_nonconst else 16)
            elif "mr" in roles and "bc" not in roles:
                mr_has_gloss_a = bool(img_mr_needs_gloss_a.get(im_i, False))
                if not mr_has_gloss_a:
                    dead_counts["spec_dead_A"] += 1
                is_grey = bool(np.array_equal(rgba[..., 0], rgba[..., 1]) and np.array_equal(rgba[..., 0], rgba[..., 2]))
                if is_grey:
                    dead_counts["spec_greyscale_RGB_to_L"] += 1
                    live_ch += 1
                    _add_zstd_ch(rgba[..., 0], "spec_l")
                    if not reuse_jxl_only:
                        jm, jpl = encode_jxl_image(rgba[..., 0], True, 1.0, wdir, f"im{im_i}_specL")
                        j_hdr += 5
                        j_pay += len(jpl)
                        if need_eval_npy:
                            l_dec = decode_jxl_image(jm, jpl, H, W, wdir, f"im{im_i}_specL")
                            jxl_decoded_for_eval["spec"] = np.stack([l_dec, l_dec, l_dec], axis=-1)
                    s_const = int(rgba[..., 0].min()) == int(rgba[..., 0].max())
                    bc_b += 0 if s_const else (n_blks * 8)
                else:
                    live_ch += 3
                    for c, ck in ((0, "spec_r"), (1, "spec_g"), (2, "spec_b")):
                        _add_zstd_ch(rgba[..., c], ck)
                    if not reuse_jxl_only:
                        jm, jpl = encode_jxl_image(rgba[..., :3], True, 1.0, wdir, f"im{im_i}_specRGB")
                        j_hdr += 5
                        j_pay += len(jpl)
                        if need_eval_npy:
                            jxl_decoded_for_eval["spec"] = decode_jxl_image(jm, jpl, H, W, wdir, f"im{im_i}_specRGB")
                    bc_b += n_blks * 16

                if mr_has_gloss_a:
                    live_ch += 1
                    _add_zstd_ch(rgba[..., 3], "spec_gloss")
                    if not reuse_jxl_only:
                        jmg, jplg = encode_jxl_image(rgba[..., 3], False, 1.0, wdir, f"im{im_i}_specA")
                        j_hdr += 5
                        j_pay += len(jplg)
                        if need_eval_npy:
                            jxl_decoded_for_eval["spec_gloss"] = decode_jxl_image(jmg, jplg, H, W, wdir, f"im{im_i}_specA")
                    a_const = int(rgba[..., 3].min()) == int(rgba[..., 3].max())
                    bc_b += 0 if a_const else (n_blks * 8)  # separate linear BC4_UNORM gloss plane
            else:
                need_a = bool(img_needs_alpha.get(im_i, False) and int(rgba[..., 3].min()) < 255)
                if not need_a:
                    dead_counts["opaque_diff_dead_A"] += 1
                live_ch += 4 if need_a else 3
                for c, ck in ((0, "diff_r"), (1, "diff_g"), (2, "diff_b")):
                    _add_zstd_ch(rgba[..., c], ck)
                if not reuse_jxl_only:
                    jm, jpl = encode_jxl_image(rgba[..., :3], True, 1.0, wdir, f"im{im_i}_diffRGB")
                    j_hdr += 5
                    j_pay += len(jpl)
                    if need_eval_npy:
                        jxl_decoded_for_eval["diff"] = decode_jxl_image(jm, jpl, H, W, wdir, f"im{im_i}_diffRGB")
                if need_a:
                    _add_zstd_ch(rgba[..., 3], "alpha")
                    if not reuse_jxl_only:
                        jma, jpla = encode_jxl_image(rgba[..., 3], False, 1.0, wdir, f"im{im_i}_diffA")
                        j_hdr += 5
                        j_pay += len(jpla)
                        if need_eval_npy:
                            jxl_decoded_for_eval["alpha"] = decode_jxl_image(jma, jpla, H, W, wdir, f"im{im_i}_diffA")
                bc_b += n_blks * 16

            if reuse_jxl_only:
                assert cached_meta is not None
                assert z_hdr == cached_meta["z_hdr"] and z_pay == cached_meta["z_pay"]
                j_hdr = cached_meta["j_hdr"]
                j_pay = cached_meta["j_pay"]
            elif need_eval_npy:
                np.savez_compressed(eval_npz_p, **jxl_decoded_for_eval)

            if need_zst:
                zst_pkt_p.write_bytes(pack_zstd3_slot_packet(H, W, zst_streams))

            res = {
                "im_i": im_i,
                "liveness_spec": exp_spec,
                "is_svbrdf": True,
                "H": H,
                "W": W,
                "live_ch": live_ch,
                "dds": dds_info,
                "z_hdr": z_hdr,
                "z_pay": z_pay,
                "j_hdr": j_hdr,
                "j_pay": j_pay,
                "bc_b": bc_b,
                "dead_counts": dead_counts,
            }
            meta_cache_p.write_text(json.dumps(res), encoding="utf-8")
            return res

        all_img_ids = sorted(img_roles.keys())
        with ThreadPoolExecutor(max_workers=3) as ex:
            for idx_done, r in enumerate(ex.map(_process_unique_image, all_img_ids), 1):
                dds = r["dds"]
                authored_dds_base_b += dds["base_bytes"]
                authored_dds_lower_mip_b += dds["lower_mip_bytes"]
                authored_dds_hdr_b += dds["header_bytes"]
                if not r["is_svbrdf"]:
                    em_zstd_bytes += r["em_zstd"]
                else:
                    slot_zstd_hdr_b += r["z_hdr"]
                    slot_zstd_pay_b += r["z_pay"]
                    slot_jxl_hdr_b += r["j_hdr"]
                    slot_jxl_pay_b += r["j_pay"]
                    slot_bc_bytes += r["bc_b"]
                    live_channel_texels_svbrdf += r["H"] * r["W"] * r["live_ch"]
                    per_img_zstd_bytes[r["im_i"]] = r["z_hdr"] + r["z_pay"]
                    for dk, dv in r["dead_counts"].items():
                        dead_channels_eliminated[dk] = dead_channels_eliminated.get(dk, 0) + dv
                if idx_done % 50 == 0 or idx_done == len(all_img_ids):
                    print(f"  Compressed {idx_done}/{len(all_img_ids)} unique Bistro DDS images ({time.perf_counter()-t_slot0:.1f}s)")

    gc.collect()

    # 5. Stream all 254 materials in 256-row strips (<50 MB RAM!) for M9-Expanded and M9-Dedup Zstd-3 + BC7/BC5 ledgers!
    t_m9_0 = time.perf_counter()
    lru_rgba = BoundedRgbaCache(scene, max_items=4)
    m9_exp_hdr_b = 32
    m9_exp_pay_b = 0
    m9_dedup_hdr_b = 32
    m9_dedup_shared_pay_b = 0
    m9_dedup_tile_hits = 0
    m9_bc_expanded_bytes = 0
    m9_nonconst_channel_texels = 0
    m9_synth_nonconst_metal_mats = 0
    m9_synth_nonconst_metal_no_spectex_mats = 0
    m9_dedup_bank: dict[str, int] = {}

    per_mat_slot_cold_read_zstd: list[int] = []
    eval_m9_u8_512: dict[int, np.ndarray] = {}

    for idx_m, md in enumerate(mat_descriptors, 1):
        mi = md["mat_index"]
        sl = md["slots"]
        He, We = md["display_hw_svbrdf"]
        wf = md["workflow"]

        diff_im = lru_rgba.get(sl["bc"]) if "bc" in sl else None
        nm_im = lru_rgba.get(sl["nm"]) if "nm" in sl else None
        mr_im = lru_rgba.get(sl["mr"]) if "mr" in sl else None
        oc_im = lru_rgba.get(sl["oc"]) if "oc" in sl else None

        interp = cv2.INTER_AREA if wf == "ddna" else cv2.INTER_NEAREST_EXACT
        diff_rgb_u8 = (
            (diff_im[..., :3] if diff_im.shape[:2] == (He, We) else cv2.resize(diff_im[..., :3], (We, He), interpolation=interp))
            if diff_im is not None
            else None
        )
        alpha_u8 = (
            (diff_im[..., 3] if diff_im.shape[:2] == (He, We) else cv2.resize(diff_im[..., 3], (We, He), interpolation=interp))
            if (diff_im is not None and md["alpha_mode"] in ("MASK", "BLEND"))
            else None
        )
        nx_u8 = (
            (nm_im[..., 0] if nm_im.shape[:2] == (He, We) else cv2.resize(nm_im[..., 0], (We, He), interpolation=interp))
            if nm_im is not None
            else None
        )
        ny_u8 = (
            (nm_im[..., 1] if nm_im.shape[:2] == (He, We) else cv2.resize(nm_im[..., 1], (We, He), interpolation=interp))
            if nm_im is not None
            else None
        )
        ao_u8 = (
            (oc_im[..., 0] if oc_im.shape[:2] == (He, We) else cv2.resize(oc_im[..., 0], (We, He), interpolation=interp))
            if oc_im is not None
            else None
        )

        gloss_u8 = None
        spec_u8 = None
        orm_rough_u8 = None
        orm_metal_u8 = None
        if wf == "ddna":
            if nm_im is not None:
                gloss_u8 = nm_im[..., 3] if nm_im.shape[:2] == (He, We) else cv2.resize(nm_im[..., 3], (We, He), interpolation=interp)
            if mr_im is not None:
                spec_u8 = mr_im[..., :3] if mr_im.shape[:2] == (He, We) else cv2.resize(mr_im[..., :3], (We, He), interpolation=interp)
        elif wf == "specular_glossiness":
            if mr_im is not None:
                gloss_u8 = mr_im[..., 3] if mr_im.shape[:2] == (He, We) else cv2.resize(mr_im[..., 3], (We, He), interpolation=interp)
                spec_u8 = mr_im[..., :3] if mr_im.shape[:2] == (He, We) else cv2.resize(mr_im[..., :3], (We, He), interpolation=interp)
        elif wf == "metallic_roughness":
            if mr_im is not None:
                orm_rough_u8 = mr_im[..., 1] if mr_im.shape[:2] == (He, We) else cv2.resize(mr_im[..., 1], (We, He), interpolation=interp)
                orm_metal_u8 = mr_im[..., 2] if mr_im.shape[:2] == (He, We) else cv2.resize(mr_im[..., 2], (We, He), interpolation=interp)
        else:
            raise ValueError(f"Unsupported workflow {wf}")

        ch_gmin = [255] * 9
        ch_gmax = [0] * 9
        ch_exp_hdr = [1] * 9
        ch_exp_pay = [0] * 9
        ch_ded_hdr = [1] * 9
        ch_ded_new_entries: list[list[tuple[str, int]]] = [[] for _ in range(9)]
        ch_ded_hits = [0] * 9

        if mi in used_sel_ids:
            u8_512_strips: list[np.ndarray] = []

        for y0 in range(0, He, TILE):
            y1 = min(He, y0 + TILE)
            hs = y1 - y0
            st_maps = eval_strip_sg2mr_f32(
                diff_rgb_u8[y0:y1] if diff_rgb_u8 is not None else None,
                alpha_u8[y0:y1] if alpha_u8 is not None else None,
                nx_u8[y0:y1] if nx_u8 is not None else None,
                ny_u8[y0:y1] if ny_u8 is not None else None,
                gloss_u8[y0:y1] if gloss_u8 is not None else None,
                spec_u8[y0:y1] if spec_u8 is not None else None,
                md,
                (hs, We),
                orm_rough_strip_u8=orm_rough_u8[y0:y1] if orm_rough_u8 is not None else None,
                orm_metal_strip_u8=orm_metal_u8[y0:y1] if orm_metal_u8 is not None else None,
                ao_strip_u8=ao_u8[y0:y1] if ao_u8 is not None else None,
            )
            C9_st = np.empty((hs, We, 9), dtype=np.uint8)
            C9_st[..., 0:3] = np.clip(np.rint(st_maps["albedo"] * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 3] = np.clip(np.rint((st_maps["nx"] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 4] = np.clip(np.rint((st_maps["ny"] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 5] = np.clip(np.rint(st_maps["ao"] * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 6] = np.clip(np.rint(st_maps["rough"] * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 7] = np.clip(np.rint(st_maps["metal"] * 255.0), 0, 255).astype(np.uint8)
            C9_st[..., 8] = np.clip(np.rint(st_maps["aux"] * 255.0), 0, 255).astype(np.uint8)

            if mi in used_sel_ids and y0 < 512:
                ym = min(hs, 512 - y0)
                u8_512_strips.append(C9_st[:ym, :512].copy())

            for c in range(9):
                ch_s = C9_st[..., c]
                cmin = int(ch_s.min())
                cmax = int(ch_s.max())
                if cmin < ch_gmin[c]:
                    ch_gmin[c] = cmin
                if cmax > ch_gmax[c]:
                    ch_gmax[c] = cmax
                for x0 in range(0, We, TILE):
                    x1 = min(We, x0 + TILE)
                    tile = np.ascontiguousarray(ch_s[:, x0:x1], dtype=np.uint8)
                    tmin = int(tile.min())
                    if tmin == int(tile.max()):
                        ch_exp_hdr[c] += 2
                        ch_ded_hdr[c] += 2
                        continue
                    raw_t = tile.tobytes()
                    comp = cctx3.compress(raw_t)
                    ch_exp_hdr[c] += 5
                    ch_exp_pay[c] += len(comp)

                    th = f"{tile.shape[0]}x{tile.shape[1]}:" + sha256_bytes(raw_t)
                    if th in m9_dedup_bank:
                        ch_ded_hdr[c] += 5
                        ch_ded_hits[c] += 1
                    else:
                        m9_dedup_bank[th] = len(comp)
                        ch_ded_hdr[c] += 5
                        ch_ded_new_entries[c].append((th, len(comp)))

        del diff_rgb_u8, alpha_u8, nx_u8, ny_u8, ao_u8, gloss_u8, spec_u8, orm_rough_u8, orm_metal_u8

        if mi in used_sel_ids:
            eval_m9_u8_512[mi] = np.concatenate(u8_512_strips, axis=0)

        if wf in ("ddna", "specular_glossiness") and ch_gmin[7] != ch_gmax[7]:
            m9_synth_nonconst_metal_mats += 1
            if "mr" not in sl:
                m9_synth_nonconst_metal_no_spectex_mats += 1

        m9_exp_hdr_b += 16
        m9_dedup_hdr_b += 16
        for c in range(9):
            if ch_gmin[c] == ch_gmax[c]:
                m9_exp_hdr_b += 2
                m9_dedup_hdr_b += 2
            else:
                m9_nonconst_channel_texels += He * We
                m9_exp_hdr_b += ch_exp_hdr[c]
                m9_exp_pay_b += ch_exp_pay[c]
                m9_dedup_hdr_b += ch_ded_hdr[c]
                m9_dedup_shared_pay_b += sum(clen for _, clen in ch_ded_new_entries[c])
                m9_dedup_tile_hits += ch_ded_hits[c]

        n_blks = max(1, (We + 3) // 4) * max(1, (He + 3) // 4)
        m9_bc_expanded_bytes += n_blks * 48
        cold_slot_b = sum(per_img_zstd_bytes[im_i] for k, im_i in sl.items() if k in ("bc", "nm", "mr", "oc"))
        per_mat_slot_cold_read_zstd.append(cold_slot_b)

        if idx_m % 50 == 0 or idx_m == 254:
            print(f"  Streamed {idx_m}/254 Bistro canonical M9 materials ({time.perf_counter()-t_m9_0:.1f}s)")

    # 6. Zero-source Zstd-3 slot decode helper + 8-window S1..S4 audit + 6-window multi-workflow edge-case audit!
    loaded_zst_slots: dict[int, dict[str, np.ndarray]] = {}
    for im_i in sorted(zstslot_img_ids):
        loaded_zst_slots[im_i] = decode_zstd3_slot_packet_independent((slot_cache_dir / f"im_{im_i:03d}.zstslot").read_bytes())

    def _eval_zero_source_slot_crop(md_dec: dict, slot_dict_by_img: dict[int, dict[str, np.ndarray]], crop_h: int, crop_w: int) -> dict[str, np.ndarray]:
        sl = md_dec["slots"]
        He, We = md_dec["display_hw_svbrdf"]
        wf = md_dec["workflow"]
        s_bc = slot_dict_by_img[sl["bc"]] if "bc" in sl else {}
        s_nm = slot_dict_by_img[sl["nm"]] if "nm" in sl else {}
        s_mr = slot_dict_by_img[sl["mr"]] if "mr" in sl else {}
        s_oc = slot_dict_by_img[sl["oc"]] if "oc" in sl else {}
        if wf == "ddna":
            g_src = s_nm.get("gloss")
        elif wf == "specular_glossiness":
            g_src = s_mr.get("spec_gloss")
        else:
            g_src = None
        return eval_strip_sg2mr_f32(
            resize_slot_strip_u8(s_bc["diff"], (He, We), 0, crop_h, wf)[:, :crop_w] if "diff" in s_bc else None,
            resize_slot_strip_u8(s_bc["alpha"], (He, We), 0, crop_h, wf)[:, :crop_w] if "alpha" in s_bc else None,
            resize_slot_strip_u8(s_nm["nx"], (He, We), 0, crop_h, wf)[:, :crop_w] if "nx" in s_nm else None,
            resize_slot_strip_u8(s_nm["ny"], (He, We), 0, crop_h, wf)[:, :crop_w] if "ny" in s_nm else None,
            resize_slot_strip_u8(g_src, (He, We), 0, crop_h, wf)[:, :crop_w] if g_src is not None else None,
            resize_slot_strip_u8(s_mr["spec"], (He, We), 0, crop_h, wf)[:, :crop_w] if "spec" in s_mr else None,
            md_dec,
            (crop_h, crop_w),
            orm_rough_strip_u8=resize_slot_strip_u8(s_mr["orm_rough"], (He, We), 0, crop_h, wf)[:, :crop_w] if "orm_rough" in s_mr else None,
            orm_metal_strip_u8=resize_slot_strip_u8(s_mr["orm_metal"], (He, We), 0, crop_h, wf)[:, :crop_w] if "orm_metal" in s_mr else None,
            ao_strip_u8=resize_slot_strip_u8(s_oc["ao"], (He, We), 0, crop_h, wf)[:, :crop_w] if "ao" in s_oc else None,
        )

    def _load_canonical_crop(mi: int, crop_h: int, crop_w: int) -> dict[str, np.ndarray]:
        mat_obj = scene.material(mi)
        entry = {
            "mode": "bistro_dds" if mat_obj.workflow == "ddna" else "gltf_pbr",
            "mat_indices": [mi],
            "alpha_modes": {mat_obj.alpha_mode},
            "max_tex_res": 0,
            "material": mat_obj,
        }
        if entry["mode"] == "bistro_dds":
            roles_map = {"bc": "diff", "mr": "spec", "nm": "ddna", "em": "em", "oc": "oc"}
            entry["sfx_images"] = {roles_map[k]: b.image for k, b in mat_obj.bindings.items() if k in roles_map}
        canon = scene.load_canonical_material_maps(entry)
        bf = canon.get("base_factor", [1.0, 1.0, 1.0, 1.0])
        diff_crop = np.clip(canon["diff"][0:crop_h, 0:crop_w], 0.0, 1.0)
        if bf[:3] != [1.0, 1.0, 1.0]:
            albedo_crop = _linear_to_srgb(np.clip(_srgb_to_linear(diff_crop) * np.asarray(bf[:3], dtype=np.float32), 0.0, 1.0))
        else:
            albedo_crop = diff_crop
        out = {
            "albedo": np.clip(albedo_crop, 0.0, 1.0).astype(np.float32),
            "nx": np.clip(canon["nx"][0:crop_h, 0:crop_w], -0.98, 0.98).astype(np.float32),
            "ny": np.clip(canon["ny"][0:crop_h, 0:crop_w], -0.98, 0.98).astype(np.float32),
            "ao": np.clip(canon["ao"][0:crop_h, 0:crop_w], 0.0, 1.0).astype(np.float32),
            "rough": np.clip(canon["rough"][0:crop_h, 0:crop_w], 0.03, 1.0).astype(np.float32),
            "metal": np.clip(canon["metal"][0:crop_h, 0:crop_w], 0.0, 1.0).astype(np.float32),
            "aux": np.clip(canon["alpha"][0:crop_h, 0:crop_w], 0.0, 1.0).astype(np.float32),
        }
        del canon
        gc.collect()
        return out

    eval_8_rows = []
    loaded_jxl_eval: dict[int, dict[str, np.ndarray]] = {}
    for im_i in selected_slot_img_ids:
        with np.load(slot_cache_dir / f"im_{im_i:03d}_jxl_dec.npz", allow_pickle=False) as zf:
            loaded_jxl_eval[im_i] = {k: zf[k].copy() for k in zf.files}

    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="eval8_") as tmp_e:
        edir = Path(tmp_e)
        for stratum, md in selected_8_mats:
            mi = md["mat_index"]
            md_dec = decoded_md_by_idx[mi]
            canon_512 = _load_canonical_crop(mi, 512, 512)
            online_exact = _eval_zero_source_slot_crop(md_dec, loaded_zst_slots, 512, 512)
            max_f32_diff = max(float(np.max(np.abs(online_exact[k] - canon_512[k]))) for k in canon_512)
            assert max_f32_diff <= 1.5e-6, f"Zero-source Zstd-3 slot parity exceeded tolerance on mat {mi}: {max_f32_diff}"

            C9_512 = eval_m9_u8_512[mi]
            f_u8 = C9_512.astype(np.float32) / 255.0
            m9_u8_maps = {
                "albedo": f_u8[..., 0:3],
                "nx": np.clip(f_u8[..., 3] * 2.0 - 1.0, -0.98, 0.98),
                "ny": np.clip(f_u8[..., 4] * 2.0 - 1.0, -0.98, 0.98),
                "ao": f_u8[..., 5],
                "rough": np.clip(f_u8[..., 6], 0.03, 1.0),
                "metal": f_u8[..., 7],
                "aux": f_u8[..., 8],
            }
            gt_ldr = render_ldr_10(canon_512)
            flip_m9_u8_exact = eval_flip_against_gt(gt_ldr, render_ldr_10(m9_u8_maps))

            online_jxl_512 = _eval_zero_source_slot_crop(md_dec, loaded_jxl_eval, 512, 512)
            flip_online_jxl = eval_flip_against_gt(gt_ldr, render_ldr_10(online_jxl_512))
            judge_online_jxl = evaluate_svbrdf_judge_v3(canon_512, online_jxl_512)

            m9_jxl_b = 16
            m9_jxl_dec = np.empty((512, 512, 9), dtype=np.uint8)
            jm_rgb, jpl_rgb = encode_jxl_image(C9_512[..., 0:3], True, 1.0, edir, f"m{mi}_m9_rgb")
            m9_jxl_b += 5 + len(jpl_rgb)
            m9_jxl_dec[..., 0:3] = decode_jxl_image(jm_rgb, jpl_rgb, 512, 512, edir, f"m{mi}_m9_rgb")
            for c in range(3, 9):
                jm_c, jpl_c = encode_jxl_image(C9_512[..., c], False, 1.0, edir, f"m{mi}_m9_c{c}")
                m9_jxl_b += 5 + len(jpl_c)
                m9_jxl_dec[..., c] = decode_jxl_image(jm_c, jpl_c, 512, 512, edir, f"m{mi}_m9_c{c}")

            fm = m9_jxl_dec.astype(np.float32) / 255.0
            m9_jxl_maps = {
                "albedo": fm[..., 0:3],
                "nx": np.clip(fm[..., 3] * 2.0 - 1.0, -0.98, 0.98),
                "ny": np.clip(fm[..., 4] * 2.0 - 1.0, -0.98, 0.98),
                "ao": fm[..., 5],
                "rough": np.clip(fm[..., 6], 0.03, 1.0),
                "metal": fm[..., 7],
                "aux": fm[..., 8],
            }
            flip_m9_jxl = eval_flip_against_gt(gt_ldr, render_ldr_10(m9_jxl_maps))
            judge_m9_jxl = evaluate_svbrdf_judge_v3(canon_512, m9_jxl_maps)

            eval_8_rows.append({
                "stratum": stratum,
                "mat_index": mi,
                "name": md["name"],
                "workflow": md["workflow"],
                "display_hw": md["display_hw_svbrdf"],
                "slot_sizes": md["slot_sizes"],
                "lossless_online_vs_canonical_f32_max_abs_diff": round(max_f32_diff, 8),
                "offline_u8_m9_quantization_flip": flip_m9_u8_exact,
                "slot_online_jxl_d1_flip": flip_online_jxl,
                "slot_online_jxl_d1_judge_passed": bool(judge_online_jxl["all_gates_passed"]),
                "slot_online_jxl_d1_judge_vetoes": judge_online_jxl["veto_reasons"],
                "slot_online_jxl_d1_metal_leak_p99": judge_online_jxl["G3_physical_brdf"]["dielectric_metal_leak_p99"],
                "m9_expanded_jxl_d1_512_bytes": m9_jxl_b,
                "m9_expanded_jxl_d1_flip": flip_m9_jxl,
                "m9_expanded_jxl_d1_judge_passed": bool(judge_m9_jxl["all_gates_passed"]),
                "m9_expanded_jxl_d1_judge_vetoes": judge_m9_jxl["veto_reasons"],
                "m9_expanded_jxl_d1_metal_leak_p99": judge_m9_jxl["G3_physical_brdf"]["dielectric_metal_leak_p99"],
            })

    # Verify zero-source Zstd-3 `.zstslot` + `.oegbsg` lossless roundtrip on the 6 non-DDNA SpecGloss & MetallicRoughness edge cases!
    edge_workflow_audit_rows = []
    for mi in edge_workflow_mat_ids:
        md_dec = decoded_md_by_idx[mi]
        He, We = md_dec["display_hw_svbrdf"]
        ch = min(512, He)
        cw = min(512, We)
        canon_crop = _load_canonical_crop(mi, ch, cw)
        online_crop = _eval_zero_source_slot_crop(md_dec, loaded_zst_slots, ch, cw)
        per_ch_diff = {k: round(float(np.max(np.abs(online_crop[k] - canon_crop[k]))), 8) for k in canon_crop}
        max_d = max(per_ch_diff.values())
        assert max_d <= 1.5e-6, f"Multi-workflow zero-source parity failed on mat {mi} ({md_dec['workflow']}): {per_ch_diff}"
        edge_workflow_audit_rows.append({
            "mat_index": mi,
            "name": md_dec["name"],
            "workflow": md_dec["workflow"],
            "crop_hw": [ch, cw],
            "slots": md_dec["slots"],
            "zero_source_zstd3_vs_canonical_f32_max_abs_diff": max_d,
            "per_channel_max_abs_diff": per_ch_diff,
        })

    # Adversarial tamper rejection suite (both outer CRC/truncation AND valid-CRC inner Zstd/schema corruptions!)
    tampered_tested = 0
    tampered_rejected = 0

    def _expect_reject_bsg(b: bytes) -> None:
        nonlocal tampered_tested, tampered_rejected
        tampered_tested += 1
        try:
            decode_bistro_material_bindings_independent(b)
        except ValueError:
            tampered_rejected += 1

    _expect_reject_bsg(mat_table_blob[:10])
    for idx_corrupt in (0, 12, len(mat_table_blob) - 1):
        bad = bytearray(mat_table_blob)
        bad[idx_corrupt] ^= 0xFF
        _expect_reject_bsg(bytes(bad))
    # Valid CRC32, wrong orig_len
    _expect_reject_bsg(struct.pack("<8sIII", MAGIC_BISTRO_SG, len(mat_table_json) + 8, len(mat_table_comp), crc32_u32(mat_table_comp)) + mat_table_comp)
    # Valid CRC32, corrupted Zstd stream
    bad_comp = bytearray(mat_table_comp)
    bad_comp[min(4, len(bad_comp) - 1)] ^= 0xFF
    _expect_reject_bsg(struct.pack("<8sIII", MAGIC_BISTRO_SG, len(mat_table_json), len(bad_comp), crc32_u32(bytes(bad_comp))) + bytes(bad_comp))
    # Valid CRC32 & valid Zstd, wrong material count / schema
    bad_json_comp = cctx3.compress(b"[{\"mat_index\":0}]")
    _expect_reject_bsg(struct.pack("<8sIII", MAGIC_BISTRO_SG, 17, len(bad_json_comp), crc32_u32(bad_json_comp)) + bad_json_comp)

    # Also test `.zstslot` packet tamper rejection (bad outer CRC + valid-CRC corrupted inner Zstd tile)
    sample_zst_im = next(iter(sorted(zstslot_img_ids)))
    sample_zst_pkt = (slot_cache_dir / f"im_{sample_zst_im:03d}.zstslot").read_bytes()
    tampered_tested += 1
    try:
        bad_zpkt = bytearray(sample_zst_pkt)
        bad_zpkt[-1] ^= 0xFF
        decode_zstd3_slot_packet_independent(bytes(bad_zpkt))
    except ValueError:
        tampered_rejected += 1

    assert tampered_rejected == tampered_tested

    m9_exp_total = m9_exp_hdr_b + m9_exp_pay_b
    m9_dedup_total = m9_dedup_hdr_b + m9_dedup_shared_pay_b
    slot_zstd_total = slot_zstd_hdr_b + slot_zstd_pay_b
    slot_jxl_total = slot_jxl_hdr_b + slot_jxl_pay_b

    summary = {
        "campaign": "K1-SG",
        "preregistered_commit": "79ddb34",
        "protocol_sha256": sha256_file(proto_copy),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scene_scope": {
            "scene": "Bistro (datasets/bistro/bistro.gltf)",
            "active_materials": 254,
            "workflow_breakdown": workflow_counts,
            "unique_svbrdf_images": 329,
            "unique_emissive_only_images": 9,
            "total_unique_bound_dds_images": 338,
            "logical_display_texels_svbrdf_default64": denom_svbrdf_default64,
            "logical_display_texels_all_default64": denom_with_em_default64,
            "logical_display_texels_svbrdf_min1": denom_svbrdf_min1,
            "m9_expanded_total_channel_texels_9ch": denom_svbrdf_default64 * 9,
            "m9_expanded_nonconstant_channel_texels": m9_nonconst_channel_texels,
            "unique_live_source_slot_channel_texels": live_channel_texels_svbrdf,
            "channel_texel_reduction_ratio_vs_9ch": round((denom_svbrdf_default64 * 9) / live_channel_texels_svbrdf, 4),
            "channel_texel_reduction_ratio_vs_m9_nonconst": round(m9_nonconst_channel_texels / live_channel_texels_svbrdf, 4),
            "synthetic_nonconstant_metallic_materials_total": m9_synth_nonconst_metal_mats,
            "synthetic_nonconstant_metallic_materials_without_any_spec_texture": m9_synth_nonconst_metal_no_spectex_mats,
            "dead_channels_eliminated": dead_channels_eliminated,
        },
        "whole_scene_svbrdf_base_byte_ledgers": {
            "M9_Expanded_Zstd3": {
                "B_index_and_header": m9_exp_hdr_b,
                "B_local_payload": m9_exp_pay_b,
                "B_total_bytes": m9_exp_total,
                "bpp_vs_svbrdf_display": round(8.0 * m9_exp_total / denom_svbrdf_default64, 6),
                "bpp_vs_all_display_1058M": round(8.0 * m9_exp_total / denom_with_em_default64, 6),
            },
            "M9_Dedup_Zstd3": {
                "B_index_and_header": m9_dedup_hdr_b,
                "B_scene_shared_payload": m9_dedup_shared_pay_b,
                "deduplicated_256_tile_hits": m9_dedup_tile_hits,
                "unique_256_tiles_stored": len(m9_dedup_bank),
                "B_total_bytes": m9_dedup_total,
                "bpp_vs_svbrdf_display": round(8.0 * m9_dedup_total / denom_svbrdf_default64, 6),
                "bpp_vs_all_display_1058M": round(8.0 * m9_dedup_total / denom_with_em_default64, 6),
            },
            "Slot_Online_SG2MR_Zstd3": {
                "B_material_binding_table_bytes": len(mat_table_blob),
                "B_index_and_header_total": slot_zstd_hdr_b,
                "B_scene_shared_slot_payload": slot_zstd_pay_b,
                "B_total_bytes": slot_zstd_total,
                "bpp_vs_svbrdf_display": round(8.0 * slot_zstd_total / denom_svbrdf_default64, 6),
                "bpp_vs_all_display_1058M": round(8.0 * slot_zstd_total / denom_with_em_default64, 6),
                "savings_ratio_vs_M9_Expanded_Zstd3": round(m9_exp_total / slot_zstd_total, 4),
                "savings_pct_vs_M9_Expanded_Zstd3": round(100.0 * (1.0 - slot_zstd_total / m9_exp_total), 2),
                "savings_ratio_vs_M9_Dedup_Zstd3": round(m9_dedup_total / slot_zstd_total, 4),
                "savings_pct_vs_M9_Dedup_Zstd3": round(100.0 * (1.0 - slot_zstd_total / m9_dedup_total), 2),
            },
            "Slot_Online_SG2MR_LibJXL_d1": {
                "B_material_binding_table_bytes": len(mat_table_blob),
                "B_index_and_header_total": slot_jxl_hdr_b,
                "B_scene_shared_slot_payload": slot_jxl_pay_b,
                "B_total_bytes": slot_jxl_total,
                "bpp_vs_svbrdf_display": round(8.0 * slot_jxl_total / denom_svbrdf_default64, 6),
                "bpp_vs_all_display_1058M": round(8.0 * slot_jxl_total / denom_with_em_default64, 6),
                "compression_ratio_vs_M9_Expanded_Zstd3": round(m9_exp_total / slot_jxl_total, 4),
                "compression_ratio_vs_authored_DDS_base": round(authored_dds_base_b / slot_jxl_total, 4),
            },
            "Hardware_BC_Block_Footprint": {
                "M9_Expanded_3Plane_BC7_BC5_BC7_bytes": m9_bc_expanded_bytes,
                "Slot_Online_SG2MR_Live_BC_bytes": slot_bc_bytes,
                "authored_DDS_base_BC7_bytes": authored_dds_base_b,
                "vram_reduction_ratio_vs_M9_Expanded_BC": round(m9_bc_expanded_bytes / slot_bc_bytes, 4),
                "vram_savings_pct_vs_M9_Expanded_BC": round(100.0 * (1.0 - slot_bc_bytes / m9_bc_expanded_bytes), 2),
            },
        },
        "separate_non_core9_sidecar_ledgers": {
            "dedicated_emissive_9_images_zstd3_bytes": em_zstd_bytes,
            "authored_dds_headers_338_bytes": authored_dds_hdr_b,
            "authored_dds_lower_mips_338_bytes": authored_dds_lower_mip_b,
        },
        "material_cold_read_zstd3_slot_bundle_stats_bytes": {
            "p50": int(np.median(per_mat_slot_cold_read_zstd)),
            "p95": int(np.percentile(per_mat_slot_cold_read_zstd, 95)),
            "max": int(np.max(per_mat_slot_cold_read_zstd)),
            "note": "Whole-image upper bound per material; 256^2 tile-addressed cold read reads only 3 slot tiles (bc+nm+mr) <= ~280 KB.",
        },
        "tamper_rejection_unit_test": {"tested": tampered_tested, "rejected": tampered_rejected, "passed": True},
        "stratified_8_window_parity_and_perceptual_audit": eval_8_rows,
        "multi_workflow_edge_case_zstd3_roundtrip_audit": edge_workflow_audit_rows,
    }
    dec_path = REPORT_DIR / "final_decision.json"
    dec_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print("K1-SG BISTRO COMPLETE! Whole-scene ledgers:")
    print(json.dumps(summary["whole_scene_svbrdf_base_byte_ledgers"], indent=2))
    print("Scene scope:", json.dumps(summary["scene_scope"], indent=2))


if __name__ == "__main__":
    main()
