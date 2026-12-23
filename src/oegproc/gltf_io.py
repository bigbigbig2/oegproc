"""
Universal glTF 2.0 (`.gltf` + `.bin` / data-URI and single-file binary `.glb`) Scene Loader & Exporter.

Supports:
  - Open-source binary `.glb` & `.gltf` ingestion with `DracoPy` (`KHR_draco_mesh_compression`),
    `meshoptimizer` (`EXT_meshopt_compression` + oct/quat/exp filters), and `KHR_mesh_quantization`
  - Standard glTF 2.0 `pbrMetallicRoughness` + `occlusionTexture` (PNG / JPEG / WebP / AVIF / embedded bufferView / data-URI)
  - `KHR_materials_pbrSpecularGlossiness` + `MSFT_texture_dds` (`_diff`, `_ddna`, `_spec`, `_emi`, `_displ`)
  - `KHR_texture_transform`, `TEXCOORD_0` / `TEXCOORD_1`, `doubleSided`, and scalar/vector `KHR_materials_*` extensions
  - Multi-primitive meshes (`TRIANGLES`, `TRIANGLE_STRIP`, `TRIANGLE_FAN`), sparse accessors, and TRS / 4x4 matrix nodes
  - Zero-PyTorch export of decoded `.oprc.pak` scenes directly to a single self-contained binary `.glb` file
    (`export_decoded_scene_to_glb`) OR a standard `.gltf` + `.bin` + `textures/*` folder (`export_decoded_scene_to_gltf`)
"""
from __future__ import annotations

import base64
import copy
import hashlib
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass

from .bitstream import (
    CHF_ALPHA,
    CHF_AO,
    CHF_DDNA,
    CHF_DIFF,
    CHF_DISPL,
    CHF_EMI,
    CHF_GLOSS_VAR,
    CHF_METAL_VAR,
    CHF_ORM_NATIVE,
    CHF_ROUGH_VAR,
    CHF_SPEC,
    CHF_SPEC_COLOR,
    CHF_SPEC_VAR,
    compute_split_unit_normals,
)

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_BISTRO_SUFFIXES = ("_ddna", "_diff", "_spec", "_displ", "_emmitance", "_emi", "_emt", "_em")

_PASSTHROUGH_KHR_MAT_EXTS = {
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_ior",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_emissive_strength",
    "KHR_materials_unlit",
    "KHR_materials_anisotropy",
    "KHR_materials_iridescence",
    "KHR_materials_dispersion",
}


def apply_khr_texture_transform(uv: np.ndarray, tf: Optional[dict]) -> np.ndarray:
    """Applies glTF 2.0 `KHR_texture_transform` (`offset`, `rotation`, `scale`) to `[..., 2]` UV array."""
    if not tf:
        return uv
    sx, sy = float(tf.get("scale", [1.0, 1.0])[0]), float(tf.get("scale", [1.0, 1.0])[1])
    ox, oy = float(tf.get("offset", [0.0, 0.0])[0]), float(tf.get("offset", [0.0, 0.0])[1])
    rot = float(tf.get("rotation", 0.0))
    if abs(sx - 1.0) < 1e-7 and abs(sy - 1.0) < 1e-7 and abs(ox) < 1e-7 and abs(oy) < 1e-7 and abs(rot) < 1e-7:
        return uv
    su = uv[..., 0] * sx
    sv = uv[..., 1] * sy
    if abs(rot) > 1e-7:
        c, s = math.cos(rot), math.sin(rot)
        u_out = c * su - s * sv + ox
        v_out = s * su + c * sv + oy
    else:
        u_out = su + ox
        v_out = sv + oy
    return np.stack([u_out, v_out], axis=-1).astype(np.float32)


def _extract_tex_transform(tex_info: Optional[dict]) -> Optional[dict]:
    if not isinstance(tex_info, dict):
        return None
    tf = tex_info.get("extensions", {}).get("KHR_texture_transform")
    if not isinstance(tf, dict):
        return None
    scale = [round(float(x), 6) for x in tf.get("scale", [1.0, 1.0])[:2]]
    offset = [round(float(x), 6) for x in tf.get("offset", [0.0, 0.0])[:2]]
    rot = round(float(tf.get("rotation", 0.0)), 6)
    if scale == [1.0, 1.0] and offset == [0.0, 0.0] and rot == 0.0:
        return None
    out: Dict[str, Any] = {}
    if offset != [0.0, 0.0]:
        out["offset"] = offset
    if rot != 0.0:
        out["rotation"] = rot
    if scale != [1.0, 1.0]:
        out["scale"] = scale
    return out


def _sanitize_khr_material_extensions(ext_dict: Optional[dict]) -> dict:
    """Preserves scalar/vector physical `KHR_materials_*` extensions while stripping un-exported auxiliary texture bindings."""
    if not isinstance(ext_dict, dict):
        return {}
    clean: Dict[str, Any] = {}
    for ext_name, ext_val in ext_dict.items():
        if ext_name not in _PASSTHROUGH_KHR_MAT_EXTS or not isinstance(ext_val, dict):
            continue
        sub = {}
        for k, v in ext_val.items():
            if isinstance(v, dict) and "index" in v:
                continue
            if isinstance(v, float):
                sub[k] = round(v, 5)
            elif isinstance(v, list):
                sub[k] = [round(float(x), 5) if isinstance(x, (int, float)) else x for x in v]
            else:
                sub[k] = v
        clean[ext_name] = sub
    return clean


def _rotmat_to_quat_xyzw(R: np.ndarray) -> List[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return q.tolist()


def decompose_gltf_node_trs(nd: dict) -> Tuple[List[float], List[float], List[float]]:
    if "matrix" in nd:
        M = np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF column-major -> row-major
        t = M[:3, 3].tolist()
        sx = float(np.linalg.norm(M[:3, 0]))
        sy = float(np.linalg.norm(M[:3, 1]))
        sz = float(np.linalg.norm(M[:3, 2]))
        R = np.column_stack([
            M[:3, 0] / max(sx, 1e-12),
            M[:3, 1] / max(sy, 1e-12),
            M[:3, 2] / max(sz, 1e-12),
        ])
        if float(np.linalg.det(R)) < 0.0:
            sx = -sx
            R[:, 0] = -R[:, 0]
        U, _, Vt = np.linalg.svd(R)
        R_ortho = U @ Vt
        if float(np.linalg.det(R_ortho)) < 0.0:
            U[:, -1] *= -1.0
            R_ortho = U @ Vt
        return t, _rotmat_to_quat_xyzw(R_ortho), [sx, sy, sz]
    return (
        [float(v) for v in nd.get("translation", [0.0, 0.0, 0.0])],
        [float(v) for v in nd.get("rotation", [0.0, 0.0, 0.0, 1.0])],
        [float(v) for v in nd.get("scale", [1.0, 1.0, 1.0])],
    )


def trs_to_mat4(t: List[float], r: List[float], s: List[float]) -> np.ndarray:
    Sm = np.diag([s[0], s[1], s[2], 1.0])
    Rm = np.eye(4, dtype=np.float64)
    x, y, z, w = r
    Rm[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    Tm = np.eye(4, dtype=np.float64)
    Tm[:3, 3] = t
    return Tm @ Rm @ Sm


def _convert_topo_to_triangles(flat_indices: np.ndarray, mode: int) -> np.ndarray:
    idx = flat_indices.ravel().astype(np.int32)
    if mode == 4:
        return idx[: (len(idx) // 3) * 3].reshape(-1, 3)
    if mode == 5:  # TRIANGLE_STRIP
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int32)
        tris = []
        for i in range(len(idx) - 2):
            a, b, c = int(idx[i]), int(idx[i + 1]), int(idx[i + 2])
            if a == b or b == c or a == c:
                continue
            tris.append([a, b, c] if (i % 2 == 0) else [b, a, c])
        return np.array(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    if mode == 6:  # TRIANGLE_FAN
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int32)
        i0 = int(idx[0])
        tris = [[i0, int(idx[i]), int(idx[i + 1])] for i in range(1, len(idx) - 1)]
        return np.array(tris, dtype=np.int32)
    raise ValueError(f"Unsupported glTF primitive topology mode={mode}")


class UniversalGltfScene:
    """
    Canonicalized glTF 2.0 / GLB scene loader with open-source `DracoPy` (`KHR_draco_mesh_compression`)
    and `meshoptimizer` (`EXT_meshopt_compression`) decompression.
    Normalizes multi-primitive meshes into 1-primitive canonical meshes and decodes both
    standard Metallic-Roughness + Occlusion (PNG/JPG/WebP/AVIF) and Specular-Glossiness/DDS PBR materials.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.base_dir = self.path.parent
        self._meshopt_bv_cache: Dict[int, bytes] = {}
        self._draco_prim_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._encoded_image_cache: Dict[int, Tuple[bytes, str, str]] = {}
        self.raw_gltf, self.buffers = self._load_gltf_or_glb(self.path)
        self.gltf = self._canonicalize_scene(self.raw_gltf)
        self._world_cache: Dict[int, np.ndarray] = {}
        self._parent_map = np.full(len(self.gltf["nodes"]), -1, dtype=np.int32)
        for ni, nd in enumerate(self.gltf["nodes"]):
            for ch in nd.get("children", []):
                self._parent_map[ch] = ni

    @staticmethod
    def _load_gltf_or_glb(p: Path):
        import mmap

        fsize = p.stat().st_size
        with open(p, "rb") as fh:
            hdr4 = fh.read(4)
        if hdr4 == b"glTF":
            if fsize >= (16 << 20):
                fh = open(p, "rb")
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                mv = memoryview(mm)
                version, length = struct.unpack_from("<II", mv, 4)
                if version != 2:
                    raise ValueError(f"Unsupported GLB container version {version} in {p}")
                pos = 12
                gltf_dict = None
                glb_bin = b""
                lim = min(length, fsize)
                while pos + 8 <= lim:
                    clen, ctype = struct.unpack_from("<II", mv, pos)
                    pos += 8
                    if ctype == 0x4E4F534A:  # JSON
                        gltf_dict = json.loads(bytes(mv[pos : pos + clen]).decode("utf-8").rstrip("\x00 \t\r\n"))
                    elif ctype == 0x004E4942:  # BIN (zero-copy memoryview over read-only mmap!)
                        glb_bin = mv[pos : pos + clen]
                    pos += clen
                if gltf_dict is None:
                    raise ValueError(f"Invalid GLB (missing JSON chunk): {p}")
                buffers = []
                for bi, binfo in enumerate(gltf_dict.get("buffers", [])):
                    if "uri" not in binfo:
                        buffers.append(glb_bin if bi == 0 else bytes(int(binfo.get("byteLength", 0))))
                    else:
                        buffers.append(UniversalGltfScene._resolve_uri_bytes(binfo["uri"], p.parent))
                gltf_dict["_mmap_keepalive"] = (fh, mm)
                return gltf_dict, buffers

            raw_bytes = p.read_bytes()
            version, length = struct.unpack_from("<II", raw_bytes, 4)
            if version != 2:
                raise ValueError(f"Unsupported GLB container version {version} in {p}")
            pos = 12
            gltf_dict = None
            glb_bin = b""
            lim = min(length, len(raw_bytes))
            while pos + 8 <= lim:
                clen, ctype = struct.unpack_from("<II", raw_bytes, pos)
                pos += 8
                cdata = raw_bytes[pos:pos + clen]
                pos += clen
                if ctype == 0x4E4F534A:  # JSON
                    gltf_dict = json.loads(cdata.decode("utf-8").rstrip("\x00 \t\r\n"))
                elif ctype == 0x004E4942:  # BIN
                    glb_bin = cdata
            if gltf_dict is None:
                raise ValueError(f"Invalid GLB (missing JSON chunk): {p}")
            buffers = []
            for bi, binfo in enumerate(gltf_dict.get("buffers", [])):
                if "uri" not in binfo:
                    buffers.append(glb_bin if bi == 0 else bytes(int(binfo.get("byteLength", 0))))
                else:
                    buffers.append(UniversalGltfScene._resolve_uri_bytes(binfo["uri"], p.parent))
            return gltf_dict, buffers

        raw_bytes = p.read_bytes()
        gltf_dict = json.loads(raw_bytes.decode("utf-8"))
        keepalives = []
        buffers = [
            UniversalGltfScene._resolve_uri_bytes(binfo["uri"], p.parent, keepalives) if "uri" in binfo else bytes(int(binfo.get("byteLength", 0)))
            for binfo in gltf_dict.get("buffers", [])
        ]
        if keepalives:
            gltf_dict["_mmap_keepalive"] = keepalives
        return gltf_dict, buffers

    @staticmethod
    def _resolve_uri_bytes(uri: str, base_dir: Path, keepalives: Optional[list] = None):
        if uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            return base64.b64decode(b64)
        fp = base_dir / uri
        if keepalives is not None and fp.stat().st_size >= (16 << 20):
            import mmap
            fh = open(fp, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            keepalives.append((fh, mm))
            return memoryview(mm)
        return fp.read_bytes()

    def _canonicalize_scene(self, src: dict) -> dict:
        """
        Ensures every mesh in `self.gltf["meshes"]` has exactly 1 triangle-compatible primitive
        and every node has normalized `translation`, `rotation`, `scale` fields.
        If all source meshes already have 1 primitive (`mode==4`) and TRS nodes, indices stay 100% identical!
        """
        src_meshes = src.get("meshes", [])
        need_mesh_split = any(
            len(m.get("primitives", [])) != 1
            or any(pr.get("mode", 4) not in (4, 5, 6) for pr in m.get("primitives", []))
            for m in src_meshes
        )
        need_mat_decomp = any("matrix" in nd for nd in src.get("nodes", []))

        if not need_mesh_split and not need_mat_decomp:
            out = dict(src)
            out.setdefault("nodes", [])
            out.setdefault("meshes", [])
            out.setdefault("materials", [])
            return out

        canon_meshes = []
        mesh_map: Dict[int, List[int]] = {}
        for mi, m in enumerate(src_meshes):
            prims = [pr for pr in m.get("primitives", []) if pr.get("mode", 4) in (4, 5, 6)]
            mapped = []
            for pi, pr in enumerate(prims):
                cid = len(canon_meshes)
                mname = m.get("name", f"mesh_{mi}")
                canon_meshes.append({
                    "name": mname if len(prims) == 1 else f"{mname}_p{pi}",
                    "primitives": [pr],
                })
                mapped.append(cid)
            mesh_map[mi] = mapped

        canon_nodes = []
        for nd in src.get("nodes", []):
            nd_c = {k: v for k, v in nd.items() if k != "matrix"}
            t, r, s = decompose_gltf_node_trs(nd)
            if any(abs(x) > 1e-9 for x in t):
                nd_c["translation"] = t
            if any(abs(r[k]) > 1e-7 for k in range(3)) or abs(r[3] - 1.0) > 1e-7:
                nd_c["rotation"] = r
            if any(abs(x - 1.0) > 1e-6 for x in s):
                nd_c["scale"] = s
            nd_c["children"] = list(nd.get("children", []))
            canon_nodes.append(nd_c)

        orig_n = len(canon_nodes)
        for ni in range(orig_n):
            nd_c = canon_nodes[ni]
            if "mesh" in nd_c:
                mapped = mesh_map.get(int(nd_c["mesh"]), [])
                if not mapped:
                    del nd_c["mesh"]
                else:
                    nd_c["mesh"] = mapped[0]
                    base_nm = nd_c.get("name", f"node_{ni}")
                    for extra_i, extra_cm in enumerate(mapped[1:], 1):
                        child_idx = len(canon_nodes)
                        canon_nodes.append({"name": f"{base_nm}_sub{extra_i}", "mesh": extra_cm, "children": []})
                        nd_c["children"].append(child_idx)

        out = dict(src)
        out["meshes"] = canon_meshes
        out["nodes"] = canon_nodes
        out.setdefault("materials", [])
        return out

    def _get_buffer_view_bytes(self, bv_idx: int) -> Tuple[bytes, int, int]:
        """Returns `(buffer_bytes, base_offset, stride_override)` supporting `EXT_meshopt_compression`."""
        bv = self.gltf["bufferViews"][bv_idx]
        ext_mo = bv.get("extensions", {}).get("EXT_meshopt_compression")
        if ext_mo is not None:
            stride = int(ext_mo["byteStride"])
            if bv_idx not in self._meshopt_bv_cache:
                try:
                    import meshoptimizer
                except ImportError as exc:
                    raise RuntimeError(
                        "GLB uses EXT_meshopt_compression; install `meshoptimizer` (`pip install meshoptimizer`)."
                    ) from exc
                src_buf = self.buffers[int(ext_mo["buffer"])]
                off = int(ext_mo.get("byteOffset", 0))
                blen = int(ext_mo["byteLength"])
                cnt = int(ext_mo["count"])
                mode = ext_mo["mode"]
                comp_slice = np.frombuffer(src_buf, dtype=np.uint8, count=blen, offset=off)
                if mode == "ATTRIBUTES":
                    dec = meshoptimizer.decode_vertex_buffer(cnt, stride, comp_slice)
                elif mode == "TRIANGLES":
                    dec = meshoptimizer.decode_index_buffer(cnt, stride, comp_slice)
                elif mode == "INDICES":
                    dec = meshoptimizer.decode_index_sequence(cnt, stride, comp_slice)
                else:
                    raise ValueError(f"Unsupported EXT_meshopt_compression mode={mode!r}")
                dec_u8 = np.ascontiguousarray(dec).view(np.uint8).reshape(-1)[: cnt * stride].copy()
                flt = ext_mo.get("filter", "NONE")
                if flt == "OCTAHEDRAL":
                    meshoptimizer.decode_filter_oct(dec_u8, cnt, stride)
                elif flt == "QUATERNION":
                    meshoptimizer.decode_filter_quat(dec_u8, cnt, stride)
                elif flt == "EXPONENTIAL":
                    meshoptimizer.decode_filter_exp(dec_u8, cnt, stride)
                self._meshopt_bv_cache[bv_idx] = dec_u8.tobytes()
            return self._meshopt_bv_cache[bv_idx], 0, stride

        buf = self.buffers[int(bv.get("buffer", 0))]
        return buf, int(bv.get("byteOffset", 0)), int(bv.get("byteStride", 0))

    def read_acc(self, acc_idx: int) -> np.ndarray:
        acc = self.gltf["accessors"][acc_idx]
        dt = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
        n_comp = _TYPE_COUNTS[acc["type"]]
        count = int(acc["count"])
        elem_bytes = dt.itemsize * n_comp

        if "bufferView" in acc:
            bv_idx = int(acc["bufferView"])
            buf, bv_off, bv_stride = self._get_buffer_view_bytes(bv_idx)
            base_off = bv_off + int(acc.get("byteOffset", 0))
            stride = bv_stride if bv_stride > 0 else elem_bytes
            if stride == elem_bytes or count <= 1:
                arr = np.frombuffer(buf, dtype=dt, count=count * n_comp, offset=base_off).copy()
                arr = arr.reshape(count, n_comp) if n_comp > 1 else arr
            else:
                raw_u8 = np.frombuffer(buf, dtype=np.uint8, count=(count - 1) * stride + elem_bytes, offset=base_off)
                strided = np.lib.stride_tricks.as_strided(raw_u8, shape=(count, elem_bytes), strides=(stride, 1))
                arr = np.ascontiguousarray(strided).view(dt).copy()
                arr = arr.reshape(count, n_comp) if n_comp > 1 else arr.ravel()
        else:
            arr = np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=dt)

        if "sparse" in acc:
            sp = acc["sparse"]
            sp_cnt = int(sp["count"])
            if sp_cnt > 0:
                idx_info = sp["indices"]
                idx_dt = np.dtype(_COMPONENT_DTYPES[idx_info["componentType"]])
                ibuf, ibv_off, _ = self._get_buffer_view_bytes(int(idx_info["bufferView"]))
                sp_idx = np.frombuffer(
                    ibuf, dtype=idx_dt, count=sp_cnt, offset=ibv_off + int(idx_info.get("byteOffset", 0))
                ).astype(np.int64)
                val_info = sp["values"]
                vbuf, vbv_off, _ = self._get_buffer_view_bytes(int(val_info["bufferView"]))
                sp_vals = np.frombuffer(
                    vbuf, dtype=dt, count=sp_cnt * n_comp, offset=vbv_off + int(val_info.get("byteOffset", 0))
                )
                if n_comp > 1:
                    sp_vals = sp_vals.reshape(sp_cnt, n_comp)
                arr[sp_idx] = sp_vals

        if acc.get("normalized", False) and dt != np.float32:
            info = np.iinfo(dt)
            if info.min < 0:
                arr = np.maximum(arr.astype(np.float32) / float(info.max), -1.0)
            else:
                arr = arr.astype(np.float32) / float(info.max)
        return arr

    def _preferred_uv_semantic(self, mat_idx: int, avail_attrs: dict) -> str:
        if mat_idx >= 0 and mat_idx < len(self.gltf.get("materials", [])):
            m = self.gltf["materials"][mat_idx]
            pbr = m.get("pbrMetallicRoughness", {})
            for obj, k in [(pbr, "baseColorTexture"), (m, "normalTexture"), (pbr, "metallicRoughnessTexture")]:
                if isinstance(obj, dict) and isinstance(obj.get(k), dict):
                    tc = int(obj[k].get("texCoord", 0))
                    cand = f"TEXCOORD_{tc}"
                    if cand in avail_attrs:
                        return cand
        return "TEXCOORD_0" if "TEXCOORD_0" in avail_attrs else ("TEXCOORD_1" if "TEXCOORD_1" in avail_attrs else "TEXCOORD_0")

    def _decode_draco_primitive(self, mesh_idx: int, p: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if mesh_idx in self._draco_prim_cache:
            return self._draco_prim_cache[mesh_idx]
        try:
            import DracoPy
        except ImportError as exc:
            raise RuntimeError(
                "GLB uses KHR_draco_mesh_compression; install `DracoPy` (`pip install DracoPy`)."
            ) from exc

        ext_d = p["extensions"]["KHR_draco_mesh_compression"]
        bv_idx = int(ext_d["bufferView"])
        buf, bv_off, _ = self._get_buffer_view_bytes(bv_idx)
        bv_len = int(self.gltf["bufferViews"][bv_idx]["byteLength"])
        dm = DracoPy.decode(buf[bv_off:bv_off + bv_len])

        d_attrs = ext_d.get("attributes", {})

        def _get_draco_attr(sem: str, n_c: int) -> Optional[np.ndarray]:
            if sem not in d_attrs:
                return None
            uid = int(d_attrs[sem])
            if hasattr(dm, "get_attribute_by_unique_id"):
                ad = dm.get_attribute_by_unique_id(uid)
                if isinstance(ad, dict) and ad.get("data") is not None:
                    arr = np.asarray(ad["data"], dtype=np.float32)
                    return arr.reshape(-1, n_c)
            return None

        pos = _get_draco_attr("POSITION", 3)
        if pos is None:
            pos = np.asarray(dm.points, dtype=np.float32).reshape(-1, 3)

        tris = np.asarray(dm.faces, dtype=np.int32).reshape(-1, 3)

        nrm = _get_draco_attr("NORMAL", 3)
        if nrm is None and getattr(dm, "normals", None) is not None and len(dm.normals) > 0:
            nrm = np.asarray(dm.normals, dtype=np.float32).reshape(-1, 3)
        if nrm is not None and len(nrm) == len(pos):
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-7)
        else:
            nrm = compute_split_unit_normals(pos, tris)

        mat_id = int(p.get("material", -1))
        uv_sem = self._preferred_uv_semantic(mat_id, d_attrs)
        uv = _get_draco_attr(uv_sem, 2)
        if uv is None and getattr(dm, "tex_coord", None) is not None and len(dm.tex_coord) > 0:
            uv = np.asarray(dm.tex_coord, dtype=np.float32).reshape(-1, 2)
        if uv is None or len(uv) != len(pos):
            uv = np.zeros((len(pos), 2), dtype=np.float32)

        res = (
            np.ascontiguousarray(pos, dtype=np.float32),
            np.ascontiguousarray(nrm, dtype=np.float32),
            np.ascontiguousarray(uv, dtype=np.float32),
            np.ascontiguousarray(tris, dtype=np.int32),
        )
        self._draco_prim_cache[mesh_idx] = res
        return res

    def read_primitive_arrays(self, mesh_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.gltf["meshes"][mesh_idx]["primitives"][0]
        if "KHR_draco_mesh_compression" in p.get("extensions", {}):
            return self._decode_draco_primitive(mesh_idx, p)

        attrs = p["attributes"]
        mode = int(p.get("mode", 4))
        pos = self.read_acc(attrs["POSITION"]).astype(np.float32)
        if "indices" in p:
            raw_idx = self.read_acc(p["indices"])
            tris = _convert_topo_to_triangles(raw_idx, mode)
        else:
            tris = _convert_topo_to_triangles(np.arange(len(pos), dtype=np.int32), mode)

        if "NORMAL" in attrs:
            nrm = self.read_acc(attrs["NORMAL"]).astype(np.float32)
            if nrm.shape[1] > 3:
                nrm = nrm[:, :3]
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-7)
        else:
            nrm = compute_split_unit_normals(pos, tris)

        mat_id = int(p.get("material", -1))
        uv_sem = self._preferred_uv_semantic(mat_id, attrs)
        if uv_sem in attrs:
            uv = self.read_acc(attrs[uv_sem]).astype(np.float32)
        else:
            uv = np.zeros((len(pos), 2), dtype=np.float32)
        return pos, nrm, uv, tris

    def read_primitive_tangents(self, mesh_idx: int) -> Tuple[np.ndarray, bool]:
        p = self.gltf["meshes"][mesh_idx]["primitives"][0]
        pos, nrm, uv, tris = self.read_primitive_arrays(mesh_idx)
        attrs = p.get("attributes", {})
        if "KHR_draco_mesh_compression" not in p.get("extensions", {}) and "TANGENT" in attrs:
            tang = self.read_acc(attrs["TANGENT"]).astype(np.float32)
            if tang.ndim == 2 and tang.shape[1] == 4 and len(tang) == len(pos):
                return tang, True
        return compute_vertex_tangents(pos, nrm, uv, tris), False

    def world_mat(self, node_idx: int) -> np.ndarray:
        if node_idx in self._world_cache:
            return self._world_cache[node_idx]
        nd = self.gltf["nodes"][node_idx]
        t, r, s = decompose_gltf_node_trs(nd)
        loc = trs_to_mat4(t, r, s)
        par = int(self._parent_map[node_idx])
        w = loc if par < 0 else (self.world_mat(par) @ loc)
        self._world_cache[node_idx] = w
        return w

    def load_image_encoded(self, img_idx: int) -> Tuple[bytes, str]:
        cached = self._encoded_image_cache.get(int(img_idx))
        if cached is not None:
            return cached[0], cached[1]
        im_info = self.gltf["images"][img_idx]
        if "bufferView" in im_info:
            bv_idx = int(im_info["bufferView"])
            buf, bv_off, _ = self._get_buffer_view_bytes(bv_idx)
            blen = int(self.gltf["bufferViews"][bv_idx]["byteLength"])
            raw = buf[bv_off:bv_off + blen]
        else:
            uri = im_info["uri"]
            raw = self._resolve_uri_bytes(uri, self.base_dir) if uri.startswith("data:") else (self.base_dir / uri).read_bytes()
        mime = im_info.get("mimeType", "").lower()
        if not mime:
            if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                mime = "image/png"
            elif raw.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
                mime = "image/webp"
            elif raw[4:12] in (b"ftypavif", b"ftypavis"):
                mime = "image/avif"
            else:
                mime = "application/octet-stream"
        self._encoded_image_cache[int(img_idx)] = (raw, mime, base64.b64encode(raw).decode("ascii"))
        return raw, mime

    def _capture_khr_extension_textures(self, ext_dict: Optional[dict]) -> List[dict]:
        if not isinstance(ext_dict, dict):
            return []
        payloads: List[dict] = []
        textures = self.gltf.get("textures", [])
        samplers = self.gltf.get("samplers", [])
        for ext_name, ext_val in ext_dict.items():
            if ext_name not in _PASSTHROUGH_KHR_MAT_EXTS or not isinstance(ext_val, dict):
                continue
            for slot, tex_info in ext_val.items():
                if not (isinstance(tex_info, dict) and isinstance(tex_info.get("index"), int)):
                    continue
                tex_idx = int(tex_info["index"])
                img_idx = self.texture_source_image_index(tex_idx)
                if img_idx is None:
                    continue
                _, mime = self.load_image_encoded(img_idx)
                cached = self._encoded_image_cache[int(img_idx)]
                sampler = None
                if 0 <= tex_idx < len(textures):
                    sampler_idx = textures[tex_idx].get("sampler")
                    if isinstance(sampler_idx, int) and 0 <= sampler_idx < len(samplers):
                        sampler = copy.deepcopy(samplers[sampler_idx])
                payloads.append({
                    "extension": ext_name,
                    "slot": slot,
                    "texture_info": {k: copy.deepcopy(v) for k, v in tex_info.items() if k != "index"},
                    "mime_type": mime,
                    "sampler": sampler,
                    "data_b64": cached[2],
                })
        return payloads

    def load_image_rgba(self, img_idx: int) -> Tuple[np.ndarray, int]:
        im_info = self.gltf["images"][img_idx]
        mime = im_info.get("mimeType", "").lower()
        if "ktx2" in mime or im_info.get("uri", "").lower().endswith(".ktx2"):
            raise RuntimeError(
                f"Image[{img_idx}] uses KTX2/BasisU (`KHR_texture_basisu`); convert KTX2 textures to PNG/WebP/JPG/AVIF GLB first."
            )
        if "bufferView" in im_info:
            bv_idx = int(im_info["bufferView"])
            buf, bv_off, _ = self._get_buffer_view_bytes(bv_idx)
            blen = int(self.gltf["bufferViews"][bv_idx]["byteLength"])
            raw = buf[bv_off:bv_off + blen]
            pil_im = Image.open(io.BytesIO(raw)).convert("RGBA")
            return np.asarray(pil_im), len(raw)
        uri = im_info["uri"]
        if uri.startswith("data:"):
            raw = self._resolve_uri_bytes(uri, self.base_dir)
            pil_im = Image.open(io.BytesIO(raw)).convert("RGBA")
            return np.asarray(pil_im), len(raw)
        fpath = self.base_dir / uri
        pil_im = Image.open(fpath).convert("RGBA")
        return np.asarray(pil_im), fpath.stat().st_size

    def texture_source_image_index(self, tex_idx: Optional[int]) -> Optional[int]:
        if tex_idx is None:
            return None
        textures = self.gltf.get("textures", [])
        if tex_idx < 0 or tex_idx >= len(textures):
            return None
        t = textures[tex_idx]
        exts = t.get("extensions", {})
        src = t.get("source")
        if src is None:
            for ext_k in ("MSFT_texture_dds", "EXT_texture_webp", "EXT_texture_avif", "KHR_texture_basisu"):
                if ext_k in exts and "source" in exts[ext_k]:
                    src = exts[ext_k]["source"]
                    break
        elif "MSFT_texture_dds" in exts and "source" in exts["MSFT_texture_dds"]:
            src = exts["MSFT_texture_dds"]["source"]
        return int(src) if src is not None else None

    def image_canonical_stem(self, img_idx: int) -> Tuple[str, str]:
        im_info = self.gltf["images"][img_idx]
        uri = im_info.get("uri", "")
        if uri and not uri.startswith("data:"):
            low = uri.replace("\\", "/")
            dot = low.rfind(".")
            no_ext = low[:dot].lower() if dot > 0 else low.lower()
            for sfx in _BISTRO_SUFFIXES:
                if no_ext.endswith(sfx):
                    return no_ext[:-len(sfx)], sfx[1:]
            return no_ext, "std"
        name = im_info.get("name", f"embedded_img_{img_idx}").lower()
        return f"textures/embedded/{img_idx:03d}_{name}", "std"

    def extract_material_descriptor(
        self, mat_idx: int, tiling_stems: Optional[set] = None, include_ext_payloads: bool = True
    ) -> dict:
        m = self.gltf["materials"][mat_idx]
        ext_sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
        pbr_mr = m.get("pbrMetallicRoughness", {})

        stem = None
        all_stems = []
        slot_sources: Dict[str, int] = {}
        tex_transforms: Dict[str, dict] = {}
        for slot_name, cand_obj, key in [
            ("bc", ext_sg if "diffuseTexture" in ext_sg else pbr_mr, "diffuseTexture" if "diffuseTexture" in ext_sg else "baseColorTexture"),
            ("mr", ext_sg if "specularGlossinessTexture" in ext_sg else pbr_mr, "specularGlossinessTexture" if "specularGlossinessTexture" in ext_sg else "metallicRoughnessTexture"),
            ("nm", m, "normalTexture"),
            ("em", m, "emissiveTexture"),
            ("oc", m, "occlusionTexture"),
        ]:
            if isinstance(cand_obj, dict) and key in cand_obj and "index" in cand_obj[key]:
                tinfo = cand_obj[key]
                src_i = self.texture_source_image_index(tinfo["index"])
                if src_i is not None:
                    slot_sources[slot_name] = src_i
                    tf = _extract_tex_transform(tinfo)
                    if tf is not None:
                        tex_transforms[slot_name] = tf
                    st_cand, _ = self.image_canonical_stem(src_i)
                    if stem is None:
                        stem = st_cand
                    if st_cand not in all_stems:
                        all_stems.append(st_cand)

        if stem and not self._is_bistro_stem_family(stem):
            # Give every distinct glTF PBR material with multiple maps or distinct factors its own clean material stem
            # so shared sub-maps (like shared white marble metallicRoughness across Pawn_Top_White & Pawn_Top_Black)
            # never collide across materials with different normal maps!
            mat_clean = m.get("name", f"mat_{mat_idx}").lower().replace(" ", "_").replace("/", "_")
            if len(all_stems) > 1 or stem.startswith("textures/embedded/"):
                stem = f"textures/materials/{mat_idx:03d}_{mat_clean}"
                all_stems = [stem]

        base_fac = list(ext_sg.get("diffuseFactor", pbr_mr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])))
        while len(base_fac) < 4:
            base_fac.append(1.0)

        has_mr_tex = "mr" in slot_sources
        has_bc_tex = "bc" in slot_sources
        has_nm_tex = "nm" in slot_sources
        has_oc_tex = "oc" in slot_sources
        has_em_tex = "em" in slot_sources

        met_f = float(pbr_mr.get("metallicFactor", 1.0 if has_mr_tex else 0.0))
        rough_f = float(pbr_mr.get("roughnessFactor", 1.0 if has_mr_tex else 0.5))
        nrm_scale = float(m.get("normalTexture", {}).get("scale", 1.0)) if isinstance(m.get("normalTexture"), dict) else 1.0
        occ_strength = float(m.get("occlusionTexture", {}).get("strength", 1.0)) if isinstance(m.get("occlusionTexture"), dict) else 1.0

        if "specularFactor" in ext_sg:
            spec_fac = ext_sg["specularFactor"]
            gloss_fac = float(ext_sg.get("glossinessFactor", 1.0))
        else:
            bc_rgb = [float(x) for x in base_fac[:3]]
            eff_m = 0.0 if (not has_mr_tex and "metallicFactor" not in pbr_mr) else met_f
            spec_fac = [(1.0 - eff_m) * 0.04 + eff_m * bc_rgb[c] for c in range(3)]
            gloss_fac = 1.0 - rough_f

        emi_fac = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        am = m.get("alphaMode", "OPAQUE")
        ac = float(m.get("alphaCutoff", 0.5))
        double_sided = bool(m.get("doubleSided", False))
        khr_exts = _sanitize_khr_material_extensions(m.get("extensions"))
        khr_ext_textures = self._capture_khr_extension_textures(m.get("extensions")) if include_ext_payloads else []

        is_tiling = bool(
            stem and (
                stem.startswith("textures/shared/tiling/")
                or "/tiling/" in stem
                or (tiling_stems is not None and stem in tiling_stems)
            )
        )
        desc = {
            "name": m.get("name", f"mat_{mat_idx}"),
            "stem": stem or "",
            "all_stems": all_stems,
            "is_tiling": is_tiling,
            "alpha_mode": am,
            "alpha_cutoff": round(ac, 4),
            "double_sided": double_sided,
            "base_factor": [round(float(x), 5) for x in base_fac[:4]],
            "metallic_factor": round(met_f, 5),
            "roughness_factor": round(rough_f, 5),
            "normal_scale": round(nrm_scale, 5),
            "occlusion_strength": round(occ_strength, 5),
            "spec_factor": [round(float(x), 5) for x in spec_fac],
            "gloss_factor": round(gloss_fac, 5),
            "emi_factor": [round(float(x), 5) for x in emi_fac],
            "has_base_tex": has_bc_tex,
            "has_mr_tex": has_mr_tex,
            "has_nm_tex": has_nm_tex,
            "has_oc_tex": has_oc_tex,
            "has_em_tex": has_em_tex,
            "tex_transforms": tex_transforms,
            "khr_extensions": khr_exts,
        }
        if khr_ext_textures:
            desc["khr_extension_textures"] = khr_ext_textures
        return desc

    def _is_bistro_stem_family(self, stem: str) -> bool:
        for im_i in range(len(self.gltf.get("images", []))):
            st, sfx = self.image_canonical_stem(im_i)
            if st == stem and sfx != "std":
                return True
        return False

    def inventory_material_sets(self, max_tex_res: int = 0) -> Tuple[dict, dict, set]:
        """
        Builds inventory of all tiling material sets and non-tiling prop material sets across the scene.
        Works identically on Lumberyard Bistro (`_diff`/`_ddna`/`_spec` DDS) AND arbitrary standard glTF 2.0 / GLB scenes!
        """
        bistro_groups: Dict[str, Dict[str, int]] = defaultdict(dict)
        has_bistro_dds = False
        for im_i, im in enumerate(self.gltf.get("images", [])):
            st, sfx = self.image_canonical_stem(im_i)
            if sfx != "std" or im.get("uri", "").lower().endswith(".dds"):
                has_bistro_dds = True
                bistro_groups[st][sfx] = im_i

        mat_meshes: Dict[int, List[int]] = defaultdict(list)
        mat_max_uv_span: Dict[int, float] = defaultdict(float)
        for mi, m in enumerate(self.gltf["meshes"]):
            mat_id = int(m["primitives"][0].get("material", -1))
            if mat_id >= 0:
                mat_meshes[mat_id].append(mi)
                _, _, uv, _ = self.read_primitive_arrays(mi)
                if len(uv) > 0:
                    sp = float((uv.max(axis=0) - uv.min(axis=0)).max())
                    mat_max_uv_span[mat_id] = max(mat_max_uv_span[mat_id], sp)

        tiling_stems = set()
        if not has_bistro_dds:
            for mat_idx in range(len(self.gltf.get("materials", []))):
                desc0 = self.extract_material_descriptor(mat_idx, include_ext_payloads=False)
                st = desc0["stem"]
                if not st:
                    continue
                if "/tiling/" in st or (
                    desc0["alpha_mode"] == "OPAQUE" and mat_max_uv_span.get(mat_idx, 0.0) > 2.25
                ):
                    tiling_stems.add(st)

        tiling_sets = {}
        prop_sets = {}

        if has_bistro_dds:
            stem_meshes = defaultdict(list)
            stem_alphas = defaultdict(set)
            for mat_idx in range(len(self.gltf.get("materials", []))):
                desc = self.extract_material_descriptor(mat_idx, include_ext_payloads=False)
                for st in desc["all_stems"]:
                    stem_meshes[st].extend(mat_meshes.get(mat_idx, []))
                    stem_alphas[st].add(desc["alpha_mode"])
            for st, sfx_map in sorted(bistro_groups.items()):
                is_til = st.startswith("textures/shared/tiling/") or "/tiling/" in st
                entry = {
                    "mode": "bistro_dds",
                    "sfx_images": dict(sfx_map),
                    "mesh_indices": sorted(set(stem_meshes.get(st, []))),
                    "alpha_modes": stem_alphas.get(st, {"OPAQUE"}),
                    "max_tex_res": max_tex_res,
                }
                if is_til:
                    tiling_stems.add(st)
                    tiling_sets[st] = entry
                else:
                    prop_sets[st] = entry
            return tiling_sets, prop_sets, tiling_stems

        seen_image_indices: set = set()
        for mat_idx in range(len(self.gltf.get("materials", []))):
            desc = self.extract_material_descriptor(mat_idx, tiling_stems=tiling_stems, include_ext_payloads=False)
            st = desc["stem"]
            if not st:
                continue
            entry = prop_sets.get(st) or tiling_sets.get(st)
            if entry is None:
                entry = {
                    "mode": "gltf_pbr",
                    "mat_indices": [mat_idx],
                    "mesh_indices": list(mat_meshes.get(mat_idx, [])),
                    "alpha_modes": {desc["alpha_mode"]},
                    "max_tex_res": max_tex_res,
                    "seen_image_indices": seen_image_indices,
                }
                if st in tiling_stems:
                    tiling_sets[st] = entry
                else:
                    prop_sets[st] = entry
            else:
                entry["mat_indices"].append(mat_idx)
                entry["mesh_indices"] = sorted(set(entry["mesh_indices"] + mat_meshes.get(mat_idx, [])))
                entry["alpha_modes"].add(desc["alpha_mode"])

        return tiling_sets, prop_sets, tiling_stems

    def load_canonical_material_maps(self, entry: dict) -> dict:
        """
        Loads a material set entry into canonical OEG-PROC float32 maps:
          `diff` [He, We, 3] (UN-premultiplied raw baseColorTexture so `baseColorFactor` never applies twice!),
          `alpha` [He, We], `nx` [He, We], `ny` [He, We],
          `rough` [He, We], `metal` [He, We], `ao` [He, We] (native glTF 2.0 ORM + Occlusion!),
          `gloss` [He, We], `spec` [He, We, 3] (legacy SpecGloss views for FastPropJudge & OP2*),
          `emi` [He, We, 3], `displ` [He, We], `ddna_rgba` [He, We, 4], `ch_flags`, `orig_bytes`.
        """
        max_cap = int(entry.get("max_tex_res", 0))
        alpha_modes = entry.get("alpha_modes", {"OPAQUE"})
        is_alpha_mode = any(m in ("MASK", "BLEND") for m in alpha_modes)

        slot_hashes: Dict[str, Optional[str]] = {}
        slot_is_jpeg: Dict[str, bool] = {}

        def _is_img_jpeg(im_i: int) -> bool:
            im_meta = self.gltf["images"][im_i]
            mt = im_meta.get("mimeType", "").lower()
            if "jpeg" in mt or "jpg" in mt:
                return True
            u = im_meta.get("uri", "").lower()
            if u.endswith(".jpg") or u.endswith(".jpeg") or u.startswith("data:image/jpeg"):
                return True
            if "bufferView" in im_meta:
                bv = self.gltf["bufferViews"][int(im_meta["bufferView"])]
                buf_b, b_off, _ = self._get_buffer_view_bytes(int(im_meta["bufferView"]))
                if int(bv["byteLength"]) >= 3 and buf_b[b_off:b_off + 3] == b"\xff\xd8\xff":
                    return True
            return False

        def _resolve_native_or_capped_hw(mh: int, mw: int) -> Tuple[int, int]:
            if max_cap <= 0:
                # 100% Native 1:1 source resolution (align up to 8 only if non-8-multiple ever occurs; never shrink!)
                he = mh if (mh % 8 == 0) else max(8, ((mh + 7) // 8) * 8)
                we = mw if (mw % 8 == 0) else max(8, ((mw + 7) // 8) * 8)
                return max(8, he), max(8, we)
            sc = min(1.0, float(max_cap) / max(mh, mw, 1))
            he = max(16, int(round(mh * sc / 16.0)) * 16)
            we = max(16, int(round(mw * sc / 16.0)) * 16)
            return he, we

        def _resize_f32_255(im_arr: np.ndarray, he: int, we: int) -> np.ndarray:
            if im_arr.shape[0] == he and im_arr.shape[1] == we:
                return im_arr.astype(np.float32) * np.float32(1.0 / 255.0)
            return cv2.resize(im_arr, (we, he), interpolation=cv2.INTER_AREA).astype(np.float32) * np.float32(1.0 / 255.0)
        if entry["mode"] == "bistro_dds":
            raw_imgs = {}
            max_h = max_w = 0
            orig_bytes = 0
            for sfx, im_idx in entry["sfx_images"].items():
                rgba, nb = self.load_image_rgba(im_idx)
                raw_imgs[sfx] = rgba
                h_im = hashlib.md5(rgba.tobytes()).hexdigest()[:16]
                if sfx == "diff":
                    slot_hashes["bc"] = h_im
                elif sfx == "ddna":
                    slot_hashes["nm"] = h_im
                elif sfx == "spec":
                    slot_hashes["mr"] = h_im
                orig_bytes += nb
                max_h = max(max_h, rgba.shape[0])
                max_w = max(max_w, rgba.shape[1])

            He, We = _resolve_native_or_capped_hw(max_h, max_w)
            ch_flags = 0

            if "diff" in raw_imgs:
                ch_flags |= CHF_DIFF
                d_rgba = cv2.resize(raw_imgs.pop("diff"), (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                diff_f = d_rgba[..., :3]
                if is_alpha_mode and float(d_rgba[..., 3].min()) < 0.96:
                    ch_flags |= CHF_ALPHA
                    alpha_f = d_rgba[..., 3]
                else:
                    alpha_f = np.ones((He, We), dtype=np.float32)
            else:
                has_em = any(k in raw_imgs for k in ("emi", "em", "emt", "emmitance"))
                diff_f = np.full((He, We, 3), 0.12 if has_em else 0.56, dtype=np.float32)
                alpha_f = np.ones((He, We), dtype=np.float32)

            if "ddna" in raw_imgs:
                ch_flags |= CHF_DDNA
                dn = cv2.resize(raw_imgs.pop("ddna"), (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                nx_f = dn[..., 0] * 2.0 - 1.0
                ny_f = dn[..., 1] * 2.0 - 1.0
                gloss_f = dn[..., 3]
                if float(gloss_f.std()) > 0.008:
                    ch_flags |= CHF_GLOSS_VAR | CHF_ROUGH_VAR
            else:
                nx_f = np.zeros((He, We), dtype=np.float32)
                ny_f = np.zeros((He, We), dtype=np.float32)
                gloss_f = np.full((He, We), 0.52, dtype=np.float32)

            if "spec" in raw_imgs:
                ch_flags |= CHF_SPEC
                spec_f = cv2.resize(raw_imgs.pop("spec")[..., :3], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                if float(spec_f.std()) > 0.012:
                    ch_flags |= CHF_SPEC_VAR
                if float(np.abs(spec_f[..., 0] - spec_f[..., 2]).mean()) > 0.025:
                    ch_flags |= CHF_SPEC_COLOR
            else:
                spec_f = np.full((He, We, 3), 56.0 / 255.0, dtype=np.float32)

            rough_f = np.clip(1.0 - gloss_f, 0.04, 1.0)
            spec_l = spec_f.mean(axis=-1)
            diff_l = np.maximum(diff_f.mean(axis=-1), 0.25)
            metal_f = np.clip((spec_l - 0.22) / np.maximum(diff_l - 0.22, 0.15), 0.0, 1.0)
            ao_f = np.ones((He, We), dtype=np.float32)

            emi_src = None
            for ek in ("emi", "em", "emt", "emmitance"):
                if ek in raw_imgs:
                    emi_src = raw_imgs.pop(ek)
                    break
            if emi_src is not None:
                emi_f = cv2.resize(emi_src[..., :3], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                del emi_src
                if float(emi_f.max()) > 0.015:
                    ch_flags |= CHF_EMI
            else:
                emi_f = np.zeros((He, We, 3), dtype=np.float32)

            if "displ" in raw_imgs:
                displ_f = cv2.resize(raw_imgs.pop("displ")[..., 0], (We, He), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                if float(displ_f.std()) > 0.008:
                    ch_flags |= CHF_DISPL
            else:
                displ_f = np.zeros((He, We), dtype=np.float32)
            raw_imgs.clear()

            base_factor = [1.0, 1.0, 1.0, 1.0]
            tex_transforms = {}

        else:
            # Standard glTF 2.0 Metallic-Roughness + Occlusion (or Specular-Glossiness)
            mat_idx0 = entry["mat_indices"][0]
            m = self.gltf["materials"][mat_idx0]
            desc = self.extract_material_descriptor(mat_idx0, include_ext_payloads=False)
            pbr_mr = m.get("pbrMetallicRoughness", {})
            ext_sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
            seen_imgs = entry.get("seen_image_indices")

            def _get_im(obj: dict, k: str, slot_tag: str):
                if isinstance(obj, dict) and k in obj and "index" in obj[k]:
                    si = self.texture_source_image_index(obj[k]["index"])
                    if si is not None:
                        rgba, nb = self.load_image_rgba(si)
                        slot_hashes[slot_tag] = f"{si}_{hashlib.md5(rgba.tobytes()).hexdigest()[:14]}"
                        slot_is_jpeg[slot_tag] = _is_img_jpeg(si)
                        if seen_imgs is not None:
                            if si in seen_imgs:
                                nb = 0
                            else:
                                seen_imgs.add(si)
                        return rgba, nb
                slot_hashes[slot_tag] = None
                slot_is_jpeg[slot_tag] = False
                return None, 0

            bc_im, nb1 = _get_im(ext_sg, "diffuseTexture", "bc") if "diffuseTexture" in ext_sg else _get_im(pbr_mr, "baseColorTexture", "bc")
            mr_im, nb2 = _get_im(ext_sg, "specularGlossinessTexture", "mr") if "specularGlossinessTexture" in ext_sg else _get_im(pbr_mr, "metallicRoughnessTexture", "mr")
            nm_im, nb3 = _get_im(m, "normalTexture", "nm")
            em_im, nb4 = _get_im(m, "emissiveTexture", "em")
            oc_im, nb5 = _get_im(m, "occlusionTexture", "oc")
            orig_bytes = nb1 + nb2 + nb3 + nb4 + nb5

            dims = [im.shape[:2] for im in (bc_im, mr_im, nm_im, em_im, oc_im) if im is not None]
            max_h = max((d[0] for d in dims), default=64)
            max_w = max((d[1] for d in dims), default=64)
            He, We = _resolve_native_or_capped_hw(max_h, max_w)
            ch_flags = CHF_ORM_NATIVE

            bf = np.array(desc["base_factor"], dtype=np.float32)
            base_factor = bf.tolist()
            tex_transforms = desc["tex_transforms"]

            if bc_im is not None:
                ch_flags |= CHF_DIFF
                bc_r = _resize_f32_255(bc_im, He, We)
                del bc_im
                # Store raw un-multiplied baseColorTexture so `baseColorFactor` preserves full 8-bit dynamic range and applies ONCE!
                diff_f = np.ascontiguousarray(np.clip(bc_r[..., :3], 0.0, 1.0))
                alpha_raw = np.clip(bc_r[..., 3], 0.0, 1.0)
                del bc_r
                if is_alpha_mode and float(alpha_raw.min() * float(bf[3])) < 0.96:
                    ch_flags |= CHF_ALPHA
                    alpha_f = np.ascontiguousarray(alpha_raw)
                else:
                    alpha_f = np.ones((He, We), dtype=np.float32)
                del alpha_raw
            else:
                # Neutral white 1.0 when no baseColorTexture exists; `baseColorFactor` carries the tint!
                diff_f = np.ones((He, We, 3), dtype=np.float32)
                alpha_f = np.ones((He, We), dtype=np.float32)

            if nm_im is not None:
                ch_flags |= CHF_DDNA
                nm_r = _resize_f32_255(nm_im, He, We)
                del nm_im
                nx_f = np.ascontiguousarray(np.clip(nm_r[..., 0] * 2.0 - 1.0, -0.98, 0.98))
                ny_f = np.ascontiguousarray(np.clip(nm_r[..., 1] * 2.0 - 1.0, -0.98, 0.98))
                del nm_r
            else:
                nx_f = np.zeros((He, We), dtype=np.float32)
                ny_f = np.zeros((He, We), dtype=np.float32)

            if "specularGlossinessTexture" in ext_sg and mr_im is not None:
                ch_flags |= CHF_SPEC
                sg_r = _resize_f32_255(mr_im, He, We)
                del mr_im
                sf = np.array(ext_sg.get("specularFactor", [1.0, 1.0, 1.0]), dtype=np.float32)
                gf = float(ext_sg.get("glossinessFactor", 1.0))
                spec_f = np.ascontiguousarray(np.clip(sg_r[..., :3] * sf[None, None, :], 0.0, 1.0))
                gloss_f = np.ascontiguousarray(np.clip(sg_r[..., 3] * gf, 0.0, 1.0))
                del sg_r
                rough_f = np.clip(1.0 - gloss_f, 0.04, 1.0)
                spec_l = spec_f.mean(axis=-1)
                eff_diff_l = np.maximum((diff_f * bf[:3][None, None, :]).mean(axis=-1), 0.25)
                metal_f = np.clip((spec_l - 0.22) / np.maximum(eff_diff_l - 0.22, 0.15), 0.0, 1.0)
                del spec_l, eff_diff_l
            else:
                rf = float(desc["roughness_factor"])
                mf = float(desc["metallic_factor"])
                if mr_im is not None:
                    ch_flags |= CHF_SPEC
                    mr_r = _resize_f32_255(mr_im, He, We)
                    del mr_im
                    rough_f = np.ascontiguousarray(np.clip(mr_r[..., 1] * rf, 0.0, 1.0))
                    metal_f = np.ascontiguousarray(np.clip(mr_r[..., 2] * mf, 0.0, 1.0))
                    del mr_r
                else:
                    rough_f = np.full((He, We), np.clip(rf, 0.0, 1.0), dtype=np.float32)
                    metal_f = np.full((He, We), np.clip(mf, 0.0, 1.0), dtype=np.float32)
                gloss_f = np.clip(1.0 - rough_f, 0.0, 1.0)
                dielectric_srgb = np.float32(56.0 / 255.0)
                tinted_diff = np.clip(diff_f * bf[:3][None, None, :], 0.0, 1.0)
                spec_f = np.clip((1.0 - metal_f[..., None]) * dielectric_srgb + metal_f[..., None] * tinted_diff, 0.0, 1.0)
                del tinted_diff

            if oc_im is not None:
                oc_r = _resize_f32_255(oc_im, He, We)
                del oc_im
                ao_f = np.ascontiguousarray(np.clip(oc_r[..., 0], 0.0, 1.0))
                del oc_r
                if float(ao_f.min()) < 0.985:
                    ch_flags |= CHF_AO
            else:
                ao_f = np.ones((He, We), dtype=np.float32)

            if float(rough_f.std()) > 0.005:
                ch_flags |= CHF_ROUGH_VAR | CHF_GLOSS_VAR | CHF_DDNA
            if float(metal_f.std()) > 0.005:
                ch_flags |= CHF_METAL_VAR | CHF_SPEC_VAR | CHF_SPEC
            if float(gloss_f.std()) > 0.008:
                ch_flags |= CHF_GLOSS_VAR | CHF_DDNA
            if float(spec_f.std()) > 0.012:
                ch_flags |= CHF_SPEC_VAR | CHF_SPEC
            if float(np.abs(spec_f[..., 0] - spec_f[..., 2]).mean()) > 0.025:
                ch_flags |= CHF_SPEC_COLOR

            if em_im is not None:
                em_r = _resize_f32_255(em_im, He, We)
                del em_im
                emi_f = np.ascontiguousarray(np.clip(em_r[..., :3], 0.0, 1.0))
                del em_r
                if float(emi_f.max()) > 0.012:
                    ch_flags |= CHF_EMI
            else:
                emi_f = np.zeros((He, We, 3), dtype=np.float32)
            displ_f = np.zeros((He, We), dtype=np.float32)

        ddna_rgba = np.empty((He, We, 4), dtype=np.float32)
        ddna_rgba[..., 0] = nx_f * np.float32(0.5) + np.float32(0.5)
        ddna_rgba[..., 1] = ny_f * np.float32(0.5) + np.float32(0.5)
        ddna_rgba[..., 2] = np.float32(1.0)
        ddna_rgba[..., 3] = gloss_f
        return {
            "He": He,
            "We": We,
            "max_orig_h": max_h,
            "max_orig_w": max_w,
            "ch_flags": ch_flags,
            "is_alpha_mode": is_alpha_mode,
            "is_mask_cutout": ("MASK" in alpha_modes),
            "base_factor": base_factor,
            "tex_transforms": tex_transforms,
            "diff": diff_f,
            "alpha": alpha_f,
            "nx": nx_f,
            "ny": ny_f,
            "rough": rough_f,
            "metal": metal_f,
            "ao": ao_f,
            "gloss": gloss_f,
            "spec": spec_f,
            "emi": emi_f,
            "displ": displ_f,
            "ddna_rgba": ddna_rgba,
            "orig_bytes": orig_bytes,
            "slot_hashes": slot_hashes,
            "slot_is_jpeg": slot_is_jpeg,
        }


# ==============================================================================
# Zero-PyTorch Standard glTF 2.0 & Single-File Binary `.glb` Scene Exporters
# ==============================================================================
def compute_vertex_tangents(pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Computes smooth MikkTSpace-compatible glTF 2.0 `TANGENT` (`VEC4`, `[tx, ty, tz, w]`) attributes
    with verified glTF `+V`-down / `+Y`-up normal-map handedness (`w in {-1.0, +1.0}`).
    """
    n_verts = len(pos)
    if n_verts == 0:
        return np.zeros((0, 4), dtype=np.float32)

    tan1 = np.zeros((n_verts, 3), dtype=np.float64)
    tan2 = np.zeros((n_verts, 3), dtype=np.float64)
    if len(tris) > 0:
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        dp1 = pos[i1].astype(np.float64) - pos[i0].astype(np.float64)
        dp2 = pos[i2].astype(np.float64) - pos[i0].astype(np.float64)
        du1 = uv[i1, 0].astype(np.float64) - uv[i0, 0].astype(np.float64)
        dv1 = uv[i1, 1].astype(np.float64) - uv[i0, 1].astype(np.float64)
        du2 = uv[i2, 0].astype(np.float64) - uv[i0, 0].astype(np.float64)
        dv2 = uv[i2, 1].astype(np.float64) - uv[i0, 1].astype(np.float64)
        det = du1 * dv2 - du2 * dv1
        valid = np.abs(det) > 1e-10
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)[:, None]
        sdir = (dp1 * dv2[:, None] - dp2 * dv1[:, None]) * inv_det
        tdir = (dp2 * du1[:, None] - dp1 * du2[:, None]) * inv_det
        np.add.at(tan1, i0, sdir)
        np.add.at(tan1, i1, sdir)
        np.add.at(tan1, i2, sdir)
        np.add.at(tan2, i0, tdir)
        np.add.at(tan2, i1, tdir)
        np.add.at(tan2, i2, tdir)

    n64 = nrm.astype(np.float64)
    n_len = np.linalg.norm(n64, axis=1, keepdims=True)
    n64 = np.where(n_len > 1e-8, n64 / np.maximum(n_len, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float64))

    t_ortho = tan1 - n64 * (n64 * tan1).sum(axis=1, keepdims=True)
    tnorm = np.linalg.norm(t_ortho, axis=1, keepdims=True)

    # Fallback orthogonal tangent for degenerate-UV vertices
    up_ref = np.where(np.abs(n64[:, 1:2]) < 0.92, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    fb_t = np.cross(up_ref, n64)
    fb_t /= np.maximum(np.linalg.norm(fb_t, axis=1, keepdims=True), 1e-8)

    t_unit = np.where(tnorm > 1e-8, t_ortho / np.maximum(tnorm, 1e-8), fb_t)
    dot_b = (np.cross(n64, t_unit) * tan2).sum(axis=1, keepdims=True)
    # glTF 2.0 MikkTSpace handedness: `B = cross(N, T) * w` points along `-tdir` (`+Y` normal map = `-V`)
    w_sign = np.where(tnorm > 1e-8, np.where(dot_b < 0.0, 1.0, -1.0), 1.0)
    return np.hstack([t_unit, w_sign]).astype(np.float32)


def _encode_image_bytes(
    arr_u8: np.ndarray,
    tex_format: str = "png",
    webp_quality: int = 92,
    lossless_data: bool = False,
) -> Tuple[bytes, str, str]:
    buf = io.BytesIO()
    pil = Image.fromarray(arr_u8)
    fmt = tex_format.lower()
    if fmt == "webp":
        if lossless_data:
            pil.save(buf, format="WEBP", lossless=True, quality=100, method=4)
        else:
            pil.save(buf, format="WEBP", quality=webp_quality, method=4)
        return buf.getvalue(), "image/webp", "webp"
    if fmt == "hybrid" and (not lossless_data) and arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        pil.save(buf, format="JPEG", quality=95, subsampling=0, optimize=True)
        return buf.getvalue(), "image/jpeg", "jpg"
    pil.save(buf, format="PNG", compress_level=6)
    return buf.getvalue(), "image/png", "png"


def _build_gltf_export_document(
    scene_dec: dict,
    decoded_material_maps: Dict[str, dict],
    embed_into_bin: bool,
    tex_dir: Optional[Path] = None,
    tex_format: str = "png",
    webp_quality: int = 92,
) -> Tuple[dict, bytes, int]:
    bin_blob = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []
    images: List[dict] = []
    textures: List[dict] = []
    samplers: List[dict] = []
    extensions_used: set = set()
    use_webp = tex_format.lower() == "webp"
    if use_webp:
        extensions_used.add("EXT_texture_webp")

    def _append_bv(raw_b: bytes, target: Optional[int] = None) -> int:
        pad = (4 - (len(bin_blob) % 4)) % 4
        if pad:
            bin_blob.extend(b"\x00" * pad)
        off = len(bin_blob)
        bin_blob.extend(raw_b)
        bvid = len(buffer_views)
        bv_d: Dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)}
        if target is not None:
            bv_d["target"] = target
        buffer_views.append(bv_d)
        return bvid

    encoded_tex_dedup: Dict[str, int] = {}
    raw_tex_dedup: Dict[str, int] = {}
    sampler_dedup: Dict[str, int] = {}

    def _add_texture_image(stem_safe: str, suffix: str, arr_u8: np.ndarray, lossless_data: bool = False) -> int:
        img_bytes, mime, ext = _encode_image_bytes(
            arr_u8, tex_format=tex_format, webp_quality=webp_quality, lossless_data=lossless_data
        )
        dedup_hash = hashlib.md5(img_bytes).hexdigest()
        if dedup_hash in encoded_tex_dedup:
            return encoded_tex_dedup[dedup_hash]

        rel_name = f"{stem_safe}_{suffix}.{ext}"
        img_id = len(images)
        if embed_into_bin:
            bvid = _append_bv(img_bytes, target=None)
            images.append({"name": f"{stem_safe}_{suffix}", "bufferView": bvid, "mimeType": mime})
        else:
            assert tex_dir is not None
            (tex_dir / rel_name).write_bytes(img_bytes)
            images.append({"uri": f"textures/{rel_name}"})
        tex_id = len(textures)
        if use_webp:
            textures.append({"extensions": {"EXT_texture_webp": {"source": img_id}}, "source": img_id})
        else:
            textures.append({"source": img_id})
        encoded_tex_dedup[dedup_hash] = tex_id
        return tex_id

    def _register_sampler(sampler: Optional[dict]) -> Optional[int]:
        if not isinstance(sampler, dict) or not sampler:
            return None
        key = json.dumps(sampler, sort_keys=True, separators=(",", ":"))
        if key in sampler_dedup:
            return sampler_dedup[key]
        samples_idx = len(samplers)
        samplers.append(copy.deepcopy(sampler))
        sampler_dedup[key] = samples_idx
        return samples_idx

    def _add_raw_texture_image(
        stem_safe: str,
        suffix: str,
        img_bytes: bytes,
        mime: str,
        sampler: Optional[dict] = None,
    ) -> int:
        sampler_idx = _register_sampler(sampler)
        dedup_key = hashlib.md5(img_bytes).hexdigest() + ":" + str(sampler_idx)
        if dedup_key in raw_tex_dedup:
            return raw_tex_dedup[dedup_key]
        ext = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/webp": "webp",
            "image/avif": "avif",
        }.get(mime.lower(), "bin")
        rel_name = f"{stem_safe}_{suffix}.{ext}"
        img_id = len(images)
        if embed_into_bin:
            bvid = _append_bv(img_bytes, target=None)
            images.append({"name": f"{stem_safe}_{suffix}", "bufferView": bvid, "mimeType": mime})
        else:
            assert tex_dir is not None
            (tex_dir / rel_name).write_bytes(img_bytes)
            images.append({"uri": f"textures/{rel_name}"})
        tex_id = len(textures)
        tex_doc: Dict[str, Any] = {"source": img_id}
        if sampler_idx is not None:
            tex_doc["sampler"] = sampler_idx
        textures.append(tex_doc)
        raw_tex_dedup[dedup_key] = tex_id
        return tex_id

    # Map each stem -> primary material descriptor for texture-slot flags & transforms
    stem_to_mds: Dict[str, List[dict]] = defaultdict(list)
    for md in scene_dec["materials"]:
        if md.get("stem"):
            stem_to_mds[md["stem"].lower()].append(md)

    stem_tex_cache: Dict[str, dict] = {}
    for stem, maps in sorted(decoded_material_maps.items()):
        safe = stem.replace("/", "__").replace("\\", "__").strip("_") or "mat"
        mds_for_stem = stem_to_mds.get(stem.lower(), [])
        md0 = mds_for_stem[0] if mds_for_stem else {}
        tfs = md0.get("tex_transforms", {})

        diff_f = maps["diff"]
        alpha_f = maps.get("alpha")
        has_alpha = alpha_f is not None and float(alpha_f.min()) < 0.99
        # Emit baseColorTexture when source had one, or when alpha < 0.99, or when diff is non-white
        emit_bc = bool(
            md0.get("has_base_tex", True)
            or has_alpha
            or float(np.abs(diff_f - 1.0).max()) > 0.015
        )
        bc_tid = None
        if emit_bc:
            diff_u8 = np.clip(np.round(diff_f * 255.0), 0, 255).astype(np.uint8)
            if has_alpha:
                al_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
                bc_u8 = np.dstack([diff_u8, al_u8])
            else:
                bc_u8 = diff_u8
            bc_tid = _add_texture_image(safe, "baseColor", bc_u8)

        ddna = maps["ddna_rgba"]
        nx = ddna[..., 0] * 2.0 - 1.0
        ny = ddna[..., 1] * 2.0 - 1.0
        emit_nm = bool(md0.get("has_nm_tex", True) or float(np.hypot(nx, ny).max()) > 0.02)
        nm_tid = None
        if emit_nm:
            nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
            nrm_u8 = np.clip(
                np.round(np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1) * 255.0),
                0,
                255,
            ).astype(np.uint8)
            nm_tid = _add_texture_image(safe, "normal", nrm_u8, lossless_data=True)

        if "rough" in maps and "metal" in maps:
            rough = np.clip(maps["rough"], 0.0, 1.0)
            metal = np.clip(maps["metal"], 0.0, 1.0)
        else:
            rough = np.clip(1.0 - ddna[..., 3], 0.04, 1.0)
            spec_l = maps["spec"].mean(axis=-1)
            diff_l = np.maximum(diff_f.mean(axis=-1), 0.25)
            metal = np.clip((spec_l - 0.22) / np.maximum(diff_l - 0.22, 0.15), 0.0, 1.0)

        ao = np.clip(maps.get("ao", np.ones_like(rough)), 0.0, 1.0)
        has_ao = bool(md0.get("has_oc_tex", False) or float(ao.min()) < 0.985)
        split_oc = has_ao and (tfs.get("oc") != tfs.get("mr"))

        orm_r = np.ones_like(rough) if split_oc else ao
        orm_u8 = np.clip(np.round(np.stack([orm_r, rough, metal], axis=-1) * 255.0), 0, 255).astype(np.uint8)
        mr_tid = _add_texture_image(safe, "orm", orm_u8, lossless_data=True)

        oc_tid = None
        if has_ao:
            if split_oc:
                ao_u8 = np.clip(np.round(np.stack([ao, ao, ao], axis=-1) * 255.0), 0, 255).astype(np.uint8)
                oc_tid = _add_texture_image(safe, "occlusion", ao_u8, lossless_data=True)
            else:
                oc_tid = mr_tid

        emi_tid = None
        emi_f = maps.get("emi")
        if emi_f is not None and float(emi_f.max()) > 0.012:
            emi_u8 = np.clip(np.round(emi_f * 255.0), 0, 255).astype(np.uint8)
            emi_tid = _add_texture_image(safe, "emissive", emi_u8)

        stem_tex_cache[stem.lower()] = {
            "bc": bc_tid,
            "nm": nm_tid,
            "mr": mr_tid,
            "oc": oc_tid,
            "em": emi_tid,
        }

    def _tex_ref(tid: int, tf: Optional[dict], extra: Optional[dict] = None) -> dict:
        ref: Dict[str, Any] = {"index": tid}
        if extra:
            ref.update(extra)
        if tf:
            extensions_used.add("KHR_texture_transform")
            ref["extensions"] = {"KHR_texture_transform": tf}
        return ref

    gltf_mats = []
    for md in scene_dec["materials"]:
        st = md.get("stem", "").lower()
        tfs = md.get("tex_transforms", {})
        pbr: Dict[str, Any] = {
            "baseColorFactor": md.get("base_factor", [1.0, 1.0, 1.0, 1.0]),
            "roughnessFactor": 1.0,
            "metallicFactor": 1.0,
        }
        gm: Dict[str, Any] = {
            "name": md.get("name", "material"),
            "alphaMode": md.get("alpha_mode", "OPAQUE"),
        }
        if md.get("double_sided", False):
            gm["doubleSided"] = True
        if gm["alphaMode"] == "MASK":
            gm["alphaCutoff"] = float(md.get("alpha_cutoff", 0.5))

        if st in stem_tex_cache:
            tc = stem_tex_cache[st]
            if tc["bc"] is not None:
                pbr["baseColorTexture"] = _tex_ref(tc["bc"], tfs.get("bc"))
            if tc["mr"] is not None:
                pbr["metallicRoughnessTexture"] = _tex_ref(tc["mr"], tfs.get("mr"))
            if tc["nm"] is not None:
                ns = float(md.get("normal_scale", 1.0))
                nm_extra = {"scale": ns} if abs(ns - 1.0) > 1e-4 else None
                gm["normalTexture"] = _tex_ref(tc["nm"], tfs.get("nm"), extra=nm_extra)
            if tc["oc"] is not None:
                os_val = float(md.get("occlusion_strength", 1.0))
                oc_extra = {"strength": os_val} if abs(os_val - 1.0) > 1e-4 else None
                gm["occlusionTexture"] = _tex_ref(tc["oc"], tfs.get("oc"), extra=oc_extra)
            if tc["em"] is not None:
                gm["emissiveTexture"] = _tex_ref(tc["em"], tfs.get("em"))
                ef = md.get("emi_factor", [0.0, 0.0, 0.0])
                gm["emissiveFactor"] = ef if max(ef) > 0 else [1.0, 1.0, 1.0]
            else:
                ef = md.get("emi_factor", [0.0, 0.0, 0.0])
                if max(ef) > 0:
                    gm["emissiveFactor"] = ef
        else:
            pbr["roughnessFactor"] = round(float(md.get("roughness_factor", 1.0 - md.get("gloss_factor", 0.5))), 5)
            pbr["metallicFactor"] = round(float(md.get("metallic_factor", 0.0)), 5)
            ef = md.get("emi_factor", [0.0, 0.0, 0.0])
            if max(ef) > 0:
                gm["emissiveFactor"] = ef

        khr_exts = copy.deepcopy(md.get("khr_extensions", {}))
        ext_safe = st.replace("/", "__").replace("\\", "__").strip("_") or "mat"
        for payload in md.get("khr_extension_textures", []):
            ext_name = str(payload.get("extension", ""))
            slot = str(payload.get("slot", ""))
            data_b64 = payload.get("data_b64")
            if not ext_name or not slot or not isinstance(data_b64, str):
                continue
            img_bytes = base64.b64decode(data_b64)
            mime = str(payload.get("mime_type", "image/png"))
            tex_id = _add_raw_texture_image(
                ext_safe,
                slot,
                img_bytes,
                mime,
                sampler=payload.get("sampler"),
            )
            tex_info = copy.deepcopy(payload.get("texture_info", {}))
            tex_info["index"] = tex_id
            khr_exts.setdefault(ext_name, {})[slot] = tex_info
            extensions_used.add(ext_name)
            for nested_ext in tex_info.get("extensions", {}):
                extensions_used.add(nested_ext)
        if khr_exts:
            gm["extensions"] = dict(khr_exts)
            for ext_k in khr_exts:
                extensions_used.add(ext_k)

        gm["pbrMetallicRoughness"] = pbr
        gltf_mats.append(gm)

    gltf_meshes = []
    mesh_names = scene_dec.get("mesh_names", [])
    for mi, dm in enumerate(scene_dec["meshes"]):
        pos = np.ascontiguousarray(dm["pos"], dtype=np.float32)
        nrm = np.ascontiguousarray(dm["nrm"], dtype=np.float32)
        uv = np.ascontiguousarray(dm["uv"], dtype=np.float32)
        tris = np.ascontiguousarray(dm["tris"], dtype=np.uint32)

        bv_p = _append_bv(pos.tobytes(), 34962)
        acc_p = len(accessors)
        accessors.append({
            "bufferView": bv_p,
            "componentType": 5126,
            "count": len(pos),
            "type": "VEC3",
            "min": pos.min(axis=0).astype(float).tolist() if len(pos) > 0 else [0.0, 0.0, 0.0],
            "max": pos.max(axis=0).astype(float).tolist() if len(pos) > 0 else [0.0, 0.0, 0.0],
        })

        bv_n = _append_bv(nrm.tobytes(), 34962)
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"})

        bv_u = _append_bv(uv.tobytes(), 34962)
        acc_u = len(accessors)
        accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(uv), "type": "VEC2"})

        tang = np.ascontiguousarray(compute_vertex_tangents(pos, nrm, uv, dm["tris"]), dtype=np.float32)
        bv_t = _append_bv(tang.tobytes(), 34962)
        acc_t = len(accessors)
        accessors.append({"bufferView": bv_t, "componentType": 5126, "count": len(tang), "type": "VEC4"})

        bv_i = _append_bv(tris.ravel().tobytes(), 34963)
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5125, "count": int(tris.size), "type": "SCALAR"})

        prim: Dict[str, Any] = {
            "attributes": {"POSITION": acc_p, "NORMAL": acc_n, "TEXCOORD_0": acc_u, "TANGENT": acc_t},
            "indices": acc_i,
            "mode": 4,
        }
        if int(dm["mat_id"]) >= 0:
            prim["material"] = int(dm["mat_id"])
        m_nm = mesh_names[mi] if mi < len(mesh_names) and mesh_names[mi] else dm.get("name", f"mesh_{mi}")
        gltf_meshes.append({"name": m_nm, "primitives": [prim]})

    children_of: Dict[int, List[int]] = defaultdict(list)
    roots = []
    for ni, nd in enumerate(scene_dec["nodes"]):
        par = int(nd["parent"])
        if par < 0:
            roots.append(ni)
        else:
            children_of[par].append(ni)

    gltf_nodes = []
    node_names = scene_dec.get("node_names", [])
    has_lights = bool(scene_dec.get("lights"))
    if has_lights:
        extensions_used.add("KHR_lights_punctual")

    for ni, nd in enumerate(scene_dec["nodes"]):
        gnd: Dict[str, Any] = {}
        n_nm = node_names[ni] if ni < len(node_names) and node_names[ni] else nd.get("name")
        if n_nm:
            gnd["name"] = n_nm
        if "mesh" in nd:
            gnd["mesh"] = int(nd["mesh"])
        if "camera" in nd:
            gnd["camera"] = int(nd["camera"])
        if "light" in nd and has_lights:
            gnd["extensions"] = {"KHR_lights_punctual": {"light": int(nd["light"])}}
        t = nd["translation"]
        if any(abs(v) > 1e-9 for v in t):
            gnd["translation"] = t
        r = nd["rotation"]
        if any(abs(r[k]) > 1e-7 for k in range(3)) or abs(r[3] - 1.0) > 1e-7:
            gnd["rotation"] = r
        s = nd["scale"]
        if any(abs(v - 1.0) > 1e-6 for v in s):
            gnd["scale"] = s
        if children_of[ni]:
            gnd["children"] = children_of[ni]
        gltf_nodes.append(gnd)

    pad_end = (4 - (len(bin_blob) % 4)) % 4
    if pad_end:
        bin_blob.extend(b"\x00" * pad_end)

    gltf_doc: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "OEG-PROC v1.3.0 Neural & Zero-Weight Runtime Decoder"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_mats,
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if samplers:
        gltf_doc["samplers"] = samplers
    if scene_dec.get("cameras"):
        gltf_doc["cameras"] = scene_dec["cameras"]
    if has_lights:
        gltf_doc["extensions"] = {"KHR_lights_punctual": {"lights": scene_dec["lights"]}}
    if extensions_used:
        gltf_doc["extensionsUsed"] = sorted(extensions_used)

    return gltf_doc, bytes(bin_blob), len(images)


def export_decoded_scene_to_glb(
    scene_dec: dict,
    decoded_material_maps: Dict[str, dict],
    out_glb_path: str | Path,
    tex_format: str = "png",
    webp_quality: int = 92,
) -> dict:
    """
    Exports a decoded OEG-PROC scene (`scene_dec`) + synthesized PBR textures (`decoded_material_maps`)
    into a SINGLE self-contained binary `.glb` v2 file ready for side-by-side comparison in any glTF viewer!
    """
    out_p = Path(out_glb_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    gltf_doc, bin_bytes, n_imgs = _build_gltf_export_document(
        scene_dec,
        decoded_material_maps,
        embed_into_bin=True,
        tex_dir=None,
        tex_format=tex_format,
        webp_quality=webp_quality,
    )
    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_bytes) % 4)) % 4
    if bin_pad:
        bin_bytes += b"\x00" * bin_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    glb_raw = (
        b"glTF"
        + struct.pack("<II", 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )
    out_p.write_bytes(glb_raw)
    return {
        "format": "glb",
        "glb_path": str(out_p),
        "glb_bytes": len(glb_raw),
        "glb_mib": round(len(glb_raw) / 1048576.0, 4),
        "tex_format": tex_format.lower(),
        "exported_meshes": len(gltf_doc["meshes"]),
        "exported_nodes": len(gltf_doc["nodes"]),
        "exported_materials": len(gltf_doc["materials"]),
        "exported_embedded_textures": n_imgs,
    }


def export_decoded_scene_to_gltf(
    scene_dec: dict,
    decoded_material_maps: Dict[str, dict],
    out_dir: str | Path,
    scene_name: str = "scene",
    tex_format: str = "png",
    webp_quality: int = 92,
) -> dict:
    """
    Exports a decoded OEG-PROC scene (`scene_dec`) + synthesized PBR textures (`decoded_material_maps`)
    into a standard glTF 2.0 folder (`<scene_name>.gltf`, `<scene_name>.bin`, `textures/*.png`).
    """
    out_p = Path(out_dir).resolve()
    tex_dir = out_p / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    gltf_doc, bin_bytes, n_imgs = _build_gltf_export_document(
        scene_dec,
        decoded_material_maps,
        embed_into_bin=False,
        tex_dir=tex_dir,
        tex_format=tex_format,
        webp_quality=webp_quality,
    )
    bin_name = f"{scene_name}.bin"
    (out_p / bin_name).write_bytes(bin_bytes)
    gltf_doc["buffers"][0]["uri"] = bin_name

    gltf_path = out_p / f"{scene_name}.gltf"
    gltf_path.write_text(json.dumps(gltf_doc, indent=2), encoding="utf-8")
    return {
        "format": "gltf",
        "gltf_path": str(gltf_path),
        "bin_path": str(out_p / bin_name),
        "bin_bytes": len(bin_bytes),
        "exported_meshes": len(gltf_doc["meshes"]),
        "exported_nodes": len(gltf_doc["nodes"]),
        "exported_png_textures": n_imgs,
    }
