"""Source-space attributes and texture sampling contracts for the offline compiler."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from . import paths

REPEAT, MIRROR, CLAMP = 10497, 33648, 33071
# GEOM554's implicit filtering convention for assets without sampler overrides.
LINEAR_MIP = {"magFilter": 9729, "minFilter": 9987}


@dataclass(frozen=True)
class Sampler:
    wrap_s: int = REPEAT
    wrap_t: int = REPEAT
    mag: int | None = None
    min_filter: int | None = None

    @classmethod
    def parse(cls, source: dict) -> Sampler:
        result = cls(source.get("wrapS", REPEAT), source.get("wrapT", REPEAT),
                     source.get("magFilter"), source.get("minFilter"))
        if any(mode not in (REPEAT, MIRROR, CLAMP) for mode in (result.wrap_s, result.wrap_t)):
            raise ValueError("Invalid glTF wrap mode")
        return result

    def serialize(self) -> dict:
        result = {}
        if self.wrap_s != REPEAT:
            result["wrapS"] = self.wrap_s
        if self.wrap_t != REPEAT:
            result["wrapT"] = self.wrap_t
        if self.mag is not None:
            result["magFilter"] = self.mag
        if self.min_filter is not None:
            result["minFilter"] = self.min_filter
        return result


@dataclass(frozen=True)
class TextureBinding:
    slot: str
    texture: int
    image: int
    size: tuple[int, int]  # width, height
    channels: str
    srgb_rgb: bool
    sampler: Sampler
    texcoord: int
    transform: dict

    @property
    def uv_set(self) -> int:
        return self.transform.get("texCoord", self.texcoord)

    @property
    def texel_matrix(self) -> np.ndarray:
        return np.diag(self.size) @ linear_transform(self.transform)

    def sampled_uv(self, sets: dict[int, np.ndarray]) -> np.ndarray:
        return transform_uv(sets[self.uv_set], self.transform)


@dataclass(frozen=True)
class Material:
    index: int
    workflow: str
    bindings: dict[str, TextureBinding]
    base_factor: tuple[float, ...]
    roughness: float
    metallic: float
    normal_scale: float
    occlusion_strength: float
    emissive: tuple[float, ...]
    alpha_mode: str

    @property
    def can_shift_islands(self) -> bool:
        # An integer UV offset is sound only if every sampled coordinate
        # changes by whole periods. Allow only exact, unrotated integer scales.
        return bool(self.bindings) and all(
            b.sampler.wrap_s == b.sampler.wrap_t == REPEAT
            and b.transform.get("rotation", 0) == 0
            and all(float(x).is_integer() for x in b.transform.get("scale", (1, 1)))
            for b in self.bindings.values()
        )


def linear_transform(tf: dict) -> np.ndarray:
    angle = tf.get("rotation", 0.0)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) @ np.diag(tf.get("scale", (1., 1.)))


def transform_uv(uv: np.ndarray, tf: dict | None) -> np.ndarray:
    if not tf:
        return uv
    return (uv @ linear_transform(tf).T + tf.get("offset", (0, 0))).astype(np.float32)


def asset_library_path() -> Path:
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    name = "oegproc_asset" + suffix
    locations = (Path(__file__).with_name(name), paths.STATIC_BUNDLES_DIR / "asset" / name)
    return next((p for p in locations if p.is_file()), locations[0])


@lru_cache(maxsize=1)
def _mikk():
    library = asset_library_path()
    if not library.is_file():
        raise RuntimeError(f"Build and install {library.name} with CMake as described in README.md")
    fn = ct.CDLL(str(library)).oeg_mikk_v1
    fn.argtypes = [ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                   ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int
    return fn


def corner_tangents(pos, normals, uv, triangles) -> np.ndarray:
    xyz, n, coords = [np.ascontiguousarray(x, np.float32) for x in (pos, normals, uv)]
    faces = np.asarray(triangles)
    if (xyz.shape != (len(xyz), 3) or n.shape != xyz.shape or coords.shape != (len(xyz), 2)
            or faces.shape != (len(faces), 3) or faces.dtype.kind not in "iu"
            or (faces.size and (faces.min() < 0 or faces.max() >= len(xyz)))):
        raise ValueError("Invalid indexed triangle mesh")
    ids = np.ascontiguousarray(faces, np.uint32)
    out = np.empty((*ids.shape, 4), np.float32)
    status = _mikk()(len(xyz), xyz.ctypes.data, n.ctypes.data, coords.ctypes.data,
                     len(ids), ids.ctypes.data, out.ctypes.data, out.size)
    if status:
        raise ValueError(f"MikkTSpace failed with status {status}")
    return out


@dataclass(frozen=True)
class Primitive:
    position: np.ndarray
    normal: np.ndarray
    uv_sets: dict[int, np.ndarray]
    triangles: np.ndarray
    material: int
    primary: int
    tangent: np.ndarray | None = None
    authored: bool = False
    repaired_faces: int = 0

    @property
    def uv(self) -> np.ndarray:
        if self.uv_sets:
            return self.uv_sets[self.primary]
        return np.zeros((len(self.position), 2), np.float32)

    def with_tangents(self, coordinates: np.ndarray) -> Primitive:
        if self.tangent is not None:
            return self
        corners = corner_tangents(self.position, self.normal, coordinates, self.triangles)
        return self._index_corners(corners)

    def _index_corners(self, corners):
        tangents = np.zeros((len(self.position), 4), np.float32)
        tangents[:, (0, 3)] = 1
        tangents[self.triangles] = corners
        if np.array_equal(tangents[self.triangles], corners):
            return replace(self, tangent=tangents)
        # Only weld identical (source vertex, tangent4) tuples. A mirror seam
        # can have opposite signs at the same indexed position.
        keys = np.column_stack((self.triangles.ravel().astype(np.uint32),
                                corners.reshape(-1, 4).view(np.uint32)))
        _, first, ids = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        src = self.triangles.ravel()[first]
        return replace(self, position=self.position[src], normal=self.normal[src],
                       uv_sets={i: u[src] for i, u in self.uv_sets.items()},
                       triangles=ids.reshape(-1, 3).astype(np.int32),
                       tangent=corners.reshape(-1, 4)[first])


def make_primitive(attributes: dict, triangles: np.ndarray, material: Material | None) -> Primitive:
    xyz = attributes["POSITION"]
    n = attributes.get("NORMAL")
    tangents = attributes.get("TANGENT")
    sets = {int(k[9:]): v for k, v in attributes.items() if k.startswith("TEXCOORD_")}
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(xyz)):
        raise ValueError("Triangle outside POSITION accessor")
    for name, arr in attributes.items():
        width = 2 if name.startswith("TEXCOORD_") else 4 if name == "TANGENT" else 3
        if arr.shape != (len(xyz), width) or (name != "TANGENT" and not np.isfinite(arr).all()):
            raise ValueError(f"Invalid {name} attribute")
    primary = min(sets, default=0)
    if material and material.bindings:
        primary = next(iter(material.bindings.values())).uv_set
        for b in material.bindings.values():
            if b.uv_set not in sets:
                raise ValueError(f"Material {material.index} {b.slot} requires TEXCOORD_{b.uv_set}")
    if n is None:
        # glTF requires flat normals and ignores TANGENT when NORMAL is absent.
        a, b, c = xyz[triangles].astype(np.float64).transpose(1, 0, 2)
        face = np.cross(b-a, c-a)
        lengths = np.linalg.norm(face, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Cannot generate a flat normal for a zero-area triangle")
        n = np.repeat((face / lengths).astype(np.float32), 3, axis=0)
        src = triangles.ravel()
        xyz = xyz[src]
        sets = {k: v[src] for k, v in sets.items()}
        triangles = np.arange(len(src), dtype=np.int32).reshape(-1, 3)
        tangents = None
    else:
        lengths = np.linalg.norm(n, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Zero length NORMAL")
        n = n / lengths
    base = Primitive(xyz, n, sets, triangles, material.index if material else -1, primary)
    if tangents is None:
        return base
    valid = np.isfinite(tangents).all(1) & (np.abs(tangents[:, 3]) == 1)
    valid &= np.linalg.norm(tangents[:, :3], axis=1) > 0
    # A face needs a single handedness. Preserve all unaffected authored
    # corners, even when they share indices with a malformed triangle.
    repair = ~valid[triangles].all(1) | (np.ptp(tangents[triangles, 3], axis=1) != 0)
    if not repair.any() and valid.all():
        return replace(base, tangent=tangents, authored=True)
    normal_map = material.bindings.get("nm") if material else None
    uv = normal_map.sampled_uv(sets) if normal_map else base.uv
    corners = corner_tangents(xyz, n, uv, triangles)
    corners[~repair] = tangents[triangles[~repair]]
    rebuilt = base._index_corners(corners)
    return replace(rebuilt, authored=bool((~repair).any()), repaired_faces=int(repair.sum()))
