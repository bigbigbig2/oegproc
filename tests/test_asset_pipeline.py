"""Exercise the public loader, geometry stream, chart builder and GLB exporter."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from oegproc import paths
from oegproc.asset import CLAMP, MIRROR, REPEAT, corner_tangents
from oegproc.geometry import compile_geometry_pak, decode_geometry_pak
from oegproc.geometry.attributes import uv_shift
from oegproc.gltf_io import UniversalGltfScene, export_decoded_scene_to_glb, export_decoded_scene_to_gltf
from oegproc.legacy_ddna import specgloss_to_metalrough
from oegproc.uv import decoded_partition, partition


@pytest.fixture
def folder():
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR) as root:
        yield Path(root)


def load(folder, doc):
    path = folder / "model.gltf"
    path.write_text(json.dumps(doc), encoding="utf8")
    return UniversalGltfScene(path)


def model(folder, *, normals=True, authored=False, uv=None, mirror=False):
    binary = bytearray()
    views, accessors = [], []

    def add(values, kind, dtype="<f4"):
        data = np.asarray(values, dtype)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=data.nbytes))
        accessor = dict(bufferView=len(views)-1, count=len(data), type=kind,
                        componentType=5126 if dtype == "<f4" else 5125)
        if not accessors:
            accessor.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        accessors.append(accessor)
        binary.extend(data.tobytes())
        return len(views)-1

    pos = [[0,0,0], [1,0,0], [0,1,0], [1,1,0 if normals else 1]]
    coords = [[0,0], [1,0], [0,1], [1,1]]
    secondary = [[0,0], [1,.125], [.25,1], [0,0] if mirror else [1,1]]
    attrs = {"POSITION": add(pos, "VEC3"), "TEXCOORD_0": add(coords if uv is None else uv, "VEC2"),
             "TEXCOORD_1": add(secondary, "VEC2")}
    if normals:
        attrs["NORMAL"] = add([[0,0,1]]*4, "VEC3")
    if authored:
        attrs["TANGENT"] = add([[0,1,0,-1]]*4, "VEC4")
    primitive = dict(attributes=attrs, indices=add([0,1,2,1,3,2], "SCALAR", "<u4"), material=0)
    (folder / "mesh.bin").write_bytes(binary)
    rgb = np.arange(13*7*4, dtype=np.uint8).reshape(7,13,4)
    rgb[..., 3] = 254
    Image.fromarray(rgb).save(folder / "paint_diff.png")
    Image.fromarray(rgb[:3,:5,:3]).save(folder / "packed.png")
    Image.new("RGB", (9, 4), (128,128,255)).save(folder / "normal.jpg")
    Image.new("L", (4, 5), 253).save(folder / "ao.png")
    transform = {"texCoord": 1, "rotation": np.pi/2, "scale": [.75,.5], "offset": [.75,0.]}
    material = dict(name="panel", alphaMode="BLEND",
                    pbrMetallicRoughness=dict(baseColorTexture={"index": 0},
                                             metallicRoughnessTexture={"index": 1}),
                    normalTexture={"index": 2, "extensions": {"KHR_texture_transform": transform}},
                    occlusionTexture={"index": 3, "texCoord": 1, "strength": .25},
                    emissiveTexture={"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}},
                    emissiveFactor=[.1,.2,.3],
                    extensions={"KHR_materials_transmission": {"transmissionTexture": {"index": 3}}})
    return dict(asset={"version": "2.0"}, scenes=[{"nodes": [0]}], scene=0,
                buffers=[dict(uri="mesh.bin", byteLength=len(binary))], bufferViews=views, accessors=accessors,
                meshes=[dict(primitives=[primitive])], nodes=[dict(mesh=0, scale=[-2,3,1])],
                materials=[material], samplers=[dict(wrapS=MIRROR, wrapT=CLAMP, minFilter=9728)],
                textures=[dict(source=i, sampler=0) if i == 3 else dict(source=i) for i in range(4)],
                images=[dict(uri=name) for name in ("paint_diff.png", "packed.png", "normal.jpg", "ao.png")],
                extensionsUsed=["KHR_texture_transform", "KHR_materials_transmission"])


def chunks(data):
    offset = 12
    while offset < len(data):
        tag, size = struct.unpack_from("<4sI", data, offset)
        yield tag, data[offset+8:offset+8+size]
        offset += 8 + size
    assert offset == len(data)


def test_native_resolution_slot_bindings_and_roundtrip(folder):
    scene = load(folder, model(folder, authored=True))
    _, entries, tiling = scene.inventory_material_sets()
    stem, entry = next(iter(entries.items()))
    m = entry["material"]
    assert m.bindings["bc"].srgb_rgb and not m.bindings["mr"].srgb_rgb
    assert m.bindings["em"].uv_set == m.bindings["nm"].uv_set == 1
    assert m.bindings["oc"].sampler.wrap_s == MIRROR
    assert m.bindings["oc"].sampler.wrap_t == CLAMP
    source = scene.native_material_maps(0)
    maps = scene.load_canonical_material_maps(entry)
    assert (maps["He"], maps["We"]) == (7, 13)
    assert maps["storage_size"] == (16, 8)
    assert maps["native_sizes"]["oc"] == (4, 5)
    assert maps["orig_bytes"] == sum((folder / i["uri"]).stat().st_size for i in scene.gltf["images"])
    assert scene.load_canonical_material_maps(entry)["orig_bytes"] == maps["orig_bytes"]
    np.testing.assert_allclose(maps["alpha"], 254/255)
    np.testing.assert_allclose(maps["ao"], 253/255)
    pak, info, _ = compile_geometry_pak(scene, tiling)
    assert info["extension_texture_bytes"] == len(dict(chunks(pak))[b"TEX1"]) + 8
    assert len(pak) == info["geom_pak_bytes"] + info["extension_texture_bytes"]
    assert info["byte_ledger"]["closed"]
    assert info["stream_bytes"]["VAT1"] > 0
    decoded = decode_geometry_pak(pak, use_c=False)
    assert decoded["byte_ledger"] == info["byte_ledger"]
    mesh = decoded["meshes"][0]
    assert set(mesh["uv_sets"]) == {0,1}
    assert "tangent" not in mesh
    prim = scene.read_primitive(0)
    for j, point in enumerate(mesh["pos"]):
        i = np.argmin(np.linalg.norm(prim.position-point, axis=1))
        np.testing.assert_array_equal(mesh["uv_sets"][1][j], prim.uv_sets[1][i])
    path = folder / "out.glb"
    glb_report = export_decoded_scene_to_glb(decoded, {stem: maps}, path)
    assert glb_report["export_ledger"]["closed"]
    restored = UniversalGltfScene(path)
    copies = restored.native_material_maps(0)
    for key, binding in m.bindings.items():
        other = restored.material(0).bindings[key]
        assert (binding.sampler, binding.uv_set, binding.transform, binding.size) == (
            other.sampler, other.uv_set, other.transform, other.size)
    np.testing.assert_array_equal(copies["bc"], source["bc"])
    np.testing.assert_array_equal(copies["mr"][..., 1:3], source["mr"][..., 1:3])
    np.testing.assert_array_equal(copies["oc"][...,0], source["oc"][...,0])
    assert restored.read_primitive(0).authored
    gltf_report = export_decoded_scene_to_gltf(decoded, {stem: maps}, folder / "out_gltf")
    assert gltf_report["export_ledger"]["closed"]
    assert gltf_report["export_ledger"]["total_bytes"] == (
        gltf_report["export_ledger"]["gltf_bytes"]
        + gltf_report["export_ledger"]["bin_bytes"]
        + gltf_report["export_ledger"]["texture_file_bytes"]
    )


def test_geometry_ledger_counts_the_file_and_rejects_trailing_bytes(folder):
    scene = load(folder, model(folder))
    pak, info, _ = compile_geometry_pak(scene)
    path = folder / "geometry.oprc.pak"
    path.write_bytes(pak)
    decoded = decode_geometry_pak(path.read_bytes())
    assert decoded["byte_ledger"] == info["byte_ledger"]
    assert decoded["byte_ledger"]["total_bytes"] == path.stat().st_size
    with pytest.raises(ValueError, match="Trailing bytes"):
        decode_geometry_pak(pak + b"\x00")


def test_mikk_split_mirror_frames_and_world_scale(folder):
    scene = load(folder, model(folder, mirror=True))
    p = scene.read_primitive(0, tangents=True)
    assert len(p.position) == 6
    expected = p.uv_sets[1] @ np.array([[0,.75],[-.5,0]]) + [.75,0]
    np.testing.assert_allclose(scene.material(0).bindings["nm"].sampled_uv(p.uv_sets), expected, atol=1e-6)
    np.testing.assert_array_equal(p.tangent[p.triangles,3], [[1]*3, [-1]*3])
    assert not p.authored
    assert abs(p.tangent[0,1]) > .5
    with pytest.raises(ValueError, match="remapped"):
        scene.read_primitive_tangents(0)
    a = partition(scene, [0], (19,23), slot="bc", node_indices={0:0})
    pak, _, _ = compile_geometry_pak(scene)
    b = decoded_partition(decode_geometry_pak(pak), [0], (19,23), node_indices={0:0})
    for surface in (a,b):
        assert len(surface.mirror_pairs) >= 19
        mat = surface.mirror_pairs[:,4:].reshape(-1,2,2)
        np.testing.assert_allclose(np.linalg.det(mat), -1, atol=1e-6)
        np.testing.assert_allclose(mat @ mat, np.broadcast_to(np.eye(2), mat.shape), atol=1e-6)
    np.testing.assert_allclose(a.mirror_pairs, b.mirror_pairs, atol=1e-5)
    assert partition(scene, [0], (19,23), slot="nm").active.sum() < a.active.sum()


def test_flat_normal_generation_and_missing_coordinates(folder):
    doc = model(folder, normals=False, authored=True)
    scene = load(folder, doc)
    prim = scene.read_primitive(0)
    assert prim.tangent is None and len(prim.position) == 6
    np.testing.assert_allclose(prim.normal[:3], [[0,0,1]]*3)
    np.testing.assert_allclose(prim.normal[3:], np.tile([-1,-1,1], (3,1))/np.sqrt(3))
    assert not scene.read_primitive(0, tangents=True).authored
    del doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"]
    with pytest.raises(ValueError, match="TEXCOORD_1"):
        load(folder, doc).read_primitive(0)


@pytest.mark.parametrize("mode,columns", [(REPEAT,[0,1,2,3]),(CLAMP,[3]),(MIRROR,[0,1,2,3])])
def test_sampler_wrap_and_rename(folder, mode, columns):
    doc = model(folder, uv=[[3,0],[4,0],[3,1],[4,1]])
    doc["materials"][0] = dict(name="leaf tree", pbrMetallicRoughness={"baseColorTexture":{"index":0}})
    doc["textures"][0]["sampler"] = 0
    doc["samplers"][0].update(wrapS=mode, wrapT=mode)
    scene = load(folder, doc)
    part = partition(scene, [0], (4,4))
    assert list(np.flatnonzero(part.active.any(0))) == columns
    pak, info, _ = compile_geometry_pak(scene, scene.inventory_material_sets()[2])
    assert decode_geometry_pak(pak)["meshes"][0]["uv"][:,0].min() == 3
    doc["materials"][0]["name"] = "panel"
    renamed = load(folder, doc)
    other, meta, _ = compile_geometry_pak(renamed, renamed.inventory_material_sets()[2])
    assert info["op_stats"] == meta["op_stats"]
    assert {k:v for k,v in chunks(pak) if k != b"OP5N"} == {k:v for k,v in chunks(other) if k != b"OP5N"}


def test_ddna_is_per_binding_and_shared_images_are_billed_once(folder):
    doc = model(folder)
    Image.new("RGBA", (11,5), (128,128,255,192)).save(folder / "metal_ddna.dds")
    doc["images"].append(dict(uri="metal_ddna.dds"))
    doc["textures"].append({"extensions": {"MSFT_texture_dds": {"source":4}}})
    doc["materials"].append({"extensions":{"KHR_materials_pbrSpecularGlossiness":{"diffuseTexture":{"index":0}}},
                             "normalTexture":{"index":4}})
    doc["materials"].append({"normalTexture":{"index":4}})
    scene = load(folder, doc)
    entries = list(scene.inventory_material_sets()[1].values())
    assert [e["mode"] for e in entries] == ["gltf_pbr","bistro_dds","gltf_pbr"]
    results = [scene.load_canonical_material_maps(e) for e in reversed(entries)]
    assert sum(r["orig_bytes"] for r in results) == sum((folder / i["uri"]).stat().st_size for i in doc["images"])
    np.testing.assert_allclose(results[1]["gloss"], 192/255)
    np.testing.assert_allclose(results[0]["metal"], 1)


def test_specgloss_conversion_matches_formula_regression():
    diffuse = np.array([[[0.62, 0.31, 0.12], [0.18, 0.27, 0.46]]], dtype=np.float32)
    specular = np.array([[[0.04, 0.04, 0.04], [0.71, 0.43, 0.22]]], dtype=np.float32)
    gloss = np.array([[0.25, 0.9]], dtype=np.float32)
    base, rough, metal = specgloss_to_metalrough(diffuse, specular, gloss)

    dielectric = np.float32(0.04)
    lum = np.array([0.3, 0.59, 0.11], dtype=np.float32)
    strength = np.max(specular, axis=-1)
    one_minus = 1.0 - strength
    db = np.sum(diffuse * lum, axis=-1)
    sb = np.sum(specular * lum, axis=-1)
    b = db * one_minus / (1.0 - dielectric) + sb - 2.0 * dielectric
    c = dielectric - sb
    m = np.clip((-b + np.sqrt(np.maximum(b * b - 4.0 * dielectric * c, 0.0))) / (2.0 * dielectric), 0.0, 1.0)
    base_d = diffuse * (one_minus / (1.0 - dielectric))[..., None] / np.maximum(1.0 - m, 1e-6)[..., None]
    base_s = (specular - dielectric * (1.0 - m)[..., None]) / np.maximum(m, 1e-6)[..., None]
    expected_base = np.clip(base_s * (m * m)[..., None] + base_d * (1.0 - m * m)[..., None], 0.0, 1.0)
    np.testing.assert_allclose(base, expected_base, rtol=0, atol=1e-6)
    np.testing.assert_allclose(rough, np.clip(1.0 - gloss, 0.04, 1.0), rtol=0, atol=1e-6)
    np.testing.assert_allclose(metal, m, rtol=0, atol=1e-6)
    assert float(metal[0, 0]) == 0.0
    assert float(metal[0, 1]) > 0.0


@pytest.mark.parametrize("ddna", [False, True], ids=["standard", "ddna"])
def test_specgloss_texture_uses_linear_factors_and_exports_srgb(folder, ddna):
    # Khronos SpecGloss BRDF inputs: a gray F0 of 0.04 is a dielectric.
    # For that case MR preserves the effective diffuse and has metallic=0.
    def srgb8_to_linear(code):
        return ((code / 255.0 + 0.055) / 1.055) ** 2.4

    doc = model(folder)
    Image.new("RGBA", (13, 7), (128, 96, 160, 140)).save(folder / "paint_diff.png")
    Image.new("RGBA", (13, 7), (64, 64, 64, 255 if ddna else 102)).save(folder / "packed.png")
    doc["materials"][0] = {
        "alphaMode": "BLEND",
        "extensions": {"KHR_materials_pbrSpecularGlossiness": {
            "diffuseTexture": {"index": 0}, "diffuseFactor": [0.5, 0.5, 0.5, 0.5],
            "specularGlossinessTexture": {"index": 1},
            "specularFactor": [0.04 / srgb8_to_linear(64)] * 3, "glossinessFactor": 0.5,
        }},
    }
    if ddna:
        Image.new("RGBA", (13, 7), (128, 128, 255, 102)).save(folder / "surface_ddna.dds")
        doc["images"].append({"uri": "surface_ddna.dds"})
        doc["textures"].append({"extensions": {"MSFT_texture_dds": {"source": 4}}})
        doc["materials"][0]["normalTexture"] = {"index": 4}
    scene = load(folder, doc)
    stem, entry = next(iter(scene.inventory_material_sets()[1].items()))
    maps = scene.load_canonical_material_maps(entry)
    np.testing.assert_allclose(maps["metal"], 0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(maps["rough"], 0.8, rtol=0, atol=1e-6)
    np.testing.assert_allclose(maps["alpha"], 70 / 255, rtol=0, atol=1e-6)
    expected_linear = np.array([srgb8_to_linear(c) * 0.5 for c in (128, 96, 160)])
    expected_srgb = 1.055 * expected_linear ** (1 / 2.4) - 0.055
    np.testing.assert_allclose(maps["diff"][0, 0], expected_srgb, rtol=0, atol=1e-6)
    assert maps["canonical_workflow"] == "specgloss_to_metalrough"
    if ddna:
        np.testing.assert_allclose(maps["nx"], 2 * (128 / 255) - 1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(maps["ny"], maps["nx"], rtol=0, atol=1e-6)
        assert maps["orig_bytes"] == sum((folder / n).stat().st_size for n in
                                         ("paint_diff.png", "packed.png", "surface_ddna.dds"))

    pak, _, _ = compile_geometry_pak(scene)
    output = folder / "specular.glb"
    export_decoded_scene_to_glb(decode_geometry_pak(pak), {stem: maps}, output)
    restored = UniversalGltfScene(output)
    assert restored.material(0).base_factor == (1.0, 1.0, 1.0, 1.0)
    native = restored.native_material_maps(0)
    np.testing.assert_array_equal(native["bc"][0, 0, :3], np.rint(expected_srgb * 255))
    assert native["bc"][0, 0, 3] == 70
    assert tuple(native["mr"][0, 0, 1:3]) == (204, 0)


def test_precision_escape_and_invalid_indices(folder):
    doc = model(folder, uv=[[0,0],[.1234567,0],[0,1],[1,1]])
    bc = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
    bc["extensions"] = {"KHR_texture_transform":{"scale":[100000, 1]}}
    scene = load(folder, doc)
    assert uv_shift(scene.material(0).bindings.values(), 0, 10) == 14
    pak, info, _ = compile_geometry_pak(scene)
    metrics = info["uv_precision"][0]
    assert metrics["primary_before_escape"]["bc"] > .5
    assert metrics["exact_primary"] and max(metrics["max_texel_error_by_slot"].values()) == 0.
    mesh = decode_geometry_pak(pak)["meshes"][0]
    np.testing.assert_array_equal(np.sort(mesh["uv"][:,0]), np.sort(scene.read_primitive(0).uv[:,0]))
    with pytest.raises(ValueError):
        corner_tangents(mesh["pos"], mesh["nrm"], mesh["uv"], [[0, 1, 2**32]])


def test_corrupt_tangent_repair_is_local(folder):
    doc = model(folder, authored=True)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    view = doc["accessors"][attrs["TANGENT"]]["bufferView"]
    with (folder / "mesh.bin").open("r+b") as binary:
        binary.seek(doc["bufferViews"][view]["byteOffset"] + 3 * 16)
        binary.write(struct.pack("<4f", np.nan, 0, 0, 0))
    scene = load(folder, doc)
    p = scene.read_primitive(0, tangents=True)
    assert p.repaired_faces == 1
    assert np.isfinite(p.tangent).all()
    np.testing.assert_array_equal(p.tangent[p.triangles[0]], [[0,1,0,-1]]*3)
    np.testing.assert_array_equal(p.tangent[p.triangles[1], 3], [1]*3)
    pak, info, _ = compile_geometry_pak(scene)
    assert info["repaired_tangent_faces"] == 1
    mesh = decode_geometry_pak(pak)["meshes"][0]
    assert "tangent" not in mesh


def test_native_corner_bounds_and_rss():
    # The subprocess exercises the native entry point directly, bypassing
    # NumPy shape checks. Buffers remain allocated for the full call.
    code = """
import numpy as np
import sys
sys.path[:0] = ["src", "tests"]
from oegproc.asset import _mikk
from test_step2_c99_safety_and_fuzz import _get_process_rss_bytes
fn = _mikk()
p = np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
uv = np.array([[0,0],[1,0],[0,1]],np.float32)
n = np.tile(np.array([0,0,1],np.float32),(3,1))
indices = np.array([0,1,2],np.uint32)
out = np.full(12,42.,np.float32)
def call(capacity):
    return fn(3,p.ctypes.data,n.ctypes.data,uv.ctypes.data,1,indices.ctypes.data,out.ctypes.data,capacity)
rng = np.random.default_rng(871)
for i in range(500):
    indices[2] = rng.integers(3,2**32) if i % 2 else 2
    assert call(12 if i % 2 else int(rng.integers(0,12))) == 1
assert (out == 42).all()
indices[2] = 2
for i in range(50):
    assert call(12) == 0
before = _get_process_rss_bytes()
for i in range(1000):
    assert call(12) == 0
assert _get_process_rss_bytes() - before < 2 * 1024**2
np.testing.assert_array_equal(out.reshape(3,4), np.tile([1,0,0,1],(3,1)).astype(np.float32))
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=paths.REPO_ROOT, check=True, timeout=30)


def test_split_primitive_owner_and_negative_sampler_addressing(folder):
    doc = model(folder, uv=[[-.5,0],[0,0],[-.5,1],[0,1]])
    doc["materials"][0] = dict(pbrMetallicRoughness={"baseColorTexture":{"index":0}})
    doc["textures"][0]["sampler"] = 0
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    del attrs["TEXCOORD_1"]
    for mode, active in [(REPEAT,[2,3]), (CLAMP,[0]), (MIRROR,[0,1])]:
        doc["samplers"][0]["wrapS"] = mode
        scene = load(folder, doc)
        raster = partition(scene, [0], (4,4), slot="bc")
        assert np.flatnonzero(raster.active.any(0)).tolist() == active
    primitive = doc["meshes"][0]["primitives"][0]
    second = dict(primitive, indices=len(doc["accessors"]))
    accessor = doc["accessors"][primitive["indices"]]
    accessor["count"] = 3
    doc["accessors"].append(dict(accessor, byteOffset=12))
    doc["meshes"][0]["primitives"].append(second)
    scene = load(folder, doc)
    packet, _, _ = compile_geometry_pak(scene)
    decoded = decode_geometry_pak(packet)
    assert [m["source_mesh"] for m in decoded["meshes"]] == [0,0]
    assert decoded_partition(decoded, [0,1], (4,4)).stats["charts"] == 1


def test_matrix_node_shear_survives_geometry_roundtrip(folder):
    doc = model(folder)
    matrix = np.array(
        [[1.0, 0.35, 0.0, 0.2], [0.0, 2.0, 0.15, -0.1], [0.0, 0.0, 1.5, 0.3], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    doc["nodes"][0] = {"mesh": 0, "matrix": matrix.T.reshape(-1).tolist()}
    scene = load(folder, doc)
    np.testing.assert_allclose(scene.world_mat(0), matrix, rtol=0, atol=1e-12)
    pak, _, _ = compile_geometry_pak(scene)
    decoded = decode_geometry_pak(pak)
    np.testing.assert_allclose(decoded["world_mats"][0], matrix, rtol=0, atol=1e-7)
    out = folder / "shear.glb"
    stem, entry = next(iter(scene.inventory_material_sets()[1].items()))
    export_decoded_scene_to_glb(decoded, {stem: scene.load_canonical_material_maps(entry)}, out)
    restored = UniversalGltfScene(out)
    np.testing.assert_allclose(restored.world_mat(0), matrix, rtol=0, atol=1e-7)
