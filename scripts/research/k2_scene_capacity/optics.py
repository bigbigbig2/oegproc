"""Blender-only independent optical consumer for frozen native-M0 packets.

Material/TBN/OSL wiring faithfully reuses canonical research optics v2. OIIO
derives all filtered levels from the exact source or independently decoded M0.
Every frame is recorded after actual completion. No visual verdict is inferred.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import bpy
from mathutils import Vector
import numpy as np
import OpenImageIO as oiio

oiio.attribute("threads", 2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import checked, output_path, read, ref, sha, write


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total", "available", "page", "page_available", "virtual", "virtual_available", "extended")]


def process_memory():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak_rss", "rss", "peak_pool_paged", "pool_paged", "peak_pool_nonpaged",
             "pool_nonpaged", "pagefile", "peak_pagefile")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    query.restype = ctypes.c_int
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"rss_bytes": counters.rss, "peak_rss_bytes": counters.peak_rss}


def memory_guard(height, width):
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot query physical memory")
    base = height * width * 10 * 4
    # Conservative simultaneous OIIO input/work buffers plus complete stored
    # pyramid. Native memmap residency and conversion temporaries are explicit.
    budget = {"two_imagebuf_bytes": 2 * base,
              "complete_mip_bytes": sum(h * w * 10 * 4 for h, w in mip_extents(height, width)),
              "native_memmap_residency_bytes": height * width * 9 * 4,
              "strip_scratch_bytes": min(64, height) * width * (9 + 10 + 32) * 4,
              "reserve_bytes": 2**30}
    required = sum(budget.values())
    if status.available < required:
        raise RuntimeError(f"Insufficient physical memory {status.available} < {required}")
    return {**budget, "required_bytes": required, "available_bytes": status.available,
            "process_before": process_memory()}


def mip_extents(height, width):
    while True:
        yield height, width
        if height == width == 1:
            return
        height, width = max(1, height // 2), max(1, width // 2)


def validate_texture(path, shape):
    image = oiio.ImageInput.open(str(path))
    if not image:
        raise ValueError(f"OIIO cannot open {path}")
    levels = list(mip_extents(*shape[:2]))
    try:
        for level, (height, width) in enumerate(levels):
            if not image.seek_subimage(0, level):
                raise ValueError(f"Missing actual 2D mip {level} in {path}")
            spec = image.spec()
            if (spec.height, spec.width, spec.nchannels) != (height, width, 10):
                raise ValueError(f"Invalid physical texture level {level} in {path}")
            if spec.format != oiio.FLOAT or spec.alpha_channel != -1:
                raise ValueError(f"Invalid scalar storage {path}")
        if image.seek_subimage(0, len(levels)):
            raise ValueError(f"Unexpected trailing Mip in {path}")
    finally:
        image.close()
    return len(levels)


def physical_strip(value):
    """Exact original canonical linear RGB / normalized positive-Z normal map."""
    result = np.empty((*value.shape[:2], 10), dtype=np.float32)
    rgb = value[:, :, :3]
    result[:, :, :3] = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    nx, ny = value[:, :, 3], value[:, :, 4]
    nz = np.sqrt(np.maximum(1.e-8, 1. - nx * nx - ny * ny))
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    result[:, :, 3] = .5 * (nx / length) + .5
    result[:, :, 4] = .5 * (ny / length) + .5
    result[:, :, 5] = .5 * (nz / length) + .5
    result[:, :, 6:] = value[:, :, 5:]
    return result


def make_texture(native, directory, old=None):
    """Reuse a frozen exact source TX or derive candidate Mips from its M0."""
    shape = native["native_shape"]
    if old is not None and old["actual_native_input_file_SHA"] == native["sha256"]:
        item = old["actual_texture"]
        path = Path(item["path"])
        if path.is_file() and path.stat().st_size == item["actual_B"]:
            try:
                levels = validate_texture(path, shape)
            except ValueError:
                pass
            else:
                return {"path": str(path), "sha256": item["actual_SHA"],
                        "native_sha256": native["sha256"], "levels": levels,
                        "reused_frozen_source_receipt": True,
                        "verification": "Frozen source-native identity and size plus all actual stored 2D Mip extents"}
    directory = output_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / f"{native['sha256']}.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        path = checked(receipt)
        validate_texture(path, shape)
        if receipt["native_sha256"] != native["sha256"]:
            raise ValueError("Texture cache native identity mismatch")
        return receipt
    path = checked(native)
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if value.dtype != np.float32 or list(value.shape) != shape or shape[-1] != 9:
        raise ValueError(f"Expected native float32 HWC9 {path}")
    height, width, _ = shape
    memory = memory_guard(height, width)
    conversion_start = time.monotonic()
    if shutil.disk_usage(directory).free < 8 * 2**30 + height * width * 10 * 8:
        raise RuntimeError("Insufficient disk reserve for native texture and Mips")
    spec = oiio.ImageSpec(width, height, 10, oiio.FLOAT)
    spec.channelnames = ("R", "G", "B", "Nx", "Ny", "Nz", "AO", "Rough", "Metal", "Aux")
    spec.alpha_channel = -1
    image = oiio.ImageBuf(spec)
    for start in range(0, height, 64):
        end = min(height, start + 64)
        strip = value[start:end]
        if not np.isfinite(strip).all():
            raise ValueError("Nonfinite native physical field")
        region = oiio.ROI(0, width, start, end, 0, 1, 0, 10)
        if not image.set_pixels(region, physical_strip(strip)):
            raise RuntimeError(image.geterror())
    config = oiio.ImageSpec()
    config.tile_width = config.tile_height = 64
    config.attribute("compression", "lzw")
    config.attribute("wrapmodes", "periodic,periodic")
    config.attribute("maketx:filtername", "box")
    target = directory / f"{native['sha256']}.tx"
    partial = target.with_suffix(".partial.tx")
    if target.exists() or partial.exists():
        raise FileExistsError("Unreceipted texture already exists, preserve for inspection")
    if not oiio.ImageBufAlgo.make_texture(oiio.MakeTextureMode.MakeTxTexture, image, str(partial), config):
        raise RuntimeError(oiio.geterror())
    memory["after_make_texture"] = process_memory()
    del image
    gc.collect()
    levels = validate_texture(partial, shape)
    stored = oiio.ImageBuf(str(partial))
    if not stored.read(0, 0, True, oiio.FLOAT):
        raise RuntimeError(stored.geterror())
    for start in range(0, height, 64):
        end = min(height, start + 64)
        region = oiio.ROI(0, width, start, end, 0, 1, 0, 10)
        if not np.array_equal(stored.get_pixels(oiio.FLOAT, region), physical_strip(value[start:end])):
            raise ValueError("Actual texture native level0 differs from decoded M0 conversion")
    partial.replace(target)
    receipt = {**ref(target), "native_sha256": native["sha256"], "levels": levels,
               "native_shape": shape, "exact_physical_native_level0": True,
               "filter": "Original OIIO box, normalize mean normal in shader",
               "construction": "Exact physical_strip into ImageBuf by 64-row ROI, no full NumPy physical copy",
               "memory": {**memory, "after_level0_validation": process_memory()},
               "conversion_seconds": time.monotonic() - conversion_start,
               "scope": "Independent evaluator scratch Mips, no production Mip acceptance"}
    write(receipt_path, receipt)
    del stored, value
    gc.collect()
    return receipt


def material(semantics, texture, shader, emit):
    """Faithful canonical v2 OSL field addressing and authored glTF TBN."""
    item = bpy.data.materials.new("canonical_native_M0")
    item.use_nodes = True
    nodes, links = item.node_tree.nodes, item.node_tree.links
    principled = nodes.get("Principled BSDF")
    principled.inputs["IOR"].default_value = 1.5
    principled.inputs["Transmission Weight"].default_value = float(semantics["transmission"])
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "actual_source_UV"

    def tex(path, channel, coord):
        node = nodes.new("ShaderNodeScript")
        node.mode = "EXTERNAL"
        node.filepath = str(shader)
        node.update()
        node.inputs["filename"].default_value = str(path)
        node.inputs["FirstChannel"].default_value = channel
        links.new(coord.outputs["UV"], node.inputs["UV"])
        return node.outputs["Value"]

    def separate(socket):
        node = nodes.new("ShaderNodeSeparateColor")
        node.mode = "RGB"
        links.new(socket, node.inputs["Color"])
        return list(node.outputs)[:3]

    def attribute(name, kind):
        node = nodes.new("ShaderNodeAttribute")
        node.attribute_name = name
        return node.outputs[kind]

    def mathop(operation, first, second=None):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        for index, value in enumerate((first, second)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                node.inputs[index].default_value = value
            else:
                links.new(value, node.inputs[index])
        return node.outputs[0]

    def vector(operation, first, second=None):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = operation
        links.new(first, node.inputs[0])
        if second is not None:
            links.new(second, node.inputs["Scale"] if operation == "SCALE" else node.inputs[1])
        return node.outputs["Value"] if operation == "DOT_PRODUCT" else node.outputs["Vector"]

    rgb = tex(texture, 0, uv)
    normal_channels = separate(tex(texture, 3, uv))
    physical = separate(tex(texture, 6, uv))
    nx, ny, nz = [mathop("SUBTRACT", mathop("MULTIPLY", channel, 2.), 1.) for channel in normal_channels]
    nn = vector("NORMALIZE", attribute("source_normal", "Vector"))
    tangent = attribute("source_tangent", "Vector")
    tt = vector("NORMALIZE", vector("SUBTRACT", tangent, vector("SCALE", nn, vector("DOT_PRODUCT", tangent, nn))))
    sign = mathop("SUBTRACT", mathop("MULTIPLY", mathop("GREATER_THAN", attribute("source_handedness", "Fac"), 0.), 2.), 1.)
    bb = vector("SCALE", vector("CROSS_PRODUCT", nn, tt), sign)
    normal = vector("NORMALIZE", vector("ADD", vector("ADD", vector("SCALE", tt, nx), vector("SCALE", bb, ny)), vector("SCALE", nn, nz)))
    multiply = nodes.new("ShaderNodeMixRGB")
    multiply.blend_type = "MULTIPLY"
    multiply.inputs[0].default_value = 1.
    links.new(rgb, multiply.inputs[1])
    links.new(physical[0], multiply.inputs[2])
    links.new(multiply.outputs[0], principled.inputs["Base Color"])
    links.new(physical[1], principled.inputs["Roughness"])
    links.new(physical[2], principled.inputs["Metallic"])
    links.new(normal, principled.inputs["Normal"])
    if semantics["alpha_mode"] in ("MASK", "BLEND"):
        alpha = separate(tex(texture, 9, uv))[0]
        if semantics["alpha_mode"] == "MASK":
            alpha = mathop("SUBTRACT", 1., mathop("LESS_THAN", alpha, float(semantics["alpha_cutoff"])))
        links.new(alpha, principled.inputs["Alpha"])
    factor = semantics["emissive_factor"]
    if any(factor):
        principled.inputs["Emission Strength"].default_value = 1.
        image = semantics["emissive_source_image"]
        if image is None:
            principled.inputs["Emission Color"].default_value = (*factor, 1.)
        else:
            emuv = nodes.new("ShaderNodeUVMap")
            emuv.uv_map = "actual_source_EM_UV"
            multiply = nodes.new("ShaderNodeMixRGB")
            multiply.blend_type = "MULTIPLY"
            multiply.inputs[0].default_value = 1.
            multiply.inputs[2].default_value = (*factor, 1.)
            links.new(tex(emit[image]["actual_texture"]["path"], 0, emuv), multiply.inputs[1])
            links.new(multiply.outputs[0], principled.inputs["Emission Color"])
    if not semantics["double_sided"]:
        geometry = nodes.new("ShaderNodeNewGeometry")
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(geometry.outputs["Backfacing"], mix.inputs[0])
        links.new(principled.outputs[0], mix.inputs[1])
        links.new(transparent.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return item


def look(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area(scene, name, location, energy):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.size, data.size_y, data.energy = 1.3, 1.2, energy
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = location
    look(obj, (0, 0, 0))
    return obj


def actual_native_footprint(patch, camera, ortho_scale, resolution):
    """Measure the real Blender camera projection of the frozen authored patch."""
    rotation = camera.rotation_euler.to_matrix()
    projection = np.array([list(rotation.col[0]), list(rotation.col[1])], np.float64)
    points = np.array(patch["normalized_vertices"], np.float64)
    edge = np.stack((points[1] - points[0], points[2] - points[0]), axis=1)
    uv = np.array(patch["source_uv"], np.float64)
    height, width, _ = patch["source_native_shape"]
    uv = uv * [width, height]
    native_edge = np.stack((uv[1] - uv[0], uv[2] - uv[0]), axis=1)
    jacobian = native_edge @ np.linalg.inv(projection @ edge) * ortho_scale / resolution[1]
    return {"selected_triangle": patch["triangle"],
            "native_texel_jacobian_per_screen_pixel": jacobian.tolist(),
            "native_texels_per_screen_pixel_singular_values": np.linalg.svd(jacobian, compute_uv=False).tolist(),
            "scope": "Local authored triangle differential, not visibility or a quality threshold"}


def run(jobpath):
    job = read(jobpath)
    if job["schema"] not in {"OEG_CAPACITY_OPTICS_JOB_V1", "OEG_CAPACITY_SOURCE_ONLY_JOB_V1"}:
        raise ValueError("Unsupported independent optical job")
    source_only = job["schema"] == "OEG_CAPACITY_SOURCE_ONLY_JOB_V1"
    checked(job["evaluation_inputs"])
    checked(job["source_manifest"])
    if not source_only:
        checked(job["candidate_receipt"])
        checked(job["packet"])
        checked(job["paid_semantics_comparison"])
    checked(job["evaluator"])
    checked(job["optics"])
    observation, settings = job["observation"], job["render"]
    out = output_path(job["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "optics_receipt.json"
    if receipt_path.exists():
        previous = read(receipt_path)
        if previous["job_sha256"] != sha(jobpath):
            raise ValueError("Existing output belongs to a different frozen job")
        for frame in previous["frames"]:
            checked(frame)
        if previous["status"] == "COMPLETE":
            print("ALREADY_COMPLETE", out, flush=True)
            return
    source = make_texture(observation["source_native"], job["source_cache_directory"], observation["source_texture"])
    textures = {"source": source}
    if not source_only:
        textures["candidate"] = make_texture(job["candidate_native"], out / "textures")
    shader = out / "canonical_native_texture.osl"
    original = checked(job["shader"])
    if shader.exists() and shader.read_bytes() != original.read_bytes():
        raise ValueError("Changed evaluator shader")
    shader.write_bytes(original.read_bytes())
    emit = {r["image"]: r for r in read(checked(job["common_emissive"]))["rows"]}
    oiio.attribute("threads", 2)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.shading_system = True
    scene.cycles.samples = settings["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.seed = settings["seed"]
    scene.render.threads_mode = "FIXED"
    scene.render.threads = settings["threads"]
    scene.render.resolution_x, scene.render.resolution_y = settings["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = settings["view_transform"]
    scene.view_settings.exposure, scene.view_settings.gamma = 0., 1.
    scene.world = bpy.data.worlds.new("common neutral research world")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (.15, .15, .15, 1.)
    background.inputs[1].default_value = .35
    mesh_path = checked({"path": observation["mesh"]["path"], "sha256": observation["mesh"]["sha256"]})
    with np.load(mesh_path) as native:
        positions = native["position"].astype(np.float64)
        center = .5 * (positions.min(0) + positions.max(0))
        scale = float(np.max(positions.max(0) - positions.min(0)))
        if scale <= 0:
            raise ValueError("Degenerate authored geometry")
        mesh = bpy.data.meshes.new("actual_authored_mesh")
        mesh.from_pydata(((positions - center) / scale).tolist(), [], native["triangles"].tolist())
        mesh.update()
        mesh.normals_split_custom_set_from_vertices(native["normal"].tolist())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        indices = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", indices)
        for name, field in (("actual_source_UV", "uv"), ("actual_source_EM_UV", "emuv")):
            layer = mesh.uv_layers.new(name=name)
            coords = native[field][indices].copy()
            coords[:, 1] = 1. - coords[:, 1]
            layer.data.foreach_set("uv", coords.ravel())
        for name, values in (("source_normal", native["normal"]), ("source_tangent", native["tangent"][:, :3])):
            attr = mesh.attributes.new(name, type="FLOAT_VECTOR", domain="POINT")
            attr.data.foreach_set("vector", np.ascontiguousarray(values, dtype=np.float32).ravel())
        handedness = mesh.attributes.new("source_handedness", type="FLOAT", domain="POINT")
        handedness.data.foreach_set("value", np.ascontiguousarray(native["tangent"][:, 3], dtype=np.float32))
    obj = bpy.data.objects.new("actual_source_mesh_uniformly_normalized", mesh)
    scene.collection.objects.link(obj)
    # Candidate optical metadata comes from the paid packet header, never from
    # the source-side evaluation manifest or an external default.
    materials = {arm: material(job[f"{arm}_semantics"], texture["path"], shader, emit)
                 for arm, texture in textures.items()}
    mesh.materials.append(materials["source"])
    camera_data = bpy.data.cameras.new("independent continuous camera")
    camera_data.type = "ORTHO"
    camera = bpy.data.objects.new("independent continuous camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    key = area(scene, "key", (0, -2, 2), 150)
    fill = area(scene, "fill", (1.9, -.7, .5), 15)
    rim = area(scene, "rim", (.1, 1.1, 2.1), 25)
    receipt = {"schema": "OEG_CAPACITY_OPTICS_RECEIPT_V1", "status": "IN_PROGRESS", "job_sha256": sha(jobpath),
               "source_only": source_only, "packet": job.get("packet"), "candidate_receipt": job.get("candidate_receipt"),
               "evaluation_inputs": job["evaluation_inputs"], "textures": textures,
               "mesh": observation["mesh"], "normalization": {"center": center.tolist(), "scale": scale},
               "render": settings, "blender": bpy.app.version_string, "oiio": oiio.VERSION_STRING,
               "optics": job["optics"], "evaluator": job["evaluator"],
               "paid_semantics_comparison": job.get("paid_semantics_comparison"),
               "source_semantics": job["source_semantics"], "candidate_semantics": job.get("candidate_semantics"),
               "frames": [], "visual_review": "NOT_REVIEWED", "scope": read(job["evaluation_inputs"]["path"])["scope"]}
    source_directory = output_path(job["source_frame_directory"])
    source_directory.mkdir(parents=True, exist_ok=True)
    completed = {}
    if receipt_path.exists():
        previous = read(receipt_path)
        completed = {(r["frame"], r["arm"]): r for r in previous["frames"]}
        receipt["frames"] = previous["frames"]
    for frame in observation["frames"]:
        camera.location = frame["camera"]
        camera_data.ortho_scale = frame["ortho_scale"]
        look(camera, frame["target"])
        footprint = None
        if observation.get("native_patch") is not None:
            footprint = actual_native_footprint(observation["native_patch"], camera,
                                                frame["ortho_scale"], settings["resolution"])
        key.location = frame["key"]
        look(key, frame["target"])
        key.data.energy, key.data.size, key.data.size_y = frame["key_power"], frame["key_size"], frame["key_size_y"]
        fill.data.energy, rim.data.energy = frame["fill_power"], frame["rim_power"]
        for arm in materials:
            identity = (frame["frame"], arm)
            if identity in completed:
                checked(completed[identity])
                continue
            directory = source_directory if arm == "source" else out
            target = directory / f"frame_{frame['frame']:03d}_{arm}.png"
            source_record = target.with_suffix(".json")
            if arm == "source" and source_record.exists():
                record = read(source_record)
                checked(record)
                if record["evaluation_inputs"] != job["evaluation_inputs"] or record["optics"] != job["optics"]:
                    raise ValueError("Independent source frame cache identity mismatch")
                receipt["frames"].append(record)
                write(receipt_path, receipt)
                continue
            if target.exists():
                raise FileExistsError("Unreceipted frame preserved for inspection")
            mesh.materials[0] = materials[arm]
            scene.render.filepath = str(target)
            start = time.monotonic()
            bpy.ops.render.render(write_still=True)
            record = {**ref(target), "frame": frame["frame"], "arm": arm, "seconds": time.monotonic() - start}
            if footprint is not None:
                record["native_footprint"] = footprint
            if arm == "source":
                record.update(evaluation_inputs=job["evaluation_inputs"], optics=job["optics"],
                              source_native_sha256=observation["source_native"]["sha256"])
                write(source_record, record)
            receipt["frames"].append(record)
            write(receipt_path, receipt)
            print("FRAME_COMPLETE", json.dumps(record), flush=True)
    receipt["status"] = "COMPLETE"
    write(receipt_path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    run(args.job)
