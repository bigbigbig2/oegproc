"""Independent, evaluator-private native-M0 optical queue.

Preparing a queue never starts Blender. Rendering is an explicit command after
the paid packet and independent native decode receipt have been frozen.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR

WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
OLD = TMP_GPU_PROBES_DIR / "k2_scene_full_independent_optics_20261230"
BLENDER = (TMP_GPU_PROBES_DIR / "k2_upv_graph_20261228/blender_portable"
           / "blender-4.5.3-windows-x64/blender.exe")
CPU_LOCK = (TMP_GPU_PROBES_DIR / "k2_multifield_proposals_20261229"
            / "local_bpy_runtime/authorized_research_cpu_bake.lock")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def checked(item):
    path = Path(item["path"])
    if not path.is_file() or sha(path) != item["sha256"]:
        raise ValueError(f"Missing or changed frozen input {path}")
    return path


def output_path(path):
    path = Path(path).resolve()
    allowed = ROOT / "artifacts"
    if not path.is_relative_to(allowed) or len(path.parts) <= len(allowed.parts) or path.parts[len(allowed.parts)] not in {
        "tmp_probes", "gate_reports", "scene_paks", "static_bundles", "prior_checkpoints"
    }:
        raise ValueError("Evaluation output must stay in an allowed artifacts directory")
    return path


def write(path, data):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8"))
    temporary.replace(path)


def native_patch(points, triangles, uv, normals, tangents, facing, source):
    """Source-only nondegenerate authored triangle and native UV footprint.

    The close camera is normal to this triangle, so screen-plane singular
    values equal those of the intrinsic surface Jacobian regardless of roll.
    """
    extent = float(np.max(points.max(0) - points.min(0)))
    center = .5 * (points.max(0) + points.min(0))
    normalized = (points - center) / extent
    vertices = normalized[triangles]
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    face_normals = cross / np.maximum(areas[:, None], 1e-30)
    front = face_normals @ facing
    texel_uv = uv * np.array([source["native_shape"][1], source["native_shape"][0]])
    uv_edges = np.stack((texel_uv[triangles[:, 1]] - texel_uv[triangles[:, 0]],
                         texel_uv[triangles[:, 2]] - texel_uv[triangles[:, 0]]), axis=2)
    valid = (areas > 1e-16) & (np.abs(np.linalg.det(uv_edges)) > 1e-12) & (front > 0)
    normal_length = np.linalg.norm(normals[triangles], axis=2)
    tangent_length = np.linalg.norm(tangents[triangles, :3], axis=2)
    valid &= (normal_length > 1e-12).all(1) & (tangent_length > 1e-12).all(1)
    valid &= np.isfinite(normals[triangles]).all((1, 2)) & np.isfinite(tangents[triangles]).all((1, 2))
    candidates = np.flatnonzero(valid)
    order = candidates[np.argsort(-(areas[candidates] * front[candidates]))]
    native = np.load(source["path"], mmap_mode="r", allow_pickle=False)
    barycentrics = np.array([[1/3, 1/3, 1/3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6],
                             [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
    for face in order:
        coords = barycentrics @ uv[triangles[face]]
        height, width, _ = source["native_shape"]
        samples = np.floor(np.remainder(coords, 1.) * [width, height]).astype(int)
        alpha = native[samples[:, 1] % height, samples[:, 0] % width, 8]
        choice = 0
        if source["alpha_mode"] == "MASK":
            supported = np.flatnonzero(alpha >= source["alpha_cutoff"])
            if not len(supported):
                continue
            choice = int(supported[np.argmax(alpha[supported])])
        elif source["alpha_mode"] == "BLEND":
            choice = int(np.argmax(alpha))
            if alpha[choice] <= 0:
                continue
        edge = np.stack((vertices[face, 1] - vertices[face, 0],
                         vertices[face, 2] - vertices[face, 0]), axis=1)
        jacobian = uv_edges[face] @ np.linalg.pinv(edge)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        scale = min(1.18, 768. / float(singular[0]))
        return {"triangle": int(face), "vertex_indices": triangles[face].tolist(),
                "barycentric": barycentrics[choice].tolist(),
                "target": (barycentrics[choice] @ vertices[face]).tolist(),
                "camera_direction": face_normals[face].tolist(), "ortho_scale": scale,
                "source_native_shape": source["native_shape"], "source_native_sha256": source["sha256"],
                "normalized_vertices": vertices[face].tolist(), "source_uv": uv[triangles[face]].tolist(),
                "source_normals": normals[triangles[face]].tolist(), "source_tangents": tangents[triangles[face]].tolist(),
                "uv_pixel_jacobian_per_normalized_world": jacobian.tolist(),
                "native_texels_per_normalized_world_singular_values": singular.tolist(),
                "planned_native_texels_per_screen_pixel": (singular * scale / 768.).tolist(),
                "sample_uv": coords[choice].tolist(), "sample_source_aux": float(alpha[choice]),
                "alpha_sample_convention": "Original authored UV, periodic nearest native source row=floor(v*H), column=floor(u*W)",
                "selection": "Largest camera-facing valid projected-area triangle with source-only alpha support",
                "visibility_status": "SOURCE_GEOMETRY_SELECTED_NOT_YET_VISUALLY_REVIEWED",
                "normalization": {"center": center.tolist(), "uniform_scale": extent}}
    raise ValueError(f"No valid authored native source patch for material {source['material']}")


def initialize(args):
    """Freeze source-derived geometric observations before candidate inspection."""
    if args.output.exists():
        raise FileExistsError("Preserve frozen evaluator inputs, choose a new versioned JSON path")
    source = read(args.source)
    geometry = read(args.geometry)
    mips = {r["material"]: r for r in read(args.source_mips)["rows"]}
    semantics = {r["mi"]: r for r in geometry["materials"]}
    materials = {r["material"]: r for r in source["materials"]}
    selected = []
    preferred = {5: 16, 202: 459, 8: 20, 215: 486, 105: 245, 207: 464, 15: 71}
    for group in source["groups"]:
        mi = group["representative"]
        meshes = [r for r in geometry["meshes"] if r["material"] == mi]
        if not meshes:
            raise ValueError(f"No authored mesh for representative {mi}")
        mesh = next((r for r in meshes if r["mesh"] == preferred.get(mi)),
                    max(meshes, key=lambda r: r["triangles"]))
        checked({"path": mesh["path"], "sha256": mesh["sha256"]})
        with np.load(mesh["path"]) as native:
            points = native["position"].astype(np.float64)
            triangles = native["triangles"]
            uv = native["uv"].astype(np.float64)
            normals, tangents = native["normal"].copy(), native["tangent"].copy()
            cross = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                             points[triangles[:, 2]] - points[triangles[:, 0]])
            anchor = cross[np.argmax(np.linalg.norm(cross, axis=1))]
            aligned = cross * np.where(cross @ anchor < 0, -1., 1.)[:, None]
            facing = aligned.sum(axis=0)
            facing /= max(float(np.linalg.norm(facing)), 1e-12)
        # Continuous source-geometry-derived trajectory. No candidate scores enter it.
        up = np.array([0., 0., 1.])
        if abs(float(facing @ up)) > .9:
            up = np.array([0., 1., 0.])
        right = np.cross(facing, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, facing)
        patch = native_patch(points, triangles, uv, normals, tangents, facing, materials[mi]) if args.native_view else None
        frames = []
        for index in range(8):
            fraction = index / 7
            angle = math.radians(-12 + 24 * fraction)
            light_angle = math.radians(-55 + 110 * fraction)
            camera = 3. * (math.cos(angle) * facing + math.sin(angle) * right) + .25 * up
            key = 2.4 * (math.cos(light_angle) * facing + math.sin(light_angle) * right) + .5 * up
            target, scale = np.zeros(3), 1.18
            if patch is not None:
                blend = fraction * fraction * (3. - 2. * fraction)
                target = blend * np.array(patch["target"])
                camera = target + (1. - blend) * camera + blend * 3. * np.array(patch["camera_direction"])
                scale = math.exp((1. - blend) * math.log(1.18) + blend * math.log(patch["ortho_scale"]))
            frames.append({"frame": index, "camera": camera.tolist(), "target": target.tolist(),
                           "ortho_scale": scale, "key": key.tolist(), "key_power": 150.,
                           "key_size": .24, "key_size_y": 1.1, "fill_power": 15., "rim_power": 25.})
        selected.append({"group": group["group"], "material": mi, "mesh": mesh,
                         "semantics": semantics[mi], "source_native": materials[mi],
                         "source_texture": mips[mi], "frames": frames,
                         "native_patch": patch,
                         "view_status": "SOURCE_GEOMETRY_PROPOSAL_NOT_YET_RENDERED_OR_VISUALLY_REVIEWED"})
    shader = ROOT / "scripts/research/k2_scene_optics_audit/native_multifield_texture.osl"
    data = {"schema": "OEG_CAPACITY_PRIVATE_EVALUATION_V1", "source_manifest": ref(args.source),
            "geometry_manifest": ref(args.geometry), "source_mips": ref(args.source_mips),
            "common_emissive": ref(args.emissive), "blender": ref(args.blender),
            "shader": ref(shader), "observations": selected,
            "render": {"resolution": [768, 768], "samples": 24, "threads": 2, "seed": 30428885,
                       "view_transform": args.view_transform, "engine": "CYCLES_CPU_OSL"},
            "scope": "Private independent local authored-mesh moving camera/light research. Canonical SG2MR source, common AO-base modulation, normalized mean normal and box Mip diagnostic. Isolated geometry and neutral world do not establish whole-scene transmission or production Mip/BC/Halo/GPU acceptance."}
    write(args.output, data)
    print(json.dumps({"evaluation_inputs": str(args.output), "sha256": sha(args.output),
                      "groups": len(selected), "rendered": False}))


def validate_native(row, expected):
    path = checked(row)
    if path.resolve() == Path(expected["path"]).resolve():
        raise ValueError("Candidate source fallback is forbidden")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or list(array.shape) != expected["native_shape"]:
        raise ValueError(f"Native float32 HWC9 shape mismatch {path}")
    if list(array.shape) != row["native_shape"]:
        raise ValueError(f"Candidate receipt shape mismatch {path}")
    for start in range(0, array.shape[0], 64):
        if not np.isfinite(array[start:start + 64]).all():
            raise ValueError(f"Nonfinite native reconstruction {path}")


SEMANTIC_FIELDS = ("alpha_mode", "alpha_cutoff", "double_sided", "transmission",
                   "emissive_factor", "emissive_source_image", "extra_extensions",
                   "binding_sha256", "group")


def paid_header(path):
    """Read only the actual paid directory, without source or encoder execution."""
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if prefix[:1] == b"{":
            return paid_bundle_header(path)
        if len(prefix) != 12 or prefix[:8] != b"OEGCAP01":
            raise ValueError("Invalid paid capacity packet prefix")
        length, = struct.unpack("<I", prefix[8:])
        if not 0 < length <= 32 * 1024 * 1024 or length > path.stat().st_size - 12:
            raise ValueError("Paid header outside actual packet bounds")
        encoded = stream.read(length)
    header = json.loads(encoded)
    if header.get("schema") != "OEG_SCENE_CAPACITY_PACKET_V1":
        raise ValueError("Unsupported actual paid packet schema")
    return header, 12 + length


def paid_bundle_header(path):
    """Inspect every charged bundle file and its paid coarse directory."""
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Bundle manifest exceeds directory bound")
    bundle = read(path)
    if bundle.get("schema") not in {"OEG_DIRECT_G_BUNDLE_V1", "OEG_JOINT16_BUNDLE_V1",
                                     "OEG_SHARED_LEAF_FIELD_BUNDLE_V1", "OEG_SPATIAL_COMMON_BUNDLE_V1",
                                     "OEG_SC_VRP_BUNDLE_V1"}:
        raise ValueError("Unsupported paid directory bundle")
    root = path.resolve().parent
    listed = {path.resolve()}
    total = path.stat().st_size
    for relative, record in bundle["files"].items():
        item = (root / relative).resolve()
        if not item.is_relative_to(root) or item in listed or Path(relative).is_absolute():
            raise ValueError("Bundle file escapes or aliases its paid directory")
        if item.stat().st_size != record["bytes"] or sha(item) != record["sha256"]:
            raise ValueError("Paid bundle file identity mismatch")
        listed.add(item)
        total += record["bytes"]
    if {p.resolve() for p in root.rglob("*") if p.is_file()} != listed:
        raise ValueError("Unaccounted files in paid bundle directory")
    if bundle["manifest_bytes"] != path.stat().st_size or bundle["actual_paid_bytes"] != total:
        raise ValueError("Bundle actual fee differs from real files")
    if bundle["schema"] in {"OEG_JOINT16_BUNDLE_V1", "OEG_SHARED_LEAF_FIELD_BUNDLE_V1"}:
        conditions_name = bundle["conditions_manifest"]
        if conditions_name not in bundle["files"] or bundle["decoder"] not in bundle["files"]:
            raise ValueError("Missing paid joint conditions or independent decoder")
        conditions_path = (root / conditions_name).resolve()
        conditions = read(conditions_path)
        if conditions.get("format") != "OEG_JOINT_ROOT10_BUNDLE_V1" or not conditions.get("complete_cohort"):
            raise ValueError("Incomplete joint research cohort")
        condition_bytes = conditions_path.stat().st_size
        for relative, record in conditions["files"].items():
            item = (conditions_path.parent / relative).resolve()
            if Path(relative).is_absolute() or not item.is_relative_to(conditions_path.parent):
                raise ValueError("Inner joint conditions escape the paid directory")
            outer_name = item.relative_to(root).as_posix()
            if outer_name not in bundle["files"] or any(
                    record[key] != bundle["files"][outer_name][key] for key in ("sha256", "bytes")):
                raise ValueError("Joint inner fee differs from actual outer paid files")
            condition_bytes += record["bytes"]
        if (condition_bytes != conditions["actual_paid_bytes"] or
                conditions["manifest_bytes"] != conditions_path.stat().st_size):
            raise ValueError("Joint conditions byte ledger differs")
        materials = []
        for source in conditions["materials"]:
            row = dict(source)
            row["source_sha256"] = row.pop("source_sha")
            materials.append(row)
        logical = sum(row["native_shape"][0] * row["native_shape"][1] for row in materials)
        if (materials != bundle["materials"] or len(materials) != 60 or logical != 411045888 or
                bundle["cohort_logical_texels"] != logical or bundle["full_Bistro_encoded"] is not False):
            raise ValueError("Joint paid material or cohort scope differs")
        return {"materials": materials, "actual_paid_bytes": total,
                "bundle_decoder": str((root / bundle["decoder"]).resolve()),
                "variant": ("JOINT16_NATIVE9_V1" if bundle["schema"] == "OEG_JOINT16_BUNDLE_V1"
                            else "SHARED_LEAF_FIELD_NATIVE9_V1")}, path.stat().st_size + conditions_path.stat().st_size
    if bundle["schema"] == "OEG_SPATIAL_COMMON_BUNDLE_V1":
        conditions_name = bundle["conditions_manifest"]
        ranges_name = bundle["ranges_manifest"]
        if (conditions_name not in bundle["files"] or ranges_name not in bundle["files"]
                or bundle["decoder"] not in bundle["files"] or bundle["model"] not in bundle["files"]):
            raise ValueError("Missing paid spatial conditions, ranges, shared model or independent decoder")
        conditions_path = (root / conditions_name).resolve()
        conditions = read(conditions_path)
        if conditions.get("format") != "OEG_SPATIAL_NORMALIZED_ROOT10_BUNDLE_V1" or not conditions.get("complete_cohort"):
            raise ValueError("Incomplete spatial normalized-root research cohort")
        condition_bytes = conditions_path.stat().st_size
        for relative, record in conditions["files"].items():
            item = (conditions_path.parent / relative).resolve()
            if Path(relative).is_absolute() or not item.is_relative_to(conditions_path.parent):
                raise ValueError("Inner spatial conditions escape the paid directory")
            outer_name = item.relative_to(root).as_posix()
            if outer_name not in bundle["files"] or any(
                    record[key] != bundle["files"][outer_name][key] for key in ("sha256", "bytes")):
                raise ValueError("Spatial inner conditions fee differs from actual outer paid files")
            condition_bytes += record["bytes"]
        if (condition_bytes != conditions["actual_paid_bytes"]
                or conditions["manifest_bytes"] != conditions_path.stat().st_size):
            raise ValueError("Spatial normalized conditions byte ledger differs")
        ranges_path = (root / ranges_name).resolve()
        ranges = read(ranges_path)
        if ranges.get("format") != "OEG_SPATIAL_RANGES_V1":
            raise ValueError("Unsupported paid spatial range sub-bundle")
        range_bytes = ranges_path.stat().st_size
        for relative, record in ranges["files"].items():
            item = (ranges_path.parent / relative).resolve()
            if Path(relative).is_absolute() or not item.is_relative_to(ranges_path.parent):
                raise ValueError("Inner spatial ranges escape the paid directory")
            outer_name = item.relative_to(root).as_posix()
            if outer_name not in bundle["files"] or any(
                    record[key] != bundle["files"][outer_name][key] for key in ("sha256", "bytes")):
                raise ValueError("Spatial inner ranges fee differs from actual outer paid files")
            range_bytes += record["bytes"]
        if (range_bytes != ranges["actual_paid_bytes"]
                or ranges["manifest_B"] != ranges_path.stat().st_size
                or range_bytes != conditions["ranges_bundle_bytes"]):
            raise ValueError("Spatial physical ranges byte ledger differs")
        if conditions["materials"] != bundle["materials"] or ranges["materials"] != bundle["materials"]:
            raise ValueError("Spatial material directory differs across top, condition and range manifests")
        materials = []
        for source in conditions["materials"]:
            row = dict(source)
            row["source_sha256"] = row.pop("source_sha")
            materials.append(row)
        logical = sum(row["native_shape"][0] * row["native_shape"][1] for row in materials)
        if (len(materials) != 60 or logical != 411045888
                or bundle["cohort_logical_texels"] != logical or bundle["full_Bistro_encoded"] is not False):
            raise ValueError("Spatial paid material or cohort scope differs")
        return {"materials": materials, "actual_paid_bytes": total,
                "bundle_decoder": str((root / bundle["decoder"]).resolve()),
                "variant": bundle["native_variant"]}, (
            path.stat().st_size + conditions_path.stat().st_size + ranges_path.stat().st_size)
    if bundle["schema"] == "OEG_SC_VRP_BUNDLE_V1":
        if (bundle.get("decoder") not in bundle["files"]
                or bundle.get("shared_decoder_spec") not in bundle["files"]
                or bundle.get("shared_decoder_weights") not in bundle["files"]):
            raise ValueError("Missing paid SC-VRP shared decoder weights/spec or independent runtime decoder")
        materials = bundle.get("materials", [])
        if not materials:
            raise ValueError("Empty SC-VRP material directory")
        for row in materials:
            if row.get("chunks_file") not in bundle["files"]:
                raise ValueError(f"Unpaid SC-VRP chunks_file for material {row.get('material')}")
        logical = sum(int(row["native_shape"][0]) * int(row["native_shape"][1]) for row in materials)
        complete_cohort = bool(bundle.get("complete_cohort", False))
        if complete_cohort and (len(materials) != 60 or logical != 411045888):
            raise ValueError("SC-VRP complete_cohort flag requires full 60-material closed cohort")
        if bundle.get("cohort_logical_texels") != logical or bundle.get("full_Bistro_encoded") is not False:
            raise ValueError("SC-VRP cohort_logical_texels or full_Bistro_encoded mismatch")
        return {"materials": materials, "actual_paid_bytes": total,
                "bundle_decoder": str((root / bundle["decoder"]).resolve()),
                "variant": bundle["native_variant"],
                "allow_pilot_subset": not complete_cohort}, path.stat().st_size
    coarse_name = bundle["coarse_packet"]
    if coarse_name not in bundle["files"] or bundle["decoder"] not in bundle["files"]:
        raise ValueError("Missing paid coarse packet or decoder")
    with (root / coarse_name).open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) != 12 or prefix[:8] != b"OEGGDS01":
            raise ValueError("Invalid paid coarse packet")
        length, = struct.unpack("<I", prefix[8:])
        if not 0 < length <= 32 * 1024 * 1024:
            raise ValueError("Paid coarse directory exceeds bound")
        encoded = stream.read(length)
        if len(encoded) != length:
            raise ValueError("Truncated paid coarse directory")
    coarse = json.loads(encoded)
    if coarse.get("format") != "generator-coarse9-v1":
        raise ValueError("Unsupported coarse directory")
    materials = [{"material": row["material"], "owner": row["owner"],
                  "native_shape": row["native_shape"], "source_sha256": row["source_sha"],
                  "source_semantics": row["source_semantics"]} for row in coarse["materials"]]
    if materials != bundle["materials"]:
        raise ValueError("Bundle material metadata differs from paid coarse data")
    return {"materials": materials, "actual_paid_bytes": total,
            "bundle_decoder": str((root / bundle["decoder"]).resolve()),
            "variant": bundle["variant"]}, path.stat().st_size + 12 + length


def compare_paid_semantics(header, expected, *, allow_subset=False):
    """Compare expected legal inputs, retain the paid values without substitution."""
    rows = header["materials"]
    paid = {r["material"]: r for r in rows}
    if len(paid) != len(rows) or (not set(paid).issubset(set(expected)) if allow_subset else set(paid) != set(expected)):
        raise ValueError("Paid material directory differs from closed source cohort")
    differences = []
    semantics = {}
    target_items = [(mi, expected[mi]) for mi in sorted(paid)] if allow_subset else list(expected.items())
    for mi, reference in target_items:
        item = paid[mi]
        actual = item.get("source_semantics", {})
        if not isinstance(actual, dict):
            raise ValueError(f"Invalid paid semantics object for material {mi}")
        semantics[mi] = actual
        for key in SEMANTIC_FIELDS:
            if key not in actual or actual[key] != reference[key]:
                differences.append({"material": mi, "field": key,
                                    "expected": reference[key], "paid_present": key in actual,
                                    "paid": actual.get(key)})
        for key, source_key in (("native_shape", "native_shape"), ("source_sha256", "sha256")):
            if item.get(key) != reference[source_key]:
                differences.append({"material": mi, "field": key,
                                    "expected": reference[source_key], "paid_present": key in item,
                                    "paid": item.get(key)})
    return semantics, differences


def prepare(args):
    inputs = read(args.inputs)
    source = read(checked(inputs["source_manifest"]))
    candidate = read(args.candidate)
    if candidate.get("schema") != "OEG_CAPACITY_NATIVE_M0_V1":
        raise ValueError("Expected frozen independent native-M0 receipt")
    packet = checked(candidate["packet"])
    if packet.stat().st_size != candidate["packet"]["bytes"]:
        raise ValueError("Paid packet byte count mismatch")
    checked(candidate["decoder"])
    expected = {r["material"]: r for r in source["materials"]}
    header, directory_bytes = paid_header(packet)
    if candidate["packet"].get("kind") == "directory_bundle":
        if candidate["packet"]["paid_bundle_bytes"] != header["actual_paid_bytes"]:
            raise ValueError("Native receipt differs from full paid bundle fee")
        if Path(candidate["decoder"]["path"]).resolve() != Path(header["bundle_decoder"]):
            raise ValueError("Native decoder is outside paid bundle")
    selected_groups = set(args.group) if args.group else None
    allow_subset = bool(header.get("allow_pilot_subset", False)) and (selected_groups is not None)
    semantics, differences = compare_paid_semantics(header, expected, allow_subset=allow_subset)
    comparison = {"packet": candidate["packet"], "actual_paid_directory_bytes": directory_bytes,
                  "actual_paid_bytes": header.get("actual_paid_bytes", packet.stat().st_size),
                  "materials": len(semantics), "fields": list(SEMANTIC_FIELDS),
                  "differences": differences, "expected_source_manifest": inputs["source_manifest"],
                  "status": "DIFFERENT" if differences else "EXACT_SEMANTIC_MATCH"}
    out = output_path(args.output)
    if out.exists():
        raise FileExistsError(f"Use a fresh evaluator directory {out}")
    if differences:
        write(out / "paid_semantics_comparison.json", comparison)
        raise ValueError(f"Paid optical semantics differ from legal evaluation input, see {out / 'paid_semantics_comparison.json'}")
    rows = candidate["materials"]
    natives = {r["material"]: r for r in rows}
    observations = [r for r in inputs["observations"]
                    if selected_groups is None or r["group"] in selected_groups]
    if selected_groups is not None and {r["group"] for r in observations} != selected_groups:
        raise ValueError("Requested group is outside frozen evaluation inputs")
    required = set(expected) if selected_groups is None else {r["material"] for r in observations}
    if len(natives) != len(rows) or not set(natives).issubset(expected) or not required.issubset(natives):
        raise ValueError("Candidate must contain every distinct closed-group consumer")
    for mi, row in natives.items():
        validate_native(row, expected[mi])
    out.mkdir(parents=True)
    write(out / "paid_semantics_comparison.json", comparison)
    jobs = []
    evaluator = ref(Path(__file__))
    optics = ref(Path(__file__).with_name("optics.py"))
    for observation in observations:
        mi = observation["material"]
        job = {"schema": "OEG_CAPACITY_OPTICS_JOB_V1", "evaluation_inputs": ref(args.inputs),
               "candidate_receipt": ref(args.candidate), "source_manifest": inputs["source_manifest"],
               "observation": observation, "candidate_native": natives[mi],
               "packet": candidate["packet"], "shader": inputs["shader"],
               "common_emissive": inputs["common_emissive"], "render": inputs["render"],
               "source_semantics": {key: expected[mi][key] for key in SEMANTIC_FIELDS},
               "candidate_semantics": semantics[mi],
               "paid_semantics_comparison": ref(out / "paid_semantics_comparison.json"),
               "evaluator": evaluator, "optics": optics,
               "output_directory": str(out / f"group_{observation['group']:03d}"),
               "source_cache_directory": str(WORK / "independent_source_texture_cache"),
               "source_frame_directory": str(WORK / "independent_source_frames" / sha(args.inputs)
                                             / optics["sha256"] / f"group_{observation['group']:03d}")}
        path = out / f"job_{observation['group']:03d}.json"
        write(path, job)
        jobs.append(ref(path))
    receipt = {"schema": "OEG_CAPACITY_PREPARED_QUEUE_V1", "inputs": ref(args.inputs),
               "candidate_receipt": ref(args.candidate), "blender": inputs["blender"],
               "optics": optics, "evaluator": evaluator, "jobs": jobs,
               "groups": len(jobs), "closed_group_materials": len(rows),
               "decoded_materials": sorted(natives), "required_materials": sorted(required),
               "coverage": "FULL_COHORT" if set(natives) == set(expected) else "PARTIAL_NATIVE_POINT_TEST",
               "logical_texels": source["logical_texels"], "visual_review": "NOT_REVIEWED",
               "status": "PREPARED_NOT_RENDERED"}
    write(out / "prepared.json", receipt)
    print(json.dumps({"prepared": str(out / "prepared.json"), "jobs": len(jobs), "rendered": False}))


def prepare_source(args):
    """Prepare actual source observation without inventing a paid candidate."""
    inputs = read(args.inputs)
    source = read(checked(inputs["source_manifest"]))
    references = {r["material"]: r for r in source["materials"]}
    selected = [r for r in inputs["observations"] if r["group"] == args.group]
    if len(selected) != 1 or not 1 <= len(args.frame) <= 2:
        raise ValueError("Select one actual group and at most two frozen source frames")
    observation = dict(selected[0])
    observation["frames"] = [r for r in observation["frames"] if r["frame"] in args.frame]
    if len(observation["frames"]) != len(set(args.frame)):
        raise ValueError("Requested frame is outside the frozen evaluator trajectory")
    out = output_path(args.output)
    if out.exists():
        raise FileExistsError("Use a fresh source-only observation directory")
    evaluator, optics = ref(Path(__file__)), ref(Path(__file__).with_name("optics.py"))
    mi = observation["material"]
    job = {"schema": "OEG_CAPACITY_SOURCE_ONLY_JOB_V1", "evaluation_inputs": ref(args.inputs),
           "source_manifest": inputs["source_manifest"], "observation": observation,
           "shader": inputs["shader"], "common_emissive": inputs["common_emissive"],
           "render": inputs["render"], "evaluator": evaluator, "optics": optics,
           "source_semantics": {key: references[mi][key] for key in SEMANTIC_FIELDS},
           "output_directory": str(out / f"group_{args.group:03d}"),
           "source_cache_directory": str(WORK / "independent_source_texture_cache"),
           "source_frame_directory": str(WORK / "independent_source_frames" / sha(args.inputs)
                                         / optics["sha256"] / f"group_{args.group:03d}")}
    path = out / f"source_job_{args.group:03d}.json"
    write(path, job)
    queue = {"schema": "OEG_CAPACITY_PREPARED_SOURCE_QUEUE_V1", "inputs": ref(args.inputs),
             "blender": inputs["blender"], "optics": optics, "evaluator": evaluator,
             "jobs": [ref(path)], "visual_review": "NOT_REVIEWED",
             "status": "SOURCE_ONLY_PREPARED_NOT_RENDERED"}
    write(out / "prepared.json", queue)
    print(json.dumps({"prepared": str(out / "prepared.json"), "source_only": True, "frames": args.frame}))


@contextmanager
def cpu_lock():
    import msvcrt
    with CPU_LOCK.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        deadline = time.monotonic() + 900
        while True:
            try:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Authorized CPU research lock busy")
                time.sleep(2)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def render(args):
    queue = read(args.prepared)
    blender = checked(queue["blender"])
    optics = checked(queue["optics"])
    checked(queue["evaluator"])
    checked(queue["inputs"])
    if queue["schema"] != "OEG_CAPACITY_PREPARED_SOURCE_QUEUE_V1":
        checked(queue["candidate_receipt"])
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", PYTHONUTF8="1")
    for item in queue["jobs"]:
        jobpath = checked(item)
        job = read(jobpath)
        group = job["observation"]["group"]
        if args.group is not None and group not in args.group:
            continue
        log = output_path(Path(job["output_directory"]) / f"run_{time.time_ns()}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with cpu_lock(), log.open("xb") as stream:
            subprocess.run([str(blender), "-b", "-t", "2", "--python-exit-code", "1", "--python", str(optics), "--",
                            "--job", str(jobpath)], env=environment, stdin=subprocess.DEVNULL,
                           stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout,
                           creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                           check=True)
        receipt = read(Path(job["output_directory"]) / "optics_receipt.json")
        arms = ("source",) if job["schema"] == "OEG_CAPACITY_SOURCE_ONLY_JOB_V1" else ("source", "candidate")
        expected = {(frame["frame"], arm) for frame in job["observation"]["frames"] for arm in arms}
        actual = [(frame["frame"], frame["arm"]) for frame in receipt["frames"]]
        if (receipt.get("status") != "COMPLETE" or receipt.get("job_sha256") != item["sha256"]
                or len(actual) != len(expected) or set(actual) != expected):
            raise ValueError(f"Missing, incomplete or unrelated actual render receipt for group {group}")
        for frame in receipt["frames"]:
            checked(frame)
        print(f"GROUP_COMPLETE {group}", flush=True)


def score(args):
    from PIL import Image
    from oegproc.judge.dists_metric import dists_evaluator
    queue = read(args.prepared)
    checked(queue["inputs"])
    checked(queue["candidate_receipt"])
    measurements = []
    with dists_evaluator(device="cpu", cpu_threads=2) as evaluator:
        for item in queue["jobs"]:
            job = read(checked(item))
            receipt_path = Path(job["output_directory"]) / "optics_receipt.json"
            receipt = read(receipt_path)
            if receipt["status"] != "COMPLETE" or receipt["job_sha256"] != item["sha256"]:
                raise ValueError("Incomplete or unrelated actual render receipt")
            frames = {(r["frame"], r["arm"]): r for r in receipt["frames"]}
            for frame in job["observation"]["frames"]:
                index = frame["frame"]
                source = checked(frames[index, "source"])
                candidate = checked(frames[index, "candidate"])
                with Image.open(source) as first, Image.open(candidate) as second:
                    value = evaluator.compare(first, second, view=f"group{job['observation']['group']}_frame{index}",
                                              display_scale="768x768 complete authored mesh view, no resize")
                measurements.append({"group": job["observation"]["group"], "frame": index,
                                     "source": ref(source), "candidate": ref(candidate), "DISTS": value})
    write(args.output, {"prepared": ref(args.prepared), "measurements": measurements,
                        "visual_review": "NOT_REVIEWED", "scope": "Official whole-render DISTS ranking, no automatic quality verdict"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-inputs")
    init.add_argument("--source", type=Path, default=WORK / "source_manifest.json")
    init.add_argument("--geometry", type=Path, default=OLD / "authored_scene_geometry_manifest.json")
    init.add_argument("--source-mips", type=Path, default=OLD / "actual_full_precomputed_mips_source_directory.json")
    init.add_argument("--emissive", type=Path, default=OLD / "common_emissive_tx/actual_common_emissive_directory.json")
    init.add_argument("--blender", type=Path, default=BLENDER)
    init.add_argument("--view-transform", choices=("AgX", "Standard"), default="AgX")
    init.add_argument("--native-view", action="store_true", help="Source-only authored-UV Jacobian close-up trajectory")
    init.add_argument("--output", type=Path, default=WORK / "evaluation_inputs_agx_v2.json")
    init.set_defaults(function=initialize)
    prep = commands.add_parser("prepare")
    prep.add_argument("--inputs", type=Path, required=True)
    prep.add_argument("--candidate", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--group", type=int, nargs="+", help="Explicit partial point-test groups, with coverage recorded")
    prep.set_defaults(function=prepare)
    source = commands.add_parser("prepare-source")
    source.add_argument("--inputs", type=Path, required=True)
    source.add_argument("--output", type=Path, required=True)
    source.add_argument("--group", type=int, required=True)
    source.add_argument("--frame", type=int, nargs="+", default=[0])
    source.set_defaults(function=prepare_source)
    run = commands.add_parser("render")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--group", type=int, nargs="*")
    run.add_argument("--timeout", type=int, default=3600)
    run.set_defaults(function=render)
    metric = commands.add_parser("score")
    metric.add_argument("--prepared", type=Path, required=True)
    metric.add_argument("--output", type=Path, required=True)
    metric.set_defaults(function=score)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
