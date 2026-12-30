"""Native source capability for the registered joint-sixteen representation.

Inputs are the frozen lossless offline cache. Source shape parameters are
explicit inverse witnesses, never free runtime inputs to a learned model.
"""
from __future__ import annotations

import os

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = "2"

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import centroid_tree
from g_dataset import NativeCacheReader, read, reference, rss_bytes, write
import stereographic_joint

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "22c324321d05490cd3c426628eb28813ca9110e0"
DATASET_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
SELECTOR = "g-source-diagnostic-v1"
ROOT_FIELDS = ["stereo_mean_x", "stereo_mean_y", "stereo_rms",
               "linear_R", "linear_G", "linear_B", "AO",
               "roughness", "metallic", "Aux"]


def physical_normal(xy):
    """Canonical positive-Z floor and normalization, computed in F64."""
    xy = np.asarray(xy, dtype=np.float64)
    z = np.sqrt(np.maximum(1.e-8, 1. - np.sum(xy * xy, axis=-1, keepdims=True)))
    normal = np.concatenate((xy, z), axis=-1)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def srgb_to_linear(value):
    value = np.asarray(value, dtype=np.float64)
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def linear_to_srgb(value):
    value = np.asarray(value)
    return np.where(value <= .0031308, 12.92 * value, 1.055 * value ** (1. / 2.4) - .055)


def atomic_groups(tile):
    tile = np.asarray(tile)
    if tile.ndim != 3 or tile.shape[2] != 9 or tile.shape[0] % 4 or tile.shape[1] % 4:
        raise ValueError("Expected native HWC9 with dimensions divisible by four")
    if not np.isfinite(tile).all() or np.min(tile) < 0 or np.max(tile) > 1:
        raise ValueError("Cache fields must be finite UNORM9")
    height, width = tile.shape[:2]
    return tile.reshape(height // 4, 4, width // 4, 4, 9).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 9)


def physical_groups(tile):
    groups = atomic_groups(tile).astype(np.float64)
    normals = physical_normal(groups[..., 3:5] * 2. - 1.)
    scalars = np.concatenate((srgb_to_linear(groups[..., :3]), groups[..., 5:]), axis=-1)
    return normals, scalars


def root_fields(tile):
    """Actual paid F32 conditions, with centered normal dispersion."""
    normals, scalars = physical_groups(tile)
    points = normals[..., :2] / (1. + normals[..., 2:3])
    mean = points.mean(axis=1)
    # An exact repeated F32 source has zero dispersion even when an ordinary
    # floating reduction would introduce a small common subtraction residual.
    constant = np.all(points == points[:, :1], axis=(1, 2))
    mean[constant] = points[constant, 0]
    centered = points - mean[:, None]
    sigma = np.sqrt(np.mean(np.sum(centered * centered, axis=-1), axis=1))
    sigma[constant] = 0.
    values = np.concatenate((mean, sigma[:, None], scalars.mean(axis=1)), axis=1)
    height, width = tile.shape[:2]
    return values.astype("<f4").reshape(height // 4, width // 4, 10)


def scalar_shapes(scalars):
    """Batched form of the qualified bounded binary split algebra."""
    group_count = len(scalars)
    means = scalars.mean(axis=1)
    shapes = []
    for nodes in (1, 2, 4, 8):
        groups = scalars.reshape(group_count, nodes, 16 // nodes, 7)
        left, right = np.split(groups, 2, axis=2)
        parent = groups.mean(axis=2)
        delta = (left.mean(axis=2) - right.mean(axis=2)) * .5
        radius = np.minimum(parent, 1. - parent)
        parameter = np.divide(delta, radius, out=np.zeros_like(delta), where=radius != 0)
        if np.max(np.abs(parameter)) > 1 + 64 * np.finfo(np.float64).eps:
            raise ValueError("Source scalar split escaped the bounded domain")
        shapes.append(np.clip(parameter, -1., 1.))
    return means, np.concatenate(shapes, axis=1)


def decode_scalars(mean, shape, dtype=np.float32):
    means = np.asarray(mean, dtype=dtype)[:, None]
    shape = np.asarray(shape, dtype=dtype)
    offset = 0
    for nodes in (1, 2, 4, 8):
        delta = shape[:, offset:offset + nodes] * np.minimum(means, 1. - means)
        means = np.stack((means + delta, means - delta), axis=2).reshape(len(mean), nodes * 2, 7)
        offset += nodes
    return means


def native9(normals, scalars, dtype=np.float32):
    result = np.empty((*normals.shape[:-1], 9), dtype=dtype)
    result[..., :3] = linear_to_srgb(scalars[..., :3])
    result[..., 3:5] = normals[..., :2]
    result[..., 5:] = scalars[..., 3:]
    return result


def qualify(manifest_path, output, owners=None):
    started = time.monotonic()
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/tmp_probes"):
        raise ValueError("Output must stay in artifacts/tmp_probes")
    if output.exists():
        raise ValueError("Use a new capability evidence directory")
    if shutil.disk_usage(ROOT).free < 40 * 2**30:
        raise RuntimeError("Disk reserve is below 40 GiB")
    manifest_ref = reference(manifest_path)
    if manifest_ref["sha256"] != DATASET_SHA:
        raise ValueError("Unexpected frozen native cache manifest")
    manifest = read(manifest_path)
    materials = manifest["materials"]
    caches = {item["owner"]: item for item in manifest["cache_owners"]}
    requested = sorted(caches if owners is None else set(owners))
    if not set(requested).issubset(caches):
        raise ValueError("Requested owner absent from frozen source")
    output.mkdir(parents=True)
    selection = []
    for owner in requested:
        descriptor = caches[owner]
        row = next(item for item in materials if item["owner"] == owner)
        height, width, _ = descriptor["native_shape"]
        columns = math.ceil(width / 128)
        count = columns * math.ceil(height / 128)
        digest = hashlib.sha256((row["source_sha"] + SELECTOR).encode()).hexdigest()
        tile_id = int(digest[:16], 16) % count
        selection.append({"owner": owner, "cache": descriptor,
                          "source_sha256": row["source_sha"],
                          "tile_xy": [tile_id % columns, tile_id // columns],
                          "selector_sha256": digest})
    write(output / "selection.json", {"protocol_commit": PROTOCOL, "owners": selection})
    rows = []
    for selected in selection:
        if time.monotonic() - started > 180 or rss_bytes() > 2**30:
            raise RuntimeError("Source capability resource bound exceeded")
        descriptor = selected["cache"]
        # Each selected decompressed block checks its stored raw SHA. A full
        # multi-gigabyte cache rehash is a separate mount operation.
        with closing(NativeCacheReader(descriptor["path"])) as reader:
            if reader.header["native_shape"] != descriptor["native_shape"]:
                raise ValueError("Cache shape changed")
            item = reader.tile(*selected["tile_xy"])
        tile = item["values"]
        normals, scalars = physical_groups(tile)
        roots = root_fields(tile).reshape(-1, 10)
        scalar_mean, shapes = scalar_shapes(scalars)
        # Independently compare the batched scalar adapter against the
        # original qualified single-cluster implementation.
        scalar_control = centroid_tree.encode_scalars(scalars[0])
        scalar_adapter_error = float(np.max(np.abs(shapes[0] - scalar_control["split_parameters"])))
        if scalar_adapter_error != 0:
            raise ValueError("Batched scalar inverse differs from original algebra")
        recovered_scalars = decode_scalars(roots[:, 3:], shapes)
        recovered_normals = np.empty_like(normals, dtype=np.float32)
        contractions = np.empty(len(normals))
        actual_rms = np.empty(len(normals))
        normal_shapes = np.empty((len(normals), 16, 2), np.float32)
        for index, leaves in enumerate(normals):
            parameters = stereographic_joint.encode(leaves)
            normal_shapes[index] = parameters["raw_q"]
            recovered = stereographic_joint.decode(roots[index, :2], roots[index, 2],
                                                   normal_shapes[index], dtype=np.float32)
            recovered_normals[index] = recovered["normals"]
            contractions[index] = recovered["lambda"]
            actual_rms[index] = recovered["actual_rms"]
        candidate = native9(recovered_normals, recovered_scalars)
        direct = native9(normals, scalars)
        candidate_physical = physical_normal(candidate[..., 3:5])
        direct_physical = physical_normal(direct[..., 3:5])
        channel_error = np.max(np.abs(candidate.astype(np.float64) - direct), axis=(0, 1))
        row = {"owner": selected["owner"], "tile_xy": selected["tile_xy"],
               "source_block_sha256": item["sha256"],
               "valid_extent": item["valid_extent"], "atomic_groups": len(normals),
               "root10_bytes": roots.nbytes,
               "root10_sha256": hashlib.sha256(roots.tobytes()).hexdigest(),
               "source_minimum_Z": float(normals[..., 2].min()),
               "source_normal_sigma_range": [float(roots[:, 2].min()), float(roots[:, 2].max())],
               "zero_sigma_groups": int(np.count_nonzero(roots[:, 2] == 0)),
               "positive_sigma_lost_groups": int(np.count_nonzero((roots[:, 2] > 0) & (actual_rms == 0))),
               "minimum_lambda": float(contractions.min()),
               "contraction_below_0999_groups": int(np.count_nonzero(contractions < .999)),
               "geometry_XYZ_max_absolute_error": float(np.max(np.abs(recovered_normals - normals))),
               "native9_channel_max_absolute_error": channel_error.tolist(),
               "direct_native_XYZ_max_absolute_error": float(np.max(np.abs(direct_physical - normals))),
               "new_native_XYZ_max_absolute_error": float(np.max(np.abs(candidate_physical - normals))),
               "new_vs_direct_native_XYZ_max_absolute_error": float(np.max(np.abs(candidate_physical - direct_physical))),
               "scalar_adapter_control_max_absolute_error": scalar_adapter_error,
               "source_inverse_shapes_are_runtime_payload_if_used": True}
        if row["positive_sigma_lost_groups"]:
            raise ValueError(f"Source variation was erased for owner {selected['owner']}")
        rows.append(row)
        write(output / f"owner_{selected['owner']:03d}.json", row)
        if selected["owner"] in (5, 215):
            np.savez_compressed(output / f"inverse_witness_{selected['owner']:03d}.npz",
                                source_cache=tile, root10=roots, normal_q=normal_shapes,
                                scalar_shape=shapes.astype(np.float32),
                                independent_native9=candidate, direct_native9=direct)
    covered = [item for item in materials if item["owner"] in requested]
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                   cwd=ROOT, timeout=15)
    report = {"format": "OEG_JOINT_SOURCE_CAPABILITY_V1", "protocol_commit": PROTOCOL,
              "protocol_sha256": hashlib.sha256(blob).hexdigest(),
              "scope": "Source inverse capability on one selected native tile per declared owner",
              "status": "COMPLETE_SOURCE_INVERSE_CAPABILITY",
              "complete_cohort": len(requested) == 58 and len(covered) == 60,
              "dataset_manifest": manifest_ref, "selection": reference(output / "selection.json"),
              "owner_count": len(rows), "material_count": len(covered),
              "closed_group_count": len({item["source_semantics"]["group"] for item in covered}),
              "cohort_logical_texels": 411045888, "full_Bistro_encoded": False,
              "source_sampled_native_texels": sum(item["atomic_groups"] * 16 for item in rows),
              "root_field_order": ROOT_FIELDS, "rows": rows,
              "code": {name: reference(Path(__file__).parent / name) for name in
                       ("joint_source.py", "stereographic_joint.py", "centroid_tree.py", "g_dataset.py")},
              "seconds": time.monotonic() - started, "last_sampled_RSS_B": rss_bytes(),
              "learned_model": False, "visual_review": "NOT_REVIEWED",
              "quality_scope": "Explicit source inverse only. No compression, dynamic-optics or production Mip claim."}
    write(output / "qualification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT /
                        "artifacts/tmp_probes/k2_scene_capacity_20261230/g_data_full_v1/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owners", type=int, nargs="+")
    args = parser.parse_args()
    result = qualify(args.manifest, args.output, args.owners)
    print(json.dumps({"status": result["status"], "owners": result["owner_count"],
                      "seconds": result["seconds"], "report": reference(args.output / "qualification.json")}))


if __name__ == "__main__":
    main()
