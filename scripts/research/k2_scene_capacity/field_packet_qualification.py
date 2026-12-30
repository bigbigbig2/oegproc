"""Actual-checkpoint shared leaf field bundle parity and paid-only runtime isolation.

This offline qualification may load Torch and the checkpoint. Its isolated
child admits only paid bundle data and NumPy/Zstd/stdlib runtime code.
No source texture, private trajectory, render or score is consumed.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import field_decode


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": field_decode.sha(path)}


def sample_points(shape):
    height, width, _ = shape
    boundary = np.array([[0, 0], [-1, -1], [width, height], [width - 1, height - 1],
                         [-width - 17, 2 * height + 3], [width // 2, height // 2],
                         [4, 7], [255, 256], [127, 127], [128, 128], [3, 4], [4, 3]], np.int64)
    yy, xx = np.mgrid[:4, :4]
    return np.concatenate((boundary, np.stack((xx.ravel(), yy.ravel()), axis=1)))


def load_paid_decoder(bundle, expected_sha=None):
    bundle = Path(bundle).resolve()
    manifest = field_decode.read(bundle / "manifest.json")
    path = field_decode.safe_file(bundle, manifest["decoder"])
    spec = importlib.util.spec_from_file_location("_qualified_actual_field_decoder", path)
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    return module, module.Decoder(bundle, expected_sha)


def independent_paid_only(bundle, expected_sha, timeout=240):
    code = r'''
import argparse,ast,collections,contextlib,hashlib,importlib.util,io,json,math,operator,os
from pathlib import Path
import shutil,struct,subprocess,sys,time,tokenize,zipfile,zlib,bz2,lzma
import numpy as np
import zstandard as zstd
root=Path(sys.argv[1]).resolve()
expected=sys.argv[2]
# Preload general runtime dependencies before admitting the paid program.
# Every subsequent filesystem open must stay in the paid bundle.
b'qualified-ascii'.decode('cp437')
np.unique(np.array([[0,0],[1,1]],np.int64),axis=0)
np.unique(np.array([[0,0],[1,1]],np.int64),axis=0,return_inverse=True)
attempts=[]
original_import=__import__
import builtins
def guarded_import(name,*args,**kwargs):
    if name.split('.')[0]=='torch':
        raise RuntimeError('Torch is forbidden in independent paid runtime')
    return original_import(name,*args,**kwargs)
builtins.__import__=guarded_import
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
        return
    path=Path(os.fsdecode(args[0])).resolve()
    mode=args[1]
    flags=args[2]
    writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    if writing or not path.is_relative_to(root):
        attempts.append(str(path))
        raise RuntimeError('Unpaid runtime data or output denied by audit hook: '+str(path))
sys.addaudithook(audit)
manifest=json.loads((root/'manifest.json').read_bytes())
path=(root/manifest['decoder']).resolve()
if not path.is_relative_to(root):raise RuntimeError('Decoder path escapes paid root')
spec=importlib.util.spec_from_file_location('paid_field_decoder',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=m.Decoder(root,expected)
rows=[]
try:
    for material,item in sorted(d.materials.items()):
        h,w,_=item['native_shape']
        xy=np.array([[0,0],[-1,-1],[w,h],[w-1,h-1],[-w-17,2*h+3],[w//2,h//2],[4,7],[255,256],[127,127],[128,128],[3,4],[4,3]],np.int64)
        yy,xx=np.mgrid[:4,:4]
        xy=np.concatenate((xy,np.stack((xx.ravel(),yy.ravel()),axis=1)))
        value=d.points(material,xy)
        rows.append(dict(material=material,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    print(json.dumps(dict(rows=rows,torch_loaded='torch' in sys.modules,unpaid_attempts=attempts,actual_paid_bytes=d.total_B,audit_policy='NumPy/Zstd/stdlib preloaded; every subsequent filesystem open restricted to paid bundle; all writes denied')))
finally:
    d.close()
'''
    result = subprocess.run([sys.executable, "-B", "-I", "-c", code, str(Path(bundle).resolve()), expected_sha],
                            capture_output=True, text=True, check=True, timeout=timeout)
    return json.loads(result.stdout)


def qualify(bundle, checkpoint, output, expected_manifest_sha256=None, page_materials=(5, 215),
            network_atol=2e-6, head_atol=2e-6, isolation_seconds=240):
    if not 0 < network_atol <= 2e-6 or not 0 < head_atol <= 2e-6:
        raise ValueError("Qualification tolerances must satisfy the registered2e-6 arithmetic bound")
    import torch
    import field_model
    import g_model
    torch.set_num_threads(2)
    started = time.monotonic()
    output = Path(output).resolve()
    artifacts = Path(__file__).resolve().parents[3] / "artifacts"
    if not output.is_relative_to(artifacts) or output.exists():
        raise ValueError("Use a fresh artifact output directory")
    output.mkdir(parents=True)
    checkpoint = Path(checkpoint).resolve()
    # The explicitly supplied trusted local training state also contains RNG
    # and sampler state. It is never loaded by the paid runtime or its child.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("format") != "oegproc-shared-leaf-field-training-v1":
        raise ValueError("Checkpoint is not the frozen shared leaf field format")
    module, decoder = load_paid_decoder(bundle, expected_manifest_sha256)
    actual_manifest_sha = module.sha(decoder.manifest_path)
    model = field_model.FieldG().cpu().eval()
    model.load_state_dict(state["model_state"], strict=True)
    code_identity = state.get("code_identity", {})
    bound_model = code_identity.get("field_model.py")
    if bound_model is not None and module.sha(field_model.__file__) != bound_model["sha256"]:
        raise ValueError("Reference joint model differs from checkpoint-bound source")
    for name in ("field_numpy.py", "field_scalar.py", "field_scalar_torch.py", "stable_noise.py"):
        bound = code_identity.get(name)
        if bound is not None and module.sha(Path(__file__).with_name(name)) != bound["sha256"]:
            raise ValueError("Checkpoint-bound reference implementation changed: " + name)
    if "protocol" in decoder.manifest and decoder.manifest["protocol"] != state["protocol"]:
        raise ValueError("Checkpoint and paid bundle protocol differ")
    provenance = decoder.manifest.get("provenance", {})
    if "checkpoint" in provenance and provenance["checkpoint"]["sha256"] != module.sha(checkpoint):
        raise ValueError("Paid bundle references another actual checkpoint")
    if "checkpoint_sha256" in provenance and provenance["checkpoint_sha256"] != module.sha(checkpoint):
        raise ValueError("Paid bundle references another checkpoint")

    def array(value):
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

    rows, pages, owner_digests = [], [], {}
    try:
        for key, value in state["model_state"].items():
            if key not in decoder.weights or not np.array_equal(array(value).view(np.uint32), decoder.weights[key].view(np.uint32)):
                raise ValueError("Paid common weights differ from actual checkpoint")
        owner_inputs = state["owner_inputs"]
        if set(owner_inputs) != set(decoder.inputs):
            raise ValueError("Paid nonconstant owner input coverage differs")
        for owner, inputs in decoder.inputs.items():
            for key in ("style", "matrices", "seeds"):
                expected = array(owner_inputs[owner][key])
                if key == "seeds" and (np.any(expected < 0) or np.any(expected > 2**32 - 1)):
                    raise ValueError("Checkpoint seed exceeds actual u32 domain")
                if not np.array_equal(expected, inputs[key]):
                    raise ValueError("Paid style/matrix/seed differs from checkpoint")
        identity = state["dataset_identity"]
        if identity["conditions_manifest"]["sha256"] != module.sha(decoder.conditions.manifest_path):
            raise ValueError("Checkpoint paid conditions manifest differs")
        if identity["constants_packet"]["sha256"] != module.sha(module.safe_file(decoder.root, decoder.manifest["constant_packet"])):
            raise ValueError("Checkpoint constants differ from actual paid packet")
        for material, item in sorted(decoder.materials.items()):
            height, width, _ = item["native_shape"]
            xy = sample_points(item["native_shape"])
            wrapped = xy % [width, height]
            owner = item["owner"]
            mask, values = decoder.constants[owner]
            constant = decoder.conditions.owners[owner]["route"] == "CONST10"
            feature_error = head_error = body_error = leaf_noise_error = 0.
            if constant:
                expected_native = np.broadcast_to(values, (len(xy), 9)).copy()
            else:
                cells, inverse = np.unique(wrapped // 4, axis=0, return_inverse=True)
                anchors = cells * 4
                # Reference scattered anchors use one bounded source-free
                # query each, preserving the reader's16-entry contract.
                conditions = [decoder.conditions.query(material, anchor[None]) for anchor in anchors]
                condition = {key: np.concatenate([row[key] for row in conditions], axis=0)
                             for key in ("root10", "context90")}
                original_inputs = {key: array(value) for key, value in owner_inputs[owner].items()}
                yy, xx = np.mgrid[:4, :4]
                offsets = np.stack((xx.ravel(), yy.ravel()), axis=1)
                leaf_xy = ((anchors[:, None] + offsets[None]) % [width, height]).reshape(-1, 2)
                noise = g_model.noise_features_numpy(original_inputs, item["native_shape"], leaf_xy)
                noise = noise.reshape(len(anchors), 16, 8, 3, 4)
                leaf_noise = np.concatenate((noise[..., :2].reshape(len(anchors), 16, 48),
                                             noise[..., 2:].reshape(len(anchors), 16, 48)), axis=2)
                features = field_model.features_numpy(original_inputs["style"], noise[:, 0], condition["context90"])
                paid_features, paid_leaf_noise = decoder.features(owner, item["native_shape"], anchors, condition["context90"])
                feature_error = float(np.max(np.abs(features - paid_features)))
                leaf_noise_error = float(np.max(np.abs(leaf_noise - paid_leaf_noise)))
                if feature_error != 0 or leaf_noise_error != 0:
                    raise ValueError("Actual field250/native96 noise order or leaf0 body anchor differs")
                with torch.no_grad():
                    head, body = model.forward_head(torch.from_numpy(features), torch.from_numpy(leaf_noise))
                    network, _ = model(torch.from_numpy(features), torch.from_numpy(condition["root10"]),
                                       torch.from_numpy(leaf_noise), torch.from_numpy(mask), torch.from_numpy(values))
                paid_head, paid_body = decoder.math.forward_head(decoder.layers, features, leaf_noise)
                head_error = float(np.max(np.abs(head.numpy() - paid_head)))
                body_error = float(np.max(np.abs(body.numpy() - paid_body)))
                expected_leaves = network.numpy().copy()
                expected_leaves[..., 3:5] = expected_leaves[..., 3:5] * 2 - 1
                expected_leaves[..., mask] = values[mask]
                local = wrapped % 4
                expected_native = expected_leaves[inverse, local[:, 0] + 4 * local[:, 1]]
            actual = decoder.points(material, xy)
            error = float(np.max(np.abs(actual - expected_native)))
            if error > network_atol or head_error > head_atol or body_error > head_atol:
                raise ValueError(f"Actual frozen field Torch/NumPy mismatch material{material}: native={error}, raw={head_error}, body={body_error}")
            if not np.array_equal(actual[:, mask].view(np.uint32), np.broadcast_to(values[mask], actual[:, mask].shape).copy().view(np.uint32)):
                raise ValueError("Native F32 constant bits changed")
            if not np.array_equal(actual, decoder.points(material, wrapped)):
                raise ValueError("Negative/wrapped point decode differs")
            permutation = np.arange(len(xy))[::-1]
            if not np.array_equal(actual[permutation], decoder.points(material, xy[permutation])):
                raise ValueError("Point decode depends on request row ordering")
            for part in np.array_split(np.arange(len(xy)), 5):
                if not np.array_equal(actual[part], decoder.points(material, xy[part])):
                    raise ValueError("Joint leaves depend on request chunk dimensions")
            value_digest = hashlib.sha256(actual.tobytes()).hexdigest()
            if owner in owner_digests and owner_digests[owner] != value_digest:
                raise ValueError("Exact source aliases differ")
            owner_digests[owner] = value_digest
            rows.append({"material": material, "owner": owner, "feature_max_abs": feature_error,
                         "unclamped_head_max_abs": head_error, "body64_max_abs": body_error,
                         "leaf_noise96_max_abs": leaf_noise_error, "native9_max_abs": error,
                         "constants_F32_bits_exact": True, "point_output_sha256": value_digest})
        for material in page_materials:
            first = decoder.bbox(material, -17, -19)
            first_read = dict(decoder.last_read)
            second = decoder.bbox(material, 239, -19)
            second_read = dict(decoder.last_read)
            if not np.array_equal(first[:, -32:], second[:, :32]):
                raise ValueError("Independent full288 pages differ on global32-pixel overlap")
            indices = np.array([0, 1, 1000, 8193, 288**2 - 1])
            point_xy = np.stack((-17 + indices % 288, -19 + indices // 288), axis=1)
            if not np.array_equal(first.reshape(-1, 9)[indices], decoder.points(material, point_xy)):
                raise ValueError("BBox and scattered point requests differ")
            pages.append({"material": material, "overlap_max_abs": 0., "whole_page_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                          "second_page_sha256": hashlib.sha256(second.tobytes()).hexdigest(), "read_receipts": [first_read, second_read]})
        try:
            isolated = independent_paid_only(bundle, actual_manifest_sha, isolation_seconds)
        except subprocess.CalledProcessError as error:
            (output / "isolated_stdout.log").write_text(error.stdout or "", encoding="utf8")
            (output / "isolated_stderr.log").write_text(error.stderr or "", encoding="utf8")
            raise
        expected_hashes = {row["material"]: row["point_output_sha256"] for row in rows}
        if (isolated["torch_loaded"] or isolated["unpaid_attempts"] or len(isolated["rows"]) != len(rows)
                or any(row["sha256"] != expected_hashes[row["material"]] for row in isolated["rows"])):
            raise ValueError("Paid-only isolated cohort decode differs")
        constant_materials = [material for material, item in decoder.materials.items()
                              if decoder.conditions.owners[item["owner"]]["route"] == "CONST10"]
        native_receipt = module.export_native(bundle, output / "native_constant", actual_manifest_sha,
                                              materials=constant_materials, max_seconds=120)
        if native_receipt["status"] != "COMPLETE":
            raise ValueError("Tiny constant native export did not complete")
        report = {"schema": "OEG_SHARED_LEAF_FIELD_PACKET_QUALIFICATION_V1", "status": "ACTUAL_SHARED_LEAF_FIELD_COHORT_NUMERIC_AND_PAID_ONLY_QUALIFIED",
                  "checkpoint": reference(checkpoint), "step": state["step"],
                  "manifest": reference(decoder.manifest_path), "actual_paid_bytes": decoder.total_B,
                  "cohort_logical_texels": 411045888, "cohort_bpp": decoder.total_B * 8 / 411045888,
                  "full_Bistro_encoded": False, "materials": len(rows), "unique_owners": len(owner_digests),
                  "shared_parameters": sum(value.size for value in decoder.weights.values()),
                  "rows": rows, "pages": pages, "independent_paid_only": isolated,
                  "native_constant_receipt": native_receipt, "tolerances": {"native9": network_atol, "head": head_atol},
                  "qualification_source": reference(__file__), "paid_decoder": reference(module.__file__),
                  "reference_field_model": reference(field_model.__file__), "seconds": time.monotonic() - started,
                  "visual_review": "NOT_REVIEWED",
                  "scope": "All60 cohort point/alias/chunk parity and declared whole288 page pairs. Only constant64 native exported. No private view, image, fitting, render, visual verdict, target-rate or production acceptance."}
        field_decode.write_atomic(output / "qualification.json", report)
        return report
    finally:
        decoder.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--page-material", type=int, nargs="+", default=[5, 215])
    parser.add_argument("--network-atol", type=float, default=2e-6)
    parser.add_argument("--head-atol", type=float, default=2e-6)
    parser.add_argument("--isolation-seconds", type=float, default=240)
    args = parser.parse_args()
    result = qualify(args.bundle, args.checkpoint, args.output, args.expected_manifest_sha256,
                     args.page_material, args.network_atol, args.head_atol, args.isolation_seconds)
    print(json.dumps({"status": result["status"], "seconds": result["seconds"],
                      "report": reference(args.output / "qualification.json")}))
