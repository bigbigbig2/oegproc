"""CPU-only random-model algebra, paid control and source-free bundle checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import g_decode
import g_packet


def qualify(dataset_manifest, output):
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import g_dataset
    d = g_dataset.read(dataset_manifest)
    coarse = g_dataset.CoarseReader(d["coarse_packet"]["path"])
    owners = [o for o, row in coarse.owners.items() if row["route"] != "CONST9"]
    if len(owners) > 2:
        raise ValueError("Use the qualified tiny10/215 dataset for random bundle qualification")
    rng = np.random.default_rng(20261230)
    state = {key: rng.normal(0, .02 if len(shape) == 4 else .001, shape).astype(np.float32)
             for key, shape in g_decode.state_shapes().items()}
    inputs = {}
    for owner in owners:
        matrices = np.tile(np.eye(2, dtype=np.int16)[None] * 16, (8, 1, 1))
        matrices[0] = np.eye(2, dtype=np.int16)
        matrices[1, 1, 1] = -16
        seeds = rng.integers(0, 2**32, (8, 3), dtype=np.uint32)
        seeds[0, :2] = [0, 2**32-1]
        inputs[owner] = {"style": rng.uniform(-1, 1, 64).astype(np.float32), "matrices": matrices, "seeds": seeds}
    direct_ref = g_packet.build(dataset_manifest, output / "direct", state, inputs,
                                {"kind": "random_untrained_CPU_qualification_only"})
    control_ref = g_packet.build(dataset_manifest, output / "control")
    zero = {key: value.copy() for key, value in state.items()}
    zero["mlp.last_conv.layer.weight"].fill(0)
    zero["mlp.last_conv.layer.bias"].fill(0)
    zero_ref = g_packet.build(dataset_manifest, output / "zero_head", zero, inputs,
                              {"kind": "zero_head_algebra_control_not_training"})
    decoder = g_decode.Decoder(output / "direct", direct_ref["sha256"])
    control = g_decode.Decoder(output / "control", control_ref["sha256"])
    zero_decoder = g_decode.Decoder(output / "zero_head", zero_ref["sha256"])
    owner = owners[0]
    item = decoder.materials[owner]
    height, width, _ = item["native_shape"]
    xy = np.array([[0,0],[-1,-1],[width,height],[width-1,height-1],[-width-19,2*height+7],
                   [3,4],[4,3],[128,256],[1023,-1024]], np.int64)
    try:
        condition = coarse.query(owner, xy)
        features = decoder.features(owner, item["native_shape"], xy, condition["context81"], condition["cell_phase"])
        # Actual original Henzler MLP on CPU, independent from the paid NumPy consumer.
        import torch
        import g_model
        torch.set_num_threads(2)
        reference_noise = g_model.noise_features_numpy(inputs[owner], item["native_shape"], xy)
        reference_features = g_model.features_numpy(inputs[owner]["style"], reference_noise,
                                                     condition["context81"], condition["cell_phase"])
        if not np.array_equal(features, reference_features):
            raise ValueError("Noise/243 feature ordering differs from the original-model adapter")
        original = g_model.DirectG().cpu()
        original.load_state_dict({key: torch.from_numpy(value.copy()) for key, value in state.items()})
        with torch.no_grad():
            expected_head = original.forward_head(torch.from_numpy(features)).numpy()
            expected = original(torch.from_numpy(features), torch.from_numpy(condition["base9"])).numpy()
        head_error = float(np.max(np.abs(decoder._head(features) - expected_head)))
        if head_error > 2e-6:
            raise ValueError(f"Unclamped common MLP head numerical difference {head_error}")
        actual = decoder.points(owner, xy, native=False)
        algebra_error = float(np.max(np.abs(actual - expected)))
        if algebra_error > 2e-6:
            raise ValueError(f"CPU original/NumPy algebra difference exceeds F32 tolerance {algebra_error}")
        if not np.array_equal(zero_decoder.points(owner, xy), control.points(owner, xy)):
            raise ValueError("Zero-head output differs from separately paid coarse-only control")
        wrapped = xy % [width, height]
        if not np.array_equal(decoder.points(owner, xy), decoder.points(owner, wrapped)):
            raise ValueError("Negative integer periodic G reconstruction mismatch")
        constant_materials = [mi for mi, row in decoder.materials.items() if decoder.coarse.owners[row["owner"]]["route"] == "CONST9"]
        for mi in constant_materials:
            if not np.array_equal(decoder.page(mi, -16, -16), control.page(mi, -16, -16)):
                raise ValueError("Paid constant bypass differs or called invalid64-pixel noise")
        first = decoder.page(owner, -16, -16)
        first_read = dict(decoder.last_read)
        second = decoder.page(owner, 240, -16)
        second_read = dict(decoder.last_read)
        if not np.array_equal(first[:, -32:], second[:, :32]):
            raise ValueError("Independent full288 G pages disagree on their global32-pixel overlap")
        if not np.array_equal(first.reshape(-1,9)[[0,1000,8193]], decoder.points(owner,
                np.array([[-16,-16],[-16+1000%288,-16+1000//288],[-16+8193%288,-16+8193//288]], np.int64))):
            raise ValueError("Fixed-row decoder depends on request batch dimensions")
        direct_sample = decoder.points(owner, xy)
        sourcefree_code = r'''
import importlib.util,sys,json,builtins,io,hashlib
from pathlib import Path
root=Path(sys.argv[1]).resolve()
s=importlib.util.spec_from_file_location('paid_g_decode',root/'code/g_decode.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
if 'torch' in sys.modules:raise RuntimeError('Torch loaded by paid decoder')
importer=builtins.__import__
def no_torch(name,*a,**kw):
    if name.split('.')[0]=='torch':raise RuntimeError('Torch forbidden')
    return importer(name,*a,**kw)
builtins.__import__=no_torch
original_open=io.open;attempts=[]
def paid_open(file,*a,**kw):
    if isinstance(file,(str,Path)) and not Path(file).resolve().is_relative_to(root):
        attempts.append(str(file));raise RuntimeError('Unpaid external runtime input')
    return original_open(file,*a,**kw)
io.open=paid_open;builtins.open=paid_open
d=m.Decoder(root)
xy=m.np.array(json.loads(sys.argv[3]),'i8');v=d.points(int(sys.argv[2]),xy)
print(json.dumps(dict(output_sha256=hashlib.sha256(v.tobytes()).hexdigest(),torch_loaded='torch' in sys.modules,unpaid_attempts=attempts,actual_paid_bytes=d.total_B,read=d.last_read)))
d.close()
'''
        isolated = subprocess.run([sys.executable, "-B", "-I", "-c", sourcefree_code,
                                    str(output / "direct"), str(owner), json.dumps(xy.tolist())],
                                   capture_output=True, text=True, timeout=120, check=True)
        isolated_result = json.loads(isolated.stdout)
        if isolated_result["output_sha256"] != hashlib.sha256(direct_sample.tobytes()).hexdigest():
            raise ValueError("Independent paid-only G decode differs")
        if isolated_result["torch_loaded"] or isolated_result["unpaid_attempts"]:
            raise ValueError("Paid-only G decode used forbidden runtime dependencies")
        # Tiny real64 constant export qualifies receipt shape without a large native dump.
        native_receipt = g_decode.export_native(output / "control", output / "native_constant",
                                                 materials=constant_materials, max_seconds=120)
        report = {"status": "ACTUAL_CPU_RANDOM_G_BUNDLE_QUALIFICATION", "direct": direct_ref,
                  "control": control_ref, "zero_head": zero_ref, "model_shared_parameters": sum(v.size for v in state.values()),
                  "feature243_exact": True, "original_torch_CPU_max_abs": algebra_error,
                  "unclamped_head_CPU_max_abs": head_error,
                  "zero_head_control_exact": True, "negative_periodic_exact": True,
                  "constant_bypass_exact": True, "two_full288_overlap_exact": True,
                  "request_batch_parity_exact": True, "read_receipts": [first_read, second_read],
                  "independent_paid_only": isolated_result, "native_constant_receipt": native_receipt,
                  "seconds": time.monotonic() - started,
                  "g_packet": g_packet.reference(g_packet.__file__),
                  "g_decode": g_packet.reference(g_decode.__file__),
                  "qualification_source": g_packet.reference(__file__),
                  "scope": "Random untrained shared model, tiny real10/215 paid coarse subset. No G fitting, GPU, large native export, visual quality or compression gain."}
        (output / "qualification.json").write_bytes(json.dumps(report, indent=2).encode())
    finally:
        decoder.close()
        control.close()
        zero_decoder.close()
        coarse.close()
    return report


def qualify_frozen(checkpoint, direct_bundle, control_bundle, output):
    """Actual frozen model reference parity, all bindings, pages and paid-only IO."""
    import torch
    import g_model
    torch.set_num_threads(2)
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    decoder = g_decode.Decoder(direct_bundle)
    control = g_decode.Decoder(control_bundle)
    original = g_model.DirectG().cpu()
    original.load_state_dict(state["model_state"], strict=True)
    manifest = decoder.manifest
    if manifest["provenance"]["checkpoint_sha256"] != g_packet.sha(checkpoint):
        raise ValueError("Actual frozen checkpoint differs from paid bundle provenance")
    if manifest["protocol"] != state["protocol"] or manifest["materials"] != control.manifest["materials"]:
        raise ValueError("Frozen protocol or control metadata differs")
    if manifest["files"]["coarse9.pak"] != control.manifest["files"]["coarse9.pak"]:
        raise ValueError("G and control do not consume the same paid coarse packet")
    expected_model_sha = state["code_identity"]["g_model.py"]["sha256"]
    if g_packet.sha(g_model.__file__) != expected_model_sha:
        raise ValueError("CPU model reference is not the checkpoint-bound implementation")
    rows = []
    owner_digests = {}
    try:
        for material, item in sorted(decoder.materials.items()):
            height, width, _ = item["native_shape"]
            xy = np.array([[0,0],[-1,-1],[width,height],[width-1,height-1],
                           [-width-17,2*height+3],[width//2,height//2],[4,7],[255,256]], np.int64)
            condition = control.coarse.query(material, xy)
            owner = item["owner"]
            constant = decoder.coarse.owners[owner]["route"] == "CONST9"
            if constant:
                expected_unorm = condition["base9"]
                head_error = feature_error = 0.
            else:
                reference_noise = g_model.noise_features_numpy(state["owner_inputs"][owner], item["native_shape"], xy)
                features = g_model.features_numpy(state["owner_inputs"][owner]["style"], reference_noise,
                                                   condition["context81"], condition["cell_phase"])
                actual_features = decoder.features(owner, item["native_shape"], xy, condition["context81"], condition["cell_phase"])
                feature_error = float(np.max(np.abs(actual_features - features)))
                if feature_error != 0:
                    raise ValueError("Actual frozen feature243 differs")
                with torch.no_grad():
                    expected_head = original.forward_head(torch.from_numpy(features)).numpy()
                    expected_unorm = original(torch.from_numpy(features), torch.from_numpy(condition["base9"])).numpy()
                head_error = float(np.max(np.abs(decoder._head(features) - expected_head)))
            actual = decoder.points(material, xy, native=False)
            error = float(np.max(np.abs(actual - expected_unorm)))
            if error > 2e-6 or head_error > 2e-6:
                raise ValueError(f"Actual frozen Torch/NumPy numerical mismatch material{material}: {error}/{head_error}")
            native = decoder.points(material, xy)
            expected_native = expected_unorm.copy()
            expected_native[:,3:5] = expected_native[:,3:5] * 2 - 1
            if float(np.max(np.abs(native - expected_native))) > 4e-6:
                raise ValueError("Signed-XY native output differs")
            if not np.array_equal(native, decoder.points(material, xy % [width,height])):
                raise ValueError("Actual model negative/wrap query differs")
            with torch.no_grad():
                control_expected = g_model.project_output(torch.from_numpy(condition["base9"])).numpy()
            control_expected[:,3:5] = control_expected[:,3:5] * 2 - 1
            control_error = float(np.max(np.abs(control.points(material, xy) - control_expected)))
            if control_error > 2e-6:
                raise ValueError("Actual full coarse-only control differs from direct base algebra")
            digest = hashlib.sha256(native.tobytes()).hexdigest()
            if owner in owner_digests and owner_digests[owner] != digest:
                raise ValueError("Exact source alias changed under common G")
            owner_digests[owner] = digest
            rows.append({"material": material, "owner": owner, "feature_max_abs": feature_error,
                         "unclamped_head_max_abs": head_error, "UNORM9_max_abs": error,
                         "control_max_abs": control_error, "native_output_sha256": digest})
        pages = []
        for material in (5, 215):
            first = decoder.page(material,-16,-16)
            first_read = dict(decoder.last_read)
            second = decoder.page(material,240,-16)
            second_read = dict(decoder.last_read)
            if not np.array_equal(first[:,-32:], second[:,:32]):
                raise ValueError("Actual frozen full288 overlap differs")
            pages.append({"material": material, "whole_page_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                          "second_page_sha256": hashlib.sha256(second.tobytes()).hexdigest(),
                          "overlap_max_abs": 0., "read_receipts": [first_read,second_read]})
        isolated_code = r'''
import importlib.util,sys,json,builtins,io,hashlib
from pathlib import Path
root=Path(sys.argv[1]).resolve()
spec=importlib.util.spec_from_file_location('paid_decoder',root/'code/g_decode.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
if 'torch' in sys.modules:raise RuntimeError('Torch loaded')
original_import=builtins.__import__
def guard_import(name,*a,**kw):
    if name.split('.')[0]=='torch':raise RuntimeError('Torch denied')
    return original_import(name,*a,**kw)
builtins.__import__=guard_import
original_open=io.open;attempts=[]
def paid_only(file,*a,**kw):
    if isinstance(file,(str,Path)) and not Path(file).resolve().is_relative_to(root):
        attempts.append(str(file));raise RuntimeError('Unpaid file denied')
    return original_open(file,*a,**kw)
io.open=paid_only;builtins.open=paid_only
d=m.Decoder(root);rows=[]
for material,item in sorted(d.materials.items()):
    h,w,_=item['native_shape'];xy=m.np.array([[0,0],[-1,-1],[w,h],[w-1,h-1],[-w-17,2*h+3],[w//2,h//2],[4,7],[255,256]],'i8')
    value=d.points(material,xy);rows.append(dict(material=material,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
print(json.dumps(dict(rows=rows,torch_loaded='torch' in sys.modules,unpaid_attempts=attempts,actual_paid_bytes=d.total_B)))
d.close()
'''
        isolated = subprocess.run([sys.executable,"-B","-I","-c",isolated_code,str(Path(direct_bundle).resolve())],
                                   capture_output=True,text=True,check=True,timeout=240)
        sourcefree = json.loads(isolated.stdout)
        expected_hashes = {r["material"]:r["native_output_sha256"] for r in rows}
        if sourcefree["torch_loaded"] or sourcefree["unpaid_attempts"] or any(
                r["sha256"] != expected_hashes[r["material"]] for r in sourcefree["rows"]):
            raise ValueError("Actual full-cohort source-free decode differs")
        native_receipt = g_decode.export_native(direct_bundle,output/"native_constant",materials=[10],max_seconds=120)
        report = {"status":"ACTUAL_FROZEN_G_FULL_COHORT_NUMERIC_CHAIN_QUALIFIED",
                  "checkpoint":g_packet.reference(checkpoint),"step":state["step"],
                  "direct_manifest":g_packet.reference(Path(direct_bundle)/"manifest.json"),
                  "control_manifest":g_packet.reference(Path(control_bundle)/"manifest.json"),
                  "direct_paid_B":decoder.total_B,"control_paid_B":control.total_B,
                  "materials":len(rows),"unique_owners":len(owner_digests),"rows":rows,"pages":pages,
                  "independent_paid_only":sourcefree,"native_constant_receipt":native_receipt,
                  "seconds":time.monotonic()-started,
                  "g_packet":g_packet.reference(g_packet.__file__),"g_decode":g_packet.reference(g_decode.__file__),
                  "qualification_source":g_packet.reference(__file__),
                  "scope":f"Actual frozen model at draw {state['step']}. Full60 binding/point parity; full288 pairs only5/215; only64 constant native exported. No quality decision, GPU, Mip/BC/Halo product claim or low-rate scan."}
        (output/"qualification.json").write_bytes(json.dumps(report,indent=2).encode())
    finally:
        decoder.close()
        control.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--frozen-checkpoint", type=Path)
    parser.add_argument("--direct-bundle", type=Path)
    parser.add_argument("--control-bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.frozen_checkpoint is not None:
        if args.direct_bundle is None or args.control_bundle is None:
            raise ValueError("Frozen qualification needs both actual paid bundles")
        report=qualify_frozen(args.frozen_checkpoint,args.direct_bundle,args.control_bundle,args.output)
        print(json.dumps({"status":report["status"],"seconds":report["seconds"],"materials":report["materials"]}))
    else:
        if args.dataset_manifest is None:
            raise ValueError("Random tiny qualification needs its dataset manifest")
        report = qualify(args.dataset_manifest, args.output)
        print(json.dumps({"status": report["status"], "seconds": report["seconds"], "direct": report["direct"],
                          "control": report["control"], "CPU_algebra_max_abs": report["original_torch_CPU_max_abs"]}))
