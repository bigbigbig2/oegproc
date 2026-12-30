"""CPU qualification of the exact author PCA core and native bootstrap glue."""
from __future__ import annotations

import argparse
import ast
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import bootstrap
import model
import train


def qualify_original_eight_channel() -> dict:
    source_path = model.HERE / "upstream/train_afntc.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "smart_init_pyramid")
    # Execute only the actual author's initializer, never the trainer/evaluator.
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"torch": torch, "F": F, "AFNTCModel": model._upstream.AFNTCModel}
    exec(compile(module, str(source_path), "exec"), namespace)
    generator = torch.Generator().manual_seed(7137)
    source = torch.rand((1, 8, 1024, 1024), generator=generator) * .9 + .05
    cfg = model._upstream.AFNTCConfig(init_mode="pca", pyr_res=512, pyr_channels=4)
    original = model._upstream.AFNTCModel(cfg)
    random_state = torch.get_rng_state()
    namespace["smart_init_pyramid"](original, source)
    reference = original.pyr.levels[0].detach().clone()
    weights = torch.tensor([1., 1., 1., 1., 1., 1.6, 1.6, 1.])
    flat = source.squeeze(0).reshape(8, -1).T
    pca = bootstrap.fit_common_pca(flat, weights)
    normalized = bootstrap.normalized_components(flat, pca).T.reshape(1, 8, 1024, 1024)
    resized = F.interpolate(normalized[:, :4], size=(512, 512), mode="area").clamp(.03, .97)
    logits = torch.log(resized / (1 - resized))
    torch.set_rng_state(random_state)
    actual = logits + .03 * torch.randn_like(logits)
    error = float((actual - reference).abs().max())
    if error > 2.e-6:
        raise RuntimeError(f"Author eight-channel PCA/logit initialization mismatch: {error}")
    return {
        "status": "PASS_ORIGINAL_EIGHT_CHANNEL_INITIALIZER",
        "author_train_source_sha256": train.sha256(source_path),
        "maximum_logit_error": error, "native_shape": [1024, 1024, 8],
        "original_branch": "smart_init_pyramid init_mode=pca, primary four channels",
    }


def full_area_reference(source, pca: dict, owner: int, config: dict) -> dict:
    native = torch.from_numpy(np.array(source, dtype=np.float32, copy=True))
    target = model.canonical_source_to_network(native)
    del native
    normalized = bootstrap.normalized_components(target, pca).permute(2, 0, 1).unsqueeze(0)
    del target
    result = {}
    generator = torch.Generator().manual_seed(config["seed"] + owner * 1009)
    for name, (stride, components) in bootstrap.ROUTING.items():
        resized = F.interpolate(normalized[:, components],
                                size=(source.shape[0] // stride, source.shape[1] // stride),
                                mode="area").clamp(.03, .97)
        logits = torch.log(resized / (1 - resized))
        result[name] = logits + torch.randn(logits.shape, generator=generator) * config["logit_noise_std"]
    return result


def qualify(manifest: Path, out: Path) -> dict:
    torch.set_num_threads(2)
    started = time.perf_counter()
    config = bootstrap.default_config()
    eight = qualify_original_eight_channel()
    gc.collect()
    declared = json.loads(manifest.read_text(encoding="utf-8"))["materials"]
    selected = [next(row for row in declared if int(row["material"]) == material)
                for material in (10, 215)]
    rows, raw = [], {}
    for item in selected:
        row = {"material": int(item["material"]), "latent_owner": int(item["material"]),
               "source_path": item.get("path", item.get("source_path")),
               "source_sha256": item["sha256"], "native_shape": item["native_shape"]}
        rows.append(row)
        raw[row["latent_owner"]] = bootstrap.source_pool(row, config)
    flat = torch.cat([pool["train_target"] for pool in raw.values()])
    weights = torch.ones(9)
    weights[3:5] = 1.6
    pca = bootstrap.fit_common_pca(flat, weights)
    cases = []
    feature_pieces, target_pieces = [], []
    for row in rows:
        source = np.load(row["source_path"], mmap_mode="r", allow_pickle=False)
        try:
            train.prefetch_source_pages(source, config["cpu_rss_limit_bytes"])
            tiled = bootstrap.initialize_logits(source, pca, row["latent_owner"], config)
            reference = full_area_reference(source, pca, row["latent_owner"], config)
            errors = {name: float((tiled[name] - reference[name]).abs().max()) for name in tiled}
            # These native power-of-two area bins retain identical accumulation
            # order. Permit only small float32 initialization roundoff.
            if any(value > 2.e-6 for value in errors.values()):
                raise RuntimeError(f"Native row-block versus full area mismatch: {errors}")
            pool = raw[row["latent_owner"]]
            with torch.no_grad():
                features = model.sample_features(tiled, pool["diagnostic_uv"][:512])
            feature_pieces.append(features)
            target_pieces.append(pool["diagnostic_target"][:512])
            cases.append({"material": row["material"], "native_shape": row["native_shape"],
                          "source_sha256": row["source_sha256"], "blocked_full_logit_max_error": errors,
                          "feature_std": features.std(0, unbiased=False).tolist(),
                          "cpu_rss_bytes": train.rss_bytes()})
            if train.rss_bytes() > config["cpu_rss_limit_bytes"]:
                raise RuntimeError("Bootstrap CPU qualifier exceeded 3 GiB RSS")
            del tiled, reference, features
        finally:
            source._mmap.close()
            del source
            gc.collect()
    torch.manual_seed(config["seed"])
    decoder = model.build_shared_decoder()
    features = torch.cat(feature_pieces).requires_grad_()
    target = torch.cat(target_pieces)
    prediction = bootstrap.predict_features(decoder, features)
    loss = (prediction - target).square().mean()
    loss.backward()
    gradients = {name: float(parameter.grad.norm()) for name, parameter in decoder.named_parameters()}
    if any(not torch.isfinite(parameter.grad).all() for parameter in decoder.parameters()):
        raise FloatingPointError("Bootstrap shared flow has nonfinite gradients")
    if any(gradients[f"hidden_layers.{index}.weight"] <= 0 for index in range(3)):
        raise RuntimeError("Original shared MLP initializer has a dead hidden gradient path")
    if features.grad is None or float(features.grad.norm()) <= 0:
        raise RuntimeError("Bootstrap features have no gradient path")
    feature_gradient_norm = float(features.grad.norm())
    decoder.zero_grad(set_to_none=True)
    decoder.requires_grad_(False)
    latent_fixture = {"fine": torch.nn.Parameter(torch.zeros(1, 8, 32, 32)),
                      "coarse": torch.nn.Parameter(torch.zeros(1, 4, 8, 8))}
    uv = raw[10]["diagnostic_uv"][:32]
    frozen_prediction = model.decode_points(decoder, latent_fixture, uv, native=False)
    (frozen_prediction - raw[10]["diagnostic_target"][:32]).square().mean().backward()
    if any(parameter.grad is not None for parameter in decoder.parameters()):
        raise RuntimeError("Frozen shared decoder acquired parameter gradients")
    if any(value.grad is None or not torch.isfinite(value.grad).all() for value in latent_fixture.values()):
        raise RuntimeError("Frozen decoder did not propagate finite latent gradients")
    # Frozen phase selection must finish every source at 1331 before Q8.
    tiny = {"materials": [{"material": owner, "latent_owner": owner, "group": owner, "steps": 1330}
                          for owner in (7, 8)], "global_step": 2660, "qat_boundary": 2662, "group_cursor": 0}
    phase_config = {"steps_per_source": 2048, "f32_steps_per_source": 1331, "freeze_shared_decoder": True}
    row, cursor = train.select_owner(tiny, phase_config)
    row["steps"] += 1
    tiny["global_step"] += 1
    tiny["group_cursor"] = cursor
    next_row, _ = train.select_owner(tiny, phase_config)
    if next_row["steps"] != 1330:
        raise RuntimeError("Q8 selection started before every source finished F32")
    next_row["steps"] += 1
    tiny["global_step"] += 1
    q8_row, _ = train.select_owner(tiny, phase_config)
    if q8_row is None or 2048 - q8_row["steps"] != 717:
        raise RuntimeError("Frozen Q8 phase remainder is incorrect")
    report = {
        "status": "PASS_CPU_BOOTSTRAP_QUALIFICATION", "original_eight_channel": eight,
        "actual_native_cases": cases, "mixed_source_gradient_norms": gradients,
        "mixed_feature_gradient_l2": feature_gradient_norm,
        "frozen_gradient_scope": "PASS_LATENT_ONLY_SHARED_PARAMETERS_NONE",
        "frozen_per_source_phase_selection": "PASS_1331_THEN_717",
        "identity": bootstrap.identity(manifest, config),
        "seconds": time.perf_counter() - started,
        "scope": "CPU two-source initializer/area/PCA core/active-gradient/phase qualification only; no full prepare, pretraining, GPU or optical verdict.",
    }
    out = train.output_path(str(out))
    (out / "bootstrap_cpu_qualification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    print(json.dumps(qualify(Path(arguments.manifest).resolve(), Path(arguments.out).resolve()), indent=2))
