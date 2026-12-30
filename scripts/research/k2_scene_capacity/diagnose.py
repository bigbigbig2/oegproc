"""CPU-only simultaneous source diagnostic of a frozen shared checkpoint.

Replays each owner's original source-validation seed/points using the latest
common decoder and its paid latent shard. This is an optimization diagnostic,
with no visual qualification, evaluator input, optimization step or GPU use.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

import train
from model import build_shared_decoder, decode_points

CHANNELS = ["sRGB_R", "sRGB_G", "sRGB_B", "physical_GL_Nx_UNORM",
            "physical_GL_Ny_UNORM", "AO", "roughness", "metallic", "Aux"]


def summary(values: torch.Tensor) -> dict:
    detached = values.detach()
    return {
        "mean": detached.mean(0).tolist(),
        "std": detached.std(0, unbiased=False).tolist(),
        "min": detached.amin(0).tolist(), "max": detached.amax(0).tolist(),
    }


def diagnose_source(state: dict, row: dict, decoder, checkpoint_directory: Path) -> dict:
    started = time.perf_counter()
    if row["latent_shard"] is None:
        return {"material": row["material"], "owner": row["latent_owner"],
                "status": "NOT_YET_INITIALIZED", "source_steps": row["steps"]}
    old = row.get("last_source_validation")
    if old is None:
        raise ValueError("Initialized source has no previous validation record")
    timings = {}
    shard = train.load_latent_shard(row, checkpoint_directory, state["config"], timings)
    logits = shard["latent_logits"]
    # Adam is irrelevant to a frozen forward/gradient diagnostic. Release it
    # before mapping the source and allocating sampled feature intermediates.
    shard.pop("optimizer_state", None)
    del shard
    gc.collect()
    source_path = Path(row["source_path"])
    checked_at = time.perf_counter()
    digest = train.sha256(source_path)
    timings["source_sha256_seconds"] = time.perf_counter() - checked_at
    if digest != row["source_sha256"]:
        raise ValueError(f"Declared source changed for material {row['material']}")
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    try:
        if list(source.shape) != row["native_shape"] or source.dtype != np.float32:
            raise ValueError("Native source shape/dtype changed")
        timings.update(train.prefetch_source_pages(source, 3 * train.GIB))
        if train.rss_bytes() > 3 * train.GIB:
            raise RuntimeError("Diagnostic CPU RSS exceeds 3 GiB")
        generator = torch.Generator().manual_seed(state["config"]["seed"] + row["latent_owner"])
        count = int(old["samples"])
        uv, target = train.source_batch(source, count, generator, torch.device("cpu"))
        recorded = {}
        handles = []

        def capture_input(module, arguments):
            recorded["inputs"] = arguments[0].detach()

        def capture_output(module, arguments, value):
            recorded["raw_output"] = value

        handles.append(decoder.register_forward_pre_hook(capture_input))
        handles.append(decoder.out_layer.register_forward_hook(capture_output))
        for index, layer in enumerate(decoder.hidden_layers):
            def capture_hidden(module, arguments, value, index=index):
                recorded[f"hidden_{index}"] = value.detach()
            handles.append(layer.register_forward_hook(capture_hidden))
        measured_at = time.perf_counter()
        try:
            prediction = decode_points(decoder, logits, uv, bool(state["quantized"]), native=False)
        finally:
            for handle in handles:
                handle.remove()
        channel_mse = (prediction - target).square().mean(0)
        if not torch.isfinite(channel_mse).all():
            raise FloatingPointError("Simultaneous source diagnostic is nonfinite")
        current = channel_mse.detach().tolist()
        previous = [float(value) for value in old["channel_mse"]]
        raw = recorded["raw_output"]
        probability = torch.sigmoid(raw.detach())
        named_parameters = list(decoder.named_parameters())
        gradient_rows = []
        for index, name in enumerate(CHANNELS):
            gradients = torch.autograd.grad(
                channel_mse[index], (raw, *(parameter for _, parameter in named_parameters)),
                retain_graph=index != len(CHANNELS) - 1,
            )
            if any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise FloatingPointError("Nonfinite per-channel diagnostic gradient")
            parameters = gradients[1:]
            norm = math.sqrt(sum(float(gradient.detach().double().square().sum())
                                 for gradient in parameters))
            by_name = dict(zip((name for name, _ in named_parameters), parameters))
            gradient_rows.append({
                "channel": name, "shared_parameter_gradient_l2": norm,
                "raw_output_gradient_abs_mean": gradients[0].detach().abs().mean(0).tolist(),
                "raw_output_gradient_sum": gradients[0].detach().sum(0).tolist(),
                "output_bias_gradient": by_name["out_layer.bias"].detach().tolist(),
            })
        timings["forward_and_nine_channel_gradients_seconds"] = time.perf_counter() - measured_at
        hidden = []
        for index in range(len(decoder.hidden_layers)):
            values = recorded[f"hidden_{index}"]
            hidden.append({
                "layer": index, "preactivation_mean": float(values.mean()),
                "preactivation_std": float(values.std(unbiased=False)),
                "preactivation_max_abs": float(values.abs().max()),
                "nonpositive_fraction_before_relu": float((values <= 0).float().mean()),
            })
        return {
            "material": row["material"], "owner": row["latent_owner"],
            "status": "SIMULTANEOUS_SOURCE_DIAGNOSTIC_COMPLETE",
            "source_steps": row["steps"], "source_sha256": digest,
            "latent_shard": row["latent_shard"], "samples": count,
            "sample_seed": state["config"]["seed"] + row["latent_owner"],
            "previous_validation_global_step": old["global_step"],
            "latest_shared_decoder_global_step": state["global_step"],
            "previous_channel_mse": previous, "current_channel_mse": current,
            "channel_mse_change": [new - old for new, old in zip(current, previous)],
            "channel_mse_ratio": [new / old if old != 0 else None for new, old in zip(current, previous)],
            "prediction": summary(prediction), "target": summary(target),
            "raw_output_logits": summary(raw),
            "raw_sigmoid_below_1e-4_fraction": (probability < 1e-4).float().mean(0).tolist(),
            "raw_sigmoid_above_1_minus_1e-4_fraction": (probability > 1 - 1e-4).float().mean(0).tolist(),
            "sigmoid_derivative_mean": (probability * (1 - probability)).mean(0).tolist(),
            "sampled_feature_and_condition": summary(recorded["inputs"]),
            "hidden_preactivations": hidden, "per_channel_gradients": gradient_rows,
            "cpu_rss_bytes": train.rss_bytes(), "seconds": time.perf_counter() - started,
            "timings": timings,
            "comparison_scope": "Same source points and unchanged latent, latest shared model versus earlier shared-model validation. Backend CPU/CUDA roundoff is also present.",
        }
    finally:
        source._mmap.close()
        del source, logits
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--materials", default="5,215,207,15,51,36")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = Path(arguments.checkpoint).resolve()
    output = Path(arguments.out).resolve()
    train.output_path(str(output.parent))
    if output.exists():
        raise ValueError("Diagnostic evidence already exists; use a new explicit output filename")
    checkpoint_sha = train.sha256(checkpoint)
    state = train.load_global(checkpoint)
    for name, expected in state["identity"]["source_code_sha256"].items():
        if train.sha256(train.HERE / name) != expected:
            raise ValueError(f"Checkpoint source implementation changed: {name}")
    decoder = build_shared_decoder().cpu()
    decoder.load_state_dict(state["shared_state_dict"])
    decoder.eval()
    requested = [int(value) for value in arguments.materials.split(",")]
    rows = {int(row["material"]): row for row in state["materials"]}
    started = time.perf_counter()
    results = []
    for material in requested:
        if material not in rows:
            raise ValueError(f"Requested material {material} is outside the frozen source roster")
        row = diagnose_source(state, rows[material], decoder, checkpoint.parent)
        results.append(row)
        print(json.dumps({"material": material, "status": row["status"],
                          "mse_current": row.get("current_channel_mse"),
                          "mse_previous": row.get("previous_channel_mse"),
                          "cpu_rss_bytes": row.get("cpu_rss_bytes")}), flush=True)
    if train.sha256(checkpoint) != checkpoint_sha:
        raise RuntimeError("Shared checkpoint changed during simultaneous diagnostic")
    report = {
        "format": "OEG_SCENE_CAPACITY_SIMULTANEOUS_SOURCE_DIAGNOSTIC_V1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
        "diagnostic_source_sha256": train.sha256(Path(__file__)),
        "protocol_identity": {key: state["identity"][key]
                                for key in ("protocol_commit", "protocol_sha256")},
        "global_step": state["global_step"], "quantized": state["quantized"],
        "channels": CHANNELS, "device": "cpu", "cpu_threads": 2,
        "seconds": time.perf_counter() - started, "results": results,
        "scope": "Frozen simultaneous source-side optimization diagnostic only. No optimization/GPU, renderer, private views or visual/product verdict. Saturation counts and MSE are continuous diagnostics.",
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output)
    print(json.dumps({"report": str(output), "sha256": train.sha256(output),
                      "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
