"""Scene-common AFNTC PCA initialization and fixed-pool shared pretraining.

Partial faithful port of MIT AFNTC smart_init_pyramid, fixed upstream
b59e5f8e57533a9364c2802467d243210a0dd8ee. The original SVD, quantiles,
normalization/clamp, area and noisy-logit formulas are retained. Explicit
adaptations are scene-common coordinates, canonical nine fields, rectangular
native sources and PC routing to the existing 8/4 latent grids. No upstream
trainer entry point or evaluator is imported.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

import train
from model import (
    HERE, build_shared_decoder, canonical_source_to_network, native_to_network,
    network_to_native, sample_features,
)

PROTOCOL_COMMIT = "5fb0ca8"
FORMAT = "oegproc-scene-capacity-bootstrap-v1"
EXPECTED_MANIFEST_SHA = "e6a4ce0b60a9922faf9860c6bf78ff411c93ebce14821d0df97050d05312e233"
POOL_FORMAT = "oegproc-scene-capacity-source-pool-v1"
RAW_POOL_FORMAT = "oegproc-scene-capacity-raw-source-pool-v1"
ROUTING = {"fine": (2, [0, 1, 2, 3, 4, 5, 6, 7]),
           "coarse": (8, [8, 0, 1, 2])}


def default_config() -> dict:
    return {
        "seed": 20261230, "train_points_per_owner": 40960,
        "diagnostic_points_per_owner": 2048, "pca_subsample_stride": 16,
        "normal_weight": 1.6, "quantiles": [.005, .995],
        "initial_clamp": [.03, .97], "range_floor": 1.e-4,
        "logit_noise_std": .03, "row_block": 64,
        "pretrain_steps": 5000, "pretrain_batch": 8192,
        "pretrain_lr": .008, "pretrain_eta_min": 2.e-4, "gradient_clip": 2.,
        "minimum_free_bytes": 40 * train.GIB, "checkpoint_quota_bytes": 24 * train.GIB,
        "cpu_rss_limit_bytes": 3 * train.GIB, "gpu_active_limit_bytes": 5 * train.GIB,
        "scope": "Scene-common PCA, fixed source feature pools, one shared MLP, no quality verdict",
    }


def identity(manifest: Path, config: dict) -> dict:
    manifest_sha = train.sha256(manifest)
    if manifest_sha != EXPECTED_MANIFEST_SHA:
        raise ValueError("Bootstrap requires the exact frozen full-scene source manifest")
    commit = subprocess.check_output(
        ["git", "rev-parse", PROTOCOL_COMMIT], cwd=train.ROOT, timeout=15,
    ).decode("ascii").strip()
    blob = subprocess.check_output(
        ["git", "show", f"{commit}:docs/research/20261230-k2-scene-capacity.md"],
        cwd=train.ROOT, timeout=15,
    )
    names = ["bootstrap.py", "bootstrap_qualification.py", "train.py", "model.py",
             "upstream/afntc_codec.py", "upstream/train_afntc.py", "upstream/LICENSE"]
    return {
        "protocol_commit": commit, "protocol_sha256": hashlib.sha256(blob).hexdigest(),
        "manifest_sha256": manifest_sha, "config": config,
        "source_code_sha256": {name: train.sha256(HERE / name) for name in names},
        "torch": str(torch.__version__), "numpy": str(np.__version__),
    }


def identity_digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def atomic_save(path: Path, value: dict, config: dict) -> None:
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    def tensor_bytes(item):
        if isinstance(item, torch.Tensor):
            return item.numel() * item.element_size()
        if isinstance(item, dict):
            return sum(tensor_bytes(child) for child in item.values())
        if isinstance(item, (list, tuple)):
            return sum(tensor_bytes(child) for child in item)
        return 0
    train.check_resources(root, config, tensor_bytes(value) + 1024 ** 2)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def reference(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": train.sha256(path),
            "bytes": path.stat().st_size}


def load_reference(ref: dict, root: Path) -> dict:
    path = Path(ref["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Bootstrap reference escaped its bound artifact directory")
    if path.stat().st_size != ref["bytes"] or train.sha256(path) != ref["sha256"]:
        raise ValueError(f"Bootstrap reference size/SHA changed: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def source_pool(row: dict, config: dict) -> dict:
    source_path = Path(row["source_path"])
    if train.sha256(source_path) != row["source_sha256"]:
        raise ValueError("Declared source changed before pool construction")
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    try:
        train.prefetch_source_pages(source, config["cpu_rss_limit_bytes"])
        training_rng = torch.Generator().manual_seed(config["seed"] + 100000 + row["latent_owner"] * 101)
        diagnostic_rng = torch.Generator().manual_seed(config["seed"] + row["latent_owner"])
        uv, target = train.source_batch(source, config["train_points_per_owner"], training_rng, torch.device("cpu"))
        diagnostic_uv, diagnostic_target = train.source_batch(
            source, config["diagnostic_points_per_owner"], diagnostic_rng, torch.device("cpu"),
        )
        return {
            "format": RAW_POOL_FORMAT, "owner": row["latent_owner"],
            "source_sha256": row["source_sha256"], "native_shape": row["native_shape"],
            "train_uv": uv, "train_target": target,
            "diagnostic_uv": diagnostic_uv, "diagnostic_target": diagnostic_target,
        }
    finally:
        source._mmap.close()


def fit_common_pca(flat: torch.Tensor, weights: torch.Tensor, stride: int = 16) -> dict:
    """Author PCA core, generalized only in channel count and scene scope."""
    if flat.ndim != 2 or weights.shape != (flat.shape[1],):
        raise ValueError("PCA expects [N,C] targets and [C] common weights")
    sub = flat[::stride]
    mean = sub.mean(dim=0, keepdim=True)
    xc = (sub - mean) * weights
    _, _, vt = torch.linalg.svd(xc, full_matrices=False)
    proj_all = ((flat - mean) * weights) @ vt.T
    lo = torch.quantile(proj_all[::stride], .005, dim=0, keepdim=True)
    hi = torch.quantile(proj_all[::stride], .995, dim=0, keepdim=True)
    return {"mean": mean, "weights": weights, "basis": vt, "lo": lo, "hi": hi}


def normalized_components(target: torch.Tensor, pca: dict) -> torch.Tensor:
    shape = target.shape
    flat = target.reshape(-1, shape[-1])
    projected = ((flat - pca["mean"]) * pca["weights"]) @ pca["basis"].T
    normalized = ((projected - pca["lo"]) / (pca["hi"] - pca["lo"]).clamp(min=1.e-4)).clamp(.03, .97)
    return normalized.reshape(shape)


def initialize_logits(source, pca: dict, owner: int, config: dict) -> dict:
    """Native row blocks, author area averaging and author noisy logit init."""
    height, width, channels = source.shape
    if channels != 9 or height % 8 or width % 8 or config["row_block"] % 8:
        raise ValueError("The frozen native bootstrap roster requires dimensions/block divisible by eight")
    logits = {name: torch.empty((1, len(components), height // stride, width // stride))
              for name, (stride, components) in ROUTING.items()}
    for top in range(0, height, config["row_block"]):
        bottom = min(top + config["row_block"], height)
        native = torch.from_numpy(np.array(source[top:bottom], dtype=np.float32, copy=True))
        target = canonical_source_to_network(native)
        normalized = normalized_components(target, pca).permute(2, 0, 1).unsqueeze(0)
        for name, (stride, components) in ROUTING.items():
            resized = F.interpolate(normalized[:, components],
                                    size=((bottom - top) // stride, width // stride), mode="area")
            resized = resized.clamp(.03, .97)
            logits[name][:, :, top // stride:bottom // stride] = torch.log(resized / (1. - resized))
        del native, target, normalized, resized
        if train.rss_bytes() > config["cpu_rss_limit_bytes"]:
            raise RuntimeError("Bootstrap row initialization exceeded CPU RSS budget")
    generator = torch.Generator().manual_seed(config["seed"] + owner * 1009)
    for name in ROUTING:
        logits[name].add_(torch.randn(logits[name].shape, generator=generator) * config["logit_noise_std"])
    return logits


def canonical_rows(state: dict) -> list[dict]:
    return [row for row in state["materials"] if row["material"] == row["latent_owner"]]


def verify_pool(pool: dict, row: dict, binding: str, final: bool) -> None:
    expected = {
        "format": POOL_FORMAT if final else RAW_POOL_FORMAT, "owner": row["latent_owner"],
        "source_sha256": row["source_sha256"], "native_shape": row["native_shape"],
        "binding_identity_sha256": binding,
    }
    if any(pool.get(key) != value for key, value in expected.items()):
        raise ValueError("Source pool identity does not match its bound owner")


def prepare(arguments) -> None:
    out = train.output_path(arguments.out)
    config = default_config()
    manifest = Path(arguments.manifest).resolve()
    current_identity = identity(manifest, config)
    binding = identity_digest(current_identity)
    deadline = time.perf_counter() + arguments.max_seconds
    with train.writer_lock(out):
        rows, owners = train.read_sources(manifest)
        if len(rows) != 60 or len(owners) != 58:
            raise ValueError("Frozen bootstrap roster must contain 60 materials and 58 exact sources")
        latest = out / "prepare_latest.pt"
        if arguments.resume:
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["identity"] != current_identity:
                raise ValueError("Bootstrap prepare source/config/code/protocol identity mismatch")
        else:
            if latest.exists():
                raise ValueError("Existing bootstrap preparation requires --resume")
            state = {"format": FORMAT, "identity": current_identity, "config": config,
                     "materials": rows, "raw_pools": {}, "pools": {}, "pca": None,
                     "prepare_complete": False, "binding_identity_sha256": binding}
            atomic_save(latest, state, config)
        completed_this_chunk = 0
        for row in canonical_rows(state):
            owner = str(row["latent_owner"])
            if owner in state["raw_pools"]:
                continue
            if time.perf_counter() >= deadline or completed_this_chunk >= arguments.max_owners:
                return
            started = time.perf_counter()
            pool = source_pool(row, config)
            pool["binding_identity_sha256"] = binding
            path = out / "raw_pools" / f"owner_{owner}.pt"
            atomic_save(path, pool, config)
            state["raw_pools"][owner] = reference(path)
            atomic_save(latest, state, config)
            train.emit(out, "BOOTSTRAP_RAW_POOL_COMMITTED", owner=owner, seconds=time.perf_counter() - started)
            completed_this_chunk += 1
            del pool
        if state["pca"] is None:
            pieces = []
            for row in canonical_rows(state):
                pool = load_reference(state["raw_pools"][str(row["latent_owner"])], out)
                verify_pool(pool, row, binding, False)
                pieces.append(pool["train_target"])
            flat = torch.cat(pieces)
            weights = torch.ones(9)
            weights[3:5] = config["normal_weight"]
            state["pca"] = fit_common_pca(flat, weights, config["pca_subsample_stride"])
            atomic_save(latest, state, config)
            del pieces, flat, pool
            gc.collect()
        for row in canonical_rows(state):
            owner = str(row["latent_owner"])
            if row["latent_shard"] is not None:
                continue
            if time.perf_counter() >= deadline or completed_this_chunk >= arguments.max_owners:
                return
            started = time.perf_counter()
            path = Path(row["source_path"])
            if train.sha256(path) != row["source_sha256"]:
                raise ValueError("Native source changed before PCA initialization")
            source = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                train.prefetch_source_pages(source, config["cpu_rss_limit_bytes"])
                logits = initialize_logits(source, state["pca"], row["latent_owner"], config)
            finally:
                source._mmap.close()
            shard = {"format": "oegproc-scene-capacity-latent-v1",
                     "owner": row["latent_owner"], "native_shape": row["native_shape"],
                     "source_sha256": row["source_sha256"], "steps": 0,
                     "binding_identity_sha256": binding, "latent_logits": logits, "optimizer_state": None}
            shard_path = out / "shards" / f"owner_{owner}_init.pt"
            atomic_save(shard_path, shard, config)
            shard_ref = reference(shard_path)
            pool = load_reference(state["raw_pools"][owner], out)
            verify_pool(pool, row, binding, False)
            with torch.no_grad():
                pool["train_features"] = sample_features(logits, pool["train_uv"])
                pool["diagnostic_features"] = sample_features(logits, pool["diagnostic_uv"])
            pool["format"] = POOL_FORMAT
            pool_path = out / "pools" / f"owner_{owner}.pt"
            atomic_save(pool_path, pool, config)
            state["pools"][owner] = reference(pool_path)
            for member in state["materials"]:
                if member["latent_owner"] == row["latent_owner"]:
                    member["latent_shard"] = shard_ref
            atomic_save(latest, state, config)
            train.emit(out, "BOOTSTRAP_OWNER_INITIALIZED", owner=owner,
                       seconds=time.perf_counter() - started, shard_bytes=shard_ref["bytes"],
                       feature_std=pool["train_features"].std(0, unbiased=False).tolist())
            completed_this_chunk += 1
            del logits, shard, pool
            gc.collect()
        state["prepare_complete"] = True
        atomic_save(latest, state, config)
        atomic_save(out / "prepared.pt", state, config)
        train.emit(out, "BOOTSTRAP_PREPARE_COMPLETE", materials=len(state["materials"]),
                   owners=len(canonical_rows(state)), checkpoint=str(out / "prepared.pt"))


def predict_features(decoder, features: torch.Tensor) -> torch.Tensor:
    condition = features.new_zeros((features.shape[0], 3))
    raw = decoder(torch.cat([features, condition], dim=1), condition)
    return native_to_network(network_to_native(raw))


def balanced_batch(pools: dict, groups: dict, batch: int, generator: torch.Generator):
    features, targets = [], []
    keys = list(groups)
    assignment = torch.randint(len(keys), (batch,), generator=generator)
    for group_index, key in enumerate(keys):
        count = int((assignment == group_index).sum())
        owners = groups[key]
        chosen = torch.randint(len(owners), (count,), generator=generator)
        for owner_index, owner in enumerate(owners):
            owner_count = int((chosen == owner_index).sum())
            if not owner_count:
                continue
            pool = pools[owner]
            rows = torch.randint(len(pool["train_target"]), (owner_count,), generator=generator)
            features.append(pool["train_features"][rows])
            targets.append(pool["train_target"][rows])
    permutation = torch.randperm(batch, generator=generator)
    return torch.cat(features)[permutation], torch.cat(targets)[permutation]


def simultaneous_pool_diagnostic(decoder, pools: dict, device) -> dict:
    results = {}
    with torch.no_grad():
        for owner, pool in pools.items():
            features = pool["diagnostic_features"].to(device)
            target = pool["diagnostic_target"].to(device)
            prediction = predict_features(decoder, features)
            results[owner] = {
                "channel_mse": (prediction - target).square().mean(0).cpu().tolist(),
                "output_std": prediction.std(0, unbiased=False).cpu().tolist(),
                "feature_std": features.std(0, unbiased=False).cpu().tolist(),
                "samples": len(target),
            }
    return results


def verify_prepared(state: dict, manifest: Path, root: Path) -> None:
    if state.get("format") != FORMAT or not state.get("prepare_complete"):
        raise ValueError("Bootstrap preparation is incomplete or has wrong format")
    if state["identity"] != identity(manifest, state["config"]):
        raise ValueError("Bootstrap protocol/input/config/source-code identity changed")
    if state["config"] != default_config() or state["binding_identity_sha256"] != identity_digest(state["identity"]):
        raise ValueError("Bootstrap configuration/binding differs from frozen solve design")
    declared = json.loads(manifest.read_text(encoding="utf-8"))["materials"]
    expected = {int(row["material"]): row for row in declared}
    if set(expected) != {row["material"] for row in state["materials"]}:
        raise ValueError("Bootstrap omitted or added a declared material")
    canonical = {}
    ownership = {}
    for original in declared:
        key = (original["sha256"], tuple(original["native_shape"]))
        owner = canonical.setdefault(key, int(original["material"]))
        ownership[int(original["material"])] = owner
    if len(expected) != 60 or len(canonical) != 58:
        raise ValueError("Frozen bootstrap source roster size changed")
    for row in state["materials"]:
        original = expected[row["material"]]
        path = Path(original.get("path", original.get("source_path", ""))).resolve()
        if (row["native_shape"] != original["native_shape"]
                or row["source_sha256"] != original["sha256"]
                or Path(row["source_path"]).resolve() != path
                or row["latent_owner"] != ownership[row["material"]]):
            raise ValueError("Bootstrap material input binding mismatch")
        if row["latent_shard"] is None:
            raise ValueError("Bootstrap material is missing initialized latent")
        shard_path = Path(row["latent_shard"]["path"]).resolve()
        if not shard_path.is_relative_to((root / "shards").resolve()):
            raise ValueError("Bootstrap latent reference is outside its bound shard root")


def save_pretrain(out: Path, state: dict, config: dict) -> None:
    latest = out / "latest.pt"
    staged = out / "next.pt"
    atomic_save(staged, state, config)
    if latest.exists():
        previous = out / "previous.pt"
        # Immutable latent/pool references are shared by these small manifests.
        os.replace(latest, previous)
    os.replace(staged, latest)


def pretrain(arguments) -> None:
    out = train.output_path(arguments.out)
    manifest = Path(arguments.manifest).resolve()
    prepared_path = Path(arguments.prepared).resolve()
    root = prepared_path.parent
    prepared = torch.load(prepared_path, map_location="cpu", weights_only=True)
    verify_prepared(prepared, manifest, root)
    config = prepared["config"]
    binding = prepared["binding_identity_sha256"]
    pools, groups = {}, {}
    for row in canonical_rows(prepared):
        owner = str(row["latent_owner"])
        pool = load_reference(prepared["pools"][owner], root)
        verify_pool(pool, row, binding, True)
        pools[owner] = pool
        groups.setdefault(str(row["group"]), []).append(owner)
    train.check_resources(out, config)
    with train.writer_lock(out):
        if arguments.resume:
            latest = out / "latest.pt"
            if not latest.exists():
                latest = out / "previous.pt"
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["identity"] != prepared["identity"] or state["prepared_sha256"] != train.sha256(prepared_path):
                raise ValueError("Shared pretrain resume identity mismatch")
        else:
            if (out / "latest.pt").exists() or (out / "previous.pt").exists():
                raise ValueError("Existing common pretraining requires --resume")
            torch.manual_seed(config["seed"])
            decoder = build_shared_decoder()
            state = dict(prepared)
            state.update({
                "bootstrap_root": str(root.resolve()),
                "prepared_path": str(prepared_path), "prepared_sha256": train.sha256(prepared_path),
                "pretrain_step": 0, "pretrain_complete": False,
                "shared_state_dict": train.cpu_tree(decoder.state_dict()),
                "shared_optimizer_state": None, "scheduler_state": None,
                "rng_state": torch.Generator().manual_seed(config["seed"] + 9181).get_state(),
            })
            del decoder
            save_pretrain(out, state, config)
        from oegproc.bc_tail import gpu_lock
        with gpu_lock("oegproc-k2-capacity-shared-bootstrap", timeout_sec=2):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable for common MLP pretraining")
            free, total = torch.cuda.mem_get_info()
            if free < 2 * train.GIB:
                raise RuntimeError("Physical GPU free memory below 2 GiB")
            torch.cuda.set_per_process_memory_fraction(min(config["gpu_active_limit_bytes"] / total, 1.))
            decoder = build_shared_decoder().cuda()
            decoder.load_state_dict(state["shared_state_dict"])
            optimizer = torch.optim.Adam(decoder.parameters(), lr=config["pretrain_lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config["pretrain_steps"], eta_min=config["pretrain_eta_min"],
            )
            if state["shared_optimizer_state"] is not None:
                optimizer.load_state_dict(state["shared_optimizer_state"])
                scheduler.load_state_dict(state["scheduler_state"])
            generator = torch.Generator()
            generator.set_state(state["rng_state"])
            deadline = time.perf_counter() + arguments.max_seconds
            executed = 0
            hidden = {}
            handles = []
            for index, layer in enumerate(decoder.hidden_layers):
                def capture(module, inputs, output, index=index):
                    hidden[index] = output.detach()
                handles.append(layer.register_forward_hook(capture))
            try:
                while state["pretrain_step"] < config["pretrain_steps"] and executed < arguments.max_steps:
                    if time.perf_counter() >= deadline or (out / "STOP").exists():
                        break
                    train.check_resources(out, config)
                    features, target = balanced_batch(pools, groups, config["pretrain_batch"], generator)
                    features, target = features.cuda(), target.cuda()
                    optimizer.zero_grad(set_to_none=True)
                    prediction = predict_features(decoder, features)
                    loss = (prediction - target).square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite common-pool pretrain loss")
                    loss.backward()
                    gradients = [parameter.grad for parameter in decoder.parameters()]
                    if any(value is None or not torch.isfinite(value).all() for value in gradients):
                        raise FloatingPointError("Invalid common decoder gradients")
                    if any(bool((value <= 0).all()) for value in hidden.values()):
                        raise RuntimeError("A complete hidden ReLU layer died on the mixed source batch")
                    gradient_norms = {name: float(parameter.grad.norm()) for name, parameter in decoder.named_parameters()}
                    hidden_positive = {str(key): float((value > 0).float().mean())
                                       for key, value in hidden.items()}
                    torch.nn.utils.clip_grad_norm_(decoder.parameters(), config["gradient_clip"])
                    optimizer.step()
                    scheduler.step()
                    state["pretrain_step"] += 1
                    executed += 1
                    if torch.cuda.memory_allocated() > config["gpu_active_limit_bytes"]:
                        raise RuntimeError("Common pretrain exceeded GPU active budget")
                    if state["pretrain_step"] % arguments.checkpoint_every == 0:
                        state["simultaneous_source_diagnostic"] = simultaneous_pool_diagnostic(decoder, pools, "cuda")
                        state["shared_state_dict"] = train.cpu_tree(decoder.state_dict())
                        state["shared_optimizer_state"] = train.cpu_tree(optimizer.state_dict())
                        state["scheduler_state"] = scheduler.state_dict()
                        state["rng_state"] = generator.get_state()
                        save_pretrain(out, state, config)
                        train.emit(out, "COMMON_PRETRAIN_CHECKPOINT", step=state["pretrain_step"],
                                   source_mse=float(loss.detach()), gradient_norms=gradient_norms,
                                   hidden_positive_fraction=hidden_positive)
                state["pretrain_complete"] = state["pretrain_step"] == config["pretrain_steps"]
                state["simultaneous_source_diagnostic"] = simultaneous_pool_diagnostic(decoder, pools, "cuda")
                state["shared_state_dict"] = train.cpu_tree(decoder.state_dict())
                state["shared_optimizer_state"] = train.cpu_tree(optimizer.state_dict())
                state["scheduler_state"] = scheduler.state_dict()
                state["rng_state"] = generator.get_state()
                save_pretrain(out, state, config)
                train.emit(out, "COMMON_PRETRAIN_CHUNK_COMPLETE", steps=executed,
                           total_steps=state["pretrain_step"], configured_steps_complete=state["pretrain_complete"])
            except BaseException as error:
                failed = dict(state)
                failed["shared_state_dict"] = train.cpu_tree(decoder.state_dict())
                failed["shared_optimizer_state"] = train.cpu_tree(optimizer.state_dict())
                failed["scheduler_state"] = scheduler.state_dict()
                failed["rng_state"] = generator.get_state()
                failed["failure_resume_allowed"] = False
                failed["failure"] = {"type": type(error).__name__, "message": str(error)}
                atomic_save(out / f"failed_state_step_{state['pretrain_step']}_{time.time_ns()}.pt", failed, config)
                train.emit(out, "COMMON_PRETRAIN_FAILED_LAST_VALID_CHECKPOINT_PRESERVED",
                           failure_type=type(error).__name__, failure=str(error))
                raise
            finally:
                for handle in handles:
                    handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--out", required=True)
    prepare_parser.add_argument("--resume", action="store_true")
    prepare_parser.add_argument("--max-seconds", type=float, default=900)
    prepare_parser.add_argument("--max-owners", type=int, default=10000)
    pretrain_parser = subparsers.add_parser("pretrain")
    pretrain_parser.add_argument("--manifest", required=True)
    pretrain_parser.add_argument("--prepared", required=True)
    pretrain_parser.add_argument("--out", required=True)
    pretrain_parser.add_argument("--resume", action="store_true")
    pretrain_parser.add_argument("--max-seconds", type=float, default=900)
    pretrain_parser.add_argument("--max-steps", type=int, default=5000)
    pretrain_parser.add_argument("--checkpoint-every", type=int, default=250)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    if arguments.max_seconds <= 0:
        raise ValueError("Timeout must be positive")
    if arguments.command == "prepare":
        if arguments.max_owners < 1:
            raise ValueError("max-owners must be positive")
        prepare(arguments)
    else:
        if min(arguments.max_steps, arguments.checkpoint_every) < 1:
            raise ValueError("Pretrain counts must be positive")
        pretrain(arguments)


if __name__ == "__main__":
    main()
