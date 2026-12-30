"""Source-only, disk-sharded, resumable scene-shared AFNTC capacity training.

Examples, from the repository root::

    .venv/Scripts/python.exe scripts/research/k2_scene_capacity/train.py qualify
    .../train.py smokeGPU --manifest .../source_manifest.json --out .../training
    .../train.py train --manifest .../source_manifest.json --out .../training --resume

Only the current source's two latent grids and Adam state enter GPU memory.
Inactive sources are immutable disk shards referenced by small atomic global
checkpoints. The shared network/optimizer is a genuine single instance.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime as dt
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc import paths
from model import (
    HERE, LATENT_SPECS, MODEL_FORMAT, UPSTREAM_REVISION,
    build_shared_decoder, canonical_source_to_network, decode_points, make_latent_logits,
)

PROTOCOL = ROOT / "docs/research/20261230-k2-scene-capacity.md"
PROTOCOL_COMMIT = "ef154d3"
GIB = 1024 ** 3


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_identity() -> dict:
    commit = subprocess.check_output(
        ["git", "rev-parse", PROTOCOL_COMMIT], cwd=ROOT, timeout=15,
    ).decode("ascii").strip()
    frozen = subprocess.check_output(
        ["git", "show", f"{commit}:docs/research/20261230-k2-scene-capacity.md"],
        cwd=ROOT, timeout=15,
    )
    return {"protocol_commit": commit, "protocol_sha256": hashlib.sha256(frozen).hexdigest()}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        # GPU->CPU already creates independent storage. Keep the CPU clone for
        # mutable CPU Adam step counters used by the transactional rollback.
        return value.detach().clone() if value.device.type == "cpu" else value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def rss_bytes() -> int:
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )
            ]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = ctypes.c_void_p
        memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        memory_info.restype = ctypes.c_int
        process = current_process()
        ok = memory_info(
            process, ctypes.byref(counters), counters.cb,
        )
        if not ok:
            raise OSError("Cannot measure process working set")
        return int(counters.WorkingSetSize)
    statm = Path("/proc/self/statm")
    if statm.exists():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    raise RuntimeError("Current RSS measurement unavailable on this host")


def emit(out: Path, event: str, **fields) -> None:
    row = {"time": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **fields}
    line = json.dumps(row, sort_keys=True, allow_nan=False)
    print(line, flush=True)
    with (out / "execution.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line + "\n")
        stream.flush()


def output_path(value: str) -> Path:
    out = Path(value).resolve()
    permitted = [
        paths.GATE_REPORTS_DIR, paths.PRIOR_CHECKPOINTS_DIR,
        paths.STATIC_BUNDLES_DIR, paths.SCENE_PAKS_DIR, paths.TMP_GPU_PROBES_DIR,
    ]
    if not any(out.is_relative_to(root.resolve()) for root in permitted):
        raise ValueError("Training output must be inside an authorized artifact directory")
    out.mkdir(parents=True, exist_ok=True)
    return out


@contextlib.contextmanager
def writer_lock(out: Path):
    lock = (out / "writer.lock").open("a+b")
    try:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        lock.close()


def check_resources(out: Path, config: dict, additional_bytes: int = 0) -> None:
    free = shutil.disk_usage(out).free
    if free - additional_bytes < config["minimum_free_bytes"]:
        raise RuntimeError(f"Disk free floor: {free} B free, {additional_bytes} B pending")
    used = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    if used + additional_bytes > config["checkpoint_quota_bytes"]:
        raise RuntimeError(f"Checkpoint quota: {used} B used, {additional_bytes} B pending")
    resident = rss_bytes()
    if resident > config["cpu_rss_limit_bytes"]:
        raise RuntimeError(f"CPU RSS limit exceeded: {resident} B")


def read_sources(manifest_path: Path) -> tuple[list[dict], list[int]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = manifest.get("materials")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("Manifest must contain a nonempty materials list")
    rows = []
    canonical = {}
    owners = []
    material_ids = set()
    verified_files = set()
    for item in inputs:
        material = int(item["material"])
        if material in material_ids:
            raise ValueError(f"Duplicate material {material}")
        material_ids.add(material)
        source = Path(item.get("path", item.get("source_path", ""))).resolve()
        shape = [int(dimension) for dimension in item["native_shape"]]
        expected = str(item["sha256"]).lower()
        if len(expected) != 64 or len(shape) != 3 or shape[2] != 9 or min(shape) < 1:
            raise ValueError(f"Invalid source declaration for material {material}")
        key = (str(source), expected)
        if key not in verified_files:
            actual = sha256(source)
            if actual != expected:
                raise ValueError(f"Source SHA mismatch for material {material}")
            verified_files.add(key)
        array = np.load(source, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != shape or array.dtype != np.float32:
            raise ValueError(f"Native shape/dtype mismatch for material {material}")
        del array
        identity = (expected, tuple(shape))
        owner = canonical.get(identity)
        if owner is None:
            owner = material
            canonical[identity] = owner
            owners.append(owner)
        rows.append({
            "material": material, "group": int(item.get("group", material)),
            "source_path": str(source), "source_sha256": expected,
            "native_shape": shape, "latent_owner": owner,
            "latent_shard": None, "steps": 0, "last_source_validation": None,
            "source_semantics": {key: item.get(key) for key in (
                "alpha_mode", "alpha_cutoff", "double_sided", "transmission",
                "emissive_factor", "emissive_source_image", "extra_extensions",
                "canonical_adapter_sha256", "binding_sha256", "group",
            )},
        })
        print(f"SOURCE_VERIFIED material={material} owner={owner} shape={shape}", flush=True)
    return rows, owners


def make_identity(manifest: Path, config: dict, rows: list[dict]) -> dict:
    files = [HERE / name for name in ("model.py", "train.py", "qualification.py")]
    files += [HERE / "upstream" / name for name in ("afntc_codec.py", "LICENSE")]
    return {
        **protocol_identity(),
        "manifest_sha256": sha256(manifest), "config": config,
        "upstream_revision": UPSTREAM_REVISION,
        "source_code_sha256": {path.relative_to(HERE).as_posix(): sha256(path) for path in files},
        "inputs": [{key: row[key] for key in ("material", "group", "native_shape",
                                                    "source_sha256", "latent_owner")} for row in rows],
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
    }


def checkpoint_files(out: Path) -> list[Path]:
    return [path for path in (out / "latest.pt", out / "previous.pt",
                              out / "f32_boundary.pt") if path.is_file()]


def load_global(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != MODEL_FORMAT:
        raise ValueError(f"Invalid training checkpoint {path}")
    return state


def freeze_f32_boundary(out: Path, state: dict, config: dict) -> None:
    """Keep the nonquantized capacity reference and every immutable shard."""
    if (state.get("qat_boundary", 0) <= 0
            or state["global_step"] != state["qat_boundary"]
            or state["phase"] != "f32"):
        return
    references = {}
    shard_root = (out / "shards").resolve()
    for row in state["materials"]:
        reference = row["latent_shard"]
        if reference is None:
            raise RuntimeError("F32 boundary cannot omit a declared material latent")
        path = Path(reference["path"]).resolve()
        if not path.is_relative_to(shard_root) or not path.is_file():
            raise RuntimeError("F32 boundary has a missing or invalid immutable shard")
        if path.stat().st_size != reference["bytes"]:
            raise RuntimeError("F32 boundary immutable shard size changed")
        references[str(path)] = reference
    destination = out / "f32_boundary.pt"
    if destination.exists():
        previous = load_global(destination)
        old_refs = [row["latent_shard"] for row in previous["materials"]]
        new_refs = [row["latent_shard"] for row in state["materials"]]
        same_weights = previous["shared_state_dict"].keys() == state["shared_state_dict"].keys()
        if same_weights:
            same_weights = all(torch.equal(value, state["shared_state_dict"][name])
                               for name, value in previous["shared_state_dict"].items())
        if (previous["identity"] != state["identity"] or old_refs != new_refs
                or previous["global_step"] != state["global_step"] or not same_weights):
            raise RuntimeError("Existing frozen F32 boundary differs from resumed state")
        return
    check_resources(out, config, 2 * 1024 ** 2)
    frozen = dict(state)
    frozen["checkpoint_role"] = "F32_CAPACITY_BOUNDARY"
    frozen["boundary_reference_validation"] = {
        "materials": len(state["materials"]), "unique_shards": len(references),
        "immutable_shard_bytes": sum(reference["bytes"] for reference in references.values()),
        "scope": "All referenced paths and recorded sizes exist. Immutable write-time SHA identities retained; independent pack/decode rechecks hashes.",
    }
    temporary = out / "f32_boundary.tmp"
    with temporary.open("wb") as stream:
        torch.save(frozen, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    emit(out, "F32_BOUNDARY_REFERENCE_FROZEN", checkpoint=str(destination),
         checkpoint_sha256=sha256(destination), global_step=state["global_step"],
         **frozen["boundary_reference_validation"])


def cleanup_unreferenced_shards(out: Path) -> int:
    referenced = set()
    for checkpoint in checkpoint_files(out):
        state = load_global(checkpoint)
        for row in state["materials"]:
            if row["latent_shard"] is not None:
                referenced.add(Path(row["latent_shard"]["path"]).resolve())
    removed = 0
    shard_root = (out / "shards").resolve()
    for path in shard_root.glob("owner_*_visit_*.pt"):
        resolved = path.resolve()
        if not resolved.is_relative_to(shard_root):
            raise RuntimeError("Shard cleanup escaped training shard root")
        if resolved not in referenced:
            removed += path.stat().st_size
            path.unlink()
    return removed


def write_global(out: Path, state: dict, config: dict) -> None:
    check_resources(out, config, 2 * 1024 ** 2)
    temporary = out / "next_global.tmp"
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    latest, previous = out / "latest.pt", out / "previous.pt"
    if latest.exists():
        os.replace(latest, previous)
    os.replace(temporary, latest)
    freeze_f32_boundary(out, state, config)
    retired = cleanup_unreferenced_shards(out)
    emit(out, "GLOBAL_CHECKPOINT", global_step=state["global_step"],
         phase=state["phase"], retired_unreferenced_recovery_bytes=retired,
         checkpoint=str(latest), checkpoint_sha256=sha256(latest))


def load_latent_shard(row: dict, out: Path, config: dict, timings: dict | None = None) -> dict:
    timings = {} if timings is None else timings
    started = time.perf_counter()
    reference = row["latent_shard"]
    if reference is None:
        generator = torch.Generator().manual_seed(config["seed"] + row["latent_owner"] * 1009)
        result = {
            "format": "oegproc-scene-capacity-latent-v1",
            "owner": row["latent_owner"], "native_shape": row["native_shape"],
            "source_sha256": row["source_sha256"], "steps": 0,
            "latent_logits": make_latent_logits(row["native_shape"], generator=generator),
            "optimizer_state": None,
        }
        timings["latent_initialize_cpu_seconds"] = time.perf_counter() - started
        return result
    path = Path(reference["path"]).resolve()
    if not path.is_relative_to((out / "shards").resolve()):
        raise ValueError(f"Latent shard path escaped training root for material {row['material']}")
    started = time.perf_counter()
    actual_sha = sha256(path)
    timings["latent_sha256_read_seconds"] = time.perf_counter() - started
    if actual_sha != reference["sha256"]:
        raise ValueError(f"Latent shard path/SHA mismatch for material {row['material']}")
    started = time.perf_counter()
    shard = torch.load(path, map_location="cpu", weights_only=True)
    timings["latent_torch_load_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    required = {
        "format": "oegproc-scene-capacity-latent-v1", "owner": row["latent_owner"],
        "native_shape": row["native_shape"], "source_sha256": row["source_sha256"],
        "steps": row["steps"],
    }
    if any(shard.get(key) != value for key, value in required.items()):
        raise ValueError(f"Latent shard identity mismatch for material {row['material']}")
    for name, (channels, stride) in LATENT_SPECS.items():
        height, width, _ = row["native_shape"]
        tensor = shard["latent_logits"][name]
        if list(tensor.shape) != [1, channels, math.ceil(height / stride), math.ceil(width / stride)]:
            raise ValueError(f"Invalid latent shape in {path}")
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid latent values in {path}")
    timings["latent_cpu_validation_seconds"] = time.perf_counter() - started
    return shard


def write_latent_shard(out: Path, row: dict, logits: dict, optimizer,
                       steps: int, visit: int, config: dict, timings: dict | None = None) -> dict:
    timings = {} if timings is None else timings
    count = sum(value.numel() for value in logits.values())
    check_resources(out, config, count * 12 + 1024 ** 2)
    shard_path = out / "shards" / f"owner_{row['latent_owner']}_visit_{visit}_{time.time_ns()}.pt"
    shard_path.parent.mkdir(exist_ok=True)
    started = time.perf_counter()
    shard = {
        "format": "oegproc-scene-capacity-latent-v1", "owner": row["latent_owner"],
        "native_shape": row["native_shape"], "source_sha256": row["source_sha256"],
        "steps": steps, "latent_logits": cpu_tree(logits),
        "optimizer_state": cpu_tree(optimizer.state_dict()),
    }
    timings["shard_gpu_to_cpu_seconds"] = time.perf_counter() - started
    temporary = shard_path.with_suffix(".tmp")
    try:
        with temporary.open("wb") as stream:
            measured = TimedWriter(stream)
            started = time.perf_counter()
            torch.save(shard, measured)
            total_save = time.perf_counter() - started
            timings["shard_serialize_and_write_seconds"] = total_save
            timings["shard_file_write_calls_seconds"] = measured.write_seconds
            timings["shard_serialization_overhead_seconds"] = max(0., total_save - measured.write_seconds)
            started = time.perf_counter()
            stream.flush()
            os.fsync(stream.fileno())
            timings["shard_flush_fsync_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        os.replace(temporary, shard_path)
        timings["shard_atomic_rename_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        digest = sha256(shard_path)
        timings["shard_sha256_read_seconds"] = time.perf_counter() - started
        reference = {"path": str(shard_path.resolve()), "sha256": digest,
                     "bytes": shard_path.stat().st_size}
    finally:
        del shard
        gc.collect()
    return reference


class TimedWriter:
    """Measure actual file write calls without a second RAM serialization."""
    def __init__(self, stream):
        self.stream = stream
        self.write_seconds = 0.

    def write(self, value):
        started = time.perf_counter()
        try:
            return self.stream.write(value)
        finally:
            self.write_seconds += time.perf_counter() - started

    def flush(self):
        return self.stream.flush()


def source_batch(source, samples: int, generator: torch.Generator, device):
    height, width, _ = source.shape
    x = torch.randint(width, (samples,), generator=generator)
    y = torch.randint(height, (samples,), generator=generator)
    target = np.array(source[y.numpy(), x.numpy(), :], dtype=np.float32, copy=True)
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite declared source samples")
    if np.min(target[:, :3]) < 0 or np.max(target[:, :3]) > 1:
        raise ValueError("Source color is outside normalized canonical range")
    if np.min(target[:, 3:5]) < -1 or np.max(target[:, 3:5]) > 1:
        raise ValueError("Source GL XY is outside signed canonical range")
    if np.min(target[:, 5:]) < 0 or np.max(target[:, 5:]) > 1:
        raise ValueError("Source scalar is outside normalized canonical range")
    uv = torch.stack([(x.float() + .5) / width, (y.float() + .5) / height], dim=1)
    return uv.to(device), canonical_source_to_network(torch.from_numpy(target).to(device))


def prefetch_source_pages(source, cpu_limit_bytes: int) -> dict:
    """Sequentially touch every active source mmap page without a dense copy."""
    started = time.perf_counter()
    byte_view = source.ravel(order="K").view(np.uint8)
    page_size = mmap.PAGESIZE
    block_bytes = 64 * 1024 ** 2
    checksum = 0
    touched = 0
    last_probe = 0
    for start in range(0, byte_view.size, block_bytes):
        stop = min(start + block_bytes, byte_view.size)
        probes = byte_view[start:stop:page_size]
        checksum += int(np.sum(probes, dtype=np.uint64))
        touched += len(probes)
        last_probe = start + (len(probes) - 1) * page_size
        if rss_bytes() > cpu_limit_bytes:
            raise RuntimeError("CPU RSS limit exceeded during sequential source prefetch")
    # The .npy header can leave a final data tail on one additional file page.
    if (source.offset + last_probe) // page_size != (source.offset + byte_view.size - 1) // page_size:
        checksum += int(byte_view[-1])
        touched += 1
    return {
        "source_prefetch_seconds": time.perf_counter() - started,
        "source_prefetch_mapped_bytes": int(source.nbytes),
        "source_prefetch_page_touches": touched,
        "source_prefetch_probe_bytes": touched,
        "source_prefetch_checksum": checksum,
        "source_prefetch_page_size": page_size,
        "source_prefetch_scope": "Sequential active-mmap page touches. Physical disk read bytes/cache residency are not measured.",
    }


def select_owner(state: dict, config: dict) -> tuple[dict | None, int]:
    canonical = {row["material"]: row for row in state["materials"]
                 if row["material"] == row["latent_owner"]}
    groups = {}
    for row in canonical.values():
        groups.setdefault(row["group"], []).append(row)
    keys = list(groups)
    limit = config["steps_per_source"]
    if config.get("freeze_shared_decoder") and state["global_step"] < state["qat_boundary"]:
        limit = config["f32_steps_per_source"]
    for offset in range(len(keys)):
        cursor = state["group_cursor"] + offset
        candidates = [row for row in groups[keys[cursor % len(keys)]]
                      if row["steps"] < limit]
        if candidates:
            return min(candidates, key=lambda row: (row["steps"], row["material"])), cursor + 1
    return None, state["group_cursor"]


def train_visit(state: dict, row: dict, next_cursor: int, decoder, shared_optimizer,
                generator, out: Path, config: dict, count: int, deadline: float) -> int:
    started = time.perf_counter()
    timings = {}
    shard = load_latent_shard(row, out, config, timings)
    check_resources(out, config)
    device = next(decoder.parameters()).device
    moved_at = time.perf_counter()
    logits = {name: torch.nn.Parameter(value.to(device))
              for name, value in shard["latent_logits"].items()}
    optimizer = torch.optim.Adam(list(logits.values()), lr=config["latent_lr"])
    if shard["optimizer_state"] is not None:
        optimizer.load_state_dict(shard["optimizer_state"])
    torch.cuda.synchronize()
    timings["latent_and_adam_to_gpu_seconds"] = time.perf_counter() - moved_at
    del shard
    gc.collect()
    prepared_at = time.perf_counter()
    source = np.load(row["source_path"], mmap_mode="r", allow_pickle=False)
    rollback = (cpu_tree(decoder.state_dict()),
                cpu_tree(shared_optimizer.state_dict()) if shared_optimizer is not None else None,
                generator.get_state())
    timings["source_open_and_rollback_seconds"] = time.perf_counter() - prepared_at
    starting_step = state["global_step"]
    losses = []
    sample_seconds = 0.
    guard_seconds = 0.
    try:
        timings.update(prefetch_source_pages(source, config["cpu_rss_limit_bytes"]))
        torch.cuda.synchronize()
        training_started = time.perf_counter()
        cuda_start = torch.cuda.Event(enable_timing=True)
        cuda_end = torch.cuda.Event(enable_timing=True)
        cuda_start.record()
        for local_step in range(count):
            if time.perf_counter() >= deadline or (out / "STOP").exists():
                break
            guard_started = time.perf_counter()
            check_resources(out, config)
            guard_seconds += time.perf_counter() - guard_started
            sample_started = time.perf_counter()
            uv, target = source_batch(source, config["samples_per_step"], generator, device)
            sample_seconds += time.perf_counter() - sample_started
            quantized = starting_step + local_step >= state["qat_boundary"]
            optimizer.zero_grad(set_to_none=True)
            if shared_optimizer is not None:
                shared_optimizer.zero_grad(set_to_none=True)
            prediction = decode_points(decoder, logits, uv, quantized, native=False)
            loss = (prediction - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite source training loss")
            loss.backward()
            parameters = list(logits.values())
            if shared_optimizer is not None:
                parameters += list(decoder.parameters())
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
                   for parameter in parameters):
                raise FloatingPointError("Nonfinite or missing training gradient")
            if shared_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
            optimizer.step()
            if shared_optimizer is not None:
                shared_optimizer.step()
            losses.append(float(loss.detach()))
            del uv, target, prediction, loss, parameters
            allocated = torch.cuda.memory_allocated()
            if allocated > config["gpu_active_limit_bytes"]:
                raise RuntimeError(f"GPU active budget exceeded: {allocated} B")
        cuda_end.record()
        torch.cuda.synchronize()
        timings["training_cuda_synchronized_wall_seconds"] = time.perf_counter() - training_started
        timings["training_cuda_timeline_seconds"] = cuda_start.elapsed_time(cuda_end) / 1000.
        timings["source_sample_target_and_h2d_wall_seconds"] = sample_seconds
        timings["training_resource_guard_wall_seconds"] = guard_seconds
        if not losses:
            return 0
        validation_started = time.perf_counter()
        validation_generator = torch.Generator().manual_seed(config["seed"] + row["latent_owner"])
        with torch.no_grad():
            uv, target = source_batch(source, config["validation_samples"], validation_generator, device)
            quantized = starting_step + len(losses) > state["qat_boundary"]
            prediction = decode_points(decoder, logits, uv, quantized, native=False)
            channel_mse = (prediction - target).square().mean(0).cpu().tolist()
            del uv, target, prediction
        torch.cuda.synchronize()
        timings["source_validation_synchronized_wall_seconds"] = time.perf_counter() - validation_started
        if not all(math.isfinite(value) for value in channel_mse):
            raise FloatingPointError("Nonfinite source validation")
        new_steps = row["steps"] + len(losses)
        new_reference = write_latent_shard(
            out, row, logits, optimizer, new_steps, state["visits"] + 1, config, timings,
        )
        for material in state["materials"]:
            if material["latent_owner"] == row["latent_owner"]:
                material["steps"] = new_steps
                material["latent_shard"] = new_reference
                material["last_source_validation"] = {
                    "global_step": starting_step + len(losses),
                    "channel_mse": channel_mse, "samples": config["validation_samples"],
                    "scope": "Fixed source-only points. Latest per-source observation, not simultaneous full-scene or optical evaluation.",
                }
        state["global_step"] += len(losses)
        state["visits"] += 1
        state["group_cursor"] = next_cursor
        state["shared_state_dict"] = cpu_tree(decoder.state_dict())
        state["shared_optimizer_state"] = (cpu_tree(shared_optimizer.state_dict())
                                           if shared_optimizer is not None else None)
        state["rng_state"] = generator.get_state()
        state["phase"] = "q8" if state["global_step"] > state["qat_boundary"] else "f32"
        state["quantized"] = state["phase"] == "q8"
        checkpoint_started = time.perf_counter()
        write_global(out, state, config)
        timings["global_checkpoint_and_retirement_seconds"] = time.perf_counter() - checkpoint_started
        element_count = sum(value.numel() for value in logits.values())
        emit(out, "SOURCE_VISIT_COMMITTED", material=row["material"],
             owner=row["latent_owner"], source_steps=new_steps, actual_steps=len(losses),
             mean_training_mse=sum(losses) / len(losses), validation_channel_mse=channel_mse,
             seconds=time.perf_counter() - started, written_shard_bytes=new_reference["bytes"],
             timings=timings, expected_operations={
                 "latent_elements": element_count,
                 "full_grid_sigmoid_elements_per_step": element_count,
                 "source_sample_values_per_step": config["samples_per_step"] * 9,
                 "latent_adam_read_write_bytes_per_step_lower_estimate": element_count * 28,
                 "steady_shard_tensor_bytes": element_count * 12,
                 "normal_source_objective": "canonical_positive_z_normalize_1e-8_then_xy_unorm",
                 "cuda_timeline_scope": "Segment includes CPU launch/guard gaps; not a sum of kernel execution times.",
             },
             gpu_allocated_bytes=torch.cuda.memory_allocated(),
             gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), cpu_rss_bytes=rss_bytes())
        return len(losses)
    except BaseException as error:
        # The previous atomic global generation remains the only resume truth.
        # Incomplete optimizer updates never become a new committed generation.
        decoder.load_state_dict(rollback[0])
        if shared_optimizer is not None:
            shared_optimizer.load_state_dict(rollback[1])
        generator.set_state(rollback[2])
        emit(out, "VISIT_FAILED_PREVIOUS_GENERATION_PRESERVED",
             owner=row["latent_owner"], attempted_steps=len(losses),
             failure_type=type(error).__name__, failure=str(error))
        raise
    finally:
        source._mmap.close()
        del source, logits, optimizer, rollback
        gc.collect()
        torch.cuda.empty_cache()


def import_bootstrap(path: Path, manifest: Path, rows: list[dict], out: Path) -> dict:
    import bootstrap
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not saved.get("pretrain_complete") or saved.get("pretrain_step") != saved["config"]["pretrain_steps"]:
        raise ValueError("Frozen latent fitting requires completed common pretraining")
    root = Path(saved["bootstrap_root"]).resolve()
    prepared_path = Path(saved["prepared_path"]).resolve()
    if prepared_path != root / "prepared.pt" or sha256(prepared_path) != saved["prepared_sha256"]:
        raise ValueError("Bootstrap prepared manifest binding changed")
    bootstrap.verify_prepared(saved, manifest, root)
    originals = {row["material"]: row for row in saved["materials"]}
    refs = {}
    shard_root = out / "shards"
    shard_root.mkdir(exist_ok=True)
    for row in rows:
        source_row = originals[row["material"]]
        if row["latent_owner"] != source_row["latent_owner"]:
            raise ValueError("Bootstrap source deduplication identity changed")
        owner = row["latent_owner"]
        if owner not in refs:
            source_ref = source_row["latent_shard"]
            shard = bootstrap.load_reference(source_ref, root / "shards")
            expected = {"format": "oegproc-scene-capacity-latent-v1", "owner": owner,
                        "native_shape": row["native_shape"], "source_sha256": row["source_sha256"],
                        "steps": 0, "binding_identity_sha256": saved["binding_identity_sha256"]}
            if any(shard.get(key) != value for key, value in expected.items()):
                raise ValueError("Bootstrap initialized shard is not source-bound")
            for name, (channels, stride) in LATENT_SPECS.items():
                expected_shape = [1, channels, math.ceil(row["native_shape"][0] / stride),
                                  math.ceil(row["native_shape"][1] / stride)]
                tensor = shard["latent_logits"][name]
                if list(tensor.shape) != expected_shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                    raise ValueError("Invalid initialized bootstrap latent")
            destination = shard_root / f"owner_{owner}_visit_0_bootstrap.pt"
            if not destination.exists():
                os.link(source_ref["path"], destination)
            if sha256(destination) != source_ref["sha256"]:
                raise ValueError("Existing imported bootstrap shard differs")
            refs[owner] = {"path": str(destination.resolve()), "sha256": source_ref["sha256"],
                           "bytes": destination.stat().st_size}
            del shard
            gc.collect()
        row["latent_shard"] = refs[owner]
        diagnostic = saved.get("simultaneous_source_diagnostic", {}).get(str(owner))
        if diagnostic is not None:
            row["last_source_validation"] = {
                "global_step": 0, "channel_mse": diagnostic["channel_mse"],
                "samples": diagnostic["samples"],
                "scope": "Source-only pretrained-model diagnostic at the same fixed owner points; latent optimization has not started.",
            }
    return saved


def legacy_joint_runtime(state: dict) -> Path:
    """Materialize exact committed code for an old joint checkpoint identity."""
    expected = state["identity"]["source_code_sha256"]
    commit = "683ccc8"
    frozen = {}
    for name, digest in expected.items():
        content = subprocess.check_output(
            ["git", "show", f"{commit}:scripts/research/k2_scene_capacity/{name}"],
            cwd=ROOT, timeout=15,
        )
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Old joint checkpoint does not match frozen Git source identity")
        frozen[name] = content
    key = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    folder = paths.TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230/legacy_joint_runtime" / key
    here = folder / "scripts/research/k2_scene_capacity"
    for name, content in frozen.items():
        destination = here / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.read_bytes() != content:
            raise ValueError("Historical source snapshot changed")
        if not destination.exists():
            destination.write_bytes(content)
    return here / "train.py"


def run(arguments) -> None:
    out = output_path(arguments.out)
    torch.set_num_threads(2)
    if arguments.resume and not arguments.freeze_shared_decoder:
        available = checkpoint_files(out)
        if available:
            old = load_global(available[0])
            recorded = old["identity"]["source_code_sha256"].get("train.py")
            if not old["config"].get("freeze_shared_decoder") and recorded != sha256(HERE / "train.py"):
                entry = legacy_joint_runtime(old)
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
                result = subprocess.run([sys.executable, str(entry), *sys.argv[1:]],
                                        env=environment, timeout=arguments.max_seconds + 600)
                if result.returncode:
                    raise RuntimeError(f"Frozen historical joint runtime exited {result.returncode}")
                return
    config = {
        "seed": arguments.seed, "steps_per_source": arguments.steps_per_source,
        "samples_per_step": arguments.samples, "steps_per_visit": arguments.steps_per_visit,
        "validation_samples": 2048, "latent_lr": .03, "shared_lr": .008,
        "qat_fraction": .65,
        "loss": "canonical_physical_normalized_xyz_1e-8_xy_unorm_nine_equal_mse",
        "sampler": "qualified_original_equivalent_local_gather",
        "initialization": "author_randn_times_0.25",
        "source_io": "sequential_active_memmap_page_touch_then_identical_random_samples",
        "cpu_rss_limit_bytes": 3 * GIB, "gpu_active_limit_bytes": 5 * GIB,
        "minimum_free_bytes": 40 * GIB, "checkpoint_quota_bytes": 24 * GIB,
    }
    if arguments.freeze_shared_decoder:
        if not arguments.bootstrap_checkpoint or arguments.steps_per_source != 2048:
            raise ValueError("Frozen mode requires a bound bootstrap checkpoint and 2048 total steps/source")
        config.update({"freeze_shared_decoder": True, "f32_steps_per_source": 1331,
                       "initialization": "bound_scene_common_pca_and_pretrained_frozen_decoder",
                       "bootstrap_checkpoint": str(Path(arguments.bootstrap_checkpoint).resolve()),
                       "bootstrap_checkpoint_sha256": sha256(Path(arguments.bootstrap_checkpoint))})
    elif arguments.bootstrap_checkpoint:
        raise ValueError("Bootstrap import requires --freeze-shared-decoder")
    if min(arguments.steps_per_source, arguments.samples, arguments.steps_per_visit,
           arguments.max_steps) < 1 or arguments.max_seconds <= 0:
        raise ValueError("Training counts and timeout must be positive")
    check_resources(out, config)
    with writer_lock(out):
        manifest = Path(arguments.manifest).resolve()
        rows, owners = read_sources(manifest)
        identity = make_identity(manifest, config, rows)
        if arguments.freeze_shared_decoder:
            import bootstrap
            frozen_identity = bootstrap.identity(manifest, bootstrap.default_config())
            identity.update({key: frozen_identity[key] for key in ("protocol_commit", "protocol_sha256")})
            identity["bootstrap_binding_identity_sha256"] = bootstrap.identity_digest(frozen_identity)
        if arguments.resume:
            available = checkpoint_files(out)
            if not available:
                raise ValueError("Resume requested without a valid global checkpoint")
            state = load_global(available[0])
            if state["identity"] != identity:
                raise ValueError("Resume protocol/input/config/source-code identity mismatch")
        else:
            if checkpoint_files(out) or list((out / "shards").glob("*.pt")):
                raise ValueError("Existing training state requires --resume")
            torch.manual_seed(config["seed"])
            decoder_cpu = build_shared_decoder()
            imported = None
            if arguments.freeze_shared_decoder:
                imported = import_bootstrap(Path(arguments.bootstrap_checkpoint).resolve(), manifest, rows, out)
                decoder_cpu.load_state_dict(imported["shared_state_dict"])
            generator = torch.Generator().manual_seed(config["seed"])
            target_steps = len(owners) * config["steps_per_source"]
            state = {
                "format": MODEL_FORMAT, "identity": identity, "config": config,
                "materials": rows, "global_step": 0, "visits": 0, "group_cursor": 0,
                "target_steps": target_steps,
                "qat_boundary": (len(owners) * config["f32_steps_per_source"]
                                 if config.get("freeze_shared_decoder") else math.floor(target_steps * .65)),
                "phase": "f32", "quantized": False,
                "shared_state_dict": cpu_tree(decoder_cpu.state_dict()),
                "shared_optimizer_state": None, "rng_state": generator.get_state(),
                "layout": {"fine": {"channels": 8, "stride": 2},
                           "coarse": {"channels": 4, "stride": 8},
                           "condition": [0., 0., 0.], "native_fields": "RGB,GL_Nx,GL_Ny,AO,R,M,Aux"},
            }
            del decoder_cpu
            write_global(out, state, config)
        # Also repairs a power interruption after publishing latest.pt but before
        # the small boundary manifest was atomically published. No QAT starts
        # until this reference is durable.
        freeze_f32_boundary(out, state, config)
        emit(out, "CHUNK_START", mode=arguments.command,
             global_step=state["global_step"], source_materials=len(rows),
             unique_latent_owners=len(owners), source_manifest_sha256=identity["manifest_sha256"],
             max_seconds=arguments.max_seconds, max_steps=arguments.max_steps,
             nominal_q8_m0_bpp=16.5, cpu_threads=2,
             scope="Wide-rate expression/optimization reference; no compression or product success claim.")
        from oegproc.bc_tail import gpu_lock
        with gpu_lock("oegproc-k2-scene-capacity", timeout_sec=2):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; GPU training was not started")
            free, total = torch.cuda.mem_get_info()
            if free < 2 * GIB:
                raise RuntimeError(f"Insufficient physical GPU memory: {free} B free")
            torch.cuda.set_per_process_memory_fraction(min(5 * GIB / total, 1.0))
            torch.cuda.reset_peak_memory_stats()
            decoder = build_shared_decoder().cuda()
            decoder.load_state_dict(state["shared_state_dict"])
            optimizer = None
            if config.get("freeze_shared_decoder"):
                decoder.requires_grad_(False)
            else:
                optimizer = torch.optim.Adam(decoder.parameters(), lr=config["shared_lr"])
            if optimizer is not None and state["shared_optimizer_state"] is not None:
                optimizer.load_state_dict(state["shared_optimizer_state"])
            generator = torch.Generator()
            generator.set_state(state["rng_state"])
            started = time.perf_counter()
            deadline = started + arguments.max_seconds
            executed = 0
            smoke_owners = set()
            while executed < arguments.max_steps and time.perf_counter() < deadline:
                if (out / "STOP").exists():
                    emit(out, "STOP_FILE_OBSERVED", global_step=state["global_step"])
                    break
                row, cursor = select_owner(state, config)
                if row is None:
                    emit(out, "CONFIGURED_STEPS_COMPLETE", global_step=state["global_step"],
                         scope="Configured optimization budget complete; convergence and visual quality unproven.")
                    break
                if arguments.command == "smokeGPU" and row["latent_owner"] in smoke_owners:
                    # Smoke touches every unique source once, irrespective of group sizes.
                    remaining = [entry for entry in state["materials"]
                                 if entry["material"] == entry["latent_owner"]
                                 and entry["latent_owner"] not in smoke_owners]
                    if not remaining:
                        break
                    row = remaining[0]
                count = min(config["steps_per_visit"],
                            config["steps_per_source"] - row["steps"],
                            arguments.max_steps - executed)
                if config.get("freeze_shared_decoder"):
                    phase_limit = (config["f32_steps_per_source"] if state["global_step"] < state["qat_boundary"]
                                   else config["steps_per_source"])
                    count = min(count, phase_limit - row["steps"])
                if arguments.command == "smokeGPU":
                    count = 1
                if state["global_step"] < state["qat_boundary"]:
                    count = min(count, state["qat_boundary"] - state["global_step"])
                done = train_visit(state, row, cursor, decoder, optimizer, generator,
                                   out, config, count, deadline)
                executed += done
                smoke_owners.add(row["latent_owner"])
                if done == 0:
                    break
                if state["global_step"] == state["qat_boundary"]:
                    emit(out, "F32_BOUNDARY_READY_FOR_INDEPENDENT_PACK",
                         global_step=state["global_step"], checkpoint=str(out / "latest.pt"))
                    break
            emit(out, "CHUNK_FINISHED", executed_steps=executed,
                 global_step=state["global_step"], seconds=time.perf_counter() - started,
                 gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    qualification = subparsers.add_parser("qualify")
    qualification.add_argument("--out", help="Optional authorized artifact directory for JSON evidence")
    qualification.add_argument("--manifest", help="Optional declared source manifest for real mat15/40 target checks")
    for name in ("smokeGPU", "train"):
        command = subparsers.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--out", required=True)
        command.add_argument("--resume", action="store_true")
        command.add_argument("--steps-per-source", type=int, default=2048)
        command.add_argument("--samples", type=int, default=4096)
        command.add_argument("--steps-per-visit", type=int, default=128)
        command.add_argument("--max-steps", type=int, default=4096)
        command.add_argument("--max-seconds", type=float, default=900)
        command.add_argument("--seed", type=int, default=20261230)
        command.add_argument("--bootstrap-checkpoint")
        command.add_argument("--freeze-shared-decoder", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "qualify":
        from qualification import qualify
        report = qualify(Path(arguments.manifest).resolve() if arguments.manifest else None)
        report.update(protocol_identity())
        report["source_code_sha256"] = {
            name: sha256(HERE / name) for name in ("model.py", "train.py", "qualification.py")
        }
        if arguments.out:
            out = output_path(arguments.out)
            (out / "cpu_qualification.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8", newline="\n",
            )
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        run(arguments)


if __name__ == "__main__":
    main()
