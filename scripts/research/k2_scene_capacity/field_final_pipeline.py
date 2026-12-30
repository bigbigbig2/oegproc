"""Bounded final-checkpoint field bundle and independent pilot orchestration.

This file contains no observation parameters. Private inputs and their frozen
SHA are explicit caller inputs. All algorithms remain in the existing packet,
decoder, qualification, evaluation and physical consumer entry points.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PILOTS = (5, 215, 207, 15)
BUDGET = 8 * 2**30
RESERVE = 40 * 2**30


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def write(path, body):
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("wb") as stream:
        stream.write((json.dumps(body, indent=2, allow_nan=False) + chr(10)).encode())
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def freeze(source, target):
    if target.exists():
        if target.stat().st_size != source.stat().st_size or sha(target) != sha(source):
            raise ValueError("Existing frozen receipt differs from its source; preserve both originals")
        return reference(target)
    temporary = target.with_suffix(target.suffix + ".writing")
    with temporary.open("xb") as stream:
        stream.write(source.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(target)
    return reference(target)


def directory_bytes(path):
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def mip_bytes(height, width):
    total = 0
    while True:
        total += height * width * 10 * 4
        if height == width == 1:
            return total
        height, width = max(1, height // 2), max(1, width // 2)


def run(args):
    checkpoint, inputs, output = (Path(value).resolve() for value in
                                  (args.checkpoint, args.inputs, args.output))
    allowed = ROOT / "artifacts"
    if (not output.is_relative_to(allowed) or len(output.parts) <= len(allowed.parts)
            or output.relative_to(allowed).parts[0] not in {"tmp_probes", "scene_paks"}):
        raise ValueError("Final evaluation output must stay in workspace artifacts")
    if checkpoint.name != "frozen_step_8192.pt" or sha(checkpoint) != args.checkpoint_sha256:
        raise ValueError("Actual final immutable checkpoint identity required")
    if sha(inputs) != args.inputs_sha256:
        raise ValueError("Frozen private input identity mismatch")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    paid = output / "paid"
    native = output / "native"
    config = {"checkpoint": reference(checkpoint), "inputs": reference(inputs), "pipeline_source": reference(__file__),
              "pilot_groups": list(PILOTS), "derivative_budget_B": BUDGET,
              "conditions": reference(args.conditions_manifest), "constants": reference(args.constants_packet),
              "entry_sources": {name: reference(HERE / name) for name in
                 ("field_packet.py", "field_packet_qualification.py", "evaluation.py", "optics.py")}}
    identity_path = output / "identity.json"
    if identity_path.exists() and read(identity_path) != config:
        raise ValueError("Final pipeline input or source identity changed across resume")
    if not identity_path.exists():
        write(identity_path, config)
    completed_path = output / "completed_pipeline.json"
    if completed_path.exists():
        completed = read(completed_path)
        if completed["identity"]["sha256"] != sha(identity_path):
            raise ValueError("Completed pipeline belongs to another frozen identity")
        for batch in completed["batches"]:
            expected = batch["native_receipt"]
            frozen = Path(expected["path"])
            if frozen.stat().st_size != expected["bytes"] or sha(frozen) != expected["sha256"]:
                raise ValueError("Completed batch frozen native receipt changed")
        print(json.dumps({"already_completed": reference(completed_path)}), flush=True)
        return
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    source_frame_directories = set()
    stages = []

    def budget(extra=0):
        used = directory_bytes(output) - (directory_bytes(paid) if paid.exists() else 0)
        used += sum(directory_bytes(path) for path in source_frame_directories)
        if used + extra > BUDGET:
            raise RuntimeError("Four-pilot derivative output would exceed8GiB")
        if shutil.disk_usage(output).free - extra < RESERVE:
            raise RuntimeError("Four-pilot stage would cross40GiB disk reserve")
        return used

    def execute(label, command, timeout):
        budget()
        log = logs / f"{label}_{time.time_ns()}.log"
        started = time.monotonic()
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        with log.open("xb") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, creationflags=flags)
            try:
                code = process.wait(timeout=timeout)
            except BaseException:
                # Only this freshly launched stage and its descendants are
                # stopped. The shared lock owner or external apps are untouched.
                if process.poll() is None:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=flags, timeout=30, check=False)
                    else:
                        process.terminate()
                    process.wait(timeout=30)
                raise
        record = {"stage": label, "returncode": code, "seconds": time.monotonic() - started,
                  "log": reference(log), "derivative_B_after_stage": budget()}
        stages.append(record)
        write(output / "stage_progress.json", {"stages": stages, "identity": reference(identity_path)})
        print(json.dumps(record), flush=True)
        if code:
            raise RuntimeError(f"Stage {label} failed; preserve its actual log {log}")

    def python(entry, *values):
        return [sys.executable, "-B", "-u", str(entry), *map(str, values)]

    sys.path.insert(0, str(ROOT / "src"))
    from oegproc.bc_tail import gpu_lock
    # The frozen optical consumer is Cycles CPU OSL. The common GPU mutex
    # reserves this evaluation window and serializes it against training.
    with gpu_lock("field-final-independent-pipeline", timeout_sec=120):
        if not (paid / "manifest.json").exists():
            execute("build_paid", python(HERE / "field_packet.py", "--checkpoint", checkpoint,
                    "--conditions-manifest", args.conditions_manifest, "--constants-packet", args.constants_packet,
                    "--output", paid), 240)
        manifest = read(paid / "manifest.json")
        manifest_sha = sha(paid / "manifest.json")
        if (manifest["schema"] != "OEG_SHARED_LEAF_FIELD_BUNDLE_V1"
                or manifest["provenance"]["step"] != 8192
                or manifest["provenance"]["checkpoint"]["sha256"] != args.checkpoint_sha256):
            raise ValueError("Existing paid bundle belongs to another frozen checkpoint")
        qualification = output / "qualification"
        report = qualification / "qualification.json"
        qualified_ref = output / "qualified_bundle.json"
        if qualified_ref.exists():
            saved = read(qualified_ref)
            report = Path(saved["report"]["path"])
            if sha(report) != saved["report"]["sha256"]:
                raise ValueError("Previously qualified report changed")
        if not report.exists():
            if qualification.exists():
                qualification = output / f"qualification_retry_{time.time_ns()}"
                report = qualification / "qualification.json"
            execute("qualify_paid", python(HERE / "field_packet_qualification.py", "--bundle", paid,
                    "--checkpoint", checkpoint, "--expected-manifest-sha256", manifest_sha,
                    "--page-material", *PILOTS, "--network-atol", 2e-6, "--head-atol", 2e-6,
                    "--isolation-seconds", 120, "--output", qualification), 240)
        qualification_body = read(report)
        if (qualification_body["status"] != "ACTUAL_SHARED_LEAF_FIELD_COHORT_NUMERIC_AND_PAID_ONLY_QUALIFIED" or
                qualification_body["step"] != 8192 or qualification_body["manifest"]["sha256"] != manifest_sha or
                qualification_body["checkpoint"]["sha256"] != args.checkpoint_sha256 or
                qualification_body["qualification_source"]["sha256"] != config["entry_sources"]["field_packet_qualification.py"]["sha256"] or
                not 0 < qualification_body["tolerances"]["native9"] <= 2e-6 or
                not 0 < qualification_body["tolerances"]["head"] <= 2e-6):
            raise ValueError("Qualification is not bound to this final package and entry source")
        if not qualified_ref.exists():
            write(qualified_ref, {"report": reference(report), "manifest_sha256": manifest_sha,
                                  "checkpoint_sha256": args.checkpoint_sha256})
        decoder = paid / manifest["decoder"]
        rows = {row["material"]: row for row in manifest["materials"]}
        batches = []
        for index, group in enumerate(PILOTS):
            selected = PILOTS[:index + 1]
            native.mkdir(exist_ok=True)
            frozen = native / f"receipt_group{group:03d}_frozen.json"
            batch = output / "optics" / f"batch{group:03d}"
            prepared = batch / "prepared.json"
            if frozen.exists():
                if prepared.exists():
                    expected = read(prepared)["candidate_receipt"]
                    if Path(expected["path"]).resolve() != frozen or sha(frozen) != expected["sha256"]:
                        raise ValueError("Existing batch frozen native receipt changed")
                else:
                    freeze(native / "native_receipt.json", frozen)
            if not frozen.exists():
                if not (native / f"mat_{group:03d}.npy").exists():
                    height, width, _ = rows[group]["native_shape"]
                    budget(height * width * 9 * 4 + 128)
                while True:
                    command = python(decoder, "--bundle", paid, "--output", native,
                                     "--expected-manifest-sha256", manifest_sha,
                                     "--material", *selected, "--max-seconds", 1740)
                    if (native / "native_receipt.json").exists():
                        command.append("--resume")
                    execute(f"native_{group:03d}", command, 1800)
                    receipt = read(native / "native_receipt.json")
                    if receipt["status"] == "COMPLETE":
                        break
                    if set(selected).issubset({row["material"] for row in receipt["materials"]}):
                        raise ValueError("Later native subset already exists; restore its earlier frozen batch instead of repeating decode")
                freeze(native / "native_receipt.json", frozen)
            subset = read(frozen)
            if subset["packet"]["sha256"] != manifest_sha or group not in {row["material"] for row in subset["materials"]}:
                raise ValueError("Frozen native batch belongs to a different paid package")
            if not prepared.exists():
                execute(f"prepare_{group:03d}", python(HERE / "evaluation.py", "prepare", "--inputs", inputs,
                        "--candidate", frozen, "--group", group, "--output", batch), 1800)
            queue = read(prepared)
            if queue["inputs"]["sha256"] != args.inputs_sha256 or queue["candidate_receipt"]["sha256"] != sha(frozen):
                raise ValueError("Existing optical queue differs from frozen private/native inputs")
            job = read(queue["jobs"][0]["path"])
            source_tx = job["observation"]["source_texture"]["actual_texture"]
            if not Path(source_tx["path"]).is_file() or Path(source_tx["path"]).stat().st_size != source_tx["actual_B"]:
                raise RuntimeError("Frozen source TX must be restored before evaluation; no unbudgeted regeneration")
            source_frame_directories.add(Path(job["source_frame_directory"]))
            actual_receipt = Path(job["output_directory"]) / "optics_receipt.json"
            if not actual_receipt.exists() or read(actual_receipt)["status"] != "COMPLETE":
                height, width, _ = rows[group]["native_shape"]
                # Twice raw F32 physical-Mip bytes plus48MiB covers tiled
                # TIFF/LZW framing, both PNG arms and bounded stage logs.
                budget(2 * mip_bytes(height, width) + 48 * 2**20)
                execute(f"render_{group:03d}", python(HERE / "evaluation.py", "render",
                        "--prepared", prepared, "--group", group, "--timeout", 1740), 1800)
            scores = batch / "dists_scores.json"
            if not scores.exists():
                execute(f"score_{group:03d}", python(HERE / "evaluation.py", "score",
                        "--prepared", prepared, "--output", scores), 900)
            batches.append({"group": group, "native_receipt": reference(frozen),
                            "prepared": reference(prepared), "optics_receipt": reference(actual_receipt),
                            "scores": reference(scores), "visual_review": "NOT_REVIEWED"})
        completed = {"status": "FOUR_PILOTS_RENDERED_SCORED_ROOT_REVIEW_PENDING",
                     "identity": reference(identity_path), "paid_manifest": reference(paid / "manifest.json"),
                     "qualification": reference(report), "batches": batches,
                     "cohort_bpp": manifest["cohort_bpp"], "full_Bistro_encoded": False,
                     "derivative_bytes": budget(), "paid_bundle_bytes_separate": manifest["actual_paid_bytes"],
                     "scope": "Four frozen research pilots only. Whole-image DISTS is diagnostic. No visual or production signature."}
        write(output / "completed_pipeline.json", completed)
        print(json.dumps({"completed": reference(output / "completed_pipeline.json")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--conditions-manifest", required=True)
    parser.add_argument("--constants-packet", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
