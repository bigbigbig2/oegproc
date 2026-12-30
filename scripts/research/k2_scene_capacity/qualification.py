"""CPU-only original AFNTC/local sampler, quantizer and gradient qualification."""
from __future__ import annotations

import json
import hashlib
import contextlib
import io
import time
import platform
from pathlib import Path

import numpy as np
import torch

from model import (
    build_shared_decoder, canonical_source_to_network, decode_points, make_latent_logits,
    original_sample_periodic_bilinear, quantize_ste_u8grid,
    sample_periodic_bilinear_local,
)


def numpy_periodic_sample(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Independent explicit NumPy four-corner reference, in float64."""
    plane = texture[0].astype(np.float64)
    height, width = plane.shape[-2:]
    position = np.remainder(uv.astype(np.float64), 1.0) * [width, height] - 0.5
    lower = np.floor(position).astype(np.int64)
    fraction = position - lower
    x0, y0 = lower[:, 0] % width, lower[:, 1] % height
    x1, y1 = (x0 + 1) % width, (y0 + 1) % height
    result = np.zeros((len(uv), plane.shape[0]), np.float64)
    for x, y, weight in (
        (x0, y0, (1 - fraction[:, 0]) * (1 - fraction[:, 1])),
        (x1, y0, fraction[:, 0] * (1 - fraction[:, 1])),
        (x0, y1, (1 - fraction[:, 0]) * fraction[:, 1]),
        (x1, y1, fraction[:, 0] * fraction[:, 1]),
    ):
        result += plane[:, y, x].T * weight[:, None]
    return result


def check_physical_source_target(values: np.ndarray) -> dict:
    """Independent canonical physical conversion, without observer inputs."""
    values = np.asarray(values, dtype=np.float32)
    nx, ny = values[:, 3], values[:, 4]
    nz = np.sqrt(np.maximum(np.float32(1.e-8), np.float32(1.) - nx * nx - ny * ny))
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    expected = values.copy()
    expected[:, 3] = np.float32(.5) * (nx / length) + np.float32(.5)
    expected[:, 4] = np.float32(.5) * (ny / length) + np.float32(.5)
    actual = canonical_source_to_network(torch.from_numpy(values)).numpy()
    error = float(np.max(np.abs(actual - expected)))
    if error > 2 * np.finfo(np.float32).eps:
        raise RuntimeError(f"Physical source target differs from canonical XYZ conversion: {error}")
    other = [0, 1, 2, 5, 6, 7, 8]
    if not np.array_equal(actual[:, other], values[:, other]):
        raise RuntimeError("Physical target conversion changed a non-normal field")
    if np.any(actual[:, 3:5] < 0) or np.any(actual[:, 3:5] > 1):
        raise RuntimeError("Physical source target escaped UNORM")
    return {
        "samples": len(values), "raw_xy_outside_disk": int(np.count_nonzero(nx * nx + ny * ny > 1)),
        "target_max_error_against_canonical_numpy_xyz": error,
        "non_normal_fields_exact": True,
        "maximum_target_signed_xy_radius_squared": float(np.max(np.sum((actual[:, 3:5] * 2 - 1) ** 2, axis=1))),
    }


def actual_source_normal_cases(manifest_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    materials = {int(row["material"]): row for row in manifest["materials"]}
    cases = []
    for material in (15, 40):
        row = materials[material]
        path = Path(row.get("path", row.get("source_path", "")))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"Physical source qualification SHA mismatch for material {material}")
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(source.shape) != row["native_shape"] or source.dtype != np.float32:
            raise ValueError("Physical source qualification header mismatch")
        inspected = 0
        found = None
        try:
            for top in range(0, source.shape[0], 32):
                strip = np.asarray(source[top:top + 32])
                outside = strip[:, :, 3] ** 2 + strip[:, :, 4] ** 2 > 1
                inspected += int(outside.size)
                indices = np.flatnonzero(outside)[:256]
                if len(indices):
                    values = np.array(strip.reshape(-1, 9)[indices], copy=True)
                    found = check_physical_source_target(values)
                    break
        finally:
            source._mmap.close()
        if found is None:
            raise RuntimeError(f"Declared problematic source {material} yielded no outside-disk samples")
        cases.append({"material": material, "source_sha256": digest,
                      "inspected_pixels": inspected, **found})
    return cases


def qualify_boundary_reference_retention() -> dict:
    """Tiny CPU shards exercise retirement after multiple QAT generations."""
    import train
    root = Path(__file__).resolve().parents[3]
    out = (root / "artifacts/tmp_probes/k2_scene_capacity_20261230/physical_qualification"
           / f"boundary_reference_fixture_{time.time_ns()}")
    shard_directory = out / "shards"
    shard_directory.mkdir(parents=True)
    config = {
        "minimum_free_bytes": 40 * train.GIB,
        "checkpoint_quota_bytes": 24 * train.GIB,
        "cpu_rss_limit_bytes": 3 * train.GIB,
    }

    def shard(owner: int, visit: int) -> dict:
        path = shard_directory / f"owner_{owner}_visit_{visit}.pt"
        torch.save({"fixture_only": True, "value": torch.arange(17) + visit}, path)
        return {"path": str(path.resolve()), "sha256": train.sha256(path),
                "bytes": path.stat().st_size}

    def state(step: int, references: list[dict]) -> dict:
        return {
            "format": train.MODEL_FORMAT, "identity": {"qualification_fixture": True},
            "global_step": step, "qat_boundary": 2,
            "phase": "f32" if step == 2 else "q8",
            "shared_state_dict": {"fixture": torch.arange(3)},
            "scope": "CPU_TINY_SHARD_REFERENCE_FIXTURE_NO_TRAINING",
            "materials": [{"material": owner, "latent_owner": owner, "latent_shard": reference}
                          for owner, reference in zip((7, 8), references)],
        }

    first, second = shard(7, 1), shard(8, 1)
    with contextlib.redirect_stdout(io.StringIO()):
        boundary_state = state(2, [first, second])
        train.write_global(out, boundary_state, config)
        # Resume must recognize the same durable boundary without replacing it.
        frozen_sha = train.sha256(out / "f32_boundary.pt")
        train.freeze_f32_boundary(out, boundary_state, config)
        if train.sha256(out / "f32_boundary.pt") != frozen_sha:
            raise RuntimeError("Idempotent boundary recovery changed its immutable manifest")
        third = shard(7, 2)
        train.write_global(out, state(3, [third, second]), config)
        fourth = shard(8, 2)
        train.write_global(out, state(4, [third, fourth]), config)
        fifth = shard(7, 3)
        train.write_global(out, state(5, [fifth, fourth]), config)
        sixth = shard(8, 3)
        train.write_global(out, state(6, [fifth, sixth]), config)
    frozen = train.load_global(out / "f32_boundary.pt")
    for row in frozen["materials"]:
        reference = row["latent_shard"]
        path = Path(reference["path"])
        if not path.exists() or train.sha256(path) != reference["sha256"]:
            raise RuntimeError("QAT retirement destroyed a frozen F32 evidence shard")
    if Path(third["path"]).exists():
        raise RuntimeError("An unreferenced QAT recovery shard was not retired")
    names = sorted(path.name for path in train.checkpoint_files(out))
    if names != ["f32_boundary.pt", "latest.pt", "previous.pt"]:
        raise RuntimeError("Global reference protection does not cover all three manifests")
    return {
        "status": "PASS_CPU_TINY_SHARD_REFERENCE_RETENTION",
        "fixture_directory": str(out), "qat_generations_after_boundary": 4,
        "protected_global_manifests": names, "f32_shards_rehashed_valid": 2,
        "obsolete_qat_shard_retired": True, "boundary_sha256": frozen_sha,
        "scope": "Tiny CPU-only checkpoint reference test. No GPU, training, source data or quality claim.",
    }


def qualify(source_manifest: Path | None = None) -> dict:
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(20261230)
    uv = torch.cat([
        torch.rand((513, 2), generator=generator) * 8 - 4,
        torch.tensor([[0., 0.], [1., 1.], [-1., -1.], [.5, .5],
                      [1.000001, -.000001], [-3.25, 4.75]]),
    ])
    rows = []
    maximum_error = 0.0
    maximum_gradient_error = 0.0
    for height, width in [(1, 1), (1, 13), (7, 1), (7, 13), (32, 19)]:
        texture = torch.rand((1, 4, height, width), generator=generator)
        author_input = texture.clone().requires_grad_()
        local_input = texture.clone().requires_grad_()
        original = original_sample_periodic_bilinear(author_input, uv)
        local = sample_periodic_bilinear_local(local_input, uv)
        independent = numpy_periodic_sample(texture.numpy(), uv.numpy())
        error = float((original - local).abs().max().detach())
        numpy_error = float(np.max(np.abs(local.detach().numpy() - independent)))
        weights = torch.rand(original.shape, generator=generator)
        (original * weights).sum().backward()
        (local * weights).sum().backward()
        gradient_error = float((author_input.grad - local_input.grad).abs().max())
        # Degenerate textures accumulate hundreds of contributions at one cell.
        # Compare relative float32 accumulation roundoff as well as absolute error.
        gradient_bound = float(32 * np.finfo(np.float32).eps * max(
            1.0, float(author_input.grad.abs().max()),
        ))
        if error > 8e-6 or numpy_error > 8e-6 or gradient_error > gradient_bound:
            raise RuntimeError(
                f"Sampler mismatch H={height},W={width}: "
                f"forward={error},numpy={numpy_error},gradient={gradient_error}"
            )
        maximum_error = max(maximum_error, error, numpy_error)
        maximum_gradient_error = max(maximum_gradient_error, gradient_error)
        rows.append(dict(height=height, width=width, samples=len(uv),
                         original_local_max=error, numpy_max=numpy_error,
                         gradient_max=gradient_error, gradient_roundoff_bound=gradient_bound))
    large_rows = []
    for height, width in [(1024, 2048), (2048, 2048)]:
        texture = torch.rand((1, 1, height, width), generator=generator)
        native_height, native_width = height * 2, width * 2
        x = torch.randint(native_width, (4096,), generator=generator)
        y = torch.randint(native_height, (4096,), generator=generator)
        center_uv = torch.stack([(x.float() + .5) / native_width,
                                 (y.float() + .5) / native_height], dim=1)
        boundary_uv = torch.tensor([
            [0., 0.], [1., 1.], [-1., -1.],
            [.5 / native_width, .5 / native_height],
            [(native_width - .5) / native_width, (native_height - .5) / native_height],
            [-.5 / native_width, 1. + .5 / native_height],
        ])
        native_uv = torch.cat([center_uv, boundary_uv])
        original = original_sample_periodic_bilinear(texture, native_uv)
        local = sample_periodic_bilinear_local(texture, native_uv)
        independent = numpy_periodic_sample(texture.numpy(), native_uv.numpy())
        # Audit the exact float32 padded-grid coordinates used by the author.
        size = native_uv.new_tensor([width, height])
        padded_size = size + 2
        wrapped = native_uv.remainder(1.)
        grid = ((wrapped * size + 1.) / padded_size) * 2. - 1.
        recovered = (grid.double() + 1.) * .5 * padded_size.double() - 1.5
        desired = wrapped.double() * size.double() - .5
        coordinate_error = (recovered - desired).abs().amax(dim=0)
        # For [0,1] texels, bilinear output is 1-Lipschitz per texel axis.
        # Two float32 multiplies/adds in grid_sample unnormalization contribute
        # at most 2*eps*size per axis, with 8*eps final interpolation allowance.
        bound = float(coordinate_error.sum()) + 2 * np.finfo(np.float32).eps * (width + height)
        bound = float(bound + 8 * np.finfo(np.float32).eps)
        error = float((original - local).abs().max())
        numpy_error = float(np.max(np.abs(local.numpy() - independent)))
        if error > bound or numpy_error > 8 * np.finfo(np.float32).eps:
            raise RuntimeError(f"Native latent coordinate mismatch {height}x{width}: {error}/{bound}")
        maximum_error = max(maximum_error, error, numpy_error)
        large_rows.append({
            "latent_shape": [height, width], "native_shape": [native_height, native_width],
            "samples": len(native_uv), "native_centers": len(center_uv),
            "boundary_wrap_points": boundary_uv.tolist(),
            "original_local_max": error, "local_numpy_max": numpy_error,
            "padded_coordinate_error_xy_texels": coordinate_error.tolist(),
            "derived_original_output_bound": bound,
        })
    values = torch.cat([
        torch.linspace(-0.25, 1.25, 1001),
        (torch.arange(255, dtype=torch.float32) + .5) / 255,
    ]).requires_grad_()
    actual = quantize_ste_u8grid(values, 8)
    expected = torch.floor(values.detach().clamp(0, 1) * 255 + .5) / 255
    if not torch.equal(actual.detach(), expected):
        raise RuntimeError("Original Q8 STE differs from documented byte values")
    actual.sum().backward()
    expected_gradient = ((values.detach() >= 0) & (values.detach() <= 1)).float()
    if not torch.equal(values.grad, expected_gradient):
        raise RuntimeError("Original Q8 STE clamp gradient is inconsistent")
    torch.manual_seed(20261230)
    shared = build_shared_decoder()
    latents = make_latent_logits((17, 31, 9), generator=generator)
    for quantized in (False, True):
        original = decode_points(shared, latents, uv, quantized, "original")
        local = decode_points(shared, latents, uv, quantized, "local")
        error = float((original - local).abs().max().detach())
        if error > 3e-6 or local.shape != (len(uv), 9):
            raise RuntimeError(f"Full model mismatch, quantized={quantized}: {error}")
        if float(local[:, 3:5].square().sum(1).max().detach()) > 1.000001:
            raise RuntimeError("Native signed XY escapes unit disk")
    train_latents = {key: value.clone().requires_grad_() for key, value in latents.items()}
    loss = decode_points(shared, train_latents, uv[:73], True).square().mean()
    loss.backward()
    gradients = [parameter.grad for parameter in shared.parameters()]
    gradients.extend(value.grad for value in train_latents.values())
    if any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("Shared decoder/latent Q8 gradients are missing or nonfinite")
    second_latents = make_latent_logits((19, 33, 9), generator=generator)
    first = decode_points(shared, latents, uv[:3])
    second = decode_points(shared, second_latents, uv[:3])
    if first.shape != second.shape:
        raise RuntimeError("One shared decoder did not accept different rectangular sources")
    source_targets = np.full((9, 9), .25, np.float32)
    source_targets[:, 3:5] = np.array([
        [-1., -1.], [1., 1.], [-1., 1.], [.9, .8], [1., 0.],
        [.8, .6], [.5, .5], [0., 0.], [-.2, -.3],
    ], dtype=np.float32)
    physical_target_case = check_physical_source_target(source_targets)
    actual_target_cases = actual_source_normal_cases(source_manifest) if source_manifest else []
    boundary_case = qualify_boundary_reference_retention()
    return {
        "status": "PASS_CPU_QUALIFICATION",
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "python": platform.python_version(), "device": "cpu",
        "sampler_cases": rows, "maximum_forward_error": maximum_error,
        "native_latent_cases": large_rows,
        "maximum_gradient_error": maximum_gradient_error,
        "quantizer_samples": values.numel(),
        "shared_parameter_count": sum(parameter.numel() for parameter in shared.parameters()),
        "physical_source_target_fixture": physical_target_case,
        "actual_source_physical_target_cases": actual_target_cases,
        "f32_boundary_reference_retention": boundary_case,
        "scope": "Original/local/NumPy sampling, degenerate rectangles, wrapping, Q8 ties/clamp, shared native-nine forward and finite gradients. No GPU, source training, optical quality or product claim.",
    }


if __name__ == "__main__":
    print(json.dumps(qualify(), indent=2))
