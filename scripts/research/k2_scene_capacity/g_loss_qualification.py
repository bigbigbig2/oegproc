"""CPU-only independent F64, mirror/alpha and native128 loss qualification."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import time

import numpy as np
import torch

from g_physics import GGXEnvironment, ROOT, canonical_normal, linear_to_srgb
from g_losses import DEFAULT_WEIGHTS, GSourceLoss, GramMatrix


def unit_np(value):
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def environment_np(direction, renderer):
    directions = renderer.env_directions.detach().numpy()
    colors = renderer.env_colors.detach().numpy()
    kappa = renderer.env_kappa.detach().numpy()
    return renderer.constant + np.sum(
        np.exp((np.sum(direction[..., None, :] * directions, axis=-1) - 1) * kappa)[..., None] * colors, axis=-2,
    )


def independent_numpy(fields, view, renderer):
    """Separate original inverse-CDF and uncancelled G/(NoV NoH) formulas."""
    points = renderer.sobol.detach().numpy()
    results = []
    for value in fields:
        nx, ny = 2 * value[3:5] - 1
        normal = unit_np(np.array([nx, ny, math.sqrt(max(1.e-8, 1 - nx * nx - ny * ny))]))
        nov = float(normal @ view)
        if nov <= 0:
            results.append(np.zeros(3))
            continue
        color = np.where(value[:3] <= .04045, value[:3] / 12.92, ((value[:3] + .055) / 1.055) ** 2.4)
        color *= value[5]
        roughness, metallic = value[6:8]
        up = np.array([0., 1., 0.])
        if 1 - abs(normal[1]) <= 1.e-7:
            up = np.array([0., 0., 1. if normal[1] > 0 else -1.])
        tangent = unit_np(np.cross(up, normal))
        bitangent = np.cross(normal, tangent)
        if roughness == 0:
            fresnel = .04 * (1 - metallic) + color * metallic
            fresnel += (1 - fresnel) * (1 - min(1., nov)) ** 5
            specular = fresnel * environment_np(unit_np(2 * nov * normal - view), renderer)
        else:
            specular = np.zeros(3)
            a2 = roughness ** 4
            for point in points:
                cosine = math.sqrt((1 - point[1]) / (1 + (a2 - 1) * point[1]))
                sine = math.sqrt(max(0., 1 - cosine * cosine))
                phi = 2 * math.pi * point[0]
                half = unit_np(tangent * sine * math.cos(phi) + bitangent * sine * math.sin(phi) + normal * cosine)
                voh = float(view @ half)
                light = unit_np(2 * voh * half - view)
                nol, noh = float(normal @ light), float(normal @ half)
                if nol <= 0 or noh <= 0 or voh <= 0:
                    continue
                denominator = (nol * math.sqrt(nov * nov * (1 - a2) + a2)
                               + nov * math.sqrt(nol * nol * (1 - a2) + a2))
                g = 2 * nol * nov / denominator
                f0 = .04 * (1 - metallic) + color * metallic
                fresnel = f0 + (1 - f0) * (1 - min(1., voh)) ** 5
                specular += fresnel * g * voh / (nov * noh) * environment_np(light, renderer)
            specular /= len(points)
        diffuse = np.zeros(3)
        for point in points:
            cosine = math.sqrt(1 - point[3])
            sine = math.sqrt(point[3])
            phi = 2 * math.pi * point[2]
            light = unit_np(tangent * sine * math.cos(phi) + bitangent * sine * math.sin(phi) + normal * cosine)
            half = unit_np(light + view)
            voh = float(view @ half)
            fresnel = .04 + .96 * (1 - np.clip(voh, 0, 1)) ** 5
            diffuse += color * (1 - metallic) * (1 - fresnel) * environment_np(light, renderer)
        results.append(specular + diffuse / len(points))
    return np.asarray(results)


def hemisphere_quadrature(roughness, nov, resolution):
    """Independent direct D*V*NoL hemisphere quadrature, unit-white metal."""
    z = (np.arange(resolution) + .5) / resolution
    phi = (np.arange(2 * resolution) + .5) * math.pi / resolution
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    light = np.stack([np.sqrt(1 - zz * zz) * np.cos(pp),
                      np.sqrt(1 - zz * zz) * np.sin(pp), zz], axis=-1)
    view = np.array([math.sqrt(1 - nov * nov), 0., nov])
    half = unit_np(light + view)
    nh = half[..., 2]
    a2 = roughness ** 4
    distribution = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    visibility = .5 / (zz * np.sqrt(nov * nov * (1 - a2) + a2)
                       + nov * np.sqrt(zz * zz * (1 - a2) + a2))
    return float(np.mean(distribution * visibility * zz) * 2 * math.pi)


def axial_adaptive_quadrature(roughness):
    from scipy.integrate import quad
    a2 = roughness ** 4
    def integrand(z):
        nh_squared = (1 + z) * .5
        distribution = a2 / (math.pi * (nh_squared * (a2 - 1) + 1) ** 2)
        visibility = .5 / (z + math.sqrt(z * z * (1 - a2) + a2))
        return 2 * math.pi * distribution * visibility * z
    value, estimate = quad(integrand, 0., 1., epsabs=1.e-11, epsrel=1.e-11)
    return float(value), float(estimate)


def physics_qualification() -> dict:
    renderer = GGXEnvironment()
    rows = []
    for roughness in (0., 1.e-6, .04, .35, 1.):
        for metal in (0., .4, 1.):
            rows.append([.7, .35, .15, .58, .45, .6, roughness, metal, .7])
    array = np.array(rows, np.float64)
    fields = torch.from_numpy(array.T.copy()).view(1, 9, 1, -1)
    comparisons = []
    for nov in (1., .5, .125, 1.e-6):
        view = torch.tensor([math.sqrt(1 - nov * nov), 0., nov], dtype=torch.float64)
        actual = renderer.foreground(fields, view).reshape(3, -1).T.detach().numpy()
        expected = independent_numpy(array, view.numpy(), renderer)
        error = float(np.max(np.abs(actual - expected)))
        if error > 2.e-9:
            raise RuntimeError(f"Independent F64 GGX mismatch at view {nov}: {error}")
        comparisons.append({"geometric_nov": nov, "samples": len(array), "max_error": error})
    white = GGXEnvironment(constant_environment=1.)
    mirror_fields = torch.tensor([1., 1., 1., .5, .5, 1., 0., 1., 1.], dtype=torch.float64).view(1, 9, 1, 1)
    mirror_errors = []
    for nov in (1., .5, .125, 1.e-8):
        view = torch.tensor([math.sqrt(1 - nov * nov), 0., nov], dtype=torch.float64)
        value = white.foreground(mirror_fields, view)
        error = float((value - 1).abs().max())
        if error > 4 * np.finfo(np.float64).eps:
            raise RuntimeError("Unit environment exact mirror failed")
        mirror_errors.append({"nov": nov, "max_error_from_one": error})
    back = white.foreground(mirror_fields, torch.tensor([0., 0., -1.], dtype=torch.float64))
    if torch.count_nonzero(back):
        raise RuntimeError("Invalid view hemisphere did not return zero")
    quadrature = []
    dense = GGXEnvironment(ray_count=65536, constant_environment=1.)
    for roughness, nov in ((.35, 1.), (.8, .125)):
        material = mirror_fields.clone()
        material[:, 6] = roughness
        view = torch.tensor([math.sqrt(1 - nov * nov), 0., nov], dtype=torch.float64)
        exact_128 = hemisphere_quadrature(roughness, nov, 128)
        exact_256 = hemisphere_quadrature(roughness, nov, 256)
        if nov == 1.:
            reference, integration_error = axial_adaptive_quadrature(roughness)
            reference_method = "Independent SciPy adaptive direct-BRDF axial hemisphere integral"
        else:
            reference = hemisphere_quadrature(roughness, nov, 1024)
            integration_error = None
            reference_method = "Independent direct-BRDF 1024x2048 hemisphere midpoint quadrature"
        high = float(dense.foreground(material, view).mean())
        low = float(white.foreground(material, view).mean())
        quadrature.append({"roughness": roughness, "nov": nov,
                           "direct_hemisphere_128": exact_128, "direct_hemisphere_256": exact_256,
                           "direct_hemisphere_reference": reference, "reference_method": reference_method,
                           "adaptive_error_estimate": integration_error,
                           "importance_samples_65536": high, "actual_training_samples_8": low,
                           "high_sample_absolute_error": abs(high - reference),
                           "eight_sample_absolute_error": abs(low - reference)})
    del dense
    gc.collect()
    gradients = []
    for roughness in (0., 1.e-8, 1.e-5, .04, .4):
        data = torch.tensor([.7, .35, .15, .58, .45, .6, roughness, .4, .7], dtype=torch.float64)
        data = data.view(1, 9, 1, 1).requires_grad_()
        value = renderer(data, {"alpha_mode": "BLEND"}, {"view_index": 2}).sum()
        derivative, = torch.autograd.grad(value, data)
        if not torch.isfinite(derivative).all():
            raise RuntimeError(f"Nonfinite high-gloss gradient at roughness {roughness}")
        h = 1.e-6 if roughness > 1.e-6 else 1.e-8
        plus, minus = data.detach().clone(), data.detach().clone()
        plus[:, 6] += h
        minus[:, 6] = max(0., roughness - h)
        step = float(plus[:, 6] - minus[:, 6])
        with torch.no_grad():
            fd = float((renderer(plus, {"alpha_mode": "BLEND"}, {"view_index": 2}).sum()
                        - renderer(minus, {"alpha_mode": "BLEND"}, {"view_index": 2}).sum()) / step)
        gradients.append({"roughness": roughness, "all_nine_gradient": derivative.flatten().tolist(),
                          "roughness_autograd": float(derivative[:, 6]), "roughness_finite_difference": fd})
    alpha_results = []
    for mode, alpha in (("OPAQUE", .2), ("MASK", .4), ("MASK", .5), ("BLEND", .3)):
        data = mirror_fields.clone()
        data[:, 8] = alpha
        semantics = {"alpha_mode": mode, "alpha_cutoff": .5}
        view = renderer.view(data, {"view_index": 1})
        foreground = renderer.foreground(data, view)
        coverage = 1. if mode == "OPAQUE" else (float(alpha >= .5) if mode == "MASK" else alpha)
        expected = coverage * foreground + (1 - coverage) * renderer.environment(-view).view(1, 3, 1, 1)
        actual = renderer(data, semantics, {"view_index": 1})
        error = float((actual - expected).abs().max())
        if error > 2.e-15:
            raise RuntimeError("Paid alpha compositing branch mismatch")
        alpha_results.append({"mode": mode, "alpha": alpha, "max_error": error})
    return {"independent_f64": comparisons, "rough_zero_unit_mirror": mirror_errors,
            "hemisphere_integrals": quadrature, "high_gloss_gradients": gradients,
            "alpha_branches": alpha_results, "source_identity": renderer.source_identity()}


def qualify(weights_path: Path) -> dict:
    torch.set_num_threads(2)
    started = time.perf_counter()
    physics = physics_qualification()
    criterion = GSourceLoss(weights_path)
    generator = torch.Generator().manual_seed(4127)
    base = torch.tensor([.45, .35, .25, .55, .52, .8, .28, .4, .7]).view(1, 9, 1, 1)
    source = (base + .02 * torch.rand((1, 9, 128, 128), generator=generator)).requires_grad_()
    candidate = (source.detach() + .01).requires_grad_()
    total, terms = criterion(candidate, source, {"alpha_mode": "BLEND"}, {"view_index": 2})
    total.backward()
    if candidate.grad is None or not torch.isfinite(candidate.grad).all():
        raise RuntimeError("Native128 five-loss candidate gradients are nonfinite or missing")
    head_gradients = candidate.grad.abs().mean((0, 2, 3)).tolist()
    if any(value <= 0 for value in head_gradients) or source.grad is not None:
        raise RuntimeError("Nine-field gradients are inactive or frozen source received gradients")
    if any(parameter.grad is not None or parameter.requires_grad for parameter in criterion.vgg.parameters()):
        raise RuntimeError("VGG loss network acquired trainable gradients")
    with torch.no_grad():
        identical, identity_terms = criterion(source.detach(), source.detach(),
                                              {"alpha_mode": "MASK", "alpha_cutoff": .5}, {"view_index": 0})
        if float(identical) != 0:
            raise RuntimeError("Identical native source has a nonzero five-part loss")
        feature_shapes = [list(value.shape) for value in criterion.vgg(source[:, :3])]
    fixture = torch.rand((2, 5, 4, 7), dtype=torch.float64, generator=generator)
    actual = GramMatrix()(fixture).numpy()
    arrays = fixture.numpy()
    reference = np.empty_like(actual)
    for batch in range(2):
        for first in range(5):
            for second in range(5):
                reference[batch, first, second] = np.mean(arrays[batch, first] * arrays[batch, second])
    gram_error = float(np.max(np.abs(actual - reference)))
    if gram_error > 8 * np.finfo(np.float64).eps:
        raise RuntimeError("Original Gram FF^T/HW formula mismatch")
    from train import rss_bytes
    rss = rss_bytes()
    if rss > 3 * 1024 ** 3:
        raise RuntimeError("CPU source-loss qualification exceeded 3 GiB RSS")
    paths = [Path(__file__), Path(__file__).with_name("g_physics.py"), Path(__file__).with_name("g_losses.py")]
    protocol_commit = subprocess.check_output(
        ["git", "rev-parse", "ef17843"], cwd=ROOT, timeout=15,
    ).decode("ascii").strip()
    protocol = subprocess.check_output(
        ["git", "show", f"{protocol_commit}:docs/research/20261230-k2-scene-capacity.md"],
        cwd=ROOT, timeout=15,
    )
    return {
        "status": "PASS_CPU_NUMERIC_AND_GRADIENT_QUALIFICATION", "physics": physics,
        "protocol_commit": protocol_commit, "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "native128_loss_terms": {key: float(value.detach()) for key, value in terms.items()},
        "native128_total": float(total.detach()), "all_nine_candidate_abs_mean_gradients": head_gradients,
        "source_gradient": "NONE", "vgg_parameter_gradients": "NONE_FROZEN",
        "identical_source_terms": {key: float(value) for key, value in identity_terms.items()},
        "native128_vgg_feature_shapes": feature_shapes, "independent_gram_max_error": gram_error,
        "feature_parameter_bytes": sum(value.numel() * value.element_size() for value in criterion.vgg.parameters()),
        "cpu_rss_bytes": rss, "seconds": time.perf_counter() - started,
        "loss_source_identity": criterion.source_identity(),
        "source_code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "limitations": [
            "CPU only; original GLSL archive was read and pinned, its hardware shader was not executed.",
            "Eight-ray-per-lobe integration is finite-sample; measured hemisphere differences are diagnostics, not visual gates.",
            "Surface reflection plus real alpha only; emissive/transmission/refraction require the complete independent paid 3D path.",
            "VGG16 replaces original VGG19, retaining the author Gram and circular-padding conventions.",
            "No G fitting, GPU memory/timing, visual, compression, client or product qualification occurred.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    arguments = parser.parse_args()
    output = Path(arguments.out).resolve()
    permitted = [ROOT / "artifacts" / name for name in
                 ("gate_reports", "tmp_probes", "scene_paks", "static_bundles", "prior_checkpoints")]
    if not any(output.is_relative_to(root.resolve()) for root in permitted):
        raise ValueError("Qualification output must be inside an authorized artifacts directory")
    output.mkdir(parents=True, exist_ok=True)
    report = qualify(Path(arguments.weights).resolve())
    path = output / f"cpu_qualification_{time.time_ns()}.json"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"report": str(path), "status": report["status"],
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "seconds": report["seconds"], "cpu_rss_bytes": report["cpu_rss_bytes"]}, indent=2))
