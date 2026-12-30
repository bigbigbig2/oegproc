"""Selected original Neural Texture Noise2D device port and CPU references.

Only the TensorAccessor/launch ABI is adapted. Original device function bodies,
constants, scalar types, loop order, and coordinate mutation are retained.
This is not the full upstream pipeline or a portable replacement hash.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

UPSTREAM = Path(__file__).resolve().parent / "upstream/neuraltexture"
REVISION = "95f2573f20d46b0bb5f67ae17c5c1cc3dc13343c"
PHI = 1.61803398874989484820459 * 0.1
PI = 3.14159265358979323846264 * 0.1
SQ2 = 1.41421356237309504880169 * 10000.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upstream_identity():
    manifest = json.loads((UPSTREAM / "manifest.json").read_bytes())
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected upstream revision")
    for item in manifest["files"]:
        if sha(UPSTREAM / item["file"]) != item["lf_sha256"]:
            raise ValueError(f"Changed archived author source {item['file']}")
    return manifest


def braced_block(text, start):
    opening = text.index("{", start)
    depth = 1
    index = opening + 1
    while depth:
        depth += (text[index] == "{") - (text[index] == "}")
        index += 1
    return text[start:index]


def device_code(corrected_gradient=False):
    upstream_identity()
    original = (UPSTREAM / "noise_cuda_kernel.cu").read_text(encoding="utf8")
    start = original.index("const double PHI")
    end = original.index("template <typename scalar_t>\n__global__")
    functions = original[start:end]
    accessor = "torch::TensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t>"
    if functions.count(accessor) != 2:
        raise ValueError("Unexpected original device signatures")
    functions = functions.replace(accessor, "OEGPosition<scalar_t>")
    # NVRTC 13 rejects a scalar restrict qualifier and has no unambiguous
    # pow(int,int) overload. Neither edit changes scalar type or loop count.
    functions = functions.replace("scalar_t __restrict__ seed", "scalar_t seed")
    functions = functions.replace("pow(2, dim)", "pow(2.0, dim)")
    backward_start = original.index("__global__ void noise_cuda_backward_kernel")
    loop_start = original.index("for(unsigned int j = 0; j < pow(2, dim); j++)", backward_start)
    backward_loop = braced_block(original, loop_start).replace("pow(2, dim)", "pow(2.0, dim)")
    if corrected_gradient:
        wrong_index = "auto pos = (current_position[p] - 0.5);"
        if backward_loop.count(wrong_index) != 1:
            raise ValueError("Unexpected original derivative expression")
        # For derivative p, every other interpolation axis contributes its
        # own barycentric factor. That coordinate belongs to axis i, not p.
        backward_loop = backward_loop.replace(wrong_index, "auto pos = (current_position[i] - 0.5);")
    prefix = r'''
template <typename T> T oeg_identity(T x) { return x; }
template <typename T> struct OEGPosition {
    T* data;
    __device__ __forceinline__ T& operator[](unsigned int index) { return data[index]; }
};
'''
    derivative = '''
template <typename scalar_t>
__device__ __forceinline__ void oeg_original_derivative(
    OEGPosition<scalar_t> current_position,
    OEGPosition<scalar_t> current_d_position,
    scalar_t current_seed, const int dim) {
''' + backward_loop + "\n}\n"
    entry = r'''
template <typename T> void oeg_noise2d(
    T x, T y, T seed, T& nearest, T& bilinear,
    T& post_x, T& post_y, T& grad_x, T& grad_y) {
    T coordinates[3] = {x, y, T(0)};
    T gradient[3] = {T(0), T(0), T(0)};
    OEGPosition<T> point = {coordinates};
    OEGPosition<T> derivative = {gradient};
    nearest = get_nearest_noise(point, seed, 2);
    bilinear = get_bilinear_noise(point, seed, 2);
    post_x = coordinates[0];
    post_y = coordinates[1];
    oeg_original_derivative(point, derivative, seed, 2);
    grad_x = gradient[0];
    grad_y = gradient[1];
}
'''
    return prefix + functions + derivative + entry


def make_device_operator(corrected_gradient=False):
    # Construct only while holding the repository GPU mutex.
    from torch.cuda.jiterator import _create_multi_output_jit_fn
    return _create_multi_output_jit_fn(device_code(corrected_gradient), num_outputs=6)


def make_autograd_noise(corrected_gradient=False):
    """Functional Torch adapter, preserving the device's post-forward state.

    The original nearest branch has zero coordinate derivative almost
    everywhere. Seeds are nondifferentiable, as in the author's NoiseFunction.
    The caller's coordinate storage is not mutated by this functional adapter.
    """
    import torch
    operator = make_device_operator(corrected_gradient)

    class SelectedNoise2D(torch.autograd.Function):
        @staticmethod
        def forward(context, coordinates, seeds):
            values = operator(coordinates[:, 0], coordinates[:, 1], seeds)
            context.save_for_backward(values[4], values[5])
            return torch.stack([values[0], values[1]], dim=1)

        @staticmethod
        def backward(context, upstream_gradient):
            dx, dy = context.saved_tensors
            gradient = torch.stack([upstream_gradient[:, 1] * dx,
                                    upstream_gradient[:, 1] * dy], dim=1)
            return gradient, None

    return SelectedNoise2D.apply


def nearest_reference(x, y, seed, dtype=np.float64):
    """Independent scalar expression for the original hash on a CPU libm."""
    cast = np.dtype(dtype).type
    x, y, seed = cast(x), cast(y), cast(seed)
    bx = float(cast(math.floor(float(x)))) * (float(seed) + PHI) - PHI
    by = float(cast(math.floor(float(y)))) * (float(seed) + PHI) - PI
    value = math.tan(math.sqrt(bx * bx + by * by + 1.0e-8)) * SQ2
    return cast(value - math.floor(value))


def scalar_reference(x, y, seed, dtype=np.float64):
    """CPU scalar reference retaining the author's storage rounding and state."""
    cast = np.dtype(dtype).type
    position = [cast(x), cast(y)]
    seed = cast(seed)
    nearest = nearest_reference(*position, seed, dtype)
    total = cast(0)
    for corner in range(4):
        fraction = [float(value) - .5 - math.floor(float(value) - .5) for value in position]
        offsets = [(corner >> axis) & 1 for axis in range(2)]
        weight = math.prod(fraction[axis] if offsets[axis] else 1 - fraction[axis] for axis in range(2))
        position = [cast(float(value) + offset - .5) for value, offset in zip(position, offsets)]
        hashed = nearest_reference(*position, seed, dtype)
        total = cast(float(total) + weight * float(hashed))
        position = [cast(float(value) - (offset - .5)) for value, offset in zip(position, offsets)]
    post = position.copy()
    gradient = [cast(0), cast(0)]
    for corner in range(4):
        fractions = [float(value) - .5 - math.floor(float(value) - .5) for value in position]
        offsets = [(corner >> axis) & 1 for axis in range(2)]
        derivative_weights = [cast(1), cast(1)]
        for axis in range(2):
            for derivative_axis in range(2):
                if derivative_axis == axis:
                    factor = 1.0 if offsets[axis] else -1.0
                else:
                    factor = fractions[derivative_axis] if offsets[axis] else 1 - fractions[derivative_axis]
                derivative_weights[derivative_axis] = cast(float(derivative_weights[derivative_axis]) * factor)
        position = [cast(float(value) + offset - .5) for value, offset in zip(position, offsets)]
        hashed = nearest_reference(*position, seed, dtype)
        for axis in range(2):
            gradient[axis] = cast(gradient[axis] + cast(derivative_weights[axis] * hashed))
        position = [cast(float(value) - (offset - .5)) for value, offset in zip(position, offsets)]
    return np.asarray([nearest, total, *post, *gradient], dtype=dtype)


def bilinear_identity(x, y, corner_values):
    """Independent four-corner interpolation and analytical partials."""
    fx, fy = (x - .5) % 1, (y - .5) % 1
    a, b, c, d = [float(value) for value in corner_values]
    value = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    dx = (b - a) * (1 - fy) + (d - c) * fy
    dy = (c - a) * (1 - fx) + (d - b) * fx
    return np.asarray([value, dx, dy])
