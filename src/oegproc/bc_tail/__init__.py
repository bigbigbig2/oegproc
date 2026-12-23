"""Hardware WebGPU BC7/BC5 Multi-Mode Page Tail (`oegproc.bc_tail`)."""
from __future__ import annotations

from oegproc.bc_tail.webgpu_bc import (
    BC_PAGES_SHAPE,
    EXPECTED_BC_TAIL_WGSL_CHARS,
    EXPECTED_BC_TAIL_WGSL_SHA256,
    RAW_MACRO288_BC_BYTES,
    decode_bc5_rg_blocks,
    decode_bc7_rgba_blocks,
    decode_bc7_rgba_blocks_u8,
    decode_macro288_bc_pages_software,
    gpu_lock,
    inspect_bc7_mode_and_rotation_histogram,
    load_sealed_bc_tail_wgsl,
    pack_bc5_block,
    pack_bc7_mode4_or_5_block,
    pack_bc7_mode6_block,
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
    stitch_quadrant_pages_to_256,
)

__all__ = [
    "BC_PAGES_SHAPE",
    "EXPECTED_BC_TAIL_WGSL_CHARS",
    "EXPECTED_BC_TAIL_WGSL_SHA256",
    "RAW_MACRO288_BC_BYTES",
    "decode_bc5_rg_blocks",
    "decode_bc7_rgba_blocks",
    "decode_bc7_rgba_blocks_u8",
    "decode_macro288_bc_pages_software",
    "gpu_lock",
    "inspect_bc7_mode_and_rotation_histogram",
    "load_sealed_bc_tail_wgsl",
    "pack_bc5_block",
    "pack_bc7_mode4_or_5_block",
    "pack_bc7_mode6_block",
    "run_webgpu_bc_tail_batch",
    "slice_macro288_to_quadrant_pages",
    "stitch_quadrant_pages_to_256",
]
