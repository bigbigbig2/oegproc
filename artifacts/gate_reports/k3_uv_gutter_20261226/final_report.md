# K3-GP Campaign Final Report: `GEOM554` Valid UV Gutter Padding on Sealed `V4.1` (`k3_uv_gutter_20261226`)

## 1. Provenance, Preregistration & Hardware Locks
- **Preregistration Record**: `docs/research/20261226-k3-geom554-uv-gutter-padding.md` (locked at local `master` commit `79ddb34`, protocol SHA-256 `7736a0ecea455460e7609e58e73bef03f5e4c6f04a180b74d22e7a46d4879a20`).
- **Frozen `V4.1` Exam Benchmark**: `benchmarks/v41_physical_source_v1/seal.json` (SHA-256 `9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827`); all 16 reconstructed windows matched `v41_inputs.json` `raw9_sha256` and `unchanged_array_sha256` bit-for-bit.
- **Encoding Frozen Prior to Any Judge Call**: All 128 logical evaluations (`72` unique `4 x 248,832 B` BC macroblock quartets) were encoded and frozen on disk (`encoding_frozen.json` SHA-256 `31d88f8be925411d22d066e4f312da577b29401e153424609f2680960ae694d6`) before invoking `Judge V3` or `diagnostics.py`.
- **Target Hardware Benchmark (`NVIDIA GeForce GTX 1650 Ti`)**:
  - Hardware `textureLoad` vs software BC7/BC5 reference decode max absolute difference: **`0.0`** across all `288` `288x288` macroblocks (`72 x 4`).
  - `16 px` `0-byte` BC Halo consistency: **`360 / 360` (`100%`) passed**.
  - Sealed `bc7_bc5_multimode_tail.wgsl` hardware `timestamp-query` (`24` rounds, `3` warmup): **`P50 = 0.6001–0.6123 ms` (`P95 = 0.6106–0.6225 ms`) per `288x288` macroblock** (`~2.42 ms` per `512x512` 4-macroblock window).

## 2. Whole-Benchmark Scoreboard (`16` Frozen `V4.1` Windows, Zero Per-Window Switching)

| Policy | `A2_raw` Pass | `A3_prep` (`Metal<=5->0`) Pass | `A_ready` (`A2 or A3`) | Gained vs Unpadded | Regressed vs Unpadded |
| --- | :---: | :---: | :---: | --- | --- |
| `sealed_unpadded` | `9/16` | `12/16` | **`12/16`** | — | — |
| `sealed_geom_padded` | `6/16` | `9/16` | **`9/16`** | `[]` | `old_drill_press_0_reflection`, `vintage_radio_transceiver_1`, `vintage_radio_transceiver_1_reflection` |
| `H_unpadded` | `12/16` | `15/16` | **`15/16`** | — | — |
| `H_geom_padded` | `8/16` | `11/16` | **`11/16`** | `[]` | `WetFloorSign_01_0`, `old_drill_press_0_reflection`, `vintage_radio_transceiver_1`, `vintage_radio_transceiver_1_reflection` |

## 3. Target 16th Window (`vintage_radio_transceiver_0_reflection`, `A3_prep`) Breakdown

| Policy | `o2_lab_de_p95` (`<= 1.20`) | `o2_slope_mean_jump_p95` (`<= 0.120`) | `o2_lean_cov_jump` (`<= 0.080`) | `Judge V3` (`G1/G2/G3`) | `dedup_g5` | `16 px` Halo | Overall |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `sealed_unpadded` | `2.4191` (FAIL) | `0.29047` (FAIL) | `0.55131` (FAIL) | PASS | PASS | PASS | FAIL |
| `sealed_geom_padded` | **`0.3955` (PASS)** | `0.29051` (FAIL) | `0.55221` (FAIL) | PASS | PASS | PASS | FAIL |
| `H_unpadded` | `1.4633` (FAIL) | `0.13172` (FAIL) | `0.17501` (FAIL) | PASS | PASS | PASS | FAIL |
| `H_geom_padded` | **`0.2235` (PASS)** | **`0.10655` (PASS)** | `0.22663` (FAIL) | PASS | PASS | PASS | FAIL |

## 4. Dual Root-Cause Diagnosis & Falsification Verdict
1. **Hypothesis Verdict (Falsified as a global 16/16 drop-in)**: Naive global `GEOM554` 0th-order Voronoi UV gutter padding does **not** achieve `16/16`; it drops `H` from `15/16` to `11/16` and `sealed` from `12/16` to `9/16`. Per stopping rules, we freeze this negative/mixed result without threshold relaxing or per-window switching.
2. **Exact Cause of the 16th Window Partial Breakthrough & Remaining Single Veto**:
   - Eliminating baked gutter contamination in `H_geom_padded` slashed `o2_lab_de_p95` by **`6.5x`** (`1.4633 -> 0.2235`, PASS) and brought `o2_slope_mean_jump_p95` below threshold (`0.13172 -> 0.10655`, PASS), confirming that first-order color and mean-normal jumps on `vintage_radio_transceiver_0_reflection` were indeed caused by UV gutter bleed into Chart A's `3–4 px` `45°` ribbon.
   - The sole remaining veto (`o2_lean_cov_jump = 0.22663 > 0.080`) persists because **0th-order piecewise-constant Voronoi replication** flattens normal variance perpendicular to the `3 px` `45°` diagonal ribbon inside `4x4` BC5 blocks while altering block min/max endpoint quantization relative to Chart B's axis-aligned `4x4` block (`x = 128..131`).
3. **Exact Cause of the 4 Regressions on Other 3D Windows**:
   - **10-bit `GEOM554` UV quantization clipping (`fx_minus_geom_pixels`)**: Because `GEOM554` quantizes UV vertices to 10-bit integers (`0..1023`, `~4.0 px` step on `4096x4096` sheets), `M_geom` under-covers `24–361` genuine active boundary texels (`WetFloorSign_01_0`: `24 px`, `vintage_radio_transceiver_1`: `124 px`, `vintage_radio_transceiver_1_reflection`: `133 px`, `old_drill_press_0_reflection`: `361 px`) and overwrites them with Voronoi copies. Every window with `fx_minus_geom_pixels >= 124` regressed on `G1_LOCK_BOUNDARY_IOU`.
   - **Unpadded GT boundary stencil coupling in frozen `Judge V3`**: `Judge V3` computes `3x3` Sobel, `7x7` Gaussian, and 2D FFT Phase Congruency on unpadded `gt_maps` before intersecting with `uv_active`; thus `gt_maps` fires `G1` semantic locks and `G3` LEAN slopes against its own raw baked UV-gutter step discontinuities, whereas padding `pr_maps` removes that artificial chart-edge step discontinuity in prediction.
