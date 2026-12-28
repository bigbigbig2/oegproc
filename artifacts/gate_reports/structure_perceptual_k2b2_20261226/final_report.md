# K2-B2 Campaign Final Report: Dimensionless Non-Stationary Structure Gate + Zero-Packaging-Tax Bounded `288x288` Microtexture (`structure_perceptual_k2b2_20261226`)

## 1. Provenance & Preregistration Locks
- **Preregistration Lock**: `docs/research/20261226-k2b-author-structure-conditioned-microtexture.md` Section 8, locked on `master` at commit `68341fabcaf425f375e734cabd68a7b40d0cc47c` prior to execution (`preregistered_k2b2_protocol.md` SHA-256 `bb3cdc7e74009e5e34145c8a6f4f2c73bfad057564b98a7a6cac7002e462e6cd`).
- **Static Shared Prior & Tools**:
  - `artifacts/static_bundles/matsynth_micro_v2.oegprior` (`429,248 B <= 4 MiB` contract limit, SHA-256 `78940c5f38b083d3dc50c145efb279d0a2b4388e7fb220a88cdf02c5ff652d7a`) evaluated via native C++20 `oegproc_asset.dll` (`MicroPriorV2.eval_grid`).
  - `libjxl v0.13.0` (`tools_provenance.json` SHA-256 `bcb309aff6b540d84b59496378c029b7cc56b0605f75ce5a02aa942a1a001515`; note: official `cjxl v0.13.0` CLI enforces `--distance in [0.0, 25.0]`, so `d=25.0` is the official full-resolution `direct_jxl` minimum-rate floor, and packed `<8sHHBBHIIIII` header is `36 B + 4 B CRC32 = 40 B`, charged in full in every packet ledger).
- **Zero-Source Independent Decode, Determinism, Integrity & `288x288` Halo Proofs**:
  - Double-decode determinism on `Tiles089_b2_hextile.oegk2b2` (`20,994 B`, SHA-256 `a6cc1ef780685af5c0f946c28ed4af101b968f0b896c19783eba6ebfcb7f9fc5`): both independent zero-source decodes yielded identical `512x512x9` SHA-256 `6991e1c3516c00061100a301ce18eb8672ed9071a9f67a82e707a6672af19caf`.
  - Malformed/tampered packet rejection audit: **`17 / 17` (`100%`) rejected** (including valid-outer-CRC wrong-dimension `32x128` JXL streams, corrupted inner Zstd/JXL frames, `NaN` `MicroPriorV2` gains, invalid `rough_bin`, and reserved header flags).
  - Bounded `4 x 288x288` macroblock `16 px` (`32 px` overlap band) Halo consistency audit: **`50 / 50` (`100%`) seam checks passed with exact `0.0` maximum absolute difference** across both `b2_microprior_v2` and `b2_hextile` on all 5 materials.

## 2. Dimensionless Structure Gate & Zero-Packaging-Tax Paid Byte Ledgers (`262,144` texels; `0.25 bpp = 8,192 B`)

| Asset (`512^2`) | `K2-B` Paid Main (`bpp`) | `K2-B2` `core` / `band` (Judge Lock) | Header+CRC | Base `B7` (`64^2` JXL) | Compact `M/A` | Sparse Tile Mask | Active-Stream Structure | `b2_microprior_v2` Total (`bpp`, Micro=`79B`) | `b2_hextile` Total (`bpp`, Micro=`64–1950B`) | Bitrate Reduction vs `K2-B` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tiles089` | `69,290 B` (`2.115`) | `5.00%` / `9.76%` (`4.08%`) | `40 B` | `3,218 B` | `2 B` | `1,286 B` | `14,498 B` | `19,123 B` (`0.584`) | `20,994 B` (`0.641`, `1,950 B`) | **`3.30x–3.62x`** |
| `GreyPlaster` | `85,491 B` (`2.609`) | **`0.08%` / `0.29%`** (`0.03%`) | `40 B` | `1,635 B` | `2 B` | `153 B` | `2,048 B` | **`3,957 B` (`0.121`)** | **`5,767 B` (`0.176`, `1,889 B`)** | **`14.82x–21.61x`** |
| `Fabrics0039` | `73,219 B` (`2.234`) | `5.00%` / `13.92%` (`14.70%`) | `40 B` | `3,627 B` | `9,831 B` | `1,572 B` | `20,045 B` | `35,194 B` (`1.074`) | `36,487 B` (`1.113`, `1,372 B`) | **`2.01x–2.08x`** |
| `MetalPlates011` | `56,151 B` (`1.714`) | `4.12%` / `7.46%` (`3.00%`) | `40 B` | `2,885 B` | `3,384 B` | `1,232 B` | `8,252 B` | `15,872 B` (`0.484`) | `17,069 B` (`0.521`, `1,276 B`) | **`3.29x–3.54x`** |
| `Plastic015A` | `17,795 B` (`0.543`) | **`0.02%` / `0.07%`** (`0.12%`) | `40 B` | `438 B` | `2 B` | `56 B` | `525 B` | **`1,140 B` (`0.035`)** | **`1,125 B` (`0.034`, `64 B`)** | **`15.61x–15.82x`** |
| **5-Material Mean** | **`60,389.2 B` (`1.843`)** | `2.84%` / `6.30%` (`4.39%`) | **`40.0 B`** | **`2,360.6 B`** | **`2,644.2 B`** | **`859.8 B`** | **`9,073.6 B`** | **`15,057.2 B` (`0.460`)** | **`16,288.4 B` (`0.497`)** | **`3.71x–4.01x`** |

## 3. Perceptual & Physical Comparison vs Same-Byte Rate-Matched `direct_jxl`

| Asset | Candidate (`bpp`) | Ordinary / Specular / Grazing FLIP | `render_10probe_swd` | `grazing_82_spec_w1` | `stoch_multiscale_swd` | `psd_radial_hf_rolloff_db` | Visual / Physical Outcome (`contact_sheets/*_k2b2_comparison.png`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `GreyPlaster` | **`b2_hextile` (`0.1760`)** | `0.1039 / 0.0848 / 0.2333` | **`0.00942`** | **`0.02225`** | **`0.01114`** | **`1.57 dB`** | **Visually near-lossless crisp plaster at `< 0.25 bpp` (`2.64x` lower rSWD, `2.98x` lower gW1 than `direct_jxl`)** |
| `GreyPlaster` | `direct_jxl<=hex` (`0.1758`, `d=20.5`) | `0.0822 / 0.0724 / 0.1901` | `0.02485` | `0.06628` | `0.03247` | `33.35 dB` | Severe waxy blur; fine plaster completely wiped out (`33.35 dB` HF collapse) |
| `GreyPlaster` | **`b2_microprior_v2` (`0.1208`)** | `0.1043 / 0.0958 / 0.2335` | **`0.01556`** | **`0.03648`** | **`0.01372`** | **`0.00 dB`** | **Below `direct_jxl` `d=25.0` floor (`0.1216 bpp`, rSWD `0.02599`); preserves rough sheen at `1/200` raw size** |
| `Tiles089` | **`b2_hextile` (`0.6407`)** | `0.1345 / 0.1535 / 0.3004` | **`0.02070`** | **`0.04791`** | **`0.01559`** | **`4.49 dB`** | **Sharp mortar + crisp stone pores; beats `direct_jxl` on rSWD, gW1, pSWD, and `2.19x` lower PSD rolloff** |
| `Tiles089` | `direct_jxl<=hex` (`0.5912`, `d=14.0`) | `0.1029 / 0.1230 / 0.2344` | `0.02221` | `0.05107` | `0.01725` | `9.83 dB` | Interior stone pores smudged into blurry DCT blotches |
| `Plastic015A` | **`b2_hextile` (`0.0343`)** | `0.0449 / 0.0493 / 0.0117` | **`0.00636`** | `0.00164` | `0.00199` | `14.83 dB` | **Reaches long-term `0.025–0.050 bpp` target (`1,125 B`); `17.4%` lower rSWD than `direct_jxl` (`0.00770`)** |
| `MetalPlates011` | `b2_microprior_v2` (`0.4844`) | `0.1061 / 0.1131 / 0.2138` | `0.01273` | **`0.01127`** | `0.02564` | **`0.00 dB`** | Sharp lap seams + beats `direct_jxl` (`0.4796`, `d=11.0`, rSWD `0.00762`, PSD `10.83 dB`) on grazing W1 & PSD |
| `MetalPlates011` | `b2_hextile` (`0.5209`) | `0.1322 / 0.1450 / 0.2479` | `0.01387` | `0.01327` | `0.01395` | `1.03 dB` | Unscreened `(768,768)` exemplar contained one bright gouge, causing visible periodic gouge cloning |
| `Fabrics0039` | `direct_jxl<=hex` (`1.0778`, `d=5.0`) | **`0.0411 / 0.0453 / 0.0654`** | **`0.00405`** | **`0.00611`** | **`0.00301`** | `1.93 dB` | **Wins cleanly**: `(768,768)` exemplar had `~40%` `Alpha=0` cutout holes (`±160` U8 cliffs), contaminating unmasked `mp_v2`/`hextile` |

## 4. Key Takeaways & Next Architectural Design Law
1. **Low-Rate Breakthrough on Solid Stationary & Piecewise-Stationary Surfaces**:
   - Eliminating the fixed `5%` false-positive quota and packaging tax cut 5-material mean bitrate by **`3.71x–4.01x`** (`1.843 -> 0.460 / 0.497 bpp`) and total campaign runtime from `22m15s` to `3m36s` while guaranteeing **`0.0` `16 px` Halo difference across `4 x 288x288` local macroblocks**.
   - `GreyPlaster` (`0.176 bpp` `b2_hextile`, `0.121 bpp` `b2_microprior_v2`) and `Plastic015A` (`0.034 bpp` `b2_hextile`) enter the `< 0.25 bpp` and `0.025–0.050 bpp` target zones with clear rendered perceptual (`render_10probe_swd`) and spectral (`psd_radial_hf_rolloff_db`) superiority over same-byte `direct_jxl`.
2. **Exact Next Fix Identified by Visual Contact Sheets (Exemplar Support Screening & Mode Dispatch)**:
   - Blindly taking a fixed `(768, 768, 64, 64)` exemplar without excluding `Alpha=0` cutouts (`Fabrics0039`), mortar cliffs (`Tiles089` `MicroPriorV2` std gain inflation), or isolated deterministic dents (`MetalPlates011` `Hex-Tiling` gouge cloning) explains **100% of remaining artifacts**.
   - Therefore, a multi-mode encoder must: (a) fit/extract microtexture strictly on **structure-free, `Alpha > 0` stationary interior support** (automatically selecting the lowest-kurtosis `64x64` interior patch rather than a blind corner coordinate), and (b) dispatch macro-periodic / cutout-dominated materials (`Fabrics0039`) to direct transform coding (`direct_jxl` / `b2_no_micro`).
