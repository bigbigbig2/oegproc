# K2-B Campaign Final Report: Author Deterministic Structure + Same-Material Conditioned Microtexture (`structure_perceptual_20261226`)

## 1. Provenance & Preregistration Locks
- **Frozen Preregistration Record**: `docs/research/20261226-k2b-author-structure-conditioned-microtexture.md` (commits `9830d1777e00cf565fb928192f32023cebc41222`, `67c62883911aac282926afc342c0afe2f1316949`; frozen copy SHA-256 `46a3acec0ed5b8e588e5854e4ac2bc9e58a17b7c4f31244a21b7fa0ddaf90c5f`).
- **Source Reference**: Reconstructed `NREF-1` (`artifacts/gate_reports/native_reference_20261226/source/manifest.json`, SHA-256 `346195cdb55e05fcf3ba230742174c959cb44ec35d2e750b21315b2817f3dcbc`; 1,280-call `FLIP 1.7` calibration `identity = 0.0`, `C_u8 = 0.004639`, `Y_flip = 0.103686`, `half_res = 0.048952`).
- **External Mature Tools (`tools_provenance.json` SHA-256 `bcb309aff6b540d84b59496378c029b7cc56b0605f75ce5a02aa942a1a001515`)**:
  - `libjxl v0.13.0` (`jxl-x64-windows-static.zip` SHA-256 `e394519c05ea9e5b83947f89b40afbf1ea7c631a608406c5de945a4c5bdcdcb7`)
  - `EmbarkStudios/texture-synthesis v0.8.2` (`texture-synthesis-0.8.2-x86_64-pc-windows-msvc.zip` SHA-256 `6a07d712a89ebf4c0afe9034b5449181f5c3fc77633b28442d36e1e70db6f643`)
  - `DirectXTex oct2024` (`texconv.exe` SHA-256 `a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad`) & `richgel999/bc7enc_rdo` (`b9438627` ZIP SHA-256 `e4b9328266568c8c345186bc246328b2dc6a248660b8c56d22e0771f00f83090`) for the `1024^2` industrial BC crop visual anchor.
- **Zero-Source Independent Decode & Integrity Proofs**:
  - Independent `.oegk2b` double-decode determinism on `Tiles089_paid_main_guided.oegk2b` (`69,290 B`, SHA-256 `091b2964c39915c94ef673ae18af586ce25a3599e660f7ea2360320e0ed211a3`): both independent decodes produced identical `512x512x9` SHA-256 `d535a97ba77e6bfc77dda450312ad592f254fc41e3977851d8804f058be0cc81` and coordinate map SHA-256 `5500fcdc3ade7d53a7390d854b51f06e5c5665b35dc87bf082daf05bf658bf94`.
  - Malformed/tampered packet rejection audit: `17/17` tampered packets (including valid-CRC wrong-dimension `64x256`/`256x1024` PNM/JXL streams, valid-CRC corrupted inner Zstd/JXL frames, invalid header dimensions/reserved flags, truncated sections, and corrupted outer CRC32) deterministically rejected.

## 2. Five-Component Paid Byte Ledger (`512x512 = 262,144` texels; `0.25 bpp = 8,192 B`)

| Asset (`512^2` target) | `paid_main_guided` Total (`bpp`) | Header+CRC | Base `B7` (`128^2` JXL) | Exact `M/A` (Zstd9) | Mask `core` (Zstd9) | Lossy Structure `7x JXL d=2` | Exemplar `64^2 i16` (Zstd9) | Guide `64^2 RGB` (Zstd9) | `paid_literal_guided` (`bpp`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tiles089` | `69,290 B` (`2.115`) | `96 B` | `9,816 B` | `74 B` | `1,413 B` | `28,297 B` | `24,412 B` | `5,182 B` | `246,314 B` (`7.517`) |
| `GreyPlaster` | `85,491 B` (`2.609`) | `96 B` | `5,128 B` | `74 B` | `6,010 B` | `43,935 B` | `26,458 B` | `3,790 B` | `379,617 B` (`11.585`) |
| `Fabrics0039` | `73,219 B` (`2.234`) | `96 B` | `9,492 B` | `5,554 B` | `1,580 B` | `33,179 B` | `17,143 B` | `6,175 B` | `276,677 B` (`8.444`) |
| `MetalPlates011` | `56,151 B` (`1.714`) | `96 B` | `7,793 B` | `2,885 B` | `1,728 B` | `16,230 B` | `22,136 B` | `5,283 B` | `233,997 B` (`7.141`) |
| `Plastic015A` | `17,795 B` (`0.543`) | `96 B` | `963 B` | `74 B` | `3,686 B` | `1,842 B` | `10,361 B` | `773 B` | `84,219 B` (`2.570`) |
| **5-Material Mean** | **`60,389.2 B` (`1.843`)** | **`96.0 B`** | **`6,638.4 B`** | **`1,732.2 B`** | **`2,883.4 B`** | **`24,696.6 B`** | **`20,102.0 B`** | **`4,240.6 B`** | **`244,164.8 B` (`7.451`)** |

## 3. Causal Attribution & Same-Byte Rate-Matched `direct_jxl` Comparison

| Asset | `ora_correct` Lock FLIP / rSWD | `ora_wrong` Lock FLIP / rSWD | `ora_no_micro` Lock FLIP / rSWD | `paid_main` (`bpp`) Ord / Lock FLIP | `paid_main` rSWD / pSWD / PSD | `paid_no_micro` (`bpp`) rSWD | `direct_jxl` (`bpp`, `d`) Ord / Lock FLIP | `direct_jxl` rSWD / pSWD / PSD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Tiles089` | `0.1359` / `0.0220` | `0.2836` / `0.0284` | `0.1351` / `0.0304` | `2.115`: `0.1162` / `0.1636` | `0.0243` / `0.0123` / `4.06 dB` | `1.211`: `0.0328` | `1.955` (`3.5`): `0.0654` / `0.0576` | `0.0120` / `0.0091` / `4.51 dB` |
| `GreyPlaster` | `0.0542` / `0.0052` | `0.1492` / `0.0052` | `0.0534` / `0.0215` | `2.609`: `0.0874` / `0.1048` | `0.0065` / `0.0063` / `0.00 dB` | `1.686`: `0.0243` | `2.294` (`2.5`): `0.0387` / `0.0476` | `0.0077` / `0.0081` / `7.87 dB` |
| `Fabrics0039` | `0.0950` / `0.0084` | `0.1098` / `0.0103` | `0.1009` / `0.0106` | `2.234`: `0.0791` / `0.1163` | `0.0105` / `0.0076` / `1.58 dB` | `1.523`: `0.0133` | `2.179` (`1.375`): `0.0199` / `0.0260` | `0.0020` / `0.0008` / `0.08 dB` |
| `MetalPlates011` | `0.0596` / `0.0048` | `0.1450` / `0.0083` | `0.0554` / `0.0086` | `1.714`: `0.0683` / `0.0836` | `0.0059` / `0.0055` / `0.90 dB` | `0.877`: `0.0102` | `1.587` (`2.5`): `0.0304` / `0.0395` | `0.0031` / `0.0034` / `3.03 dB` |
| `Plastic015A` | `0.0082` / `0.0026` | `0.0450` / `0.0027` | `0.0079` / `0.0054` | `0.543`: `0.0409` / `0.0378` | `0.0026` / `0.0005` / `1.21 dB` | `0.203`: `0.0057` | `0.477` (`1.0`): `0.0187` / `0.0171` | `0.0038` / `0.0013` / `7.93 dB` |

## 4. Scientific Conclusions & Direct Motivation for `K2-B2`
1. **Causal spatial specificity & stochastic surface fidelity confirmed**:
   - Shifting the structure mask (`ora_wrong`) more than doubles phase-locked ordinary `FLIP` on `Tiles089` (`0.1359 -> 0.2836`) and `MetalPlates011` (`0.0596 -> 0.1450`) and visibly breaks tile grout and metal plate lap seams in `contact_sheets/*_k2b_comparison.png`.
   - Removing microtexture (`no_micro`) causes severe waxy blur in interior areas, degrading `render_10probe_swd` by `1.35x` to `3.77x` (`GreyPlaster`: `0.0065 -> 0.0243`; `MetalPlates011`: `0.0059 -> 0.0102`; `Tiles089`: `0.0243 -> 0.0328`).
   - On stationary `GreyPlaster` and smooth `Plastic015A`, `paid_main_guided` already achieves lower `render_10probe_swd`, lower `stoch_multiscale_swd`, and vastly lower high-frequency PSD rolloff (`0.00 dB` vs `7.87 dB` on `GreyPlaster`; `1.21 dB` vs `7.93 dB` on `Plastic015A`) than rate-matched `direct_jxl`.
2. **Why `K2-B` did NOT achieve a net rate-distortion win at `1.84 bpp` (Three Bottlenecks Targeted by `K2-B2`)**:
   - **Packaging & Exemplar Tax (`49,039 B = 81.2%` of total packet!)**: Raw `int16` Zstd `64^2x7` exemplar + `64^2x3` guide alone averaged `24,343 B` (`0.743 bpp`), and 7 separate `512^2` JXL frames for the structure band averaged `24,697 B` (`0.754 bpp`), pushing total packet size to `1.843 bpp` where `direct_jxl` (`d=1.0..3.5`) already preserves almost all fine detail.
   - **Fixed `5%` Quota False Positives**: Forcing `top 5%` (`13,108 px`) on stationary `GreyPlaster` (`judge_lock = 0.03%`) and smooth `Plastic015A` (`judge_lock = 0.12%`) fabricated `1-LSB` contour noise and wasted `49.9 KB` (`GreyPlaster`) and `5.5 KB` (`Plastic015A`) on false structure bands.
   - **Anisotropic Woven Cutout Failure Mode (`Fabrics0039`)**: Unoriented patch copy (`texture-synthesis`, `119–518 s/material` CPU search) pasted dark cross-over shadow blotches onto smooth longitudinal rattan straps.
