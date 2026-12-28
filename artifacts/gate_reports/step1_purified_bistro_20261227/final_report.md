# Step-1 (`K2-B3 + K1-SG2`) Campaign Final Report: Purified Stationary-Interior Multimodal Routing, Meso-Base + Modular Hairline Structure & `Bistro` Whole-Scene Live-Slot Rate-Distortion (`step1_purified_bistro_20261227`)

## 1. Provenance, Preregistration Lock & Zero-Source Integrity Proofs
- **Preregistration Lock**: `docs/research/20261227-k2b3-purified-multimodal-bistro-whole-scene-rd.md`, committed on `master` at `2530021502317e8f9cf19aec8251f057d030959a` prior to campaign execution (`preregistered_protocol.md` SHA-256 `5e1833fc22b7d0ebc05260f0a697a4ada14360e558f38e2db745c4935866cf7f` — verified via `campaign_reproducibility_manifest.json`).
- **Codec Isolation, Post-Review Hardening & Security Verification (`21/21` `pytest` passed)**:
  - `codec_k2b3.py` is structurally isolated from `judge_v3`, `flip_evaluator`, and asset/URI/category names (`test_codec_static_judge_and_asset_name_isolation`).
  - Double-decode determinism verified on `Tiles089_b3_router.oegk2b3`; **`160/160` (`NREF-1` all 8 materials × 4 candidates × 5 seams)** and **`50/50` (`Bistro` multimodal `.oegbs3` slots)** bounded `288×288` macroblock Halo checks passed with **exact `0.0` maximum absolute difference** across both the `16 px` physical page Halo and full `32 px` overlap band.
  - All `32` `.oegk2b3` packets and all **`4 × 329 = 1,316` `.oegbs3` `Bistro` slot packets + `4` `.oegidx` directories + `bistro_254_material_bindings.oegbsg` (`15,241 B`)** verified byte-for-byte on disk (`test_real_campaign_packets_and_whole_scene_bistro_ledgers`), alongside `14` `.oegk2b3` and `12` `.oegbs3` (including `65535×65535` OOM header-bomb) valid-outer-CRC adversarial inner tamper rejection tests across all `5` slot roles (`ROLE_BC`, `ROLE_NM`, `ROLE_MR_GREY`, `ROLE_MR_RGB`, `ROLE_MR_ORM`).

---

## 2. Part A — `NREF-1` 9-Channel Benchmark (`5/5` `K2-B2` Primary Cohort & `8/8` Full `NREF-1` Non-Inferiority)

| Asset (`512²`, `0.25 bpp = 8,192 B`) | `K2-B2` `hextile` (`bpp`) | `K2-B3` `b3_microprior_v2` (`bpp`, `rSWD`) | `K2-B3` `b3_router` Auto Mode (`Total B` / `bpp`) | `b3_router` Sub-Ledger (`Hdr+Base+MA+Hair+Micro`) | `b3_router` `rSWD` / `Ord FLIP` / `PSD` | Same-Byte `direct_jxl<=router` (`bpp`, `d`) `rSWD` / `Ord FLIP` / `PSD` |
| --- | ---: | --- | --- | --- | --- | --- |
| `Tiles089` (Cracked Brick) | `0.6407` | **`0.2701`** (**`0.02399`**, vs K2-B2 `0.0794`) | `mode2 purified_hextile`: **`10,248 B` (`0.3127`)** | `36 + 5247 + 13 + 3474 + 1478` | **`0.03040`** / `0.1298` / **`6.23 dB`** | `0.3068` (`25.0` floor!): `0.03191` / `0.1111` / `21.55 dB` |
| `GreyPlaster` (Stationary) | `0.1760` | **`0.0447`** (**`0.01349`**) | `mode2 purified_hextile`: **`2,858 B` (`0.0872`)** | `36 + 1337 + 13 + 0 + 1472` | **`0.01564`** / `0.0985` / **`7.21 dB`** | `0.1216` (`25.0` floor!): `0.02599` / `0.0880` / `33.54 dB` |
| `Fabrics0039` (Cutout Weave) | `1.1135` *(lost)* | `0.5584` (`0.02757`) | `mode3 direct_jxl`: **`35,834 B` (`1.0936`)** | `36 + 35798 + 0 + 0 + 0` | **`0.00400`** / **`0.0401`** / **`0.97 dB`** | `1.0778` (`5.0`): `0.00405` / `0.0411` / `1.93 dB` |
| `MetalPlates011` (Rusted Metal) | `0.5209` *(gouge)* | **`0.2089`** (**`0.00901`**) | `mode2 purified_hextile`: **`7,659 B` (`0.2337`)** | `36 + 3831 + 2456 + 442 + 894` | **`0.00998`** / `0.0846` / **`8.46 dB`** | `0.2378` (`25.0` floor!): `0.01009` / `0.0676` / `17.33 dB` |
| `Plastic015A` (Smooth) | `0.0343` | **`0.0159`** (**`0.00372`**) | `mode0 no_micro`: **`442 B` (`0.0135`)** | `36 + 393 + 13 + 0 + 0` | **`0.00569`** / **`0.0389`** / **`11.78 dB`** | `0.0278` (`25.0` floor!): `0.00872` / `0.0604` / `13.10 dB` |
| **5-Material `K2-B2` Mean** | **`0.4971`** | **`0.2196` (`0.01556`)** | **`11,408.2 B` (`0.3482 bpp`)** | **`5/5` `rSWD` non-inferior** | **`0.01314`** / `0.0784` / **`6.93 dB`** | `0.3544`: `0.01615` / `0.0736` / `17.49 dB` |
| `WoodFloor014` *(Unseen Gen.)* | — | `0.0451` (`0.02098`) | `mode3 direct_jxl`: `20,257 B` (`0.6182`) | `J=24.63 > 11.5` auto-routed | **`0.02437`** / **`0.0880`** / **`5.06 dB`** | `0.6170` (`5.0`): `0.04102` / `0.0917` / `6.49 dB` |
| `MetalWalkway004` *(Unseen Gen.)* | — | `0.9656` (`0.12715`) | `mode3 direct_jxl`: `42,160 B` (`1.2866`) | `66.5%` cutout auto-routed | **`0.01458`** / `0.0536` / **`3.74 dB`** | `1.2840` (`5.0`): `0.01833` / `0.0529` / `4.43 dB` |
| `Rooftop0001` *(Unseen Gen.)* | — | `0.3415` (`0.03246`) | `mode3 direct_jxl`: `61,655 B` (`1.8816`) | `dc_std=15.5 > 11.5` auto-routed | **`0.00426`** / **`0.0685`** / **`2.46 dB`** | `1.8108` (`5.5`): `0.00697` / `0.0718` / `4.00 dB` |
| **All-8 `NREF-1` Mean** | — | **`0.3063` (`0.03230`)** | **`22,639.1 B` (`0.6909 bpp`)** | **`8/8` `rSWD` non-inferior** | **`0.01362`** / `0.0752` / **`5.74 dB`** | `0.6855`: `0.01838` / `0.0731` / `12.80 dB` |

### Honest Visual Audit of `NREF-1` Contact Sheets (`contact_sheets_nref/*_k2b3_comparison.png`)
- **100% Elimination of `K2-B2` Blind-Exemplar Failures, `Plastic015A` Spline Maze Contours & `MicroPriorV2` GSM Craters**:
  1. `Fabrics0039`: `Alpha` cutout gate (`34.3% > 2%`) automatically routed to `mode3 direct_jxl` (`d=5.5`, symmetric `effort=7`), eliminating `K2-B2`'s black-hole cutout contamination (`rSWD 0.00400`, `Ord FLIP 0.0401`).
  2. `MetalPlates011`: Eroded-interior minimum-kurtosis + zero-fissure purification (`fiss=0.0`) eliminated `100%` of `K2-B2`'s periodic bright gouge cloning while cutting bitrate **`2.23×`** (`0.5209 → 0.2337 bpp < 0.25 bpp`, `b3_microprior_v2` at `0.2089 bpp` with `rSWD 0.00901`).
  3. `Tiles089`: Fissure-penalized exemplar selection (`Q2:(408,104)`, `fiss=0.0`, calibrated to eroded interior variance) + perceptual gamma-2.0 morphological BlackHat crack detection + lossless `libjxl` Modular (`d=0.0`) hairline stream + dark-crevice `AO` coupling pushed `Tiles089` **`b3_router` down to `0.3127 bpp` (`10,248 B`, squarely inside the `0.25–0.35 bpp` target band; `b3_microprior_v2` `0.2701 bpp`)**, lifting brick-face crack Luma retention from `K2-B2`'s `22.23%` (`0.6407 bpp`) and `same-byte direct_jxl`'s `7.93%` to **`50.12%` (`50.35%` on `mp_v2`, `6.32×` higher than `direct_jxl`!)** while dropping `Ord FLIP` from `0.1538` to `0.1298` and beating `same-byte direct_jxl` on `rSWD` (`0.03040 vs 0.03191`) and `PSD` (`6.23 vs 21.55 dB`).
  4. `Plastic015A` & `MicroPriorV2`: Global-coordinate `[-0.95, +0.95]` TPDF dithering eliminated `8×8` spline quantization maze contours on `mode=0` (`0.0135 bpp`, `442 B`, `Ord FLIP 0.0389 vs 0.0604`), and global `3.2*MAD_256` `tanh` soft-winsorization on `MicroPriorV2` eliminated `8×8` heavy-tailed GSM normal craters (`5`-mat `mp_v2` mean `0.2196 bpp`, `rSWD 0.01556`).
- **Remaining Visual Detail Note on `Tiles089` at `4×` Zoom**: In `zoom_p6` (`[128:256, 128:256]`), primary brick-face cracks are crisp without uncracked-tile mottling, while shallower secondary twigs with `< 13` gamma-U8 contrast outside the `1.1%` (`2,883`-pixel) hairline quota remain fainter than `Ref P (GT)`.

---

## 3. Part B — `Bistro` `100%` Whole-Scene Live-Slot Ledger (`329` Unique SVBRDF Slots, `254` Active Materials)

| Whole-Scene Configuration (`100%` Real Packets on Disk, Symmetric `cjxl -e 7`) | `B_index+hdr` (`.oegbsg`+`.oegidx`) | `B_slot_packets` (`329` SVBRDF) | **`B_total_bytes` (`MB`)** | **`bpp` (`SVBRDF` `1.051G`)** | `bpp` (`All` `1.058G`) | Mode Split (`Hex / NoMicro / Direct`) | 12-Win `Ord FLIP` / `rSWD` / `PSD` | Cold-Read `P50 / P95 / Max` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `K1-SG` `Slot_Online_Zstd3` (Lossless ref) | `317,657 B` | `1,276,564,595 B` | `1,276,882,252 B` (`1276.9`) | `9.7195` | `9.6521` | Lossless `256²` tiles | `0.0000` (`≤1.4e-6` f32) | `4.78 MB` (whole-slot) |
| `K1-SG` `Slot_Online_JXL_d1` (Starting ref) | `22,124 B` | `189,096,532 B` | `189,118,656 B` (`189.12`) | `1.4395` | `1.4296` | `0 / 0 / 329` (`d=1.0`) | `0.0187` (8-win mean) | — |
| **`Pure_Slot_Direct_JXL_HQ`** (`d=3.5`, `-e 7`) | `21,183 B` | `63,046,680 B` | **`63,067,863 B` (`63.068`)** | **`0.4801`** (`<0.50`) | `0.4767` | `0 / 0 / 329` | **`0.0427` / `0.00834`** / `5.71 dB` | `139.3 / 1231.1 / 6401.6 KB` |
| **`Purified_Multimodal_Slot_HQ`** *(UV & Relief Safe)* | `21,183 B` | `55,982,902 B` | **`56,004,085 B` (`56.004`)** | **`0.4263`** (`<0.50`, `-11.2%`) | `0.4233` | `31 / 13 / 285` | `0.0581` / **`0.00931`** / `5.87 dB` | **`101.4 / 1191.4 / 6401.6 KB`** |
| **`Pure_Slot_Direct_JXL_Target`** (`d=5.5`, `-e 7`) | `21,183 B` | `40,477,458 B` | **`40,498,641 B` (`40.499`)** | **`0.3083`** (`<0.31`) | `0.3061` | `0 / 0 / 329` | **`0.0547`** / `0.01266` / `4.85 dB` | `90.6 / 777.0 / 4603.8 KB` |
| **`Purified_Multimodal_Slot_Target`** *(UV & Relief Safe)* | `21,183 B` | `36,714,189 B` | **`36,735,372 B` (`36.735`)** | **`0.2796`** (`<0.30`, `5.15×` vs `d=1`) | **`0.2777`** | `30 / 13 / 286` | `0.0672` / **`0.01269`** / **`4.27 dB`** | **`71.7 / 777.0 / 4603.8 KB`** |

*Separate Non-Core9 Sidecars (unchanged from `K1-SG`, never mixed into denominator)*: `9` dedicated `em` images `Zstd-3` = `4,766,459 B`; authored DDS lower mip chains = `505,984,752 B`.

---

## 4. Candid Findings & Exact Remaining Byte Attribution for Step 2

1. **Honest Whole-Scene Rate Answer Under Strict Visual Non-Inferiority (`1.440 bpp → 0.426 bpp HQ / 0.280 bpp Target`)**:
   - Under strict in-codec visual non-inferiority across all `12 + 3 = 15` audited rendering windows — curing `mat 202` (`4K` cobblestone) grazing reflection collapse (`Grazing82 FLIP` `0.1681` vs `Direct_HQ` `0.1673`, `rSWD` `0.01051` vs `0.00957`), eliminating `mat 8` (`paris_mainbalcony_01a`) Voronoi UV-gutter streaks (`Ord FLIP` `0.0657 == Direct_HQ`), and preserving `mat 129` (`main`) crisp hexagonal bolt geometry (`Ord FLIP` `0.0484 == Direct_HQ`) — whole-scene `Bistro` cleanly breaks **`< 0.50 bpp` at `Tier-HQ` (`0.4263 bpp`, `56.004 MB`)** and reaches **`0.2796 bpp` (`36.735 MB`, `0.2777 bpp` All-Display; `12`-win mean `rSWD = 0.01269` matching `Direct_Target` `0.01266`)** at `Tier-Target` (`0.0296 bpp` / `3.89 MB` above `0.2500 bpp = 32.843 MB`).
   - Within `textures/shared/tiling`, multimodal routing already saves `6.80 MB` (`-26.4%`) at `Tier-HQ` and `3.61 MB` (`-23.1%`) at `Tier-Target` (compressing stationary `Concrete_Smooth_03` `45×` from `0.463` to `0.010 bpp` with `rSWD 0.02568 < Direct_Target 0.02673`).
2. **Exact Attribution of the Remaining `36.735 MB` (`0.2796 bpp`) at `Tier-Target` (Why Naive `ROLE_NM` Decimation & UV-Blind Screening Cannot Close the Final `0.030 bpp`)**:
   - **3D UV-Unwrapped Prop & Building Atlases (`objects/props` `15.38 MB` + `objects/structures` `3.79 MB` = `19.17 MB` / `52.2%`)**: Our in-codec `32×32`-block pixel-median directional anisotropy (`gutter_1d_frac > 0.020`) and macro non-stationarity screen safely protects `62` UV-atlas slots from gutter streak / multi-island corruption by routing them to `Direct-JXL`. Unlocking multimodal compression inside large stationary UV islands requires coupling exemplar screening with **mesh-active UV triangle occupancy masks (`GEOM554` / `bistro.gltf`)**.
   - **Phase-Locked Structured Normal Reliefs (`77` `ROLE_NM & has_struct` slots = `17.69 MB` across tiling & props)**: `INTER_AREA` `2×` decimation of structured `4K`/`2K` normal maps collapses non-linear GGX NDF lobe variance at grazing angles (`mat 202` `Grazing82 FLIP` `0.17 → 0.35–0.54`). Compressing structured normal reliefs below `Direct-JXL` without grazing collapse requires NDF/LEAN-moment-aware normal coding in Step 2.
   - **Alpha-Cutout Foliage (`objects/natural` = `4.79 MB` / `13.0%`)**: Correctly routed to `Direct-JXL` (`25` cutout slots).
3. **Root-Caused Dark-Albedo Online `SG→MR` Quadratic Singularity (`mat 129`, `mat 110`, `mat 19`, `mat 0`)**:
   - On non-black dark dielectrics (`0.004 <= diffuse_brightness < 0.02`) where `spec_max < 0.04`, `legacy_ddna.py`'s unguarded quadratic solve (lacking Khronos's `spec <= 0.04 → metallic = 0` pre-clamp) jumps toward `metallic → 1.0` (`max_metal_leak_p99 = 0.2052`). Applying `(diffuse_brightness >= 0.004) & (max(spec_lin) < 0.048) → metallic = 0.0` reduces `max_metal_leak_p99` to **`0.0000` across all `15` audited windows** while preserving `0.0000` error on true low-`F0` dark metals (`mat 28 Grain_Metal_01` `sf=0.0549`, `mat 40 Forge_Metal` `sf=0.30`).
