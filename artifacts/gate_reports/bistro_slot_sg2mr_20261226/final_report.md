# K1-SG Campaign Final Report: Bistro Unique Source-Slot Compression + Online Shader `SG/DDNA -> MR` Whole-Scene Ledger (`bistro_slot_sg2mr_20261226`)

## 1. Provenance & Preregistration Locks
- **Preregistration Record**: `docs/research/20261226-k1-bistro-source-slot-online-sg2mr.md` (locked at local `master` commit `79ddb34`, frozen prefix SHA-256 `f7b939110ceaa5c8fc0706890b656ed6567f9fe50fd172a1983bb8b9b9f93db7`).
- **Scene Scope (`datasets/bistro/bistro.gltf`, read-only)**:
  - `254` active mesh-used materials (`199 ddna` + `35 specular_glossiness` + `20 metallic_roughness`) referencing `338` unique bound DDS textures (`329` SVBRDF `bc/nm/mr` images + `9` dedicated `em` images).
  - Logical display texels: `1,050,988,544` (`SVBRDF` slot grid, default `64x64` untextured fallback) / `1,050,927,119` (`1x1` untextured fallback) / `1,058,324,480` (including `mat 212/233` `2048^2` `em` slot union grid).
  - **Root-Cause Channel-Texel Inflation Audit**:
    - Offline expanded canonical 9-channel MR (`M9-Expanded`): `9,458,896,896` total channel-texels (`6,488,621,056` non-constant channel-texels); **`175 / 254`** materials have non-constant intermediate `Metallic` fields synthesized offline by `specgloss_to_metalrough`, of which **`80` materials have ZERO `_spec` texture bound** (synthesized purely from scalar `specularFactor > 0.04` interacting with spatially varying `diffuse_brightness(x, y)`!).
    - Unique live source slots (`Slot-Online-SG2MR`): `4,438,430,720` live channel-texels (**`2.131x` reduction vs 9ch total, `1.462x` vs non-constant expanded channels**), eliminating `119` unreachable `nm` (`_ddna`) blue channels, `2` `MR`-only `nm` dead alpha channels (`img 159/477`), `117` opaque `_diff` dead alpha channels, `71` `ddna`-only `_spec` dead alpha channels (preserving the `2` live `specular_glossiness` `_spec` gloss alpha channels on `img 61/657`), and collapsing `23` strictly greyscale `R==G==B` `_spec` maps from `RGB` to `1ch`.
  - Self-contained `254`-material binding & multi-workflow factor packet (`bistro_254_material_bindings.oegbsg`): **`15,241 B`** (`60.0 B / material`, verified via zero-source `decode_bistro_material_bindings_independent` and `8/8` adversarial tamper-rejection tests).

## 2. Whole-Scene Real Byte Ledgers (`100%` of `254` Active Materials, `256x256` Tile Granularity)

| Representation & Codec | `B_index+header` | `B_scene_shared` / `B_local` | **`B_total_bytes`** | `bpp` (`SVBRDF` `1.051G` texels) | `bpp` (`All` `1.058G` texels) | Savings / Ratio vs `M9-Expanded` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `M9_Expanded_Zstd3` (Lossless 9ch MR per material) | `474,640 B` | `2,078,380,571 B` | **`2,078,855,211 B`** (`2.079 GB`) | `15.8240` | `15.7143` | `1.000x` (baseline) |
| `M9_Dedup_Zstd3` (Lossless 9ch MR + exact `256^2` tile dedup, `19,948` hits) | `474,640 B` | `1,625,034,543 B` | **`1,625,509,183 B`** (`1.626 GB`) | `12.3732` | `12.2874` | `1.279x` (`-21.81%`) |
| **`Slot_Online_SG2MR_Zstd3`** (Lossless unique live slots + online multi-workflow shader) | `317,657 B` (incl. `15,241 B` mat table) | `1,276,564,595 B` | **`1,276,882,252 B`** (`1.277 GB`) | **`9.7195`** | **`9.6521`** | **`1.628x` (`-38.58%` vs Expanded; `1.273x` / `-21.45%` vs Dedup)** |
| **`Slot_Online_SG2MR_LibJXL_d1`** (`libjxl v0.13.0` `-d 1.0 -e 5` on all `329` SVBRDF images) | `22,124 B` (incl. `15,241 B` mat table) | `189,096,532 B` | **`189,118,656 B`** (`189.1 MB`) | **`1.4395`** | **`1.4296`** | **`10.992x` vs `M9_Expanded_Zstd3` (`8.026x` vs `1.518 GB` authored DDS base)** |
| `M9_Expanded_3Plane_BC` (`BC7+BC5+BC7` 24bpp VRAM) | — | — | **`3,152,965,632 B`** (`3.153 GB`) | `24.0000` | `23.8336` | `1.000x` VRAM baseline |
| **`Slot_Online_SG2MR_Live_BC`** (`BC7/BC5/BC4` unique live slots VRAM) | — | — | **`1,724,510,208 B`** (`1.725 GB`) | **`13.1268`** | **`13.0358`** | **`1.828x` (`-45.31%`, `-1.428 GB` GPU BC VRAM)** |

*Separate Non-Core9 Sidecar Ledger*: `9` dedicated emissive images (`Zstd-3`): `4,766,459 B`; `338` authored DDS headers: `50,024 B`; `338` authored DDS lower mip chains: `505,984,752 B`.

## 3. Stratified 8-Window + 6 Multi-Workflow Edge-Case Numerical (`Zstd-3 .zstslot`), Perceptual (`FLIP 1.7`) & Physical (`Judge V3`) Audit

| Stratum | Material (`mat_idx`: Name) | Zero-Source `.zstslot` vs Canonical `f32` Max Diff | Offline `U8 M9` Quantization `FLIP` (All10) | `Slot-Online JXL d=1` `FLIP` (Ord / Spec / All10) | `M9-Expanded JXL d=1` `FLIP` (Ord / Spec / All10) | `dielectric_metal_leak_p99` (Online / Expanded) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `S1` (No `_spec`, `F0>0.04`) | `40`: `Forge_Metal` | `1.2e-07` | `0.00058` | **`0.00567 / 0.00490 / 0.00519`** | `0.00582 / 0.00497 / 0.00529` | `0.0000 / 0.0000` |
| `S1` (No `_spec`, `F0>0.04`) | `32`: `Concrete_Smooth_03` | `1.0e-07` | `0.00449` | **`0.03346 / 0.04084 / 0.03942`** | `0.03415 / 0.04092 / 0.03965` | `0.0000 / 0.0000` |
| `S2` (`_diff+_ddna+_spec`) | `75`: `buildings_details` | `2.8e-07` | `0.00353` | **`0.02941 / 0.03605 / 0.03514`** | `0.02990 / 0.03644 / 0.03553` | `0.0049 / 0.0039` |
| `S2` (`_diff+_ddna+_spec`) | `129`: `main` | `4.8e-07` | `0.01879` | **`0.02972 / 0.02311 / 0.02400`** | `0.03185 / 0.03009 / 0.02913` | `0.1144 / 0.0196` |
| `S3` (Mixed-res slots) | `18`: `awning_fabric_cian` | `1.2e-07` | `0.00397` | **`0.02099 / 0.02024 / 0.02054`** | `0.02147 / 0.02132 / 0.02138` | `0.0000 / 0.0039` |
| `S3` (Mixed-res slots) | `241`: `Grid` | `4.2e-07` | `0.00494` | **`0.01509 / 0.01598 / 0.01721`** | `0.01703 / 0.01794 / 0.01900` | `0.0000 / 0.0039` |
| `S4` (`MASK/BLEND` alpha) | `107`: `Green_Leaves` | `0.0` | `0.00339` | **`0.00494 / 0.00471 / 0.00441`** | `0.00548 / 0.00539 / 0.00597` | `0.0000 / 0.0000` |
| `S4` (`MASK/BLEND` alpha) | `110`: `Foliage` | `1.4e-06` | `0.00225` | **`0.01038 / 0.01071 / 0.01049`** | `0.01107 / 0.01142 / 0.01115` | `0.0163 / 0.0118` |

*Multi-Workflow Edge-Case Zero-Source `.zstslot` Parity*: `mat 14` (`metal_grain_01`, `metallic_roughness`), `mat 20` (`black_metal`, `metallic_roughness`, `base=[0.3,0.3,0.3]`), `mat 49` (`glass_focus`, `metallic_roughness`, `MR`-only `nm`), `mat 167` (`Paris_Glass_Detailed_01`, `metallic_roughness`, `MR`-only `nm`), `mat 120` (`odometer_glass`, non-`ddna` `specular_glossiness` with `mr` alpha), and `mat 242` (`Brushed_Metal`, non-`ddna` `specular_glossiness` with `mr` alpha `254..255`) all achieved **`0.0` `float32` max abs diff** across all 9 channels against `UniversalGltfScene.load_canonical_material_maps`.

## 4. Key Engineering Findings & Protection Boundary
1. **Structural ~`1.63x–1.83x` Whole-Scene Win Confirmed Without Losing 1 Bit of Source Information**: Moving `SG/DDNA -> MR` (plus multi-workflow `pbrMetallicRoughness` factor evaluation) into the client `f32` shader eliminates `802 MB` (`-38.58%`) of lossless `Zstd-3` bytes vs `M9-Expanded`, `349 MB` (`-21.45%`) even after exact `256^2` tile deduplication, and `1.428 GB` (`-45.31%`, `1.828x`) of GPU BC block residency, with `<= 1.4e-6` `float32` zero-source `.zstslot`+`.oegbsg` roundtrip parity across all 8 stratified windows and `0.0` diff across all 6 multi-workflow edge-case windows (`mat 14, 20, 49, 120, 167, 242`) while avoiding offline `U8` intermediate quantization loss (`FLIP = 0.0006–0.0188`).
2. **8/8 Perceptual `FLIP` Win Under Lossy `libjxl d=1.0` + Dielectric Guardband Insight**: `Slot-Online JXL d=1.0` (`1.440 bpp` whole-scene) achieves lower 10-probe `FLIP` than `M9-Expanded JXL d=1.0` on **all `8/8` windows** while suppressing severe DCT checkerboard spikes on synthesized metallic channels (`29813.9 -> 2.76` on `Concrete_Smooth_03`, `2492.2 -> <1.45` on `Forge_Metal`). On dark-albedo texels where `specular` hovers near `0.04` (`mat 129 main`, `mat 110 Foliage`), lossy albedo/spec ringing can trigger small quadratic metallic solutions (`dielectric_metal_leak_p99 = 0.016–0.114`), indicating that an online shader `SG->MR` path paired with lossy source codecs should include a dielectric deadzone (`if metallic < 0.02 -> 0.0`, analogous to `A3_prep` `Metal <= 5 -> 0`).
