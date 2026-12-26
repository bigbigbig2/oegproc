# K3-GP：`GEOM554` 有效 UV 沟槽填充对标准 BC 第 16 镜像接缝窗口的可达性验证（独立研究预注册）

## 1. 问题、根因定位与授权边界

用户已明确授权并行开展独立 `K3` 物理输出可达性最小前置验证：**实测严格由 `GEOM554` 解码几何导出的有效 UV 沟槽填充（Gutter Padding），能否在不触碰任何裁判掩码或放宽门限的前提下，打通长期阻塞标准 BC 格式的最后一个 `O(2)` 镜像反射接缝窗口 `vintage_radio_transceiver_0_reflection`，并在全部 16 个 `V4.1` 冻结考卷窗口上保持零退化。** 基线 `master` `67c62883911aac282926afc342c0afe2f1316949`。

### 历史阻塞与前沿调用链最小根因证据

- 在修正源污染后的 `V4.1` 冻结物理参考（`benchmarks/v41_physical_source_v1/seal.json` SHA `9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827`）上：
  - 现行封存实时尾段 `bc7_bc5_multimode_tail.wgsl` 为 `12/16` A-ready；
  - `PH1` 固定成熟标准 BC 混合策略 `H`（Plane0 `DirectXTex oct2024 CPU BC7` + Plane1 `rgbcx HQ BC5` + Plane2 原封存 `ORM`）提升至 `15/16` A-ready（零退化），唯独 `vintage_radio_transceiver_0_reflection` 在三项 `O(2)` 跨镜像缝补充门被否决（`o2_lab_de_p95 = 1.4633 > 1.20`、`o2_slope_mean_jump_p95 = 0.13172 > 0.120`、`o2_lean_cov_jump = 0.17501 > 0.080`）；
  - `PH1-FU` 的 `H3`（跨缝有限 BC 块 MILP 联合选择）与 `H4`（Intel ISPC WGSL 移植）均未能使该窗口过门（`15/16` 与 `13/16`）。
- 调用链源像素根因核查表明：`vintage_radio_transceiver_0_reflection` 镜像缝两侧 UV 岛呈现高度非对称的 `4×4` BC 块边界几何——Chart A（局部窗坐标 `[360:376, 400:416]`）有效 UV 仅占 `29/256` 纹素，是一条宽约 `3–4 px`、斜跨 `4×4` BC 网格的 `45°` 细带，其紧邻 `1–4 px` 外的无效 UV 沟槽（Gutter）烘焙背景色相对有效带跳变约 `+14` U8 码值（`RGB [111.3, 103.9, 64.0] → [125.7, 117.7, 78.5]`），切线法线 `Ny` 更是剧烈跳变 `-26` 至 `-44` U8 码值（`112.2 → 86.2 / 67.9`）；而对侧 Chart B（`[272:288, 124:140]`）恰好沿 `x = 128..131` 对齐 `4×4` BC 块列边界，受沟槽污染极小。任何标准 `4×4` BC7/BC5 编码器在对整块 16 个纹素拟合端点时，Chart A 的端点被块内占多数面积的无效沟槽死像素严重拉偏，从而在跨缝 `O(2)` 比对中产生系统性色差、平均坡度与 `LEAN` 协方差跳变；`H3` 仅在三个同样遭受沟槽污染的编码器输出块之间切换，因此无法消除根因。

## 2. 零作弊 `GEOM554` 有效 UV 沟槽填充机制

严格遵守反作弊红线：**编码预处理函数仅接收源九通道 `U8` 贴图、冻结场景 `GEOM554` 几何压缩流 `geometry_bytes`、原生贴图尺寸 `native_shape`、窗口原点 `origin` 及材质 ID 列表 `materials`；严禁读取 `fixture['active']`、`fixture['pairs']`、`fixture['mirror']`、`Judge V3` 锁相掩码或任何评测分数。**

1. **`GEOM554` 有效 UV 掩码恢复 `M_geom`**：
   - 若窗口无三维几何流（`len(geometry_bytes) == 0`，对应 7 个纯 2D 材质窗口），定义 `M_geom` 全域为 `True`，沟槽填充退化为严格 `0 LSB` 恒等变换（不改一字节）。
   - 若窗口含 `GEOM554` 几何流（9 个三维模型窗口），调用现有零 PyTorch 解码器 `oegproc.geometry.decoder.decode_geometry_pak(geometry_bytes)` 与 `oegproc.uv.partition.decoded_partition(scene, mesh_indices, native_shape, slot="bc")` 光栅化材质有效 UV 覆盖，并按窗口 `origin` 裁出 `512×512` 布尔掩码 `M_geom`（若 `M_geom` 全空或全满亦为恒等变换）。
2. **确定性欧氏 Voronoi 最近有效纹素外推（Nearest-Active-Texel Gutter Padding）**：
   - 对 `~M_geom`（无效沟槽像素），调用成熟 `scipy.ndimage.distance_transform_edt(~M_geom, return_distances=False, return_indices=True)` 求取二维欧氏最近 `M_geom == True` 像素坐标 `(iy, ix)`，令 `padded_u8 = raw_u8[iy, ix]`。
   - 所有 `M_geom == True` 有效像素严格保持原码值 `0 LSB` 不变；随后按现行物理页规范执行 `16 px` 边缘复制外扩至 `544×544` 并切分为 `4` 个 `288×288` 宏块（`12 × 144×144` 页，步长 `256 px`），天然保持跨页与跨宏块 `16 px` Halo 确定性一致。

## 3. 全 16 窗预注册实验设计与本机目标硬件 `GTX 1650 Ti` 校验

在完整重建并经 `seal.json` 逐窗核验 `raw9_sha256` 的 **`V4.1` 全部 16 个冻结考卷窗口**上，固定对比以下四组整库统一策略（每组均独立测试 `A2` 原 `U8` 与 `A3` 固定 `P1 Metal<=5→0`，**绝不按窗口挑策略或混搭**）：

1. **`sealed_unpadded`**：现行封存 `runtime_wgsl/bc7_bc5_multimode_tail.wgsl` 实时尾段无填充基线（复核 `12/16` A-ready 及目标卡 `GTX 1650 Ti` 实际硬件 `timestamp-query` 尾段耗时 `P50 / P95`）。
2. **`sealed_geom_padded`**：`GEOM554` 沟槽填充 + 现行封存 `bc7_bc5_multimode_tail.wgsl` 实时尾段（检验纯实时封存尾段在消除沟槽污染后的增益边界）。
3. **`H_unpadded`**：`PH1` 固定成熟标准 BC 混合策略 `H`（Plane0 `DirectXTex oct2024 texconv.exe -nogpu -bc x -m 1 -dx10` CPU BC7 + Plane1 `bc7enc_rdo` `rgbcx::encode_bc5_hq(..., 0, 1, 4, 16, BC4_USE_ALL_MODES)` + Plane2 对应封存 `ORM` BC7）无填充对照（复核 `15/16` A-ready）。
4. **`H_geom_padded`**：`GEOM554` 沟槽填充 + 固定 `H` 标准 BC 编码（核心待检假设）。

所有候选必须先完整生成并冻结全部 `4 × 248,832 B` 标准 BC 物理页字节与 SHA-256，再经本机真实 **`NVIDIA GeForce GTX 1650 Ti`** WebGPU `run_webgpu_bc_tail_batch(..., skip_tail_encode=True)` 硬件纹理采样回读（共用 `oegproc.bc_tail.gpu_lock`），与软件解码逐像素核对 `0 ULP` 对齐，并在**原始冻结 `fixture['maps']` 与原始未修改 `fixture['active'] / pairs / mirror` 考卷**上运行一字节未改的 `Judge V3` + `diagnostics.py`（去重 `G5`、`O(2)` 镜像反射手性与跳变、`16 px` `0-byte` BC Halo 审计）。

## 4. 判定准则、资源预算与边界声明

- **强成功信号**：`H_geom_padded` 在 `V4.1` 全部 **16/16** 窗口上满足完整 `Judge V3 + Supplementary (dedup G5 + O(2)) + 16 px BC Halo` 零否决（且相对 `H_unpadded` 15 个已过窗口零退化，软硬件解码差 `0`）。若达成，即首次实证**在现行冻结 `12 × 144×144` `BC7/BC5` 物理页 ABI 与全部严苛物理/跨镜像切架门限下，标准 BC 格式 16/16 全量物理可达**。
- **失败/部分信号**：若 `vintage_radio_transceiver_0_reflection` 仍有某项 `O(2)` 残余否决或其它三维窗口出现边界 `G1` 退化，如实逐项披露全部 16 窗指标与 `M_geom` vs `fixture['active']` 量化边界误差，绝不调阈值、绝不按窗口切换填充开关。
- **生产边界**：即使离线成熟 `H_geom_padded` 达成 `16/16`，亦仅证明标准 `BC7/BC5` 格式与 `GEOM554` 预处理在 `K3` 上的物理可达性；**不替换现行封存 `bc7_bc5_multimode_tail.wgsl`、不宣称离线 CPU `DirectXTex/rgbcx` 满足 `GTX 1650 Ti` 实时预算、不自动开启产品 Gate B**。预计全 16 窗 CPU/GPU 执行耗时 `8–18` 分钟，落盘 `< 1.5 GiB`，产物仅写 `artifacts/tmp_probes/k3_uv_gutter_20261226` 与 `artifacts/gate_reports/k3_uv_gutter_20261226`。
