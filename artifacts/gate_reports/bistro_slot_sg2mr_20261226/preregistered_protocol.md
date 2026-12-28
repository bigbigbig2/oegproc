# K1-SG：Bistro 唯一有效源槽压缩与客户端着色器在线 `SG/DDNA → MR` 整景字节账本（独立研究预注册）

## 1. 问题、历史因果与研究授权

用户已明确授权并行开展低成本高确定性突破验证之一：**在 `Bistro` 上实测“唯一源槽压缩 + 着色器在线 `SG→MR`”相对离线展开九通道 `MR` 的整景真实字节节省账本、数值/感知等价性与冷读边界。** 基线 `master` `67c62883911aac282926afc342c0afe2f1316949`。本研究不修改生产 ABI、`src/oegproc/`、冻结 `Judge V3`、封存 `BC` 或 `datasets/`，所有探针与实包隔离存放于 `artifacts/tmp_probes/bistro_slot_sg2mr_20261226` 与 `artifacts/gate_reports/bistro_slot_sg2mr_20261226`。

### 与历史 `PH2-H5`、`PH3-SGF-A` 及 `K1` 的本质差异

- `K1` 与 `SG-V1` 已证实：六大基准场景共同显示逻辑纹素 `1,140,117,504` 中，`Bistro` 单景占 **`92.826%`**（`254` 个在用材质、`338` 张绑定 DDS 源图，其中 `329` 张服务于 SVBRDF 核心槽位 `bc/nm/mr`、`9` 张专用于自发光 `em`），且其纹理化 PBR 材质全部来自 `KHR_materials_pbrSpecularGlossiness` + `MSFT_texture_dds`（`_diff`、`_ddna`、`_spec`、`_emi`）。
- 历史 `H5`（基础层无损去重省 `6.99%`）与 `SGF-A`（保守活性闭包再省 `0.87%`，当时将 `114` 张 `_ddna.dds` 保守保留为全 `RGBA`）仅在“源 `RGBA` 容器内部”对比有无去重，**从未测量“将 `Bistro` 离线烘焙展开为逐材质共域九通道 `MR`”与“仅压缩唯一有效原生源槽 + 客户端着色器在线执行 `SG/DDNA → MR`”之间的真实结构性倍率差距**。
- 离线展开为逐材质九通道 `MR` 存在三重结构性字节膨胀机制：
  1. **跨材质共享纹理与标量因子解耦失效**：`254` 个材质复用 `137` 张 `_diff`、`119` 张 `_ddna`、`73` 张 `_spec`；一旦离线乘入材质私有的 `diffuseFactor`、`specularFactor`、`glossinessFactor` 并做非线性 `specgloss_to_metalrough` 变换，原本共享同一源图的多个材质会退化为彼此无法去重的独立九通道贴图。
  2. **异分辨率槽位强制上采样**：同一材质内低分辨率 `_spec` 或 `_ddna` 被上采样至最大槽位尺寸 `(He, We)`。
  3. **非线性 `SG→MR` 凭空合成高频 `Metallic` 场**：在 `src/oegproc/legacy_ddna.py::specgloss_to_metalrough` 中，二次方程一次项系数 `b` 逐像素依赖 `diffuse_brightness(x, y)`；只要材质具有超过电介质 `0.04` 的常数 `specularFactor`（即使根本没有绑定 `_spec` 贴图），离线转换也会在整张 `(He, We)` 网格上凭空生成与反照率耦合的密集非恒定中间值 `Metallic` 贴图（直接解释了 `PH2` 观测到的 `Bistro` 全显示域 `43.05%` 中间金属度现象），而历史编码器又被迫对 `Metallic` 支付高昂无损码率以防 `G3` 电介质金属泄漏否决。
  4. **`_ddna` 死通道冗余**：`load_ddna_maps` 仅消费 `_ddna.dds` 的 `R`（`Nx`）、`G`（`Ny`）与 `A`（`Glossiness`），第 3 通道 `B` 完全不可达；`_diff.dds` 在仅被 `OPAQUE` 材质引用时 `A` 通道恒为 `1.0`；`_spec.dds` 仅消费 `RGB`（`A` 不可达，且大量电介质/灰阶高光满足 `R == G == B`）。

## 2. 预注册对照矩阵与全分项字节口径

固定只读输入 `datasets/bistro/bistro.gltf` 及其全部 `254` 个实际网格在用材质。严格按 `ARCHITECTURE_AND_ABI_CONTRACT.md` §0.3 场景材质账本 `B_mat = B_index+header + B_scene_shared + B_local_payload + B_exceptions + B_alignment` 实包计费，逻辑分母固定为 `Bistro` 全部 `254` 个材质的共同显示逻辑纹素总数 `N_logical`（无纹理纯因子材质按现行 `load_canonical_material_maps` 默认 `64×64` 与按实际 `1×1` 两种分母并列披露，禁止混换分母制造压缩率）。自发光 `em` 槽位（`10` 张纹理，非九通道 SVBRDF 核心）单独建账披露，不混入九通道 SVBRDF 主账本亦不隐瞒。

在完全相同的 `256×256` 局部随机访问瓦片粒度（边界不足 `256` 的 partial 瓦片按真实原生宽×高编码并计入索引）下，固定对比三种表示结构 × 三种成熟编码器（零调参）：

1. **三种表示结构**：
   - **`M9-Expanded`（逐材质共域九通道 `MR` 展开基线）**：按现行 `load_canonical_material_maps` 生成每个材质的 `(He, We, 9)` 标准 `U8` 场（`BaseColor RGB sRGB, Normal XY GL, AO, Roughness, Metallic, Aux`）；严格常量通道按材质头 `1 B` 字面值存储（不虚增死通道字节，确保基线公平强健），非常量通道按 `256×256` 瓦片独立编码。
   - **`M9-Dedup`（跨材质共域九通道 `MR` 瓦片精确去重强基线）**：在 `M9-Expanded` 基础上，对跨材质逐字节完全相同的 `256×256` 标量/RGB 瓦片按 SHA-256 + 逐字节校验精确去重，共享瓦片存一次于 `B_scene_shared`，所有材质瓦片引用表如实计入 `B_index+header`。
   - **`Slot-Online-SG2MR`（唯一有效源槽压缩 + 着色器在线 `SG→MR` 候选）**：
     - 仅对 `329` 张唯一 SVBRDF 源纹理按其**真实原生分辨率 `(H_native, W_native)`** 存储**语义可达有效通道**：
       - `bc`（`_diff`）：默认 `RGB`（3ch）；仅当至少一个引用该图的在用材质 `alphaMode ∈ {MASK, BLEND}` 且图像 `min(A) < 255` 时额外编码有效 `A` 通道。
       - `nm`（`_ddna` / 法线）：仅编码 `Nx`（`R`）、`Ny`（`G`）与有效 `Glossiness`（`_ddna` 的 `A` 通道），严格剔除不可达的 `B` 通道；若某通道全域严格恒定则记 `1 B` 常量头。
       - `mr`（`_spec`）：`A` 通道剔除；若全域 `R == G == B`（严格灰阶 F0）则以单标量通道编码，若全域严格恒定则记 `3 B` 常量头，否则编码 `RGB`（3ch）。
     - 完整序列化全部 `254` 个材质的精确绑定与着色参数表（`workflow`、`alphaMode`、`alphaCutoff`、`diffuseFactor[4]`、`specularFactor[3]`、`glossinessFactor`、`normalScale`、`KHR_texture_transform`、采样器 wrap 模式及各槽位引用的源图 ID），连同瓦片偏移表与 CRC32 全额计入 `B_index+header`。
     - 客户端解码器仅从落盘源槽包与材质表读取数据，在着色器 `float32` 精度（与 WGSL `f32` `1:1` 对应）在线执行 `specgloss_to_metalrough` 输出标准九通道物理场。

2. **三种固定成熟编码口径（无超参扫描）**：
   - **无损瓦片实包（`Zstd` level 3）**：完全消除有损率失真干扰，纯粹测量整景结构冗余与非线性 `SG→MR` 熵增的真实落盘字节比；独立解码器对抽样材质与瓦片逐字节校验。
   - **有损感知实包（官方 `libjxl v0.13.0` `-d 1.0 -e 5 --num_threads=2`）**：对全 `329` 张唯一源槽与代表性展开 `M9` 材质分层实测真实有损 JXL 字节比（由于全 `254` 材质 `1.05×10^9` 纹素逐瓦片外部进程 `cjxl` 耗时过高，无损 `Zstd-3` 与硬件 `BC` 覆盖 **`100%` 全 `254` 材质整景**；`libjxl d=1.0` 覆盖 **`100%` 唯一有效源槽整景实包**，并在预冻结分层材质集上与 `M9-Expanded/Dedup` `libjxl d=1.0` 同口径精确配对及核验非线性误差放大）。
   - **标准硬件块格式账本（`BC7/BC5/BC4` 物理块字节）**：精确核算逐材质九通道三平面（`24 bpp`）与唯一有效源槽硬件块（`_diff` `BC7` 8bpp、`_ddna` `BC5+BC4` 12bpp 或恒定 Gloss `BC5` 8bpp、`_spec` 灰阶 `BC4` 4bpp / 彩色 `BC7` 8bpp）的显存驻留比。

## 3. 在线 `SG→MR` 数值精度、感知 FLIP 与物理诊断

按确定性哈希 `SHA256("BISTRO-SG2MR-V1|" + str(mat_idx))` 从 `Bistro` 四类分层（① 无 `_spec` 图仅常数 `specularFactor > 0.04` 材质、② 含全套 `_diff + _ddna + _spec` 材质、③ 异分辨率槽位材质、④ `MASK/BLEND` 透明材质）各固定抽取 2 个原生尺寸 `≥ 512²` 的在用材质（共 8 个固定 `512×512` 窗口，原点 `(0, 0)`，编码前锁定，绝不按得分挑样）：

- **无损在线 vs 离线等价性**：验证从 `Zstd-3` 唯一源槽包独立解码并在线 `f32` 执行 `SG→MR` 的九通道浮点场，与 `UniversalGltfScene.load_canonical_material_maps` 原始浮点输出的逐像素最大绝对误差（预期 `≤ 1e-6`），同时量化离线 `U8` 九通道中间量化造成的固有信息损失。
- **有损 `libjxl d=1.0` 非线性误差传播检验**：对比 `Slot-Online-SG2MR (JXL d=1.0)` 与 `M9-Expanded (JXL d=1.0)` 在相同源浮点真值下的十探针 GGX 渲染 `FLIP 1.7`（`ppd=67`，普通 `6/7/8`、镜面 `0–5`、掠射 `9`）、`Judge V3` 完整适用 2D Pre-BC 物理诊断（含 `G3` `dielectric_metal_leak_p99` 与 `LEAN` 协方差）及实际字节净节省倍率。

## 4. 资源上限与停止条件

预计整景无损实包与唯一源槽 JXL 实包构建 + 8 窗独立感知/物理审计耗时 `4–10` 分钟 CPU，新增落盘产物 `< 2.5 GiB`。不将本轮源槽压缩率冒称 `0.25 bpp` 终局达标或 GTX 1650 Ti 完整流送证书；若在线有损 `SG→MR` 在特定高光区间出现非线性金属度放大，必须如实报告误差机制与保护边界，禁止隐瞒。
