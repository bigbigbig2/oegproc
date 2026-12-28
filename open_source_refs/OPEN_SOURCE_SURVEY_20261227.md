# OEG-PROC 外部前沿开源项目源码级调研与去滤镜评估档案（2026-12-27）

> 历史调研快照（2026-12-27），保留原分析及数据以供复核。现行目标及选题纪律只以 [唯一研究路线图](../docs/MASTER_EXECUTION_PLAN.md) 为准。

## 0. 目录定位与合规红线声明

本目录（`e:/oegproc_v4/open_source_refs/`）仅用于本地存放外部前沿开源项目的**只读参考与移植对拍源码**，已通过 `.git/info/exclude` 排除在 Git 版本库之外（不污染 `master` 工作树，不占用仓库 `< 3 MiB` 追踪配额）。

**严格执行纪律（见 `AGENTS.md` 与 `docs/RESEARCH_PROTOCOL.md`）：**
1. **不盲目崇拜、不照单全收**：任何外部项目的宣传压缩率或 PSNR，必须先核对其分母口径、是否携带逐材质神经网络权重、是否依赖整图全局变换、是否满足 `288×288`（外侧 `8 px` 支撑余量）`0-byte BC Halo` 以及 `GTX 1650 Ti P50 <= 10.0 ms` 生产红线。
2. **成熟开源复用与严格登记（P0–P3）**：若后续经用户批准将本目录中某个许可证兼容的子算子移植入研究探针或生产模块，必须锁定上游精确 commit SHA、保留许可证声明、完成原版输出独立对拍，并在 `third_party/algorithms.toml` 登记通过 `scripts/check_algorithm_sources.py` 校验。无明确兼容开源许可证的外部仓库（如 `Ubpa/DBC`、`Ludicon/spark.js`）**未克隆且严禁复制任何代码**，仅作公开学术论文/博客机制对照。

---

## 1. 本地已克隆 7 大参考仓库总览与红线对表

| 本地目录 | 上游仓库 | 固定 HEAD | 许可证 | 真实码率区间（实测核对） | 与 OEG-PROC 生产红线的直接冲突项 | 核心可借鉴子算子价值 |
|---|---|---|---|---|---|---|
| `Mapsynth/` | `xirtus/Mapsynth` | `f214b8b` | `MPL-2.0` (文件级兼容) | 预设 `~1.5 KB`（无锁相）；`trace` 铺路石 `4K` `~85 KB` (`~0.04 bpp`) | ① `trace` 强制要求 `4K` 高度图（`_disp`）且写死石块轮廓+花岗岩晶粒；② 默认整图烘焙 `BC3/BC5/BC1` | **`Scan::rugged` 子纹素丢失斜率方差场 + `trace_mips.wgsl` 斜率方差转粗糙度 + 石面/灰缝双层无渗色软颜色网格** |
| `neural_upsampler/` | `richgel999/neural_upsampler` | `c33a4c6` | `The Unlicense` (公有领域) | 纯解码端后处理核（全局共享权重 FAST `5,468` floats ≈ `11 KB`，BEST `11,948` ≈ `24 KB`，单材质 `0 B`） | ① 仅在 sRGB 自然照片上训练（直接喂切线法线有越盘与斜率失真风险）；② 单级 `7×7` 支撑在 `2×` 下为 `6 px <= 8 px` 合规，但**级联 `4×` 达 `18 px > 8 px` 越界** | **零逐材质权重的全局微型 `2×` 边缘残差上采样核（替代像素 DCT 底图放大，可放入 `<= 4 MiB` 全局 `OEGPRIOR`）** |
| `nntc/` | `richgel999/nntc` | `8e18640` | `Apache-2.0` (兼容) | 默认全分 `BC5` + `1/4` `RGBA8` = **`10.0 bpp`**（含 Mip `13.3 bpp`）；调色板模式含全分密集索引 `>= 2 bpp` | ① 原版依赖全分密集通道/索引（违背 `0.25 bpp` 目标与禁止逐纹素密集索引红线）；② 忽略 Alpha 通道 | **零神经网络二阶双线性跨通道调制（`W[c, s, s⊗c]+b`）+ 针对 GPU 硬件亚像素双线性采样点（`±3/8, ±1/8`）闭环拟合粗网格的 `ALS` 求解器** |
| `synth-6k/` | `IanCadle/synth-6k` (v6.1.0) | `c3bd764` | `MIT` (兼容) | Tier 1 随机合成 `5.2 KiB`（无锁相）；Tier 2 Blueprint `1K` 中位 **`126 KiB` (`~1.01 bpp`)**；Tier 3 NTC `523 KiB` (`~4.18 bpp`) | ① Tier 2/3 每材质携带 **`35,584 B` MLP 权重**（违反单材质 `0 B` 神经权重红线）；② `s6k_dtcwt.slang` 采用全图周期取模 `pmod_u32(..., W)` | **零 DCT 的 `rANS32 + 2D-MED` 量化网格熵编码规范（`docs/FORMAT.md`）+ 零超越函数/零寄存器溢出 WGSL 写法 + 4,000 例 CRC32C Fuzz 框架** |
| `afntc/` | `wrong-nebula/afntc` | `b59e5f8` | `MIT` (兼容) | `1K` 5 贴图平均 **`1,525 KB` (`~11.6 bpp` 含 Mip，占 BC7 `22.34%`)** | ① 每材质独立训练 `48×3` FiLM MLP 权重；② 码率远高于 `0.25 bpp` | **`THEORY.md` 60 轮正负实验账本（含 `75°–82°` 掠射角 + 法线夹角联合损失、`SVD + 高通残差 PCA` 双金字塔去冗余、`LOCO-I MED` 平面预测、`shader-f16` 寄存器驻留）** |
| `BC7AnalyticalEncoder/` | `shaderjp/BC7AnalyticalEncoder` | `955f39f` | `MIT` + `Apache-2.0` (`bc7f`) | 标准硬件 `BC7` 实时编码器（`8 bpp`/平面，RTX 4070 压 `1024²` 全 8 模式仅 **`0.147 ms`**） | ① 仅按无权 RGBA MSE 选模，无 `O(2)` 跨缝偏置与 `ORM` 电介质金属泄漏保护；② 为 D3D12 HLSL，需移植为 WGSL 并在 `GTX 1650 Ti` 实测 | **仅 269 行代码的 `bc7f` 解析式全 8 模式（含双子集 Mode 1/7 64 分区位掩码预测）GPU 编码算法，供 `K3` 新尾段升级参考** |
| `block_compression/` | `hasenbanck/block_compression` | `975d5fa` | `MIT` (兼容) | 标准硬件 `BC1–BC7` WGSL 计算着色器编码库 | 基于 Intel ISPC 固定 preset（本仓 `PH1-FU H4` 已实测固定 ISPC 为 `13/16`，有两窗退化） | **现成纯 `WGSL` 的 `bc7.wgsl` 与 `bc1_to_5.wgsl` 双子集位流打包与多任务调度参考实现** |

---

## 2. 逐仓源码级“泼冷水”排雷记录（防止后续踩坑）

### 2.1 `xirtus/Mapsynth` (`Mapsynth/`)
- **核查文件**：`src/trace.rs`、`src/shaders/trace.wgsl`、`src/shaders/trace_mips.wgsl`、`src/shaders/trace_squeeze.wgsl`、`src/ab.rs`。
- **真本事**：
  1. `src/trace.rs:58-63` 在将 `4096²` 法线缩至 `1024²` 时，显式把法线转为斜率 `s = (-nx/nz, ny/nz)`，同时保存一阶平均斜率 `slope` 与**子纹素丢失斜率方差 `rugged = E[sx² + sy²] - (E[sx]² + E[sy]²)`**；`src/shaders/trace_mips.wgsl:15-23` 在每次 `2×2` Mip 减半时精确执行 `al = E[alpha² + |s|²] - |E[s]|²` 并开四次方写回粗糙度。
  2. `src/shaders/trace.wgsl:6-8` 使用 `trace_cells (rgba8uint)` 空间网格记录每个格子附近最多 4 块石头 ID（实现 `O(1)` 局部查找），并用 `trace_soft` 双层数组纹理把**石面颜色（layer 0）与灰缝底床颜色（layer 1）彻底隔离**，粗网格线性插值绝不跨石头边界渗色。
- **硬伤与绝对不能盲目乐观之处**：
  1. **`trace.wgsl:95-155` 的细观晶粒是硬编码的花岗岩程序噪声（`tr_granite` 云母/石英斑点 + `tr_pebbles` 灰缝砂砾）**！它并没有从扫描图中通用地提取任意材质微结构，拿到木头、布料、油漆金属或普通混凝土上完全不成立。
  2. `Scan::load`（`src/trace.rs:48`）硬性依赖外部提供 `4096²` 位移高度图（`_disp_4k.jpg`）做分水岭石头分割（`standing` / `stony` / `regions`），而标准 `glTF` / `Bistro` 资产没有高度图。
  3. `rugged` 是标量各向同性方差，对拉丝金属或定向沟槽缺乏 `2×2` 各向异性协方差分量 `(ΔΣ_xx, ΔΣ_xy, ΔΣ_yy)`。

### 2.2 `richgel999/neural_upsampler` (`neural_upsampler/`)
- **核查文件**：`jpegc_up2x.h`、`jpegc_up2x.cpp`、`jpegc_up2x_fast_weights.h`、`jpegc_up2x_best_weights.h`。
- **真本事**：
  1. 全局固定权重（单材质 `0 B`），零堆分配、零异常、跨 Windows/Linux（禁 FMA 下）逐字节一致；在 148 张盲测图像上比双线性高 `+3.7 dB`、比 Catmull-Rom 高 `+3.2 dB`。
  2. 输入特征设计极巧（`jpegc_up2x.cpp:58-73`）：取 `7×7`（半径 `R = 3`）窗口内其余 48 个像素相对中心像素的 RGB 差值（`144` 维，天然具备直流亮度平移不变性）外加缩放后的中心 RGB（`3` 维，共 `147` 维），仅预测相对双线性/Catmull-Rom 基底的 `2×2 × RGB = 12` 维高频边缘锐化残差。
- **硬伤与踩坑警告**：
  1. **`8 px` Halo 越界陷阱**：单次 `2×` 上采样（如 `144×144 → 288×288`）所需输入半径为 `R = 3` 粗纹素 = 原生 `6 px <= 8 px`（合法）；但若按 README 建议连跑两次做 `4×` 上采样，总支撑半径将达 **`18 px > 8 px`**，除非宏块包显式冗余存储外扩粗网格点，否则必然破坏跨宏块 `0-byte Halo`！
  2. **域失配与算力账**：内置权重仅在 sRGB 照片 Mitchell `2×` 下采样对上用有限差分训练，**未针对有符号切线法线 `(Nx, Ny)` 或粗糙度训练**；且 FAST 模型每输出 `2×2` RGB 块需 `147×32 + 32×16 + 16×12 = 5,408 MACs`（每像素 `1,352 MACs`），在 `GTX 1650 Ti` 上必须严格放入 `f16` 常量/片上缓存且仅对需要锐化边缘的通道按需启用，不可无脑对 9 通道连跑多遍。

### 2.3 `richgel999/nntc` (`nntc/`)
- **核查文件**：`README.md`、`docs/MATHEMATICS.md`、`docs/RESULTS.md`。
- **真本事**：
  1. `docs/MATHEMATICS.md` 第 1–4 节给出了一个极其严谨的数学结构：解码器 `out = W [c, s, s⊗c] + b` 完全没有非线性激活（固定 `s` 时对 `c` 仿射，固定 `c` 时对 `s` 仿射，固定 `s, c` 时对 `(W, b)` 线性），可用四色 Gauss-Seidel / 块 Jacobi 预条件共轭梯度精确交替求解。
  2. **硬件滤波感知拟合**：目标函数同时在整数纹素中心与 4 个旋转网格亚像素采样点 `(±3/8, ∓1/8)` 上拟合硬件双线性插值后的输出，并严格按 GPU `UNORM8` 采样器的位复制规则 `rep(k)/255` 量化（避免了 3/5/6/7-bit 量化时高达半个字节的系统性直流偏置！）。
- **硬伤与踩坑警告**：
  1. 原版码率（`10.0 ~ 13.3 bpp`）比我们的 `0.25 bpp` 高 **40~50 倍**，且不支持 Alpha 通道；其调色板模式依赖全分辨率逐纹素密集索引（违反本仓生产禁区）。
  2. 因此**绝不能照搬其码流格式**，只能借用其**“针对插值核闭环求解低分粗网格 `c`”**与**“几十字节非神经线性/双线性跨通道耦合矩阵 `(W, b)`”**两项纯代数机制。

### 2.4 `IanCadle/synth-6k` (`synth-6k/`) 与 `wrong-nebula/afntc` (`afntc/`)
- **核查文件**：`synth-6k/docs/FORMAT.md`、`shaders/s6k/s6k_ntc_blueprint.slang`、`shaders/s6k/s6k_dtcwt.slang`、`shaders/s6k/s6k_mip_bcn.slang`；`afntc/THEORY.md`。
- **最关键的反乐观警告（`afntc/THEORY.md:91-94` 宝贵负结果）**：
  - `afntc` 在 60 轮受控实验中**已经明确证伪了两条诱人死路**：① 在没有大高维潜码支撑时强行用**单一跨材质共享小 MLP 解码器**替代逐材质解码器会大幅掉分；② 盲目做 **zero-shot patch upscaling** 暴跌 **`-7.57 dB`**；③ 动态索引 WGSL Storage 循环在移动端/中低端 GPU 上会触发栈寄存器溢出使帧率暴跌 `3×`（`61 fps → 18.8 fps`）。
  - `synth-6k` 的 Tier 2 Blueprint（`126 KiB` @ `1K` = `1.01 bpp`）在 `1K` 反照率 PSNR 与 LPIPS 上 `8/11` 输给同体积 AVIF，且在 `4K` 下得分低于简单 `1K` 双三次放大（要打赢 `4K` 需 `2.26~3.75 MiB`）；同时 `s6k_dtcwt.slang` 使用整图模运算 `pmod_u32` 且多级级联会越出 `8 px` 局部支撑。
- **真正经得起检验、可直接吸收的工程精华**：
  1. **零 DCT 平面熵编码（`2D-MED + rANS32`）**：两仓独立验证了在量化粗网格/潜码平面上使用 **JPEG-LS LOCO-I 中值边缘预测器（`MED`）+ `rANS` 算术编码**，完全不含任何像素域 `8×8` DCT，却能高效压紧含锐利边缘的网格并支持块内极速顺序解码。
  2. **`SVD` 主基底 + 高通残差 `PCA`（`pca_hp`）初始化 + 掠射角/法线夹角联合优化目标**（`afntc` `gen32/gen49/gen50`）。
  3. **零超越函数、寄存器全展开无溢出的 WGSL 编码范式**（`synth-6k` `s6k_mip_bcn.slang` 与 `afntc` `shader-f16`）。

### 2.5 `shaderjp/BC7AnalyticalEncoder` (`BC7AnalyticalEncoder/`) 与 `hasenbanck/block_compression` (`block_compression/`)
- **核查文件**：`BC7AnalyticalEncoder/README.md`、`Shaders/BC7F/Encoder.hlsl`；`block_compression/src/shader/bc7.wgsl`。
- **真本事**：
  - `Encoder.hlsl` 仅用 **269 行代码**完整实现了 BC7 全 8 模式（Mode 0–7）解析式编码：通过 2 步幂迭代求 `4×4` 块主轴与残差能量，用 `countbits(candidateSectionBit[p] ^ pos)` 位运算一次性匹配 64 种双子集/三子集分区，再用解析量化误差公式 `predict()` 直接选出最优模式（或 `partial` 模式实测前 2 名），速度比传统全模式搜索快 **100 倍以上**。
- **硬伤与踩坑警告**：
  - `Encoder.hlsl` 只优化普通 RGBA 均方误差（不处理 `BC5` 切线法线斜率二阶矩 `LEAN`，也不感知 `O(2)` 镜像缝有效纹素掩码与 Plane 2 `ORM` 的 `dielectric_metal_leak_p99 <= 0.005` 铁律）。因此若用于 `K3` 新尾段研究，**Plane 0（BaseColor+Aux）适合引入 `bc7f` 的 Mode 1/7 解析式双子集分支吃掉高对比度贴花硬边，而 Plane 1（Normal `BC5`）与 Plane 2（`ORM` `BC7`）仍须保留物理斜率矩与零金属泄漏保护约束**。

---

## 3. X 社区与 2025–2026 学术前沿补充情报（未克隆，机制备忘）

1. **Laurent Belcour (Intel), *Neural Texture Compression using Hypernetworks*, EGSR 2026 (`arXiv:2606.26913`)**：
   - 用离线 DiT 超网络前馈秒级预测潜码与逐材质 MLP 权重，消除了逐材质几千步梯度下降的离线编码时间瓶颈；但客户端仍需逐材质权重，不符合本仓单材质 `0 B` 神经权重红线。
2. **Takahiro Harada (`@haradatakahiro`, AMD Research), *Explicit LOD-Conditioned Anisotropic Filtering for Neural Texture Compression*, SIGGRAPH Asia 2026**：
   - 指出隐式随机抖动采样在斜视角会产生噪点闪烁，显式学习/解析表达各向异性足迹与 LOD 过滤才能保证动态镜头干净稳定（提醒我们在阶段 4 必须严查 3D 慢速镜头下的高光时间闪烁）。
3. **Richard Geldreich (`@richgel999`), `XUASTC` 算术超压缩 + 像素着色器环内去块滤波（2026-12-02 ~ 12-27）**：
   - 展示了将超粗块纹理压至 `0.278 bpp` 后通过 Mip 感知着色器环内去块消除块伪影的可行性，并引入 Lean 4 形式化验证排查区间算术解码器在损坏码流上的边界漏洞。
4. **`Ubpa/DBC` (*Differentiable Block Compression for Neural Texture*, EGSR 2025)** 与 **`Ludicon/spark.js` (Ignacio Castaño, 2025–2026)**：
   - 注意：**两仓均无标准宽松开源 LICENSE（或为自定义许可），严禁拷贝代码**。本仓离线端已拥有自主实现的 `ExactSealedBc7Bc5Surrogate` 可微 BC 闭环代理。

---

## 4. 结论汇总：对 OEG-PROC 后续台阶 2–4 的“去伪存真”武器单

- **坚决不碰的三条死胡同**：
  1. 不引入任何携带逐材质 MLP 权重的 NTC 容器（违反 `0 B` 权重红线，且在 `< 0.30 bpp` 并无优势）；
  2. 不把 `neural_upsampler` 照片权重盲套在法线通道或级联 `4×` 越出 `8 px` Halo；
  3. 不把 `Mapsynth` 的硬编码花岗岩晶粒或整图周期小波当成通用随机访问解码器。
- **真正高确定性、完全合规的四件移植利器**：
  1. **各向异性 `2×2` 子纹素丢失斜率协方差补偿**（推广自 `Mapsynth` `Scan::rugged` + `trace_mips.wgsl`）→ 攻克 `Bistro` `17.69 MB` 结构法线降采样掠射崩塌；
  2. **上采样核闭环拟合粗网格（`nntc` Filter-Aware ALS）+ `2D-MED (LOCO-I) + ryg_rans` 无 DCT 块级编码**（外加前景/凹缝双值网格与 `11 KB` 全局共享 `2×` 反照率锐化核受控对照）→ 彻底脱掉客户端 `libjxl` 像素 DCT 外壳并实现 `288×288` `O(1)` 有界冷读；
  3. **零超越函数、零寄存器溢出的 `var<workgroup>` / `shader-f16` 融合 WGSL 范式**（参考 `synth-6k` / `afntc`）→ 保住本机 `GTX 1650 Ti P50 <= 10.0 ms`；
  4. **`bc7f` 269 行解析式双子集 Mode 1/7 分区预测器**（`BC7AnalyticalEncoder`）→ 供 `K3` 新实时 WGSL 尾段补齐硬边缘双子集能力。
