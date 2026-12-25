# OEG-PROC v4 数据与运行时接口

物理页按现有 WGSL 和软件回读约定。场景材质段与静态先验头为设计契约，尚待完整编解码与互操作验收。

## 一、 系统边界划分（`1.1` 离线编译/计量 vs `1.2` 客户端实时合成）

1. **`1.1` 引擎无关 3D/PBR 生成式物理场压缩与计量 SDK**：
   * 输入：任意原生分辨率标准 `glTF 2.0 / GLB` 场景或 9 通道 SVBRDF 贴图组（BaseColor RGB, Tangent Normal OpenGL XYZ/XY, Roughness, Metallic, AO, Aux/Opacity）。
   * 输出：双独立账本 `.oprc.pak` 场景压缩包 + 全局唯一冻结静态引擎先验包（`<= 4.00 MiB`）。
2. **`1.2` 客户端 WebGPU 虚拟纹理物理页合成与 `.vtcache` 异步流送 ABI**：
   * 输入：驻留显存的静态先验包 + 单个按需寻址的材质宏块压缩切片 + 宏块坐标 `(tile_y, tile_x, mip)`（含可选运行时几何恢复的 $O(2)$ 接缝辅助流）。
   * 输出：覆盖 `288×288`（中心 `256×256` + 四周 `16 px` Halo）的 `12` 张 `144×144` 硬件 `BC7 / BC5` 压缩物理页（精确 **`248,832 Bytes`**），可直接写入 `.vtcache` 或经 `copyBufferToTexture` 零计算上屏。

## 二、 二进制容器与静态先验包 ABI 规范

### 1. 全局静态引擎先验包（Engine Static Prior Bundle）
* **体积上限**：严格 **`<= 4,194,304 Bytes`（`4.00 MiB`）**。
* **头部结构（64 Bytes 对齐）**：
  * `magic[8]` = `b"OEGPRIOR"`
  * `version_u32` = `0x00040000` (`v4.0.0`)
  * `total_bytes_u32`、子表数量 `num_sections_u32`、保留对齐字段、以及载荷整体 `sha256[32]`。
* **驻留语义**：客户端引擎启动时仅校验一次并映射至 WebGPU 只读 Storage/Texture Buffer，跨所有场景、所有材质族 `100%` 共享，严禁夹带任何特定测试场景私有参数。

### 2. 场景压缩包（`.oprc.pak`）双独立账本布局
* **账本 A — `GEOM554` 三维几何段**：
  * 保持 `GEOM554` 格式（`Strip-84` 拓扑流、量化顶点/分裂法线/单 UV 图集、CAD 子算子 `OP5D/OP5L/OP5X`、`Order-1 Exp-Golomb rANS` 熵流与 `vg_lod_manifest`）。
  * 客户端由零 PyTorch 解包器（`oegproc.geometry.decode_geometry_pak` + C99 `oegproc_kernel`）恢复网格。uv.seam_surface.edge_samples 由解码几何估算对应关系，切架在 UV 剪切下为近似，镜像与多套 UV 须单独复核。
* **账本 B — 材质物理场段（强制支持宏块 `O(1)` 随机寻址）**：
  * 每个材质段头部必须包含显式宏块偏移索引表（Macro-Tile Offset Table），使得客户端请求任意单个 `288×288` 宏块时，只需按字节区间读取该材质全局轻量头与目标宏块局部切片，**严禁要求 CPU 预先解压整张 `2K / 4K` 图像**。
  * **硬性零字节禁区**：单材质段内神经网络权重 `== 0 B`，像素域 `8×8` 分块余弦残差 `== 0 B`。

## 三、 WebGPU `288×288 -> 12× 144×144` 物理页布局与实时契约

### 1. 空间拆分与 `16 px` Halo 重叠带零差值铁律
* 单个 `288×288` 合成域对应纹理空间中心 `256×256` 区域外扩一周 `16 px` Halo（坐标范围 `[-16, 272)`）。
* 拆分为 `2×2 = 4` 个象限子页（Quadrant `q in {0, 1, 2, 3}`，`mx = qx * 128 + 8 + page_px`），每个子页覆盖 `144×144` 纹素（即中心 `128×128` 有效核 + 四周各 `8 px` 各向异性过滤安全边带 = `36×36` 个 `4×4` BC 块，子页间及跨宏块相邻子页间均精确共享 `8 + 8 = 16 px` = `4` 列/行 BC 块重叠带；最外圈 `[0..8)` 与 `[280..288)` 留作 `3×3` 导数/抗锯齿滤波护城河）：
  * `q = 0`（左上）：宏块内偏移 `(8..152, 8..152)`（有效核 `16..144, 16..144`）
  * `q = 1`（右上）：宏块内偏移 `(8..152, 136..280)`（有效核 `16..144, 144..272`，与 `q = 0` 共享 `136..152` 共 `16 px` Halo）
  * `q = 2`（左下）：宏块内偏移 `(136..280, 8..152)`（有效核 `144..272, 16..144`，与 `q = 0` 共享 `136..152` 共 `16 px` Halo）
  * `q = 3`（右下）：宏块内偏移 `(136..280, 136..280)`（有效核 `144..272, 144..272`，与 `q = 1, 2` 各共享 `16 px` Halo）
* **跨宏块一致性**：相邻两个 `288×288` 宏块（步长 `256 px`）各自独立随机解码并经 `bc7_bc5_multimode_tail.wgsl` 编码后，在 32 px 合成交集内实际共同输出的 16 px 页边带上， `4×4` BC 物理块字节必须 **`0 Bytes` 差异**。因此运行时合成算子严禁使用整图 FFT、跨宏块因果状态传递或非全局锚定的局部随机数。

两侧外缘各留 8 px。仅使用已展开的本地输入时，多级滤波在原生尺度的累计支撑不可超过这一余量。额外条件、跨块记录以及几何查询必须逐项计量。常数时间查偏移不保证读取量或解熵时间有界。

### 2. 三平面 `BC7 + BC5` 通道映射（共 `248,832 Bytes`）
每个象限子页包含 `3` 个连续的 `144×144` 硬件压缩平面（每平面 `36 × 36 × 16 B = 20,736 Bytes`，单象限 `62,208 Bytes`，四象限合计 `12 × 20,736 = 248,832 Bytes`）：
* **Plane 0（`bc7-rgba-unorm`，`20,736 B`）**：`R, G, B` = 线性/sRGB 规范对齐的 BaseColor 反照率，`A` = 第 9 通道 Aux（Opacity / 辅助掩码）；由多模式 `BC7 Mode 4 / 5 / 6 + LSQ 端点重拟合` 编码。
* **Plane 1（bc5-rg-unorm，偏移 20,736 B）** 编码切线空间 Nx、Ny，UNORM 解回后映射到有符号 XY，再恢复 Nz。
* **Plane 2（bc7-rgba-unorm，偏移 41,472 B）** 依次编码 AO、Roughness、Metallic、常数 1。硬件多模式端点拟合后仍需实测电介质与强金属区域。

平面顺序依据 runtime_wgsl/bc7_bc5_multimode_tail.wgsl 的 read_pixel、fit_normal 与 src/oegproc/bc_tail/webgpu_bc.py 的 decode_macro288_bc_pages_software。每个 4×4 块 16 B，象限内块偏移为 plane×20736 + (block_y×36 + block_x)×16。

### 3. 硬件性能与显存红线（基准卡：`NVIDIA GeForce GTX 1650 Ti 4 GB`）
* 已固化多模式硬件编码尾段 `runtime_wgsl/bc7_bc5_multimode_tail.wgsl`（`14,620` 字符，SHA-256 前缀 `557eaab53ed5fc0c`）：本机 GTX 1650 Ti 4 GB 的 `timestamp-query` 门禁为 **`P50 <= 0.80 ms, P95 <= 1.00 ms`**，软件解码与 GPU 硬件纹理采样 `0 LSB / 0 ULP` 对齐。
* 全链路单宏块冷合成总耗时的硬件 `timestamp-query` 中位数必须 **`<= 10.0 ms`**，瞬态 Scratch 显存峰值 **`<= 24.0 MiB`**，`.vtcache` 磁盘/显存页缓存命中时帧内 Shader 计算耗时 **`0.00 ms`**。

## 四、 封存物理裁判 `Judge V3` 与补充盲区审计契约

### 1. 封存 `Judge V3`（`src/oegproc/judge/judge_v3.py`，`56,861 B`，一票否决制）
所有重建结果必须先经过真实 `bc7_bc5_multimode_tail.wgsl` 硬件压缩解回 9 通道表面（post-BC），再在零修改的 `Judge V3` 下同时通过四大物理门：
* **`G1` 硬语义锁相门**：`lock_csf_flip_mean <= 0.055`；`lock_min_boundary_iou >= 0.880`（高密贴花窗口 `>= 0.900`）；`lock_grad_cos_sim >= 0.880`。
* **`G2` 随机微结构感知与频谱门**：`stoch_multiscale_swd <= 0.045`；`psd_radial_hf_rolloff_db <= 2.80`；`psd_checkerboard_spike_ratio <= 1.45`；`psd_azimuthal_aniso_l1 <= 0.085`；`macro_lab_w1_p95 <= 2.60`。
* **`G3` `LEAN` 微表面光学与探针渲染门**：`lean_mean_slope_rmse <= 0.045`；`lean_eff_cov_rel_err <= 0.160`；`lean_aniso_err <= 0.085`；`render_10probe_swd <= 0.038`；`grazing_82_spec_w1 <= 0.040`；`dielectric_metal_leak_p99 <= 0.005`。
* **`G5` 三维跨缝连续门**：`seam3d_lab_de_p95 <= 1.20`；`seam3d_lean_cov_jump <= 0.080`。

### 2. 非封存补充盲区诊断器（`src/oegproc/judge/diagnostics.py`）
针对封存 `Judge V3` 已知的两处几何采样盲区与虚拟纹理页边界要求，每次评测同步强制审计以下三项指标：
1. **异纹素去重 `G5` 跨缝跳变**：剔除四舍五入后落入同一整数纹素中心的退化接缝点对（原集中约占 `48%`），仅在真正跨越不同整数纹素的接缝对上统计色差与 `LEAN` 协方差跳变。
2. **$O(2)$ 镜像反射（$\det = -1$）切线与各向异性手性一致性**：利用 `uv.seam_surface.edge_samples` 恢复的正交变换矩阵 $T_{B\to A} \in O(2)$，审计镜像对称接缝两侧切线法线 $(N_x, N_y)$ 与局部主方向二阶张量是否严格服从 $T_{B\to A}$ 变换（防止人字形拉丝断裂）。
3. **`12× 144×144` 物理页 `16 px` Halo 重叠带零差值审计**：逐纹素/逐 BC 块核验子页间与相邻宏块间共享 Halo 条带的最大绝对偏差必须为 `0`。
