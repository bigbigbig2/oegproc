# K2-R2-MS2 · 直角砌体灰缝图 + `MapSynth` 全频段 `trace.wgsl`/`calib.rs` 无删减移植 + 零斜率镜面水泥表皮与 `2048²` `scikit-image` `RAG` 平面图集

## 1. 预注册与范围

2026-12-28，基线 `master f7d1a38`（`f7d1a38 research: complete K2-R2-MS1 MapSynth trace/Voronoi port and planar UV partition study`）。`K2-R2-MS1` 实证确立了两项正结果（`trace.wgsl` Voronoi 晶胞微表面消除砂纸条纹、`mat 19` 无空隙平面分区消除圆弧灰舌与椭圆漏光）并证伪了“烘焙法线积分高度 + 星形 64 射线极坐标分水岭用于直角长方砌石/方砖”（将 `mat 202` `20` 行切石与 `mat 5` `12` 行混凝土砖圆角化/阿米巴化），同时暴露 `mat 5` 原生恒定 `rough=0.04` 下零斜率镜面水泥残皮（占全图 `7.7%`）未被 `128²` 粗统计触发以及 `mat 19` `1024²`（`4 px`）自定义聚类在窄装饰线上存在阶梯颗粒。经用户明确授权（“继续仔细严谨完成这两块，能有移植就移植，不能简化实现”），本轮严禁任何简化算子，全部基于成熟开源库与 `xirtus/Mapsynth` 无删减原版着色/校准模块完成两块合体升级。

以下 §1–5 在实验运行前提交锁定，提交 SHA 与协议文件 SHA-256 冻结至 `artifacts/gate_reports/k2_r2_ms2_20261228/preregistered_protocol.md`；完成后仅在 §6 追加实测结果并更新 `docs/RESEARCH_HISTORY.md`。源码位于 `scripts/research/k2_r2_ms2/` 并登记 `third_party/algorithms.toml`；产物仅写 `artifacts/{tmp_probes,gate_reports}/k2_r2_ms2_20261228/`。不修改生产 ABI、封存 `Judge V3`、封存 BC 尾段或冻结参考。

## 2. 成熟开源调用与无删减移植清单（零简化实现）

| 模块 | 上游成熟实现与固定版本 | 无删减调用 / 忠实移植范围与 `Part 0` 对拍门 |
|---|---|---|
| 规则/波浪砌体二维灰缝网络与圆角矩形有向距离场（替代星形极坐标分水岭） | `SciPy 1.18.1` `scipy.signal.find_peaks`（`BSD-3-Clause`）+ `OpenCV 5.1.0` `cv2.createLineSegmentDetector`（Grompone von Gioi IPOL 2012，`Apache-2.0`）+ `xirtus/Mapsynth@f214b8be9bc7b42b068db8d9276109073fd44110` `src/masonry.rs:150-177`（`Bond::Ashlar` 圆角矩形解析 SDF）与 `src/fit.rs:342-383`（`crack_width` 灰缝宽度测量） | 在多尺度法线凹曲率与亮度凹槽能量场上，由 `find_peaks` 逐条带检出精确水平通缝行数 `K_y` 并经周期动态规划追踪每条通缝 `64` 控制点中心线 `y_r(x)`（不截断为低阶正弦，笔直砖缝保持 `1 px` 直线、波浪石缝保留真实起伏）；在每行内部由 `find_peaks` 独立检出不等距竖向顶缝 `x_{r,c}(v)`（不强迫各行同列数），按 `masonry.rs::locate` 求精确圆角矩形 SDF 与外法线，并在每块砖内运行 `trace.rs::plane`（4 轮 IRLS）、`trace.rs::axis` 与 `trace.rs::soft`（2 的幂 `128×128` 石面/灰缝隔离软网格）。**`Part 0A` 必过对拍门**：合成含不等宽错缝的 `12×6 = 72` 块直角切石基准，要求检出行数精确 `== 12`、石块数精确 `== 72`、砖缝中心线误差 `< 1.0 px`。 |
| 全频段岩石/砂床物理微表面着色与 17 分位色调/粗糙度校准 | `xirtus/Mapsynth@f214b8be9bc7b42b068db8d9276109073fd44110` `src/shaders/trace.wgsl:34-345`（`MPL-2.0`）与 `src/calib.rs:11-138` | **零频段删减**：完整移植 `tr_granite` **全部 5 个频段**（`0.0045`、`0.0018`、`0.0007` `3×3` Voronoi 晶胞+云母、`0.00016`、`0.00004`）、`tr_sand` **全部 6 个频段**（`0.0050`、`0.0036`、`0.0012`、`0.0005`、`0.00018`、`0.00005`）、色度偏移 `tr_tint`、频段抗混叠权重 `tr_keep`/`tr_lost` 及 3 频段崩边 `tr_chip`，按检出砌缝尺度自动设定物理米制尺寸 `size_m`；完整移植 `calib.rs` 的 17 分位单调亮度曲线、饱和度、三通道白平衡与 17 分位粗糙度曲线（`37` 个参数 = `74 B`）。**`Part 0B` 必过对拍门**：验证 `Calib::fit` 17 分位单调映射分位误差 `< 1e-4`。 |
| 零斜率镜面水泥残皮层（`masonry.rs::plaster` + 原生 `4K` 零斜率检测） | `xirtus/Mapsynth@f214b8b` `src/masonry.rs:235-253` | 纯源侧检测原生 `4K` 石面内高光零斜率纹素占比 `mirror_frac = mean((rough < 0.16) & (hypot(nx, ny) < 0.025))`；当 `mirror_frac >= 0.03` 时（如 `mat 5` 实测 `7.7%`，而粗糙石材 `mat 202` 实测 `0.0%` 自动零字节跳过），编码 `512×512` `2D-MED + Zstd-19` 亚纹素镜面覆盖率场；解码端经 `masonry.rs` 窄阶跃掩码在残皮岛内严格置零微倾角 `slope = (0, 0)`（使 `N=(0,0,1)` 精确落入 `rough=0.04` 的 `0.1°` GGX 镜面锥）并在断裂边缘生成陡峭剥落法线崖。 |
| `2048×2048`（`2 px` 精度）边缘分水岭 + 区域邻接图（RAG）层次合并平面图集（`Family-A`） | `scikit-image 0.26.0` `skimage.segmentation.watershed` + `skimage.graph.rag_boundary` + `skimage.graph.cut_threshold`（`BSD-3-Clause`，原生编译 Cython/CSR 图核）+ `OpenCV 5.1.0` `bilateralFilter` / `Scharr` | 废除 `K2-R2-MS1` 的 `1024²` 自定义 K-means 与手写合并循环；升级至 **`2048×2048`（`4K` 下 `2 px` 精细度）**，调用 `OpenCV` 双边保边滤波与 6 通道加权 `Scharr` 梯度，经 `skimage.segmentation.watershed` 生成严格贴合 `45°` 斜接角与窄装饰线的超像素，再由 `skimage.graph.rag_boundary` 构建稀疏 CSR 区域邻接图并融合区域特征距离执行 `cut_threshold` 图割合并、`trace.rs::plane` 4 轮 IRLS 平面拟合、`16×16` 独立 `128×128` 瓦片（带逐瓦片本地死区 UV 底色）及 `EPX` `2×` 抗锯齿有界 `288×288` 求值。 |

## 3. 冻结考卷与五列演进同屏对照（`GT | S2A | POC v1 | MS1 v2 | MS2 v3`）

保持与 `K2-R2-POC`、`K2-R2-MS1` **100% 相同的三套 `4096×4096` 材质与 6 个 `512×512` 评测窗口**（`mat 202`、`mat 5`、`mat 19`）。每窗输出 **`1920×1624` 五列四行演进对比图**：
`1. GT Canonical (24.00 bpp)` | `2. S2A UV-Only` | `3. R2-POC v1` | `4. R2-MS1 v2` | `5. R2-MS2 v3 (本轮)`。

同步审计实包字节闭合、`12/12` 恶意篡改拒收、乱序独立 `288×288` 解码 `72/72` 浮点 Halo `0.0` 差、本机 `GTX 1650 Ti` 真实封存 WebGPU `bc7_bc5_multimode_tail.wgsl` 硬件页 Halo `0 Bytes` 差、以及 `FLIP 1.7`、十探针 `rSWD`、多尺度纹理 `SWD`、`2D PSD`、无截断 `1e-12` `82°` GGX `W1` 与高光对比度保持率、强坡面方向余弦和金属零泄漏。

## 4. 可证伪预测与成功/止损线

1. **`Part 0A + Part 0B` 必过门**：`72` 块错缝直角砌石合成真值必须精确检出 `12` 行、`72` 块且缝中心误差 `< 1.0 px`；`calib.rs` 17 分位单调曲线拟合误差 `< 1e-4`。
2. **针对 `K2-R2-MS1` 三项视觉缺陷的可证伪改善预测**：
   - `mat 202` 检出真实 `~20` 行水平砌缝与独立直角圆角铺路石（消除 `MS1` 的阿米巴变形虫团块与 `POC` 的 `14` 行错位），`rSWD` 与强坡面余弦全面优于 `MS1-Pure` 且保持第 3 行无砂纸条纹；
   - `mat 5` 检出真实 `~12` 行笔直直角混凝土砌缝（消除 `MS1` 波浪枕头边），且第 2 行 `82°` 极端掠射恢复大片刺眼亮白镜面水泥残皮岛与粗糙剥落坑的二元对比（`unclamped_g82_spec_w1` 与 `rSWD` 较 `MS1` 显著下降）；
   - `mat 19` `[0, 0]` 逐瓦片死区底色恢复源图深暗背景（消除 `MS1` 第 2 行死区大白板），`2048²` `skimage` 分水岭+`RAG` 消除窄装饰线 `4 px` 阶梯感，且 `[0, 3584]` 主窗 `rSWD` 较 `MS1`（`0.0750`）显著回落。
3. **码率约束**：三套 `4K` 平均码率严格保持在长期目标区间 **`0.025–0.050 bpp`**（`<= 0.050 bpp`，零像素残差补丁印）。所有剩余肉眼瑕疵照常逐项如实报告。

## 5. 硬件与资源上限

全程在 `oegproc.bc_tail.gpu_lock` 下运行于本机 `NVIDIA GeForce GTX 1650 Ti (4 GB)`，显存峰值 `<= 1.8 GiB`，预计总耗时 `4–9 分钟`（硬超时 `18 分钟`），总落盘量 `< 80 MiB`。
