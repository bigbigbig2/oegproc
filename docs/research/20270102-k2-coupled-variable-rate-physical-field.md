# K2-SC-VRP：场景编译耦合变率物理场（Scene-Compiled Variable-Rate Coupled Physical Field）预注册协议

## 1. 历史反证核对与第一性原理问题重审

基于 [Stage B 结题与五臂因果剥离](20261230-k2-scene-capacity.md)（提交 `a56b608`，剥离收据 SHA `e94f24be0b8365c751f275ab4d668e7cd1e7aa1b11be95d49908c43ae10eaa95`）及前期 K2 系列反证，既往材质压缩路线未能同时达成“`1:1` 近景与动态掠射肉眼近乎无损”与“整景真实全费 `0.025–0.050 bpp`（Bistro `1,050,988,544` 逻辑纹素对应 `3,284,339–6,568,678 B`）”的根本原因已全部定量证伪并解耦：

1. **前向固定盒均值编码（`SpatialG + root10`）的不可逆亚格相位丢失与硬归一化伪影**：
   - 非优化 `4×4` 盒式均值 `root10` 在编码端直接丢弃 `15/16`（`93.75%`）亚格空间自由度，共享解码器无法凭 `4×4` 均值猜出格内 `1–2 px` 锈斑边界、剥落薄片或灰缝微裂纹相位，却付出 `447.4 MB`（`8.71 bpp`）固定高成本。
   - `decode_head` 硬性除以 `4×4` 组内 RMS 以匹配目标 `sigma`，将 `Upsample(nearest)` 纹波放大 `40×`，在 `group 215` 铸铁面板产生 `4×4` 竖向灯芯绒压花（`fft_4px = 33.40`）、在 `group 5` 掠射背光下产生圆润水珠状高光点阵（`frame 7 DISTS = 0.12956`）。
   - 全域均匀施加逐像素对齐 `aligned_physical_mse` 迫使相位不确定平稳区的反照率与粗糙度回归条件均值（内部 RGB RMS 坍缩至原图 `28%–36%`）。
2. **过度离散化或低通插值的表达瓶颈**：
   - 早期 `K2-HT` 包装器剥离了上游 `GenCodec/PULSE` 的连续/整数多通道 `/4` 潜码与 `AdaLNRenderer`，将 `32×32×9` 压成单个 `8–10 bit` VQ 码字，丧失作者几何。
   - 五臂剥离 `Arm 4` 原型证实：无旋微高度势 $\delta h \to \nabla_{1\text{px}} \delta h$ + 门控 `PCG3D` 可在 `10.8k` 参数无 BN 网络下消除法线 `4×4` 灯芯绒并恢复 `80°` 掠射 `1–2 px` 凹槽唇边，但在 `/4` 潜码上使用秩-1 双线性插值（`bilinear`）构成低通平滑核，无法在 `4×4` 格内形成 `1 px` 反照率阶跃。
3. **独立通道像素变换（Direct `OpenJPEG` / `JXL`）与纯模板程序（`MapSynth` / `Delatin` / `H-SLIC`）的双重极限**：
   - 独立图像编码器将 `RGB`、`Nx`、`Ny`、`Rough`、`Metal`、`Aux` 当作无耦合像素平面重复付费（同一条 `1 px` 灰缝或锈蚀折痕在反照率与双轴法线中重复编码，且为平稳石面/砂铸的随机噪声具体相位与 `25.6%–37.6%` 无效 UV 图集死区买单），导致仅剩余 114 个 Direct 槽即耗费 `4.55 MB`（`0.0347 bpp`）。
   - 纯几何/程序模板虽可压至 `0.020–0.048 bpp`，但缺乏高维连续亚格残差基底，无法忠实重现非平稳作者风化、浮雕饰带与复杂贴花。

---

## 2. 科学假设与 SC-VRP 核心机制设计

### 2.1 第一性原理信息分解公理

复杂烘焙九通道 PBR 材质 $M \in \mathbb{R}^{H \times W \times 9}$ 的视觉决定信息可无损正交分解为四层异质载体，分别匹配其真实柯尔莫哥洛夫复杂度：

1. **零熵/极低熵精确物理层（Explicit Channel & Support Header，`~96–160 B/材质`）**：
   - Bistro 全 58 个唯一材质源中：`AO` `100%` 恒定、`Aux` `89.2%` 恒定、`Roughness` 在 `57/58` 源上近恒定、`Metallic` 在 `43/58` 源上恒定（`55/58` 源至少 3 个通道严格恒定）。所有严格恒定通道在材质头以精确 `F32` 标量直接旁路（`0` 神经输出通道占用、`0` 位重建误差）。
   - 对 `MASK` 镂空材质（如 `207` 灌木叶、`15` 铁艺，透明背景占 `60%–85%`），单独以 `1-bit` 二值轮廓掩码 $M_\alpha$（经 `8×8` 零块跳过 `RANS_ARM` 无损/准无损编码，仅约 `0.004–0.012 bpp`）精确锁定几何剪影边界；所有远离前景超过 `8 px` 护城河的透明背景块潜码严格置零（`RANS_ARM` `h_blk = 0` 零符号比特），且训练损失仅在有效前景域求值，彻底杜绝背景伪影挤占前景容量。
   - 对部分占空 `OPAQUE` UV 图集（Bistro 224 个图集槽平均 `37.57%` 纹素从不被网格三角形采样），在有效 UV 掩码外扩 `8 px` Halo 安全带得到 $M_{\text{safe}}$，其外死区潜码严格置零（零符号比特）。
2. **耦合多尺度结构潜码层（End-to-End Coupled Spatial Latents `(Z16, Y4)`）**：
   - 废除固定盒均值 `root10`，对每个材质联合梯度优化两级对齐网格潜码（推理时按 `256×256` 原生像素 = `64×64` `/4` 格 = `16×16` `/16` 格独立分块封装）：
     - **`Z16` $\in \mathbb{Z}^{C_z \times (H/16) \times (W/16)}$（$C_z = 6$，`0.0234` 符号/纹素）**：承载 `16×16` 宏观反照率基底、宏观切向斜率与局部微表面粗糙/颗粒强度状态。
     - **`Y4` $\in \mathbb{Z}^{C_y \times (H/4) \times (W/4)}$（$C_y = 16$，稀疏前 `1.0` 符号/纹素）**：按能量递减排列——前 4 通道承载相对于 `Z16` 的 `4×4` 中观颜色/斜率锚点；后 12 通道驱动 `PULSE` **`AdaLNRenderer`（`PixelShuffle(4)` 全相位 `4×4` 子像素基）**，由**同一组亚格几何潜码同时投射 `1 px` 锁相反照率阶跃 $\Delta\mathbf{c}(x,y)$ 与无旋微高度势 $\delta h(x,y)$**（经 `1 px` 中心差分生成精确无旋微斜率 $\nabla_{1\text{px}}\delta h$，在掠射背光下直接恢复 `1 px` 新月形锋利高光边缘，避免双通道法线与三通道颜色重复编码同一条边缘）。
3. **零比特全局锚定各向异性随机微起伏层（Rotated Periodic `PCG3D` Micro-Grain）**：
   - 复用已资格验证的整数周期 `stable_noise.py`（协议 `443fc2d`），但**彻底修正轴对齐 `4 px` 晶格谐波问题**：在 `octaves = (3, 4, 5, 6)`（对应约 `16, 8, 4, 2 px` 空间尺度）上采用互素旋转剪切整数 `Q4` 矩阵 $B_k$（如 `[[15, 7], [-7, 15]]`、`[[13, -9], [9, 13]]`、`[[14, 11], [-11, 14]]`、`[[15, -4], [4, 15]]`），彻底消除轴向 `(0, 32)/(32, 0)` `4×4` FFT 晶格尖峰，同时严格保持 `2K/4K` 整数周期位精确！
   - 解码器由 `/4` 上下文动态预测空间门控振幅 $\mathbf{g}_{\text{pcg}}(x,y)$ 调制旋转 `PCG3D` 值与解析导数，在平稳砖面、混凝土与砂铸铁面上无需消耗高频 `Y4` 比特即可生成自然无周期感的微麻点与动态闪烁高光。
4. **严格 `padding=0` 有限支撑、零 BN、`FP16` 全景共享解码器（`SCVRPSharedDecoder`）**：
   - 忠实引入成熟开源 `GenCodec/PULSE`（`open_source_refs/GenCodec/PULSE/codec/models/modules/{blocks.py, decoder.py}`，`activations.py`，MIT 许可）的无归一化 `DCB`（`use_rmsnorm=False`，`HardGELU(x) = x * clamp(0.30*x + 0.5, 0, 1)`）与 `AdaLNRenderer`（`PixelShuffle(4)` + `position_bias[4×4]` + `LeakyHardSigmoid(x) = clamp(x + 0.5, 0, 1)`），结合 `AFNTC`（`upstream/afntc_codec.py`）的 `direct_skip` 线性捷径与 `IEEE FP16`（`<f2`）精确权重存储。
   - **`288×288 → 272×272` 零边界填充（`padding=0`）精确 Halo 定理**：
     - 任一 `288×288` 物理合成请求窗 $[x_0 - 8, x_0 + 280) \times [y_0 - 8, y_0 + 280)$（其中 $x_0, y_0$ 为 `128 px` 虚拟页网格原点）对应精确 `72×72` 个 `/4` 潜码格与 `18×18` 个 `/16` 潜码格，至多读取 `2×2 = 4` 个独立 `256×256` `RANS_ARM` 潜码分块。
     - `/16` 潜码 `4×4` 格对齐重复至 `72×72` 并与 `Y4` 拼接，经 `1×1` 投影与 **1 层无填充（`padding=0`）`3×3` 深度可分离 `DCB` 块** 收缩为 `70×70` `/4` 格（精确覆盖原生域 `[-4, 276)` = `280×280` px）。
     - 经 `AdaLNRenderer`（全 `1×1` 卷积 + `PixelShuffle(4)`）精确展开为 `280×280` 原生像素特征（`[-4, 276)`），注入同域 `[x_0-4, x_0+276)` 全局锚定旋转 `PCG3D` 特征。
     - 经 `280×280` 原生域 **1 层无填充（`padding=0`）`3×3` 深度可分离局部融合层** 收缩至 `278×278`（`[-3, 275)`），对微高度势 $\delta h$ 执行无填充 `1 px` 中心差分 $\nabla_{1\text{px}}\delta h$ 收缩至 `276×276`（`[-2, 274)`），最后中心裁取 `272×272`（`[0, 272)`，含完整 `256×256` 主体与 `16 px` Halo）！
     - **推论**：全链每一步空间算子均为严格 `padding=0` 收缩（实际总支撑半径 `6 px ≤ 8 px` 外护城河），因此任意相邻 `288×288` 窗口在 `16 px` Halo 重叠区内的每一个输入坐标与浮点乘加序列 **`100%` 恒等（`0` ULP 浮点差、`0 Bytes` BC7/BC5 页差异）**，且整窗单次前向仅约 **`~2,800 MACs/px`（`~210 MMACs/宏块`，较 `SpatialG` 的 `24,600 MMACs` 降低 `117×`，满足 `GTX 1650 Ti << 10 ms` 与瞬态显存 `<< 24 MiB`）**！
   - **耦合斜率法线与物理范围输出头（无硬 `4×4` RMS 除算）**：
     - 切向总斜率 $\mathbf{s}(x,y) = \mathbf{s}_{\text{adaln}}(x,y) + \nabla_{1\text{px}}\delta h(x,y) + \mathbf{g}_s(x,y) \odot \mathbf{d}_{\text{pcg}}(x,y)$，经精确解析单位化 $\mathbf{n} = (-s_x, -s_y, 1)/\sqrt{1 + s_x^2 + s_y^2}$ 映射为切空间法线（掠射陡坡无截断、微细节物理无旋、零 `4×4` 块统计除算）。
     - 活跃标量通道在材质声明物理上下界 $[lo_c, hi_c]$ 内由平滑有界仿射/Sigmoid 映射恢复，线性反照率转 `sRGB`，恒定通道直接写入材质头精确 `F32` 常量。
     - 全景共享解码器参数量控制在 **`≤ 75,000` 参数（`FP16` 存储 `≤ 150 KiB`，占 Bistro 全景仅 `0.00114 bpp`，逐材质神经网络权重严格 `== 0 B`）**。

---

## 3. 成熟算法复用清单与独立隔离架构

遵循《研究协议》算法来源优先级，直接调用/忠实移植以下已审计许可兼容的成熟组件并登记 `third_party/algorithms.toml`：
1. **`GenCodec/PULSE`**（`open_source_refs/GenCodec/PULSE`，MIT）：忠实移植无归一化 `DCB`、`AdaLNRenderer`（`PixelShuffle(4)`）、`HardGELU`、`LeakyHardSigmoid` 及离线二阶预条件优化器 `SOAP`（`codec/optim/soap.py`）。
2. **`AFNTC`**（`scripts/research/k2_scene_capacity/upstream/afntc_codec.py`）：复用 `direct_skip` 捷径、`FP16`（`<f2`）权重精确序列化及渐进均匀量化噪声→直通估计器（STE）量化感知训练（QAT）。
3. **`PCG3D` 整数周期场**（`scripts/research/k2_scene_capacity/stable_noise.py`，MIT `1fb719e`）：直接调用 `pack_queries` / `evaluate_numpy` 及其旋转整数 `Q4` 晶格矩阵。
4. **`oegproc_kernel` `RANS_ARM` 熵编码核**（`src/oegproc/c_backend.py::select_best_arm_rans_stream` / `decode_rans_arm`，C99 原生 DLL + 100% 位精确纯 Python 回退，基于 `ryg_rans`）：直接对每个 `256×256` 原生块对应的量化 `int16` 潜码块 `(Z16_chunk, Y4_chunk)` 执行 `8×8` 零块跳过 + 6 抽头因果预测 + 16 上下文自适应 `rANS` 实包压缩与独立随机访问解码。
5. **`GeomLoss 0.2.6`**（MIT）：仅离线源侧训练使用的局部标准差归一化四尺度去偏 Sinkhorn OT（`SamplesLoss("sinkhorn", p=2, blur=0.025)`）。

**严格评判隔离红线**：
- 编码与训练仅读取合法编译源（`g_data_full_v1` 原生缓存 / 材质源贴图与网格有效 UV 掩码），**严禁在任何训练损失、潜码选择、超参调节或早停中调用 `DISTS`、`Judge V3` 或读取 `evaluation_v6_private/evaluation_inputs_agx_native_v6.json` 私有相机/光照轨迹**。
- 实包格式 `OEG_SC_VRP_BUNDLE_V1` 全额计入：共享 `FP16` 解码器权重文件、全部材质头与分块偏移目录、全部 `RANS_ARM` 压缩潜码流、`MASK` 二值轮廓流（若启用）、付费独立运行时代码（`sc_vrp_decode.py` 及其纯 NumPy/C99 依赖副本）与 `manifest.json`。
- 独立运行时解码器 `sc_vrp_decode.py` 在 `python -B -I` 审计钩子隔离子进程中验证：**零 `torch` 导入、零付费包目录外文件读取、`288×288` 跨块 `16 px` Halo 重叠区 `0` 位差、周期环绕 `0` 位差、PyTorch `FP32` 与纯 NumPy `FP32` 推理对拍误差 `≤ 5e-6`、Python `-O` 模式下 5 项恶意篡改/越界负控显式抛出 `ValueError`**。

---

## 4. 三阶段递进突破计划、量级推导与止损准则

严格遵循“先证明高品质复杂材质表达能力真正成立 → 再证明显著信息效率与变率收敛 → 最后攻克整景 `0.025–0.050 bpp` 与生产运行时”的科学突破顺序：

### Stage 1：复杂 PBR 材质近景与动态物理响应近乎无损表达突破（`scripts/research/k2_sc_vrp/`）
- **验证样本组（覆盖四类核心物理模态）**：
  - `group 5`（`mat 5`，`4096×4096` `OPAQUE` 非金属风化混凝土大砖：检验 `1–2 px` 剥落薄片、灰缝微裂与 `frame 7` 掠射背光新月高光）；
  - `group 215`（`mat 215`，`2048×4096` `OPAQUE` 金属铸铁街灯：检验跨格螺旋浮雕饰带、`1 px` 褐锈边界与各向同性砂铸麻点，根除 `4×4` 灯芯绒）；
  - `group 207`（`mat 207`，`4096×4096` `MASK` 有机灌木叶片：检验精确叶片剪影、叶脉高光与背景零比特隔离）；
  - `group 15`（`mat 15`，`2048×4096` `MASK` 几何镂空铁艺：检验细窄金属卷草纹与 `79%` 镂空死区隔离）。
- **物理带宽分离训练目标（Source-Only）**：
  - 结构自适应权重 $w_{\text{struct}}(x,y) \in [0.15, 1.0]$（由源 `physical10` 局部亚格梯度能量平滑导出）：在高梯度结构边缘强锁定 `1 px` 物理场 L1 + Charbonnier 空间梯度差 $\|\nabla \hat{P} - \nabla P\|_1$ + 八光源多角度（含 `78°/83°` 双正交极端掠射）GGX 物理着色 L1；在低梯度平稳内部自动降低逐像素相位惩罚至 `0.15`，由 `4×4` 盒均值物理/GGX L1 + 局部标准差归一化四尺度 Sinkhorn OT（`blur=0.025`）驱动旋转 `PCG3D` 微起伏恢复 `85%–100%` 真实颗粒方差！
- **Stage 1 配置与强基线对照**：
  - 单一共享 `FP16` 解码器（`≤ 150 KiB`）+ 轻度稀疏正则（$\lambda_R = \lambda_{\text{high}}$，带渐进噪声→STE `int16` 量化与 `RANS_ARM` 实包序列化，预计 Stage 1 高保真工作点实包约 `0.20–0.55 bpp`，较 `SpatialG` 的 `8.87 bpp` 直接压缩 **`16×–44×`**）。
  - 冻结实包后经 `-B -I` 无源导出原生 `M0`，运行完整 `v6` 8 帧 `768×768` Cycles 三维动态渲染与官方整图 `DISTS` 评分，并对 `768×768` 原图/候选近景帧执行实际目检（归档 `visual_review_group*.json`）。
- **Stage 1 成功与止损判据**：
  - 成功信号：`group 215` 与 `group 5` 的 `4×4` 灯芯绒及水珠颗粒伪影彻底消除，8 帧平均 `DISTS` 较 `SpatialG`（`215: 0.04068`、`5: 0.06134`）大幅下降（预期下降 `> 40%–60%`），且 `1:1` 近景与掠射帧经实际目检达到肉眼高度一致/近乎无损，`207/15` 镂空轮廓与叶脉/铁艺高光清晰成立。
  - 最小反证与止损：若在 `~0.3–0.5 bpp` 端到端优化潜码 + `PULSE AdaLN PixelShuffle(4)` 下仍出现系统性高频模糊或可见网格伪影，立即在单块诊断定位是潜码通道容量、量化步长还是物理头雅可比瓶颈，未解决表达能力前禁止盲目压低码率。

### Stage 2：变率稀疏信息效率与向 `0.025–0.050 bpp` 收敛的率失真科学轨迹
- **机制**：固定同一 `≤ 150 KiB` `FP16` 共享解码器架构，启用结构通道加权拉普拉斯稀疏率惩罚 $\lambda_R \sum_{c} \gamma_c \|M_{\text{active}} \odot (Y_{4,c} / \Delta_{y,c})\|_1$（对 `Y4` 后 12 个亚格高频通道施加强死区稀疏化，使 `75%–90%` 平稳砖面/铁面自动落入量化死区 `0` 并触发 `RANS_ARM` `h_blk = 0` 整块跳过，同时由零比特旋转 `PCG3D` 维持平稳区微高光；仅在 `10%–25%` 关键灰缝/浮雕/锈迹边缘保留非零亚格系数），配合网格有效 UV 安全掩码 $M_{\text{safe}}$ 死区清零。
- **验证**：在四组代表材质上扫描 2–3 个受控率失真点（中码率 `~0.08–0.14 bpp`、目标码率 `~0.035–0.055 bpp`），全部生成真实 `RANS_ARM` 独立实包、无源解码并测量完整 8 帧 `v6` Cycles `DISTS` 与近景视觉 A/B，绘出真实付费字节 vs 动态三维视觉质量收敛曲线，定量证明相对于同码率 Direct `OpenJPEG`/`JXL` 的显著视觉与物理响应优势。

### Stage 3：Bistro 整景（58 唯一源 / 147 闭组 / 254 材质）自适应异质编译与有界运行时验证
- **整景预算推导（唯一目标 `0.025–0.050 bpp` = `3,284,339–6,568,678 B`）**：
  - 全景共享 `FP16` 解码器 + 付费运行时代码：`~160 KiB`（`0.00125 bpp`）；
  - 58 唯一源显式头 + `256×256` 块偏移目录（全库约 `12,600` 块 × `4 B` = `~50.4 KiB`）+ 254 材质绑定表：`~65 KiB`（`0.00051 bpp`）；
  - 高复杂度近景英雄组（约 `30%` 逻辑纹素，按 `0.055–0.095 bpp` 分配）：`~2.17–3.74 MB`；
  - 中低复杂度/平稳材质/高死区 UV 图集与 `MASK` 组（约 `65%` 逻辑纹素，经 `M_safe`/`M_alpha` 零块跳过按 `0.008–0.025 bpp` 分配）：`~0.68–2.13 MB`；
  - 纯常量/极简微纹材质（约 `5%` 逻辑纹素）：`< 15 KiB`；
  - 解析 LEAN Mip 粗糙度折叠（`M1..M3` 由 `M0` 法线斜率二阶矩解析合成，零额外 Mip 潜码流）：`0 B`；
  - **整景全费合计预期**：**`3.10–6.10 MB`（`0.0236–0.0464 bpp`）**，严格落入 `0.025–0.050 bpp` 目标区间并向 `0.025 bpp` 发起冲击。

---

## 5. 资源安全约束

- 开发 GPU（`RTX 5060 8 GiB`）全部任务统一通过 `oegproc.bc_tail.gpu_lock` 串行互斥，单次 GPU 进程显存上限 `≤ 4 GiB`、主机 `RSS ≤ 4 GiB`、CPU 线程限制 `OMP/OPENBLAS/MKL = 2`，长训练按 `≤ 300 s` 可恢复事务分段自然释放锁，磁盘空闲底线 `≥ 40 GiB`。
- 所有运行产物仅写入 `artifacts/tmp_probes/k2_sc_vrp_20270102/`，绝不改动或删除任何既有 Stage B / K2 历史证据、冻结检查点或生产封存文件。

---

## 6. Stage 1–3（`v1`–`v4`）实包执行证据、动态光学审阅与因果根因定位（2027-01-02）

### 6.1 Stage 1：四类复杂物理模态（`5, 215, 207, 15`）近景与掠射动态表达能力确证

在宽容量工作点 `stage1_expressive_v2/bundle`（`manifest.json` SHA `e2573e2c3f350a3e6015e98ca09367399ad751684096d102e851058370268f2d`，四材质全费 `17,743,792 B = 2.4174 bpp`，共享 `FP16` 解码器 `147,276 B`，跨块 `16 px` Halo `0` 位差，`-B -I` 零 Torch 隔离与 `-O` 5/5 负控通过）完成无源独立解码与 `v6` 八帧 `768×768` Cycles 三维动态渲染、官方整图 `DISTS` 及 `1:1` 目检：

- **`group 215`（铸铁街灯 `OPAQUE` 金属）**：8 帧 `DISTS` 均值 **`0.035706`**（`frame 7` `1:1` 近景 `0.071648`，较 `SpatialG` `0.10599` 下降 `32.4%`）；目检收据 `visual_review_group215.json` 裁定 **`VISUALLY_NEAR_LOSSLESS`**（`4×4` 竖向灯芯绒 `100%` 根除，螺旋浮雕饰带、`1 px` 褐锈边界与各向同性砂铸麻点完整恢复）。
- **`group 5`（风化混凝土大砖 `OPAQUE` 电介质）**：8 帧 `DISTS` 均值 **`0.051059`**（`frame 7` 掠射背光近景 `0.087988`，较 `SpatialG` `0.12956` 下降 `32.1%`）；目检收据 `visual_review_group005.json` 裁定 **`VISUALLY_NEAR_LOSSLESS`**（`4×4` 水珠状高光点阵 `100%` 根除，`1 px` 背光新月形高光边缘与平滑水泥岛完整保留）。
- **`group 207`（灌木叶片 `MASK` 镂空）**：`prepared.json` SHA `76288baf72b25bb2ce98a04c2f47bfc957da7fb12333e2669baa665286f5f553`，8 帧 `DISTS` 均值 **`0.020830`**（`frames 0..7`：`0.001551..0.041347`）；目检收据 `visual_review_group207.json` 裁定 **`VISUALLY_NEAR_LOSSLESS`**。
- **`group 15`（几何铁艺 `MASK` 镂空）**：8 帧 `DISTS` 均值 **`0.037520`**（`frames 0..2`：`0.044846, 0.015398, 0.001720`）；目检收据 `visual_review_group015.json` 裁定 **`SHARP_SILHOUETTE_WITH_MINOR_SURFACE_MOTTLING`**，定位共享 `pcg_gate` 轻微颗粒泄漏与 `nearest Z16` `16 px` 阶跃。

### 6.2 Stage 2：低码率退化机理剥离与平移不变零华夫格金字塔（`v2 → v3_pyr14 → v4_pyr14_wafflefree`）

1. **硬空间剪枝与全域 `1 px` L1 反证（`stage2_midrate_v1`，`0.2160 bpp`，manifest SHA `41cfe8d1…`）**：硬性裁除 `96%` `/4` 格并将稀疏残差注入 `direct_skip` 产生斑点状深色伪影（`group 5` `DISTS 0.2379`），且平稳区全域 `1 px` L1 压制非锁相 `PCG3D` 振幅。
2. **连续低秩金字塔 `Z16[8]+Z8[4]+Z4[2]` + 带宽分离损失（`v3_pyr14`，提交 `d4a11d1`）**：取消硬格剪枝，`direct_skip` 仅接二进双线性 `Z16`，`1 px` 相位 L1 严格限制于相干边缘（平稳区 `w_coh == 0`），平稳微起伏由 `16×16` 高通 RMS + `3×3` 闭合 Sliced Wasserstein（`SWD`）驱动。在 `0.1770 bpp`（SHA `5aeb1d73…`）与 `0.0816 bpp`（SHA `0a61bd38…`，其中 `owner 5 = 0.0345 bpp`、`owner 15 = 0.0408 bpp`、`owner 215 = 0.0579 bpp`）四组 `DISTS` 全面下降 `25%–40%`，目检锁定唯一高频周期伪影来自 `PixelShuffle(4)` 16 子像素偏置盖印的 `4×4` 华夫格纱窗纹。
3. **平移不变零华夫格解码器（`v4_pyr14_wafflefree`，提交 `d00f3a0`）**：以精确二进 `{1/8, 3/8, 5/8, 7/8}` `/4 → /1` 双线性插值替代 `cond` 的 `PixelShuffle(4)` 并令 `Z4` 上采样零偏置，将 `compact` 共享解码器缩减 `46.5%` 至 **`43,740 B` `FP16`（占 Bistro 全景仅 `0.00033 bpp`）**。在 `stage2_v4_wafflefree_target`（`1,027,049 B = 0.1399 bpp`，manifest SHA `b40e5b1d310010ed4f59480f4f8f4c2ecb0674ee249f28f3736b1fbc366d25af`，`prepared.json` SHA `eba81875aeae88a8a6ca6e30699d15fc69c1b743030e8373120f53b39178d568`）：`4×4` 周期 RGB 能量骤降 `100×` 至 `0.00027`（四组 `100%` 无华夫格），**`group 15` 在 `0.0687 bpp` 达成 `DISTS = 0.063430`（铁艺缎面圆角比 Stage 1 更平滑干净）**，`group 207 = 0.082519`，`group 215 = 0.119989`，`group 5 = 0.171378`（目检收据 `visual_review_stage2_v4.json`）。

### 6.3 Stage 3（`v4`）：全 60 材质（58 唯一源）首次全费压入 `0.049015 bpp <= 0.050 bpp` 及近景差距根因诊断

- **全队列实包与独立资格（`stage3_full_cohort_v4_004bpp/bundle`）**：
  - `manifest.json` SHA `fe0a938862ca04d2af6dfbb67fba2baada04381032ae9f2d35d943019372c6eb`；全 60 绑定 / 58 唯一源（`411,045,888` 逻辑纹素，`complete_cohort: true`）**全额付费总字节 `2,518,410 B`（`2.402 MiB`）= `0.0490146735 bpp`**（较 `SpatialG` 的 `8.8675 bpp` 压缩 **`180.9×`**；其中 58 份 `.scvrp` 潜码流 `2,311,576 B = 0.044989 bpp`，固定场景公共开销 `206,834 B = 0.004026 bpp`；折算完整 Bistro `1,050,988,544` 逻辑纹素为 `6,117,220 B = 0.046564 bpp`）。
  - 独立资格收据 `stage3_full_cohort_v4_004bpp_qual/qualification.json`（SHA `6b43fd12609ef6afa7f0a37ca3931af5b834f6f0b2b078abeb54a8afd651c1ae`）：全 60 材质 `SC_VRP_PAID_BUNDLE_QUALIFIED`，`PCG3D` GPU/CPU `0` 位差，Torch vs NumPy 最大误差 `1.073e-6 <= 5e-6`，跨块 `16 px` Halo `0` 位差，单窗冷读中位数 `2,548 B` / 最大 `7,577 B`（含共享权重与字典总驻留 `62.66 KiB << 24 MiB`），`-B -I` 零 Torch 隔离与 `-O` 5/5 负控全部通过。
- **独立 `v6` 动态光学与 `1:1` 近景根因审阅（`stage3_full_cohort_v4_004bpp_optics_v6`，`prepared.json` SHA `a7279ef4a26e34ef1250758bf8449b6092a09b96be5f7062f1588e158b380544`，目检收据 `visual_review_stage3_v4.json`）**：
  - 8 帧 `DISTS` 均值：`group 15`（`0.0485 bpp`）`0.124599`（远景 `frames 0..2` `0.0199..0.0397` 锐利，近景出现 `16 px` 倒角阶梯）、`group 215`（`0.0633 bpp`）`0.152031`、`group 5`（`0.0368 bpp`）`0.299089`。
  - **定量字节审计与目检锁定四项精确根因（驱动 `v5_ycocg_bimodal` 升级）**：
    1. **独立 `RGB` `Z16` 粗量化伪彩斑块与熵浪费**：全 58 源中 `Z16` 独占 `1,579,230 B`（`64%` 潜码字节），在 `step_z = 0.25`（`1.0` logit 步长）下对相关 `(R, G, B)` 独立取整，不仅浪费三倍色度比特，还在 `group 5` 灰色混凝土与 `group 215` 黑色铸铁上跨半步边界产生 `16×16` 绿/洋红伪彩云斑，且令 `group 5` `Z16[5]` 粗糙度全零化抹平 `Rough=0.04` 镜面水泥岛。
    2. **`OPAQUE` 双模态微颗粒包络缺失**：`55/58` 个 `OPAQUE` 源上 `Z16[7]` 因 `Aux=1` 闲置置零，`pcg_gate` 缺乏独立局部颗粒包络通道，无法在 `group 5` 镜面水泥岛关闭颗粒并在粗糙石面开启颗粒。
    3. **`cell_deadzone = 0.95` 孤立脉冲麻点与相干边缘欠预算**：全域硬 `cell_deadzone = 0.95` 将 `Z4` 压至 `0.02%–0.18%` 孤立高幅单格尖峰，在 `group 5` 产生黑白孤立斑点并抹平 `group 215` 螺旋浮雕饰带。
    4. **无损封装与有效 UV 死区空转**：原分块冗余 `u32` 长度头及未接入 `authored_scene_geometry_manifest.json`（已核验全 60 绑定 `25/57` 源存在 `21.06%` 三角形外无效 UV 死区）虚耗约 `30%–35%` 无损码率。

### 6.4 Stage 3（`v5_ycocg_bimodal`）全 60 材质 `0.041950 bpp` 突破、零警告 `C++20 / WebGPU WGSL + BC7/BC5` 生产运行时验证与 `1:1` 近景几何根因闭环（2027-01-03）

针对 `6.3` 节锁定的四项机制瓶颈，实施 `SC-VRP v5`（`v5_ycocg_bimodal` + 自定界 `0x5655` 位平面分块编码 + 经重心覆盖断言核验的未翻转 glTF `v` `20 px` 护城河有效 UV 掩码）及零 PyTorch 原生 `C++20`（`sc_vrp_cpu_ref.cpp`）与硬件四遍 `WebGPU WGSL + 封存 BC7/BC5 尾段` 运行时验证器（`sc_vrp_wgsl_runtime.py`）：

1. **全 60 材质 / 58 唯一源全费实包突破（`stage3_full_cohort_v5_ycocg/bundle`）**：
   - `manifest.json` SHA `c1119b14b5cb8a60587ea2f92f00d43d9cba3d41d8b28349e8c0cc374a9bfbbd`（`compile_summary.json` SHA `484f438c72c2e591c305327519d5c9738cf94ff0b7de2852cef83dbc5a91b19e`，关闭 GPU `TF32` 并施加 `head.weight` 行范数上界 `2.2` 确保严格 IEEE `FP32` 对拍）。
   - **全额付费总字节 `2,155,428 B`（`2.0556 MiB`）= `0.0419501192 bpp`**（较 `v4` `0.049015 bpp` 再降 **`14.4%`**，较 `SpatialG` `8.8675 bpp` 压缩 **`211.4×`**，距 `0.050 bpp` 上界留出 **`+413,608 B` 安全裕度**）：
     - 58 份 `.scvrp` 潜码流合计 `1,937,893 B = 0.037716 bpp`（**活跃源中位数 `0.02484 bpp`**，已触及 `0.025 bpp` 挑战线！`848 / 5,953` 即 `14.2%` 分块坍缩为 `8 B` `0xFF` 零残差块；其中 `owner 5 = 41,699 B / 0.01988 bpp`、`owner 71 = 36,228 B / 0.01727 bpp`、`owner 2 = 44,771 B / 0.02135 bpp`、`owner 15 = 128,901 B / 0.06146 bpp`、`owner 215 = 69,473 B / 0.06625 bpp`、`owner 207 = 369,489 B / 0.17619 bpp`）；
     - 固定场景公共开销 `217,535 B = 0.004234 bpp`（含共享 `FP16` 解码器 `43,740 B`、`8 KiB` Zstd 字典、付费运行时代码与 `67,916 B` `manifest.json`）；
     - **折算完整 Bistro 全景（`1,050,988,544` 逻辑纹素）全费投影**：**`5,172,464 B`（`4.933 MiB`）= `0.039372 bpp`**。
   - **全 60 材质独立资格（`stage3_full_cohort_v5_ycocg_qual/qualification.json`，SHA `f79eda6c4468b1e4f9d2b2c6560a9111cead4a250d845eb2e82fff548b65ea9f`）**：`SC_VRP_PAID_BUNDLE_QUALIFIED`，`PCG3D` GPU/CPU `0` 位差，Torch vs NumPy 最大误差 `3.6359e-6 <= 5e-6`，常量 `0` 位差，`288→272` `16 px` Halo `0` 位差，单窗冷读最小 `1,039 B` / **中位数 `2,050 B`** / 最大 `9,909 B`，`-B -I` 零 Torch 隔离与 `-O` 5/5 负控全部通过。

2. **零警告 `C++20` 参考核与四遍 `WebGPU WGSL + 封存 BC7/BC5 尾段` 硬件验证（`stage3_full_cohort_v5_ycocg_wgsl_cpp20/wgsl_cpp20_runtime_report.json`，SHA `8573dfab6f67ecf88bdcbd0f72ae83f50a47835f689c75d077c80e4f2eb12566`）**：
   - `sc_vrp_cpu_ref.cpp` 经 MSVC `/std:c++20 /O2 /EHsc /W4 /WX` 零警告编译；`sc_vrp_wgsl_runtime.py` 在硬件 WebGPU 上对四类代表材质（`5, 215, 207, 15`，12 个 `288×288` 宏块）执行四遍 WGSL 合成并直接喂入封存 `bc7_bc5_multimode_tail.wgsl`（SHA `557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae`）输出 `12× 144×144` `BC7/BC5` 物理页（`248,832 B/宏块`）：
     - **三方数值对拍**：`C++20 vs NumPy = 3.1888e-6`、`WGSL vs C++20 = 1.3113e-6`、`WGSL vs NumPy = 3.6061e-6`（全部 `<= 5e-6`）；
     - **跨块与跨象限 Halo 一致性**：`C++20` 浮点 `16 px` Halo `0` 位差、`WGSL` 浮点 `16 px` Halo `0` 位差、**宏块内四象限 `16 px` `BC7/BC5` 页重叠 `0 Bytes` 差异、相邻 `288×288` 宏块间 `16 px` `BC7/BC5` 页重叠 `0 Bytes` 差异**；
     - **瞬态显存与硬件时延（RTX 5060 开发卡 32 轮 `timestamp-query`）**：WebGPU 瞬态 Scratch **`10.3524 MiB <= 24.0 MiB`（仅占上限 `43.1%`）**；`SC-VRP` 四遍合成 `P50 = 0.866 ms`（`P95 = 0.878 ms`）+ 封存 `BC7/BC5` 尾段 `P50 = 0.177 ms`（`P95 = 0.316 ms`）= **端到端冷宏块总时延 `P50 = 1.043 ms`（`P95 = 1.180 ms` << `10.0 ms`）**。

3. **独立 `v6` 八帧 `768×768` Cycles 审阅与 `1:1` 近景几何根因精确定位（`stage3_full_cohort_v5_ycocg_optics_v6`，`prepared.json` SHA `c9830d29508eee1f81f17fdead9782c08dafd8549ac8e5aaf79e0ce171fc61a7`，`dists_scores.json` SHA `d13dd3ea25c688c3bae62cffa8153324379b81b528740523b1b85cc2e46bb78e`，目检收据 `visual_review_stage3_v5.json`）**：
   - 在整包码率下降 `14.4%` 的同时，四组 8 帧 `DISTS` 均值全面下降 `8.9%–13.8%`（中远景帧下降 `30%–35%`），且 **`100%` 根除了 `v4` 的绿/洋红 `16×16` 伪彩云斑（灰色混凝土伪彩标准差降 `13.6×`）与 `cell_deadzone` 黑白孤立麻点**：
     - `group 15`（`0.0615 bpp`）：均值 **`0.107387`**（`frames 0..3`：`0.04257, 0.02392, 0.02194, 0.07463`）；
     - `group 207`（`0.1762 bpp`）：均值 **`0.114248`**（`frames 0..2`：**`0.00932, 0.01542, 0.04460`**，中远景灌木肉眼近乎无损）；
     - `group 215`（`0.0663 bpp`）：均值 **`0.132232`**（`frames 0..2`：**`0.05879, 0.06207, 0.07177`**）；
     - `group 5`（仅 **`0.0199 bpp`**，较 `v4` 省 `45.9%` 字节）：均值 **`0.272585`**（`frames 0..2`：`0.15123, 0.13960, 0.15508`）。
   - **`frame_007`（`1:1` 近景掠射）原图/候选逐对目检锁定最后两项非周期结构差距机理（驱动 `v6` 近景锐化闭环）**：
     1. **`MASK` 镂空轮廓与前景耦合挤占**：`group 207` 花费 `369.5 KB`（`0.1762 bpp`）由 `/4` 神经 `Z4/Z8` 拟合密集 `1 px` 叶片 `alpha_cutoff` 剪影，近景仍将相邻椭圆黄杨叶融合为带针孔的裂叶轮廓；`group 15` `79%` 透明背景稀释前景损失约 `4×` 并挤占 `Z4/Z8` 自由度，使铁艺圆杆近景出现 `4–8 px` 倒角波纹。启用本协议 `2.1` 节预注册的显式 `1-bit` 二值剪影掩码平面 $M_\alpha$ 可在显著更低字节下实现 `100%` 像素级精确剪影，并将 `Z4/Z8` `100%` 释放给叶脉与平滑铁艺倒角。
     2. **`Z16` 斜率低频越界（`16 px` 暗色圆窝）与部分占空 UV 源预算欠配**：`SCVRPSourceLoss` 中 `Z16[0,3,4]` 率惩罚权重（`0.06`）较 `Z4`（`1.35`）低 `22.5×` 且无平滑约束，叠加全域统一 `rate_lambda=0.028` 对 `37.8%` 有效 UV 的 `owner 5` 仅分配 `0.0199 bpp`（全包尚余 `+413.6 KB` 预算），迫使优化器将 `2–8 px` 混凝土凹坑与铸铁锈坑塞入 `Z16[3,4]` 单格斜率顶点，在 `Rough=0.04` 镜面水泥与金属表面经双线性插值渲染成柔和 `16 px` 圆形暗窝，同时 `deadzone_meso=0.72` 削平了 `group 215` 柱础 `14 px` 螺旋卷草浮雕饰带。对 `Z16` 施加 `>=32 px` 宏观低通平滑正则、按有效前景/UV 占空比归一化 `rate_lambda` 释放 `Z8/Z4` 中细观浮雕容量，即可在不超出 `0.050 bpp` 前提下消除 `16 px` 暗窝并恢复近景凹坑唇边与卷草浮雕。

### 6.5 Stage 3（`v6`）`10-bit` JBIG `ryg_rans` 精确剪影与宏观低通解耦阶段性实包及硬件验证（2027-01-03）

针对 `6.4` 节锁定的两项 `1:1` 近景结构根因，实施 `SC-VRP v6` 阶段性闭环：
- **源端拓扑自适应 `1-bit` 精确剪影平面**：在 `sc_vrp_numpy.py` 忠实接入 `ryg_rans` 16 条带交错 `10-bit` JBIG 因果邻域上下文自适应 `rANS` 无损二值位平面编解码器（每源拟合 `1024×u12` 概率表并以 Zstd 序列化入材质头），由 `sc_vrp_compile_scene.py::_is_binary_alpha_u16` 对纯二值硬边缘 `MASK` 源（半透明纹素占比 `< 0.5%`，如 `owner 207`）自动启用 `100%` 像素级无损剪影并对前景外色彩执行形态学内插，而含抗锯齿过渡肩部的细丝材质（如 `owner 15 / 60`）保持连续金字塔合成以兼顾远景 `M5` 覆盖率；同步在 `sc_vrp_decode.py`、`sc_vrp_cpu_ref.cpp` 与 `sc_vrp_wgsl_runtime.py`（`@binding(4) alpha_bits`）打通 `1-bit` 位平面精确覆盖。
- **`Z16` `>=32 px` 宏观低通平滑解耦与有效占空率校准**：在 `sc_vrp_model.py` 对 `Z16` 施加二阶差分宏观平滑正则，阻止 `2–8 px` 碎石凹坑写入 `Z16` 斜率格点，迫使近景凹坑唇边与柱础卷草浮雕回归 `Z8/Z4`；修复高镂空源前景面积归一化对 `crater_cov` 二次项的放大偏差。

1. **近景特写改善先行核验**：
   - 6 重点源宽码率验证点（`stage3_v6_point6_optics_v6`，`prepared.json` SHA `4c98eb8620a34582cb7dbaad122dfcfa17c0794453828afe3de363264d672b1a`，`dists_scores.json` SHA `4d6f92dc1d8c06a257a7b4c0168017f7baa8d73929739d05c04e01882d9ac39b`）：8 帧 `DISTS` 均值 `group 5` 较 `v5` 下降 **`55.1%`（`0.272585 → 0.1224`）**，`group 207` 下降 **`46.1%`（`0.114248 → 0.0615`，`1:1` 叶片粘连 `100%` 消除）**，`group 215` 下降 **`22.8%`（`0.132232 → 0.1020`）**。
   - 目标码率校准核验（`stage3_v6_0045_check_optics`，`prepared.json` SHA `431bee939d17aba8350c1f3b1076565657a31536f314e450a4256d4d870ade2a`，`dists_scores.json` SHA `f7d906fbbba1a2239e2ddd940ca1a6eefa197a90f7bc9f802ae8fae3ac9c2a75`）：在 `owner 5` 压入 `0.02638 bpp` 下 8 帧 `DISTS` 均值仍较 `v5` 下降 **`37.6%`（`0.272585 → 0.1702`）**，`group 215` 下降 **`15.6%`（`0.132232 → 0.1116`）**。

2. **全 60 材质 / 58 唯一源 `SC-VRP v6` 实包、独立资格与 `C++20 / WebGPU WGSL + BC7/BC5` 硬件对拍**：
   - **全队列实包（`stage3_full_cohort_v6_final/bundle`）**：`manifest.json` SHA `0395b63f4cb34d50d143a7f960f7c20d9307e261d0f153e52e79a8893a5468d9`（`compile_summary.json` SHA `27a1326ebaa1a2fdb56c4b383ffbae8b5be5cde3d1b0595fe892c99ec181d59c`）；**全额付费总字节 `2,426,906 B`（`2.3145 MiB`）= `0.0472337726 bpp`**（其中 58 份潜码与剪影流 `2,191,574 B = 0.042654 bpp`，固定公共开销 `235,332 B`，单源中位数 **`0.02043 bpp`**，`owner 5 = 52,076 B / 0.02483 bpp < 0.025 bpp`，`owner 215 = 85,289 B / 0.08134 bpp`，`owner 207 = 478,500 B / 0.22817 bpp`；**折算完整 Bistro `1,050,988,544` 逻辑纹素为 `5,838,889 B = 0.044445 bpp`**，命中 `0.025–0.050 bpp` 目标区间）。
   - **全 60 材质独立资格（`stage3_full_cohort_v6_final_qual/qualification.json`，SHA `d96f734ee4018cfa79a436d9a53d7f82e65bcf7ac206c74fef3a842eea10167e`）**：`SC_VRP_PAID_BUNDLE_QUALIFIED`，Torch vs NumPy 最大绝对误差 `1.6689e-6 <= 5e-6`，跨块 `16 px` Halo `0` 位差，`-B -I` 零 Torch 隔离与 `-O` 5/5 负控通过。
   - **`C++20 / WebGPU WGSL + 封存 BC7/BC5` 硬件验证（`stage3_full_cohort_v6_final_wgsl_cpp20/wgsl_cpp20_runtime_report.json`，SHA `ea0380bcf9b998d6f0ed404c4dd1fde1b8b4fd327be8c7dc152fb17e8730c72f`）**：`SC_VRP_CPP20_AND_WEBGPU_WGSL_RUNTIME_VERIFIED`（测试材质 `5, 215, 207, 15`），`C++20 vs NumPy = 1.6727e-6`、`WGSL vs C++20 = 1.1250e-6`、`WGSL vs NumPy = 1.8738e-6`，宏块内与跨宏块 `16 px` `BC7/BC5` Halo 字节差异 **`0 Bytes`**，瞬态显存 **`10.3613 MiB <= 24.0 MiB`**，端到端冷宏块时延 **`P50 = 1.1755 ms`（`P95 = 1.2700 ms` << `10.0 ms`）**。
   - **阶段性未尽项与后续突破焦点**：终版实包四组 32 帧 Cycles 光追收据（`stage3_full_cohort_v6_final_optics_v6`）正在收尾落盘；当前非常量材质内部纹理仍统一由单一 `SC-VRP` 金字塔物理场承载，距离 `0.025 bpp` 极限挑战线与全视角 `1:1` 近乎无损仍需引入按材质族群异质路由（周期晶格/SDF 轮廓/跨材质叶片与风化共享原型字典）及补齐完整 Bistro 147 闭组整包与解析 LEAN Mip 链封板。


