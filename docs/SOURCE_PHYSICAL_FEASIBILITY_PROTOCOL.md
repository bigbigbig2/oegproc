# Source Physical Feasibility v1 — 预注册方案（2026-12-25）

起点：`research/adaptive-shared-primitives-v1` `ae4af41`。新分支 `research/source-physical-feasibility-v1`。继续用户批准的调整步骤：先求 A 物理可达性，再决定多模式表示；不复跑 LN-R1、Image-GS、A+ 全场标量优化，不放宽 Judge、2048B、8px、静态包、全局码率目标，不删除困难窗口，不推远端。任何可变码率逃生策略需要另行工程合同决策，本轮不实现。

## F0：来源核查和因果诊断（先执行）

1. 原 A0–A3 + A+ ledger SHA 核验，四窗冻结输入、封存 BC/Judge、原 DLL SHA 和护栏通过。精确更正前报告表述：old_drill 原 A0/A2 因金属泄漏失败，A1/A3 通过；不是四项都通过。
2. 从 `benchmarks/v4_sources.json` 已锁定 manifest 取 WetFloorSign_01 官方 CC0 源文件，下载至独立 artifacts（不得覆盖 datasets），验证所有原文件 size/MD5/SHA256。官方 [Poly Haven asset](https://polyhaven.com/a/WetFloorSign_01) 标注塑料标牌，[CC0 license](https://polyhaven.com/en/license)，核查原 glTF PBR 材质、ARM JPEG 色彩通道/色度采样与材质元数据，比较源纹理与冻结裁片。若官方 API 同资产同分辨率提供 lossless ARM，只做独立来源诊断、核对元数据/替代档 SHA 及原图配准；禁止用 alternate texture 参与编码、评价参考或更换冻结数据。无法保证版本/对齐时明确限制。
3. 统计全部四窗源 raw、UV 有效区低金属（0<m≤5/255，沿用项目既有物理预处理常量）、原始 F0、漫反射能量在强制 m=0 时的解析差异。不以 Judge 派生掩码做分析输入。标准 metallic-roughness 具有 Cdiff=C_linear(1-m)、F0=0.04(1-m)+C_linear*m；对严格介电 m=0，F0 固定0.04，不可能同时逐点保留一般非0弱金属原始 F0 和漫反射参数。是模型参数的等价限制，不是 Judge 数学不可达证明。参考 [Khronos glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) 原始规范。
4. 对四窗全部执行真实 raw/prepared BC 原 A2/A3 重放，核对历史映射与载荷哈希。各窗口的 prepared 后 BC 场，对三物理组（RGB+Aux、normal XY、AO/rough/metal）所有 2^3 个源组替换组合，另将 rough/metal 单项恢复为 prepared 来源，进行独立 Judge/物理指标因果对照，原 raw/prepared 基线保留。所有组合全局定义，非真实独立可解码方案，不把源像素插入硬件输出作为产品候选、不用任何替换结果选编码。把组替换作为归因而非编解码效果，roughness 影响 BC5 normal 选择是实际交叉耦合。完整保留全部结果。

## F1：两条独立的可证伪新假设（不根据 F0 Judge 反馈调参）

H1（源物理最小干预投影）：既有 A1/P1 将 ≤5/255 metallic 置零但保留原 base color，改变原漫反射能量；在相同低金属区域，P2 将 m 置零并通过标准 sRGB ↔ linear 转换令 C_linear' = C_linear*(1-m)，保持原 Cdiff 精确，固定其余8场（RGB为同一组）。不保留非零泄漏，不以 Judge 目标修改颜色。如果源 m=0 则颜色严格原样；若 m>5/255 亦保持所有场。P2 不是重绘原材质或声称可保留 F0：记录原法线/rough/AO/aux 严格相等、m=0、解析 Cdiff 误差、不可保留的 F0 差、真实 BC 前后完整独立评价。仅复用既有标准颜色转换或 IEC sRGB 变换；没有训练、额外字典或改参考。

H2（约束式物理矩闭环，不复跑 A+）：上轮 A+ 用全9通道标量代理目标使 mud 的 LEAN 由原控制通过变为失败；本轮只优化 normal XY / 可选 roughness，并且严格固定 base color、AO、metal、Aux。P1/P2 两个冻结输入上做同一个独立的 normal-only（N）和 normal+roughness（NR）对照，共四窗×(两个输入×两个物理变量组)；对照原 P1/P2 无闭环，共6候选/窗。源唯一监督为 raw normal/roughness、原始 UV 有效区和原项目 `_PhysicalSvbrdfLoss._lean_moments`（复用现有原始矩算子）、原 `ExactSealedBc7Bc5Surrogate`，保持其原 BC5/BC7 计算；优化只使用已存在 Adam / BC STE，固定80步、tail_lr及梯度裁剪沿用原 CFG，无 warmup 全通道配准，也不读 Judge mask、3D seam、门限、评分。仅优化独立源域全512场，边界使用全局相同延拓。

- 硬 trust region：每个全局对齐4×4块，输入法线/roughness 在源 U8 值附近，最多 max(1 U8 code, 源块的实际通道 span/7)；来源为 BC 常见8级端点间隔和原像素量化，不据评价资产调节。它是保守名义扰动界，并非真正 BC7 mode palette 承诺。正常输入按 [0,1] / XY合法单位盘 / roughness≥.03 投影，若原源自身不满足约束则记录精确差异，绝不默默改其它通道。N 严格冻结 roughness，NR 只允许该 trust region 内的 roughness。非优化通道严格位相同；输出可能因 BC7 plane2 耦合而有误差，分项记录，不能称为硬冻结输出。
- 独立 source moment 目标：使用现有 _lean_moments 得到 bx/by 与二阶原始矩；4、8、16、128 尺度、70%有效覆盖沿用已有 loss 中的尺度/覆盖约定。原始矩分量 pooled 到有效区，计算均值斜率和协方差 Frobenius 误差（分母源物理幅度+既有 .020）；显式独立逐像素斜率、roughness误差与源结构梯度作为非劣保护。使用全窗8项（四尺度 mean/cov）的均值作为矩目标，在 trust region 中由固定原 Adam STE 优化。非目标通道严禁自由调参。独立源保护只用原始源数据和实际 BC 后重建，不用 Judge。
- 固定真实 BC 候选检查点 0/20/40/60/80，保留入参/BC 输出 hash 及各源分项。每方法只用实际 BC 数据作 Pareto 选择：相较该 P 的原始真实 BC，源逐像素斜率 MSE、roughness MSE、source normal/roughness 原始一阶梯度 MAE、RGB/AO/Metal/Aux 对该投影源的 MSE 均不得增加（浮点容差1e-8），且矩目标严格更低时选矩目标最低候选；若无则保持step0，报告保护约束挡住更新的事实。每种方法均固定，检查点选择绝不用 Judge；全部四窗所有 P/N/NR 候选冻结后才调用独立 Judge/补充指标。原始固定 A 组与源物理保护均保留。本机制和先前无约束 A+ 的区别是分通道硬冻结、局部邻域输入边界、明确矩可达性与保护量，不是更换聚合权重继续扫。
- 严格执行源、代码及真实 BC 校验；真实 payload 与 H/W–S/W max diff、规范 Halo 必须验证。Causal hybrid 或 dense 诊断都不是真实 OEG 码流。没有产品 C++/WGSL 实现；所有大结果写 artifacts。

## F2：门禁和后续

若至少一种固定方法（P1、P2、P1+N、P1+NR、P2+N、P2+NR）在四窗全部完整独立质量门限满足，可先用该单一机制固定（按预列顺序第一种，不按单窗 Judge择优）扩展到16窗 A 可达性复核、再独立设计有根据的多模式稀疏表示假设。不得将 A 诊断当 B 通过。若没有一个方法可固定全四窗，停止该物理投影/矩修正路线，报告数据/损失/BC/约束的独立证据；不执行下一轮稀疏表示、DiffVG/PPTBF、码率/QAT/真实码流/WGSL 或整景产品验收，不继续盲目扫描。不得通过更改参考、降低 Judge 或挑选专门资产解决矛盾。

硬结构多属性拓扑的新假设和可变码率逃生路径，仅在上述证据及用户明确合同决策基础上讨论或再预注册执行。
