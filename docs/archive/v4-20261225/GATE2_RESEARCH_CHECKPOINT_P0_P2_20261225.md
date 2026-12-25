# Gate 2 工程研究检查点：P0 / P1 / P2（2026-12-25，本地时间）

**结论：P0 数据/环境/数值一致性整改完成，P1 与 P2 均完成真实四窗 A/B 试验，但最终 B 质量门仍为 0/4。P3 真实码流与 P4 客户端/场景验收被门禁阻断，未执行，也未签发产品证书。**

依据 docs/RESEARCH_PROTOCOL.md、docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md：实验失败不等于整个 0.25 bpp 方向已被证明不可行；不能以简化 demo、名义字节账或 Halo 一致性替代真实质量。两项独立修复假设都未使目标质量达标，因此停止盲目实验轮转，进行架构复审。

## 1. 数据与设备

- 工作目录：`D:\oegproc`。从用户提供的 `D:\oegproc_migration_pack.zip` 按项目及 `D:\Devtool` 白名单还原；原压缩包保留，迁移约 14,406 个文件、7.68 GB（解压后），21 项关键 SHA 检查通过。五套数据和旧证据恢复；16 个冻结窗口原数据未改动。
- 真实设备：NVIDIA GeForce RTX 5060 8 GiB，PyTorch 2.14.1+cu130，CUDA 13.0；原离线 C++/OpenCV DLL 及 MSVC 2022 原生资产 DLL 实际可用。此 GPU 不等同于 GTX 1650 Ti 目标，不能据此声称目标 10 ms。
- 静态先验：原 MatSynth v2 429,248 B，SHA-256 `78940c5f38b083d3dc50c145efb279d0a2b4388e7fb220a88cdf02c5ff652d7a`，没有新每材质网络权重；原 Judge 和 BC shader SHA 保持封印。
- 最终 v5 对照三组的源指纹、数据、冻结先验、solver 配置一致（仅候选开关互斥），四窗四种 A 对照产物 SHA 完全一致。对应源清单摘要 SHA-256：`173bcbff8a8d78a55494cb155977f5c97b8bf3256facabb64928cd954af4f290`。
- CTest 3/3、pytest 11/11（含原生真实 prior、四块 Halo 与真实 WebGPU BC）、guardrails 通过；算法源登记 0 errors、11 pending 仍待人审，未冒充完成来源审核。

## 2. 数值一致性修复与实证

1. S2 训练表达为线性 RGB 与 +Nxy/Nz；原组合误把线性残差当 sRGB code，并混用 S3 高度坡度符号。物理域转换修正后，原生 64 像素实测最大参考误差 8.31e-8，旧错误 code-domain 与正确值的最大差异 0.217111。
2. 原先验硬原型选择中，C++ 逐项累加与 Torch 归一化累计在 1 ULP 边界可选择不同原型。真实冻结先验独立复现 0.29052848 最大差异；v5 统一使用实际原生 CDF 与 GSM 硬阈值表，软代理仅保留梯度。
3. P1 真实 L-BFGS/BC 过程中曾出现 2.68e-6 与 3.04e-6 暗部取消误差；均保留 incomplete ledger 并停止，门限不改。v4/v5 把相同原生 S3 前向函数复用于 offline STE，完整客户端仍按 latent/seed 局部生成 prior，不接受 source 或缓存像素。
4. 原生 v3/v4：16 个冻结真实扰动参数宏块，16×288×288×9 值逐元素一致；v4/v5：4,096 个连续 latent/全局坐标抽样、9 通道原生先验输出全部一致。最终 v5 真实全流程完成，无放宽 2e-6。

## 3. 实现与顺序

- **P0**：原始 A0 自比 / A1 仅预处理 / A2 原始真实 BC / A3 预处理+真实 BC；B_open / B_postbc 使用固定全量 Adam + L-BFGS + BC STE，压力测出实际质量。
- **P1**：复用既有 MatSynth posterior encoder、已冻结 native S2 prior，在共享边角注入全局坐标微结构。现有 S3 64 B 熵预留改为 62 B latent + 2 B enable/mask，z[61:63]=0，S3 槽 320 B；无新支持半径、无跨块读取。
- **P2**：复用 OpenCV Otsu/PCA、原 320 B native 曲线拟合和真实客户端 SDF；固定物理源通道/第一主成分候选，含两种极性和原 baseline，按实际 SDF 分区解释源方差排名。该排名不是最终质量；胜选流进入完整 B 原生合成+真实 BC，禁止 Judge/评估掩码进入编码器。
- 候选开关默认均关闭、实验 CLI 互斥；实际 C 码流没有实现/验收。上述字节仅 Group B 名义记录配额，不是实际熵码率。

## 4. 完整同指纹真实四窗结果

| 模型 | B_open 前/后BC通过 | B_postBC 前/后BC通过 | 最大 C++/Torch 误差 | 实际 GPU/软件解码最大差 | Halo 审计次数 / 错误元素 | 名义最大 B |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 0/4 · 0/4 | 0/4 · 0/4 | 1.4603138e-06 | 0 | 40 / 0 | 2044 |
| P1 | 0/4 · 0/4 | 0/4 · 0/4 | 7.74860382e-07 | 0 | 40 / 0 | 2044 |
| P2 | 0/4 · 0/4 | 0/4 · 0/4 | 1.16229057e-06 | 0 | 40 / 0 | 2044 |

B_postBC 的 Judge 关键指标（HF dB 越低越好，门限 ≤2.80；锁定边界 IoU ≥0.880；LEAN 协方差相对误差 ≤0.160）：

| 窗口 | HF dB P0 / P1 / P2 | IoU P0 / P1 / P2 | LEAN P0 / P1 / P2 | veto 数 P0 / P1 / P2 |
|---|---:|---:|---:|---:|
| denim_fabric | 16.84 / 4.24 / 16.32 | 1.0000 / 1.0000 / 1.0000 | 0.0572 / 0.1615 / 0.0512 | 7 / 5 / 7 |
| mud_cracked_dry_03 | 10.53 / 0.66 / 11.68 | 0.0274 / 0.0756 / 0.0315 | 0.5519 / 1.0885 / 0.5001 | 12 / 9 / 12 |
| WetFloorSign_01_0 | 13.46 / 0.26 / 14.04 | 0.0000 / 0.0021 / 0.0000 | 3.6335 / 4.0958 / 3.9026 | 13 / 12 / 13 |
| old_drill_press_0 | 5.60 / 0.00 / 5.10 | 0.0661 / 0.0669 / 0.0466 | 0.3567 / 0.4157 / 0.3417 | 12 / 11 / 13 |

注：denim 无显著锁定结构时 IoU=1 是 Judge 无锁定区约定，不应视为几何重建能力的证明。详细 G1/G2/G3/G5、候选排序、BC payload 哈希、物理损失皆见机器账本。

### 4.1 A 对照揭示的问题

| 窗口 | A0 原始自比 | A1 仅预处理 | A2 原始真实 BC | A3 预处理+真实 BC |
|---|---:|---:|---:|---:|
| denim_fabric | 通过 | 通过 | 通过 | 通过 |
| mud_cracked_dry_03 | 通过 | 通过 | 通过 | 通过 |
| WetFloorSign_01_0 | 失败 | 失败 | 失败 | 失败 |
| old_drill_press_0 | 失败 | 通过 | 失败 | 通过 |

- WFS 原图自比已有 G3 dielectric metallic leak 0.0196 > 0.0050；仅预处理 A1 边界 IoU 0.7887 < 0.880，同时真实原始 BC A2 引入边界/LEAN 误差，A3 边界 IoU 0.7013。不能把问题全部归于 BC，也不能静默放宽/重定义 Judge。
- drill 原图自比、raw BC 存在金属泄漏；预处理后 A1/A3 通过。denim 和泥裂全部四个 A 对照通过，但 B 仍失败：这些问题与表示/求解而非输入/BC 单独有关。

### 4.2 P1 证据：共享高频机制成立，但非足够条件

分区高频梯度能量比 = 预测/原始；理想接近 1，仅辅助定位，不是 Judge PSD。

| 窗口 | 内部 P0 → P1 | 共享边 P0 → P1 | 共享角 P0 → P1 | B_postBC 物理 loss P0 → P1 |
|---|---:|---:|---:|---:|
| denim_fabric | 0.035478 → 0.019026 | 0.0012034 → 1.3533 | 7.549e-05 → 1.1187 | 20.92180 → 24.24917 |
| mud_cracked_dry_03 | 0.13872 → 0.045063 | 0.0018636 → 5.3285 | 0.0051337 → 3.9091 | 18.43286 → 24.61043 |
| WetFloorSign_01_0 | 1.2087 → 1.4638 | 0.015665 → 2.0949 | 0.032826 → 3.899 | 6.16514 → 7.02542 |
| old_drill_press_0 | 0.17955 → 0.16611 | 0.019861 → 1.3651 | 0.001142 → 1.0788 | 10.75143 → 12.08217 |

原 S3 平滑闭合确实系统性削弱边角高频。P1 在零字节重叠约束下实测显著恢复，并使多窗 HF veto 消失；然而统一固定共享 prior 会导致泥裂、WFS 过冲，不能恢复相位锁定硬结构，LEAN/方向性/颜色分布仍不稳定。现有 loss 的点对点项与随机纹理统计存在冲突的证据：P1 物理 loss 上升而 HF Judge 明显改善，内部高频仍偏弱；具体原因需进一步复审。不能直接用这一候选进入 C。

### 4.3 P2 证据：结构候选辅助排名不是 Gate 质量

| 窗口 | 各宏块原生分区解释源方差（原排名 → 新排名，仅辅助） |
|---|---|
| denim_fabric | 0.0000→0.0006；0.0000→0.0003；0.0001→0.0009；0.0000→0.0014 |
| mud_cracked_dry_03 | 0.0032→0.0113；0.0005→0.0268；0.0061→0.0099；0.0004→0.0055 |
| WetFloorSign_01_0 | 0.0010→0.1683；0.0003→0.0935；0.0000→0.3084；0.0013→0.0651 |
| old_drill_press_0 | 0.0003→0.0708；0.0002→0.4752；0.7425→0.7425；0.7924→0.8255 |

WFS 与 drill 上的若干 S0 原生候选排名虽有数量级改善，独立完整 B 却仍不通过固定硬结构指标。故不能把原生分区辅助指标或简化区域重建当最终结论。该试验否证的是当前候选选择+现有表示/求解组合足以满足门的假设，不是 2048 B 表征能力数学上限。

## 5. P3 / P4 为什么不能执行

- 2048 B 是 256² 逻辑宏块 0.25 bpp 的上限；Group B 的连续参数维度仍存在 float32，当前只有名义配额统计，没有真实量化、序列化、rANS、索引和实际数据体积。
- Gate 2 B 未通过，按门禁不得开展 C/D 真实码流/码率扫描；更不能以现有精确 Halo 和原生一致性跳到 WGSL 速度或场景压缩率。
- GTX 1650 Ti 真目标卡和场景验收只有在前序质量门打开后才有意义；RTX 5060 真实尾端结果不证明目标硬件 P50≤10ms 或 24MiB scratch。

## 6. 架构复审建议（下一轮需重新审定实验计划）

1. 将 deterministic hard geometry 在共享边/角的保持与 stochastic texture 分开；目前 Coons 共享场只能压掉块内参数，无法传递完整硬结构。保持 288×288/16px/零重叠、确定性全局坐标和固定可支持范围，审定同一 2048 B 预算内的规范共享几何记录方案；不要直接复制真值边界或用 Judge lock mask 编码。
2. 将实际训练 prior 的本地 posterior 初始化/物理通道方向性统计与相位保真目标分开；随机纹理使用成熟的方向多尺度统计损失，而硬结构必须保留相位。可评审作者维护的 Portilla–Simoncelli PyTorch 实现（https://github.com/plenoptic-org/plenoptic ，原作者 MATLAB https://github.com/LabForComputationalVision/textureSynth），尚未引入或运行。不能手写简化 demo 或根据冻结窗分数定制。
3. 对 WFS 的原始金属 floor 与 phase lock 原图目标冲突进行单独数据/物理规格复审；冻结 Judge、数据和阈值不改。若要新评估口径或数据版，应正式另立可追溯版本。
4. 重新冻结候选、参数预算、失效预期和真实四窗协议，再开始架构实验；不得把现阶段结果标成 Gate 2/3/4 通过。

## 7. 复现与证据

在 D:\oegproc 的同一 .venv、实际 v5 DLL 与本地数据：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_gate2_p0.py tests/test_gate2_ab_capacity.py
.\.venv\Scripts\python.exe -B scripts/verify_guardrails.py
.\.venv\Scripts\python.exe -B scripts/run_gate2_p0.py --with-b
.\.venv\Scripts\python.exe -B scripts/run_gate2_p0.py --with-b --shared-micro
.\.venv\Scripts\python.exe -B scripts/run_gate2_p0.py --with-b --s0-native-search
```

- P0 完整 ledger：`artifacts/gate_reports/gate2_p0_20261224T195909Z_0498ec8a.json`（SHA-256 `f2444d6ea653d6526836e1e12f016f6faa665dac0238757ac676e7aafe2ae0e4`）
- P1 完整 ledger：`artifacts/gate_reports/gate2_p1_shared_micro_20261224T193026Z_2fc1a2be.json`（SHA-256 `897009b5a0eb84d1e83f60c7fcd95c3a14957576e3593b2357892011568c4559`）
- P2 完整 ledger：`artifacts/gate_reports/gate2_p2_native_s0_20261224T194525Z_679fa508.json`（SHA-256 `d38ea10800e74b14c2dd0371cfdbe94baffc663fbdf9cc3d060e1ad0a3bfa277`）
- 汇总机器账本：`artifacts/gate_reports/gate2_p0_p1_p2_comparison_v5_20261225.json`。先前 incomplete ledgers 与原始历史 ledger 均保留，不覆盖。
- 原生 refactor 对照：`artifacts/gate_reports/gate2_native_v3_v4_baseline_parity_20261224T191058Z.json`、`artifacts/gate_reports/native_v4_v5_micro_prior_parity_20261224T192713Z.json`。
- 预诊断（非 Gate B 能力证明）：`artifacts/gate_reports/p2_native_s0_selection_diagnostic_20261224T185044Z.json`。
- 当前 v5 资产 DLL、实验源与文档保留在工作区，未提交/推送，不覆盖旧证书或训练先验；此报告在三次运行完成后新增，不在三份 ledger 的历史源指纹中。

