# OEG-PROC

OEG-PROC 研究面向 WebGPU 实时流送的场景材质信息压缩：在支持复杂已有 glTF/GLB 与九通道 PBR、以实际光照及视角下肉眼近乎无损的有损材质表示为品质目标，同时保持必要作者信息和物理响应、原生分辨率及独立有界随机访问，最小化全场景真实材质字节。现有几何编译、物理参考、独立品质评估和标准 BC7/BC5 输出是兼容底座，不等于完成超低码率材质系统。

**2026-12-25/27 战略治理、K0/K1、SG-V1、NREF-1、K2-A、K2-B→K2-B2/K1-SG/K3-GP、台阶1（K2-B3+K1-SG2）及阶段2A（K2-S2A）已完成：** 采用目标驱动、证据先行；L0–L3等均为候选、PH1–PH3证据保持、PH4未开。K0四新两旧实际源确认标签/法线方向矛盾；K1六景实包和真实面积复核、12×8全9交叉0/96、固定donor e8 0/12，e0全付比同P1精确AMF约3.085倍成本，停止当前机制。详见 [K0/K1唯一研究记录](docs/research/20261225-k0-k1-source-information-capacity.md)。SG-V1独立审计889资产、4,445裁片，完成R0/A/P/C/J五层候选版本设计与校验（[冻结协议](docs/research/20261225-source-governance-trusted-reference-design.md)、[实际报告](artifacts/gate_reports/source_governance_20261225/final_report.md)）。NREF-1构建8种可信方向原生1024²研究材质/32窗并完成1280次官方FLIP校准（[实际报告](artifacts/gate_reports/native_reference_20261226/final_report.md)）。K2-A完成JPEG XL/OpenJPEG/RTXNTC/工业BC共96实包、1920 FLIP（[实际证据](artifacts/gate_reports/k2_perceptual_20261226/final_report.md)）。在并行完成 **`K2-B → K2-B2`**（[研究记录](docs/research/20261226-k2b-author-structure-conditioned-microtexture.md)）、**`K1-SG`**（[研究记录](docs/research/20261226-k1-bistro-source-slot-online-sg2mr.md)，`Bistro`唯一活源槽无损省`1.628×`、BC显存省`1.828×`、`JXL d=1` `1.440 bpp`）、**`K3-GP`**（[研究记录](docs/research/20261226-k3-geom554-uv-gutter-padding.md)，`GTX 1650 Ti`尾段`P50=0.600–0.612 ms`/宏块）及 **台阶 1（`K2-B3 + K1-SG2`）**（[研究记录](docs/research/20261227-k2b3-purified-multimodal-bistro-whole-scene-rd.md)，`NREF-1` `8/8`同字节`rSWD`只赢不输、`Bistro`压至`0.426/0.280 bpp`）后，最新获令执行的 **阶段 2A（`K2-S2A`）**（[研究记录](docs/research/20261227-k2s2a-uv-mask-and-slope-covariance-bistro.md)、[实际报告](artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/final_report.md)）已结案：在`Bistro`全`329`唯一SVBRDF源槽落盘`1,645`份`.oegbs2a`实包（全`5`组多模态槽`2,820/2,820` Halo `0.0`差），对`mode=4` `2×2`子纹素斜率协方差结构法线降采样执行严格预注册止损——在`Mip 0`因`mat 202`鹅卵石`82°`掠射`Grazing82 FLIP` `0.2194 → 0.3670`（`+0.1476 > +0.015`）诚实证伪并关闭`Mip 0`结构法线降采样（拒绝冒领`0.1794 bpp`），而在`Mip 1..3`经`Mapsynth` `trace_mips.wgsl`证实`tr(ΔΣ)`折算粗糙度稳定优于普通`1/2`法线降采样（`Mip 3`粗糙度偏差缩减`10.6×`、`Grazing82 FLIP`降`21.1%`）；同时在`100%`保留结构法线`1:1`原生分辨率的严格止损配置下，单靠`bistro.gltf`/`GEOM554`精确半平面裁剪网格有效UV占空掩码`M_uv`岛内净化、`6 px`护城河外死区平滑与`1/16`占空方差包络（**`S2A_UV_Only`**，多模态覆盖由`43`翻倍至`95`槽）即在`15+3`审计窗零掠射/零沟槽退化且`18/18`窗`metal_leak_p99 = 0.0`下再省 **`4.134 MB`**，将整座`Bistro`实打实压入 **`Tier-Target 0.2482 bpp`（`32,601,747 B = 32.602 MB <= 32.843 MB / 0.2500 bpp`，全显示`0.2464 bpp`，较`K1-SG JXL d=1.0`压缩`5.80×`）** 与 **`Tier-HQ 0.3740 bpp`（`49.134 MB`）**。执行纪律见 [R/V/D/P 感知研究协议](docs/RESEARCH_PROTOCOL.md)，原产品A=12/16、B关闭及全部封印不变。

| 已有实证（限定原样本、口径与路径） | 尚未解决 |
|---|---|
| 几何/UV、独立 Judge、真实 WebGPU BC 与回读；GTX1650Ti 历史尾段实测；成熟标准 BC H/H3 15/16、H4 13/16 | 原产品A=12/16、B关闭；新材质生产包、完整独立生产解码和目标卡整链未认证；历史Step1–5证书STALE |
| H5六景精确共享基础净省6.99%（含作者Mip5.60%）；AMF-D固定12开发窗12/12适用Pre、最佳16.95733 bpp；原作者MaterialX图正控3,882 B / 0.118469 bpp | 未证明任意baked材质的生成式逆向、高品质整景0.25 bpp或长期0.025–0.050 bpp；所有失败和未测项原样保留 |

阶段0.25 bpp（256²平均约2,048 B）及长期0.025–0.050 bpp为全九通道实际场景平均研究目标，非逐块硬限或已兑现承诺。困难块可真实付费；现有品质、原生尺寸、静态包、禁止项、随机访问、Halo、ABI、BC及目标硬件合同不变，所有私有/共享/索引/例外/Mip与对齐完整分账。

优先回答严格品质下作者特定信息能被替代多少、不同源信息条件下的实际场景覆盖率以及强成熟参考能否给出数量级可行性信号。复杂算法必须优先成熟开源复用或忠实移植。由证据选择技术及未来架构，而不是为了实施架构安排实验。

## 阅读入口

| 资料 | 用途 |
|---|---|
| [开发约束](AGENTS.md) | 单 master 工作流、算法复用与反作弊规范 |
| [主路线图](docs/MASTER_EXECUTION_PLAN.md) | 科学问题、证据门、优先级、授权及停止条件 |
| [架构与 ABI](docs/ARCHITECTURE_AND_ABI_CONTRACT.md) | 现行合同、冻结物理页、计量边界与未定候选接口 |
| [研究与验证](docs/RESEARCH_PROTOCOL.md) | 来源、预注册、独立对照、证伪与停机 |
| [执行与测试手册](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md) | 命令、环境、测试、证据与未测范围 |
| [研究历史](docs/RESEARCH_HISTORY.md) | 历史时点、失败边界及证据；原 [PH1](docs/research/20261225-phase1-physical-rate-baselines.md)、[PH2](docs/research/20261225-phase2-scene-shared-physical-fields.md)、[PH3](docs/research/20261225-phase3-structured-conditional-material-fields.md) |
| [v4 历史归档](docs/archive/v4-20261225/README.md) | 原研究报告、协议及旧核心合同的精确字节 |
| [旧 v4 Gate 0](docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md) | 历史实现参考，非下一代强制字节分区 |

## 现有模块（v4 兼容基线）

| 模块 | 入口 |
|---|---|
| 资产中间表示、显式材质绑定 | `src/oegproc/asset.py`、`src/oegproc/gltf_io.py` |
| 几何编解码 | `src/oegproc/geometry/`、`csrc/oegproc_kernel.h` |
| UV 分区及 O(2) 跨缝 | `src/oegproc/uv/partition.py`、`src/oegproc/uv/seam_surface.py` |
| 数据与评测 | `src/oegproc/data/`、`src/oegproc/judge/` |
| 旧算子、共享先验、Gate 2 对照 | `csrc/material_*.cpp`、`src/oegproc/prior/`、`src/oegproc/codec/gate2_ab_fitter.py` |
| 现行 GPU 物理页、回读 | `runtime_wgsl/bc7_bc5_multimode_tail.wgsl`、`src/oegproc/bc_tail/webgpu_bc.py`、`probes/` |

旧实现和试验入口保留为真实数值及质量对照，并非新架构、默认后续步骤或产品资格。独立失败的 LN-R1 学习码流代码由历史标签保存，不进入主线。

## 本地工作方式

唯一活跃开发分支为 `master`；历史研究用标签和档案定位，不为每个实验建立分支。产品发布与质量资格由证据和里程碑标签决定，不由分支名决定。

仓根相对路径用于 Windows x64、Python 3.12、仓内 `.venv`、CMake 与原生 DLL；硬件验证需 Node、WebGPU 浏览器及指定 GPU。`datasets/` 只读，`artifacts/` 保存本机输出和冻结证据，不随 Git 克隆分发。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
```

来源严格审查使用 `--strict`，当前已有 11 项待人工复核，不能冒充通过。构建与授权测试须按执行手册进行。
