# OEG-PROC

OEG-PROC 研究面向 WebGPU 实时流送的场景材质信息压缩：在支持复杂已有 glTF/GLB 与九通道 PBR、以实际光照及视角下肉眼近乎无损的有损材质表示为品质目标，同时保持必要作者信息和物理响应、原生分辨率及独立有界随机访问，最小化全场景真实材质字节。现有几何编译、物理参考、独立品质评估和标准 BC7/BC5 输出是兼容底座，不等于完成超低码率材质系统。

**2026-12-25/26 战略治理、K0/K1、SG-V1、NREF-1与K2-A首轮已完成：** 采用目标驱动、证据先行；L0–L3等均为候选、PH1–PH3证据保持、PH4未开。K0四新两旧实际源确认标签/法线方向矛盾；K1六景实包和真实面积复核、12×8全9交叉0/96、固定donor e8 0/12，e0全付比同P1精确AMF约3.085倍成本，停止当前机制。详见 [K0/K1唯一研究记录](docs/research/20261225-k0-k1-source-information-capacity.md)。原产品A/B与生产门不变。SG-V1独立审计889资产、4,445裁片，累计9个对应官方源横跨三家方向/标签矛盾；5个 Khronos GLB 精确官方身份、17个声明core9候选/13源组但0个新物理参考准入。完成R0/A/P/C/J五层候选版本设计、独立登记与实际校验；未更改loader/参考/Judge/BC、未发布新参考。详见 [冻结协议](docs/research/20261225-source-governance-trusted-reference-design.md) 和 [实际报告](artifacts/gate_reports/source_governance_20261225/final_report.md)。NREF-1已实际构建8种可信方向的原生1024²研究材质/32个native512窗，源物理P与C投影分离；1280次官方FLIP控制证实U8投影普通平均0.00464、反转法线0.10356、半尺寸还原0.04628，非新硬门。新研究以一致渲染感知率失真为主、原物理Judge独立诊断；禁止将逐参数无损当目标或来源流程越做越严。详见 [NREF-1实际报告](artifacts/gate_reports/native_reference_20261226/final_report.md)。K2-A原版成熟codec已实际完成：JPEG XL/OpenJPEG/RTXNTC/工业BC共96实体包、1920真实FLIP；.25档J2K实际.1943bpp且可见细节明显损失，固定官方NTC直接.25被拒、1.258/3.908/6.797bpp普通FLIP .0605/.0441/.0365；JXL2.425bpp .0357 vs BC24.003bpp .0181；简单塑料.464bpp接近该资产工业锚，异质性明显。详见 [K2-A实际证据](artifacts/gate_reports/k2_perceptual_20261226/final_report.md)。执行纪律见 [R/V/D/P 感知研究协议](docs/RESEARCH_PROTOCOL.md)，下一轮新机制另行批准，不变更新生产参考或K3/K4门。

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

仓根相对路径用于 Windows x64、Python 3.12、仓内 `.venv`、CMake 与原生 DLL；硬件验证需 Node、WebGPU 浏览器及指定 GPU。当前工作区位于 `D:\oegproc`。`datasets/` 只读，`artifacts/` 保存本机输出和冻结证据，不随 Git 克隆分发。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
```

来源严格审查使用 `--strict`，当前已有 11 项待人工复核，不能冒充通过。构建与授权测试须按执行手册进行。
