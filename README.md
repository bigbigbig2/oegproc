# OEG-PROC

OEG-PROC 研究面向 WebGPU 虚拟纹理的场景级、自适应、生成式 3D/PBR 材质压缩。离线编译器将 glTF / GLB 几何与材质分账，研究分层物理材质场，分解跨材质、跨通道、跨频率的信息，区分可共享原型、确定性结构、条件微结构与付费保真补偿；客户端按缺页请求，有界地重建材质并输出硬件采样的 BC7 / BC5 物理页。

**当前状态（2026-12-25）**：原 v4 资产/几何/UV、九通道评测、封存 BC 与黄金参考基础设施保留；P0–P2、学习型单一表示、图元及物理可达性研究均已结束，未通过产品压缩门。V4.1 独立物理参考 A1 为 16/16、封存 BC 后最终 A 可达仅 12/16。阶段一独立成熟标准BC固定混合策略实测A-ready 15/16，恢复3窗，仍剩镜像缝未过；全12开发域96真RD包未达到0.25 bpp。下一代自适应码率架构尚未实现，未通过产品A/B、整景码率或性能。补充阶段一研究已完成：H3几何联合选择仍15/16，最后镜像协方差首次达标但色差/斜率仍不达标；H4两成熟WGSL固定策略均13/16、相对H回退2。两机制停止复审，原封印未变、GTX1650Ti与整链仍未验证；用户已批准解耦进入阶段二 L0 场景级共享独立研究，参见 [阶段二研究](docs/research/20261225-phase2-scene-shared-physical-fields.md)；生产Gate A/B不变。详见 [阶段一证据](docs/research/20261225-phase1-physical-rate-baselines.md)。

下一代不再强制每个宏块最多 2,048 B；阶段性目标为同品质的场景材质平均 0.25 bpp，长期研究目标 0.025–0.050 bpp，均按真实落盘字节量计。品质、原生分辨率、随机访问、Halo、目标硬件性能及冻结验证规则保持。

## 阅读入口

| 资料 | 用途 |
|---|---|
| [开发约束](AGENTS.md) | 单 master 工作流、算法复用与反作弊规范 |
| [主路线图](docs/MASTER_EXECUTION_PLAN.md) | 当前状态、阶段、进入/退出条件及尚未决定的问题 |
| [架构与 ABI](docs/ARCHITECTURE_AND_ABI_CONTRACT.md) | 已确认的自适应方向、现行冻结物理页与计量边界 |
| [研究与验证](docs/RESEARCH_PROTOCOL.md) | 来源、预注册、独立对照、证伪与停机 |
| [执行与测试手册](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md) | 命令、环境、测试、证据与未测范围 |
| [研究历史](docs/RESEARCH_HISTORY.md) | 既有失败边界、证据和禁止重复的机制 |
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

旧实现和试验入口保留为真实数值及质量对照，并非新架构实现或产品资格。独立失败的 LN-R1 学习码流代码由历史标签保存，不进入主线。

## 本地工作方式

唯一活跃开发分支为 `master`；历史研究用标签和档案定位，不为每个实验建立分支。产品发布与质量资格由证据和里程碑标签决定，不由分支名决定。

仓根相对路径用于 Windows x64、Python 3.12、仓内 `.venv`、CMake 与原生 DLL；硬件验证需 Node、WebGPU 浏览器及指定 GPU。当前工作区位于 `D:\oegproc`。`datasets/` 只读，`artifacts/` 保存本机输出和冻结证据，不随 Git 克隆分发。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
```

来源严格审查使用 `--strict`，当前已有 11 项待人工复核，不能冒充通过。构建与授权测试须按执行手册进行。
