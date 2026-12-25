# OEG-PROC

OEG-PROC 研究面向 WebGPU 虚拟纹理的场景级、自适应、生成式 3D/PBR 材质压缩。离线编译器将 glTF / GLB 几何与材质分账，研究分层物理材质场，分解跨材质、跨通道、跨频率的信息，区分可共享原型、确定性结构、条件微结构与付费保真补偿；客户端按缺页请求，有界地重建材质并输出硬件采样的 BC7 / BC5 物理页。

**当前状态（2026-12-25）**：原 v4 资产/几何/UV、九通道参考、生产BC及冻结Judge保持。阶段一成熟BC固定H/H3=15/16，H4=13/16，原产品A=12/16、B关闭。阶段二真实六景276材质/394活跃图，H5源级无损净省6.99%（含作者Mip5.60%），H6–H8仅局部同门槛收益。**阶段三核心MIR可替代性研究检查点完成，按机制证伪规则转架构复审：** 44次独立Oracle完整适用Pre Judge证明部分真实法线高频相位可替代（2/4），16个实际付费包中紧凑Normal子字段0.0428–0.0818 bpp但低码率候选0/4品质通过；全九通道实际base仍22.94–22.975 bpp、未证明同品质突破。既有最低三路径联合过门3.992 bpp，场景0.25 bpp未达。暂不继续同机制扫描或新GPU/大训练、阶段四未开启。目标GTX1650Ti完整冷合成/瞬态未认证。详见 [阶段一](docs/research/20261225-phase1-physical-rate-baselines.md)、[阶段二](docs/research/20261225-phase2-scene-shared-physical-fields.md)、[阶段三MIR证据与复审](docs/research/20261225-phase3-structured-conditional-material-fields.md)。 本轮复审批准后追加局部谱/真实作者PS与精确基线研究：WOLA+密集源保护复杂窗1/2原适用Pre通过但Normal锚点昂贵；完整作者三通道PS 50轮+局部cov 0/6过门，停止同机制。directional_0 真实无损Normal局部.10455 bpp（较旧有损小14.56倍），全九无损20.7582 bpp/Pre通过、原Post仍失门；复杂材质仍昂贵。证据已归档，下一独立机制需复审批准。

**最新独立研究 PH3-OSP：** 两个困难开发窗口十个实际包。成熟过完备方向稀疏固定配置 0/4（必付低频超0.25子预算，1.0几乎未选择方向组）；官方 OpenJPEG 在 complex_0 真实 Normal 1.134247bpp vs 同布局旧7.875092bpp，完整适用Pre同门通过、全base净省19.13%。metal仍失败，非场景/产品通过。冻结研究、实际包、负面边界与后续模式分工见[唯一阶段三研究记录](docs/research/20261225-phase3-structured-conditional-material-fields.md)。

**PH3-AMF 连续研究：** 168实际完整9通道包、129新独立Pre（168逻辑）。源逐码e4/e8仅4/12与1/12；固定物理方向/尺度差分约束D两档12/12，最佳16.95733bpp，较PH2同源无损省52.05%，但仍未达到原Level2同门联合率门，未做GPU/Mip，离场景目标远。C跨属性单驱动/E精确Metal结构真实净收益有限，停止该固定机制。见[唯一阶段三研究记录](docs/research/20261225-phase3-structured-conditional-material-fields.md)。

**PH3-SGF 作者结构研究：** 原MaterialX author图真实3,882B/0.11847bpp正控，独立区域零差，但两既有复杂材质反解无同门净收益；原者绑定6场景省16.48MB（含已有Mip .685%）；固定16²真实精确D4字典不能超过强AMF。现有数据无原图/height；两开发源Normal标签与官方GL/DX匹配提示需独立来源治理（未修改参考）。见[唯一阶段三记录](docs/research/20261225-phase3-structured-conditional-material-fields.md)。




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
