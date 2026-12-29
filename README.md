# OEG-PROC

OEG-PROC 是面向完整真实场景的 **AI 自主分析与场景专用极限 PBR 压缩研究**。通用的是离线分析、发现、选择、编译及独立验证工作流，而不是固定的压缩器。允许依实际 glTF/GLB 场景、烘焙贴图、合法作者信息和模型几何创造不同付费表示、程序及场景共享资产；客户端无需 AI Agent，而须在既有运行约束内按需生成标准 BC 物理页。所有场景私有信息全额计费，原生作者结构、观感与必要物理响应保持不变。

**唯一研发目标：全九通道完整场景平均真实 `0.025–0.050 bpp`，最终渲染肉眼近乎无损，并满足实时随机访问。** 优先挑战 `0.025 bpp`，`0.050 bpp` 是目标区间上边界。以最终目标决定研究资源，不固定表示架构；优先高覆盖、数量级潜力和真实证据。详见[唯一研究路线图](docs/MASTER_EXECUTION_PLAN.md)。

**现行品质：肉眼近乎无损，而非逐像素/逐属性无损。** 同原生分辨率与显示尺度的真实渲染 A/B 和视觉审阅决定品质；旧 Judge/FLIP/物理数值只作诊断，不自动判定通过或失败。完整实际费率、随机访问、GPU输出及工程一致性不变。

## 目前能复核什么

| 问题 | 证据和限制 |
|---|---|
| 全场景历史基线 | [K2-S2A](docs/research/20261227-k2s2a-uv-mask-and-slope-covariance-bistro.md) 的 Bistro 基础层覆盖 254 个材质、329 个源槽，32,601,747 B / 0.248161 bpp，仍远高于唯一目标上边界；依赖整槽 JXL，完整 Mip、独立寻址及产品总率未验证。 |
| 最新场景差距与反证 | [K2 多物理候选与事件信息](docs/research/20261229-k2-multifield-proposals.md) 的非重叠候选乐观总账 21,817,784 B，仍超过 3,284,339–6,568,678 B 目标。真实4K叶形付费随机访问 34,846 B，256 页含 Halo 同重建零差；两种完整付费外观、长藤真实实包近景未达到作者视觉，不能计新整景通过。 |
| 局部超低率候选证据 | [R2-MS2](docs/research/20261228-k2-r2-ms2-ashlar-full-wgsl-mirror-and-2k-rag.md) 三个真实 4K 包合计 230,195 B、局部私有率 0.036589 bpp，另有共享先验；完整原生视觉、整景覆盖、完整费用与产品约束仍须核验。 |
| 高光和结构能否保住 | 结构法线在 Mip 0 保持原生分辨率。协方差降采样在鹅卵石掠射视图触发止损。现有有限窗口审计之外，还需独立场景和动态镜头证据。 |
| 现有运行时到哪一步 | 已有几何、UV、物理评测和标准 BC 输出基线。原 V4.1 A 12/16、B 关闭属于历史证据；现行视觉品质不由旧数值门否决。新材质码流到可采样页的目标卡完整链路待验。 |

## 按任务查阅

| 需要做什么 | 入口 |
|---|---|
| 开始工作，核对授权范围 | [开发约束](AGENTS.md) |
| 选择问题、比较主选与备选、判断何时停止 | [研究路线图](docs/MASTER_EXECUTION_PLAN.md) |
| 查三份字节账本、冷读、Halo、物理页与硬件要求 | [架构与 ABI](docs/ARCHITECTURE_AND_ABI_CONTRACT.md) |
| 设计可证伪的研究，核对算法来源和公平对照 | [研究协议](docs/RESEARCH_PROTOCOL.md)及[算法清单](third_party/algorithms.toml) |
| 复核本机状态、构建、测试 | [执行与测试手册](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md) |
| 查负结果、协议提交与本机证据缺项 | [研究历史](docs/RESEARCH_HISTORY.md)及[本机复核](docs/RESEARCH_HISTORY.md#2026-12-27-治理复核)、[v4 归档](docs/archive/v4-20261225/README.md)、[旧 Gate 0](docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md) |

## 现有模块（v4 兼容基线）

| 模块 | 入口 |
|---|---|
| 资产中间表示、显式材质绑定 | `src/oegproc/asset.py`、`src/oegproc/gltf_io.py` |
| 几何编解码 | `src/oegproc/geometry/`、`csrc/oegproc_kernel.h` |
| UV 分区及 O(2) 跨缝 | `src/oegproc/uv/partition.py`、`src/oegproc/uv/seam_surface.py` |
| 数据与评测 | `src/oegproc/data/`、`src/oegproc/judge/` |
| 旧算子、共享先验、Gate 2 对照 | `csrc/material_*.cpp`、`src/oegproc/prior/`、`src/oegproc/codec/gate2_ab_fitter.py` |
| 现行 GPU 物理页、回读 | `runtime_wgsl/bc7_bc5_multimode_tail.wgsl`、`src/oegproc/bc_tail/webgpu_bc.py`、`probes/` |

## 本地入口

在仓根 `master` 工作树使用 Windows x64、Python 3.12 与仓内 `.venv`。数据集只读，`artifacts/` 下的大体积缓存随工作区保管，关键实验源码、文字/JSON 账本与开源调研记录已随 Git 同步。换新电脑接手、重建 `.venv` 与一键克隆 `open_source_refs/` 参考仓见[跨机恢复与开源参考索引](open_source_refs/README.md)；原生 DLL 构建见[手册](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md)。

以下命令只读历史 v4 证书状态和来源登记，不代表现行视觉验收。`STALE` 表示输入指纹已变化，`pending` 表示人工审阅待完成。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
```
