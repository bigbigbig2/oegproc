# OEG-PROC v4 (`v4.0.0`)

面向通用三维资产与实时渲染管线的 **3D/PBR 生成式物理场压缩与 WebGPU 虚拟纹理实时页合成 SDK**。

## 一、 工程单目录全内聚结构（`E:\oegproc_v4`）

本工程所有源码、Python/CUDA 虚拟环境、只读评估/训练数据集及运行产物 `100%` 收拢于单一自包含根目录 `E:\oegproc_v4` 下，无任何跨盘散落依赖：

```text
E:\oegproc_v4\
├── .venv\                      # 唯一自包含环境 (Python 3.12.14 + PyTorch 2.14.1+cu126 + C99/几何/图像/测试库)
├── datasets\                   # 本地只读锁定数据集 (IsReadOnly=True, Git 忽略)
│   ├── matsynth_train\         # 4 个真实 SVBRDF 训练分片 .tar (800 材质 / 4,000 切片)
│   ├── matsynth_test\          # 1 个独立留出验证分片 .tar (445 切片)
│   ├── v4_fixtures\            # 16 个冻结 512x512 跨族考题 (.npz) 与 v4/r0 源网格
│   ├── khronos5\               # 5 个 Khronos 官方 2K 评估场景 (.glb)
│   └── bistro\                 # Zeux Bistro 145 材质全场景
├── artifacts\                  # 唯一可写产出区 (gate_reports / prior_checkpoints / static_bundles / scene_paks / tmp_probes)
├── AGENTS.md                   # [必读 L0 宪章] 核心目标、8 条工程死线与 AI Agent 十大行为禁令
├── docs\
│   ├── MASTER_EXECUTION_PLAN.md              # [总控蓝图] 单盘全内聚工程架构、AI Agent 治理与五维测试执行总案
│   ├── ARCHITECTURE_AND_ABI_CONTRACT.md      # [L1 技术契约] 双账本容器、WebGPU 288->12x144 BC 页合成与裁判规格
│   └── STAGE_EXECUTION_AND_TEST_RUNBOOK.md   # [L2 执行手册] Step 1~8 闯关步骤、白名单与五维测试验收矩阵
├── csrc\                       # 纯净零依赖 ANSI C99 高性能几何/熵编解码内核
├── runtime_wgsl\ & probes\     # 独立 WebGPU 多模式 BC7/BC5 硬件尾段着色器与真卡测速运行器
├── benchmarks\                 # 冻结评估窗口拓扑清单与 SHA-256 封条
├── src\oegproc\                # 核心 Python 包 (geometry / uv / data / bc_tail / judge / prior / codec)
└── scripts\ & tests\           # 静态防作弊审计、阶段门禁总控与 Step 1~8 五维工程测试套件
```

## 二、 快速启动与测试校验

所有命令统一使用仓内唯一虚拟环境 `.venv\Scripts\python.exe` 执行（无需设置任何 `PYTHONPATH`）：

```powershell
cd E:\oegproc_v4

# 运行全量已落地单元测试
.\.venv\Scripts\python.exe -m pytest -v
```

## 三、 权威文档阅读顺序

1. **`AGENTS.md`**：开发红线与 AI Agent 自治行为准则；
2. **`docs/ARCHITECTURE_AND_ABI_CONTRACT.md`**：`1.1` 双账本 `.oprc.pak` 容器与 `1.2` WebGPU `248,832 B` 物理页合成 ABI 契约；
3. **`docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`**：当前所处阶段、五维测试要求与下一步准入标准。
