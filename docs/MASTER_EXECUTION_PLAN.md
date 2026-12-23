# OEG-PROC v4 单盘全内聚工程架构、AI Agent 文档治理与五维工业级测试执行总案

**文档定位**：面向 `oegproc` 下一代 3D/PBR 生成式物理场压缩与 WebGPU 虚拟纹理实时页合成 SDK 的唯一权威总控蓝图（Master Runbook）

**版本与基准日期**：`v4.0.0`（`2026-12-23` 全单盘统合定稿版：工程全内聚于 **`E:\oegproc_v4`**，零跨盘软链、零双虚拟环境拼凑、内嵌四层 AI Agent 宪章与五维测试门禁）

**协作推进纪律**：严格遵照仓内已落地的 `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md` 按 `Step 2.5` 至 `Step 8` 串行闯关——每一关必须通过专属五维工程测试套件、在 `E:\oegproc_v4\artifacts\gate_reports\` 签发机器可核验的阶段门禁证书（`stepN_certificate.json`）并打上 Git 标签，经人工确认后方可解锁下一步。

## 一、 当前工程统合完成快照（`fbc6524` / `tag: v4.0-single-root-workspace`）

针对此前“代码、双虚拟环境、五类数据集与历史备份跨 `D:`/`E:` 七处散落飞舞”的结构性隐患，已完成**单盘单目录 100% 物理收拢与历史冷归档**：

| 维度 | 统合前乱象 | 统合后实测状态（当前已就绪） |
| :--- | :--- | :--- |
| **唯一工作区根目录** | `D:\code` 并存 6 个 `oegproc*` 目录，`E:` 盘并存 `v22_backup` 与 `v4_artifacts` | **全工程唯一根目录 `E:\oegproc_v4`**（`D:\code` 下 `oegproc*` 目录数清零为 **`0`**；`E:` 盘顶层仅剩 `oegproc_v4` 与冷归档 `oegproc_legacy_archive`） |
| **唯一自包含虚拟环境** | `D:` 盘 CPU `.venv` 与 `E:` 盘残缺 CUDA `venv` 靠 `.pth` 跨盘互相寄生 | **`E:\oegproc_v4\.venv`** 单一完整环境（`Python 3.12.14` + `PyTorch 2.14.1+cu126` + `cv2 / scipy / pygltflib / DracoPy / meshoptimizer / pytest`），清空 `PYTHONPATH` 异地裸跑 `100%` 自包含 |
| **五类只读锁定数据集** | 分散在旧仓 `build/`、`E:\oegproc_v22_backup` 与 `D:\models` 两块盘五处目录 | **全部内聚于 `E:\oegproc_v4\datasets\`**（`matsynth_train` `3.53 GiB`、`matsynth_test` `415.7 MiB`、`v4_fixtures` `242.2 MiB`、`khronos5` 5 套 `.glb` 团聚 `75.61 MiB`、`bistro` `2.27 GiB`），全量 `IsReadOnly = True` 锁死且 `16/16` SHA-256 校验通过 |
| **路径零盘符硬编码** | `paths.py` 硬编码 7 条 `D:\`、`E:\` 跨代绝对路径 | `src/oegproc/paths.py` **零盘符硬编码**，100% 基于 `REPO_ROOT` 相对派生（`datasets/` 与 `artifacts/`） |
| **双盘可用空间水位** | `D:` 盘仅剩 `18.62 GiB` 濒临告急 | **`D:` 盘回血至 `20.53 GiB` 可用**；**`E:` 盘（同块 Phison NVMe SSD）统合全部环境与数据后仍余 `43.01 GiB` 可用** |
| **仓内 AI Agent 权威文档** | 尚未入仓 | 已正式写入 `AGENTS.md`、`docs/MASTER_EXECUTION_PLAN.md`、`docs/ARCHITECTURE_AND_ABI_CONTRACT.md`、`docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`、`README.md` 与 `pyproject.toml`（全量 `0 BOM / 0 CRLF`） |

## 二、 单目录全内聚拓扑（`E:\oegproc_v4` 白名单全貌）

```text
E:\oegproc_v4\                                      # 【唯一自包含总根：代码 + 环境 + 数据 + 产物】
├── .venv\                                          # [Git 忽略] 唯一完整 Python 3.12 + CUDA 12.6 + 几何/图像/测试环境
├── datasets\                                       # [Git 忽略, IsReadOnly=True] 五大只读标准数据集
│   ├── matsynth_train\                             # 4 个真实 SVBRDF 训练 .tar (800 材质 / 4,000 切片)
│   ├── matsynth_test\                              # 1 个独立留出验证 .tar (445 切片)
│   ├── v4_fixtures\                                # v4/ 与 r0/ 全部 16 个冻结 512x512 .npz 考题与源网格
│   ├── khronos5\                                   # DamagedHelmet / Lantern / ToyCar / AntiqueCamera / ABeautifulGame_source.glb
│   └── bistro\                                     # Zeux Bistro 145 材质全场景 (bistro.gltf + 纹理几何资产)
├── artifacts\                                      # [Git 忽略] 唯一可写运行与评测输出区
│   ├── gate_reports\                               # Step 1~8 机器签发 JSON 门禁证书 (stepN_certificate.json)
│   ├── prior_checkpoints\                          # Gate 1 先验训练检查点
│   ├── static_bundles\                             # <= 4.00 MiB 静态引擎共享先验二进制包
│   ├── scene_paks\                                 # Khronos 5 & Bistro 编译产出的双账本 .oprc.pak
│   └── tmp_probes\                                 # 一次性 GPU/Fuzz 临时探针（跑完即清）
├── .editorconfig & .gitattributes & .gitignore     # 强制 UTF-8 无 BOM + LF 原始字节锁定
├── pyproject.toml & CMakeLists.txt                 # 统一版本 4.0.0 与纯净 ANSI C99 编译定义
├── AGENTS.md                                       # [L0 最高宪章] 核心物理等价目标、8 条工程死线、10 条 Agent 禁令
├── README.md                                       # [L3 极简入口] 目录导览与单环境测试命令
├── docs\
│   ├── MASTER_EXECUTION_PLAN.md                    # [总控蓝图] 单盘全内聚工程架构、AI Agent 治理与五维测试执行总案
│   ├── ARCHITECTURE_AND_ABI_CONTRACT.md            # [L1 技术契约] 1.1 双账本容器 + 1.2 WebGPU 288->12x144 BC 页与裁判规格
│   ├── STAGE_EXECUTION_AND_TEST_RUNBOOK.md         # [L2 执行手册] Step 1~8 逐关操作步骤、白名单与五维测试通关表
│   └── GATE0_OPERATOR_AND_RATE_CONTRACT.md         # [L3 算法槽位] 进入 Step 6 (Gate 0) 时提交的算子与码率数学契约
├── csrc\
│   ├── oegproc_kernel.h                            # 提纯加固后 C99 头文件
│   └── oegproc_kernel.c                            # 提纯加固后零历史纹理死代码、边界内存安全的 C99 内核
├── runtime_wgsl\
│   └── bc7_bc5_multimode_tail.wgsl                 # 独立 14,620 字符多模式 BC7(4/5/6+LSQ)+BC5 硬件尾段着色器
├── probes\
│   ├── bc_roundtrip_harness.js                     # WebGPU BC7/BC5 硬件编解码与硬件纹理采样回读内核
│   └── run_webgpu_bc_probe.mjs                     # 零依赖 Node + Chrome/Edge 真卡测速与数值校验运行器
├── benchmarks\
│   ├── v4_sources.json                             # 冻结测试源清单与原始哈希
│   ├── v4_inputs.json                              # 16 个 512x512 跨族真实窗口拓扑统计与 fixture_sha256 封条
│   └── bc_tail_hardware_baseline.json              # GTX 1650 Ti 真卡 BC7/BC5 尾段 timestamp-query 基准
├── src\oegproc\
│   ├── __init__.py & paths.py & bitstream.py & c_backend.py & oegproc_kernel.dll & gltf_io.py
│   ├── geometry\                                   # compiler.py, decoder.py (GEOM554 无损拓扑/量化编解码)
│   ├── uv\                                         # partition.py, seam_surface.py (单 UV 分区与 O(2) 镜像跨缝切线变换)
│   ├── data\                                       # blacklist.py, matsynth_loader.py, v4_fixtures.py
│   ├── bc_tail\                                    # webgpu_bc.py (内置 gpu-lock.json 互斥锁)
│   ├── judge\                                      # judge_v3.py (56,861 B 硬封条) + diagnostics.py (三项盲区补充审计)
│   ├── prior\                                      # [Gate 1 插槽] <= 4.00 MiB 跨材质真实共享先验
│   └── codec\                                      # [Gate 2~4 插槽] 闭环编码器、零 PyTorch 独立解包器与双账本容器
├── scripts\
│   ├── verify_guardrails.py                        # 封条哈希、白名单目录树、文档一致性与 AST 反作弊静态防火墙
│   └── run_stage_gates.py                          # 分阶段门禁总控运行器（执行累计套件并签发 JSON 门禁证书）
└── tests\
    ├── test_step1_workspace_and_fixtures.py        # Step 1 五维单测：16 夹具张量/无 NaN/哈希、只读锁触发、LF/BOM
    ├── test_step2_c99_safety_and_fuzz.py           # Step 2A 五维单测：C99 全算子对拍 + 500 轮恶意截断/翻转子进程 Fuzzing
    ├── test_step2_geometry_and_uv_physics.py       # Step 2B 五维单测：Khronos 复杂场景三维几何误差 + O(2) 3D 向量场跨缝传输定理
    ├── test_step3_judge_and_diagnostics.py         # Step 3 五维单测：Judge V3 P0/P1 & N1..N6 校准 + diagnostics 三颗毒丸校准
    ├── test_step4_webgpu_bc_and_data.py            # Step 4 五维单测：真卡 BC7/BC5 全模式 0-ULP 对齐、Halo 零差值、半球法线散度与 4445 切片实扫
    └── test_step5_abi_and_env_isolation.py         # Step 5 五维单测：异地无 PYTHONPATH 裸跑、AST 作弊毒丸自测、容器 ABI 头部校验
```

## 三、 AI Agent 四层文档治理与十大行为铁律（已固化于 `E:\oegproc_v4\AGENTS.md`）

1. **唯一权威文档体系**：`AGENTS.md`（L0 最高宪章） -> `docs/MASTER_EXECUTION_PLAN.md`（全局重构与治理总案） -> `docs/ARCHITECTURE_AND_ABI_CONTRACT.md`（L1 技术与二进制 ABI 规格） -> `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`（L2 工程内嵌分步与测试通关手册） -> `README.md` + `docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md`（L3 入口与算法会审槽位）。严禁在仓内制造额外临时总结或野脚本，由 `verify_guardrails.py` 白名单扫描刚性拦截。
2. **十大 Agent 硬约束**：① 全仓白名单零野文件（临时探针仅限 `artifacts/tmp_probes/` 且用完即删）；② 无前序 JSON 门禁证书严禁跨步抢跑；③ 严禁调宽容差或 `skip/xfail` 降级测试；④ 算法评测强制编解码双进程裸字节隔离与乱序宏块逐字节恒等；⑤ 零资产名 `if-else` 特判、全套考题共用唯一冻结先验与超参；⑥ `Gate 1` 先验必须在 `matsynth_test` 消融击败高斯替换基线；⑦ 强制走 `matsynth_loader` 执行 DirectX `G = 255 - G` 法线翻转与 `is_blacklisted()` 拦截；⑧ C99 修改必过零警告编译与 500 轮子进程崩溃隔离 Fuzzing；⑨ 每次提交同步勾选 `STAGE_EXECUTION_AND_TEST_RUNBOOK.md` 账本；⑩ `Gate 2` 任一试金石窗口未过立即硬止损停机。

## 四、 十大工程与算法暗坑硬性兜底清单

1. **单目录自包含解耦**：`.venv`、`datasets/`、`artifacts/` 全部收拢于 `E:\oegproc_v4`，与 `D:\code\EEngine - 副本` 及 `E:\oegproc_legacy_archive` 保持 `100%` 物理隔离。
2. **`MatSynth` DirectX 法线左右手翻转**：`matsynth_loader.py` 唯一入口强制 `G_gl = 255 - G_dx`，用解析凸半球 3D 光照与切线散度符号单测锁死。
3. **碎 UV 岛外部空白区（Inactive Gutter）跨块渗色**：统一提供基于 `uv_active` 的 Voronoi / EDT 边界安全外推（覆盖 `>= 16 px` Halo），防 `4×4` BC 块渗黑或伪金属泄漏。
4. **弱金属连续氧化过渡 vs 纯电介质死区零泄漏**：`Gate 0` 显式设计带死区精确锁零（`0.000`）与连续渐变表达的金属度机制，兼顾 `G3 dielectric_metal_leak_p99 <= 0.005` 与 `G1 Boundary IoU >= 0.880`。
5. **封存 `Judge V3` 整数舍入盲区与 $O(2)$ 镜像接缝**：`judge_v3.py`（`56,861 B`）一字不改，`diagnostics.py` 同步审计异纹素去重 `G5` 跳变与 $\det = -1$ 镜像接缝手性连续性。
6. **`288×288` 随机访问确定性与 `16 px` Halo 零跳变**：禁整图 FFT 与跨块顺序状态；相邻宏块独立解码后共享 `16 px` 物理页边带必须 `0 Bytes` 差异。
7. **单卡 `GTX 1650 Ti` 互斥锁与 `< 10 ms` 实时预算**：统一 `~/.eengine/gpu-lock.json` 进程锁；BC 尾段 `~0.602 ms`，总冷合成中位数 `<= 10.0 ms`，瞬态显存 `<= 24.0 MiB`。
8. **`1.1 <-> 1.2` 二进制 ABI 定死**：静态先验包 `<= 4.00 MiB`；`.oprc.pak` 双独立账本支持单宏块 `O(1)` 文件偏移读取；直出 `12× 144×144` BC 页（`248,832 B`），`.vtcache` 命中 `0.00 ms`。
9. **首代硬码率预算锚点（`0.08 ~ 0.25 bpp`）**：从求解器首行代码起把 `len(packet_bytes)*8/(H*W)` 纳入硬预算，保留向 `0.025 ~ 0.050 bpp`（Khronos 5 `1.50 ~ 1.80 MiB`、Bistro `<= 7.00 MiB`）演进的清晰通路。
10. **C99 内存安全防崩兜底**：所有 C99 解码入口必须校核输入缓冲区边界与输出容量，500 轮截断/翻转恶意流 Fuzzing 必须 `0` 段错误干净报错。

## 五、 后续按仓内手册逐步执行工序（从 `Step 2.5` 开始逐关推进）

1. **`Step 2.5`**：落地 `scripts/run_stage_gates.py` 与 `test_step1_workspace_and_fixtures.py`、`test_step2_c99_safety_and_fuzz.py`（全算子对拍 + 500 轮 C99 崩溃隔离 Fuzzing + RSS 泄漏检测）、`test_step2_geometry_and_uv_physics.py`（`DamagedHelmet / ToyCar / AntiqueCamera` 多层级三维几何真值误差 + 解析与工业网格 $O(2)$ 3D 切向量场跨缝传输定理），移除旧冒烟单测，签发 `artifacts/gate_reports/step2_certificate.json`（标签 `v4.0-step2.5-hardened`）。
2. **`Step 3`**：原字节迁入封存 `judge_v3.py`（`56,861 B`）与 `diagnostics.py`，跑通 `P0/P1 + N1..N6` 盲测校准及三颗反向毒丸单测 `test_step3_judge_and_diagnostics.py`，签发 `step3_certificate.json`（标签 `v4.0-step3-judge-calibrated`）。
3. **`Step 4`**：固化独立 `runtime_wgsl/bc7_bc5_multimode_tail.wgsl`，在 `GTX 1650 Ti` 真卡跑通 BC7 Mode 4/5/6 全旋转与 BC5 `0 ULP` 硬件采样对齐、Halo 零差值、`gpu_lock` 并发压测，以及 `matsynth_loader` 半球法线散度与 `4,445` 切片黑名单穷举实扫 `test_step4_webgpu_bc_and_data.py`，签发 `step4_certificate.json`（标签 `v4.0-step4-webgpu-and-data`）。
4. **`Step 5`**：落地 `scripts/verify_guardrails.py`（含白名单目录树、文档一致性与 AST 作弊毒丸自测）及 `test_step5_abi_and_env_isolation.py`，一键全跑 `Step 1 ~ Step 5` 签发基建总封板证书 `step5_certificate.json`（金标 **`v4.0-clean-foundation`**）。
5. **`Step 6 ~ Step 8`（`Gate 0 -> Gate 4`）**：在纯血 `E:\oegproc_v4` 启动全新 Codex 会话，严格按仓内 `AGENTS.md` 与 `STAGE_EXECUTION_AND_TEST_RUNBOOK.md` 依次通关 `Gate 0` 数学契约会审、`Gate 1` 先验消融门禁、`Gate 2` 4 窗口双进程黑盒硬止损、`Gate 3` 16 窗口真卡 `<= 10.0 ms` 同构合成、以及 `Gate 4` Khronos 5 / Bistro 145 随机宏块流送封板。
