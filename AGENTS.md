# AGENTS.md — OEG-PROC v4 AI Agent 最高工程宪章

所有接入本仓库（`E:\oegproc_v4`）的 AI Agent（包括架构审计 Agent 与 Codex 研发会话）在执行任何读写、测试或代码生成前，必须首先完整阅读并无条件遵守本宪章，随后查阅 `docs/MASTER_EXECUTION_PLAN.md`、`docs/ARCHITECTURE_AND_ABI_CONTRACT.md` 与 `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`。

## 一、 单一自包含工作区拓扑（All-in-One Single Root）

本工程采用**单盘单目录 100% 物理内聚架构**，所有代码、唯一虚拟环境、只读数据集与训练评测产物全部收拢于 `E:\oegproc_v4` 根目录下，彻底杜绝跨盘软链与散落路径：

* **唯一 Python 解释器**：`E:\oegproc_v4\.venv\Scripts\python.exe`（Python 3.12.14 + PyTorch 2.14.1+cu126 + 全套 C99/几何/图像/测试扩展；运行时零 PyTorch 隔离测试统一在子进程中设置 `sys.modules["torch"] = None` 强制封锁）。
* **唯一只读数据集根**：`E:\oegproc_v4\datasets\{matsynth_train, matsynth_test, v4_fixtures, khronos5, bistro}`（全部启用操作系统级 `IsReadOnly = True` 写保护锁，Git 忽略）。
* **唯一可写产物根**：`E:\oegproc_v4\artifacts\{gate_reports, prior_checkpoints, static_bundles, scene_paks, tmp_probes}`（所有门禁证书、训练权重、静态先验包、场景成品包与临时探针必须且只能写入此处，Git 忽略）。
* **零盘符硬编码原则**：Python 业务与测试代码必须统一通过 `oegproc.paths`（基于 `REPO_ROOT` 相对派生）访问文件，严禁硬编码任何绝对盘符路径。

## 二、 核心产品目标：肉眼几乎无损的视觉与物理等价

1. **双区物理表征**：在硬语义锁相区 `M_lock`（文字贴花、刻度、锐利机械槽线，通常占面积 `0.25% ~ 5%`）精确保持边缘与梯度相位；在随机微结构区（磨损、锈斑、裂纹、织物纤维、毛孔）无需锁定 `(u, v)` 像素坐标，而必须严格满足**多尺度感知分布守恒（`G2`）**、**微表面法线/粗糙度二阶协方差守恒（`LEAN G3`）**以及**含镜像反射 $O(2)$ 的三维跨缝连续性（`G5`）**。
2. **首代真实序列化码率硬预算锚点**：离线闭环求解器从第一行代码起必须以真实落盘字节数 `len(packet_bytes) * 8.0 / (H * W)` 为硬约束，首代原型锁死在 **`0.08 ~ 0.25 bpp`**（`512×512` 窗口约 `2.6 ~ 8.2 KiB`），并保留通过跨材质图实例化与熵模型向终极 **`0.025 ~ 0.050 bpp`**（Khronos 5 整包 `1.50 ~ 1.80 MiB`、Zeux Bistro 整包 `<= 7.00 MiB`）演进的清晰通路。

## 三、 八条不可逾越的物理与工程死线

1. **跨项目绝对物理隔离**：在 `oegproc_v4` 完成全部 `Step 1 ~ Step 8` 封板前，严禁对下游引擎目录 `D:\code\EEngine - 副本` 执行任何读取或修改（`0 Bytes` 触碰），亦严禁触碰历史冷归档 `E:\oegproc_legacy_archive`。
2. **封存裁判字节级神圣不可侵犯**：`src/oegproc/judge/judge_v3.py` 必须严格保持 **`56,861 Bytes`**，SHA-256 恒为 **`2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3`**，严禁修改半个字节，严禁在编码器或训练损失中直接 import 调用裁判函数偷分。
3. **原生 `1:1` 分辨率单一模式**：全局 `max_tex_res = 0`，严禁降采样贴图分辨率或设置多档妥协画质开关。
4. **零逐材质神经权重 & 零像素域分块余弦残差**：单材质数据包内神经网络权重必须 `== 0 B`，像素域分块余弦变换（历史作废残差流）必须 `== 0 B`，严禁逐纹素码本索引平面（`> 1 bpp` 查表）。
5. **双独立账本核算**：三维网格几何账本（`GEOM554` 字节数）与材质贴图净码率（`net texture bytes / bpp`）必须严格分开计量汇报，严禁混算掩盖贴图体积。
6. **客户端通用 WebGPU 实时硬预算**：随机访问单个 `288×288`（`256² + 16 px` Halo）宏块直出 `12× 144×144 BC7/BC5` 物理页（`248,832 B`），在 `GTX 1650 Ti (4 GB)` 真卡上 `timestamp-query` 冷合成中位数 **`<= 10.0 ms`**（其中 `bc7_bc5_multimode_tail.wgsl` 占 `~0.602 ms`，上游合成预算 `<= 9.4 ms`），瞬态工作显存 **`<= 24.0 MiB`**，`.vtcache` 命中时帧内计算 **`0.00 ms`**。
7. **单卡 GPU 进程互斥**：一切 CUDA 求解/训练与 WebGPU 浏览器真卡探针必须通过 `C:\Users\ooco\.eengine\gpu-lock.json` 文件锁严格串行，严禁无锁并发争抢显卡。
8. **字节编码纯洁性**：全仓源码、配置与文档强制 `UTF-8 without BOM` + `LF`（`\n`）换行，严禁混入任何 `CRLF` 或 UTF-8 BOM。

## 四、 AI Agent 十大行为禁令（Anti-Demo & Anti-Entropy Protocol）

1. **严禁制造野文件**：严格实行白名单目录树管理（见 `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`）。严禁在仓内遗留未登记的 `tmp_*.py`、`debug_*.py`、`probe_v*.py`、`SUMMARY.md` 或 `.pt/.bin` 权重；一次性探测脚本只准放入 `artifacts/tmp_probes/` 且用完即删。
2. **严禁跨步抢跑**：必须按 `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md` 顺序逐关推进。前序阶段未在 `artifacts/gate_reports/` 生成绿灯 JSON 门禁证书并获确认前，严禁编写下一阶段代码。
3. **严禁弱化测试标准**：严禁通过放宽误差容差、删除极端边界用例、打 `@pytest.mark.skip / xfail` 来掩盖缺陷。测试不过只能修复实现或原地停机上报根因。
4. **严禁同进程内存偷传评测**：算法阶段（`Gate 2 ~ Gate 4`）编码与解码必须通过磁盘裸字节文件 + 独立无真值（No-GT）解码子进程物理隔离，且必须通过 `288×288` 宏块正序/逆序/随机乱序合成逐字节恒等测试。
5. **严禁样本特判与超参过拟合**：全仓 AST 严禁任何按资产名、窗口名或材质名的 `if-else` 分支；全部 `16` 窗口、`Khronos 5` 与 `Bistro 145` 必须共用同一份 SHA-256 锁定的静态先验包（`<= 4.00 MiB`）与同一组冻结超参。
6. **严禁假先验退化**：`Gate 1` 共享先验必须在未见过的 `datasets/matsynth_test`（`445` 切片）上通过同码率高斯替换消融对照测试，证明学到真实高阶非高斯材质结构与 9 通道物理耦合。
7. **严禁绕过 `MatSynth` 法线翻转与黑名单防火墙**：训练数据必须唯一经由 `oegproc.data.matsynth_loader` 加载（内置 DirectX `normal_dx` `G = 255 - G` 翻转对齐 OpenGL `+Ny` 及 `is_blacklisted()` 全考题阻断）。
8. **严禁 C99 裸指针未校验崩溃**：对 `csrc/oegproc_kernel.c` 的任何修改必须保证 `-Wall -Wextra -Werror=implicit-function-declaration` 零警告编译，并通过 500 轮截断/篡改字节流独立子进程 Fuzzing（零段错误崩溃、零内存泄漏）。
9. **严禁文档与代码失步**：每完成一关必须同步更新 `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md` 状态账本与证书记录，全仓只保留规定的四层权威文档。
10. **硬止损停机纪律**：`Gate 2` 四张正交试金石窗口只要有任意 `1` 张未过 post-BC `Judge V3` 或超出 `0.08 ~ 0.25 bpp`，必须立即停机定位根因，严禁带病盲跑 16 窗口或大场景。
