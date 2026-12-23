# OEG-PROC v4 分步执行与五维工业级测试通关手册（Stage Runbook）

**文档等级**：`L2` 工程内嵌执行说明书——所有人类开发者与 AI Agent 必须严格按本手册阶段顺序推进，每过一关必须跑通对应五维单测套件并在 `artifacts/gate_reports/` 签发 JSON 门禁证书。

## 一、 全阶段进度总账本（实时同步）

* `[x]` **Step 1**：单盘全内聚工作区 `E:\oegproc_v4`、唯一自包含 `.venv`、5 类只读锁定数据集 `datasets/` 与输出仓 `artifacts/` 统合落成（证书：`artifacts/gate_reports/step1_certificate.json`）
* `[x]` **Step 2（核心代码）**：提纯重编零警告 C99 `oegproc_kernel.dll`、`GEOM554` 三维几何编解码、`gltf_io` 与 $O(2)$ 跨缝拓扑层迁入
* `[x]` **Step 2.5（五维测试加固与排雷闭环）**：回炉补齐 `Step 1 ~ Step 2` 五维工业级测试套件（修复 6 处 C99 边界/Python 回退与折叠镜像接缝隐患，通过 550+ 轮 C99 崩溃隔离 Fuzzing、5 场景三维几何真值计量与 $O(2)$ 3D 向量场跨缝传输定理，签发 `artifacts/gate_reports/step2_certificate.json`）
* `[x]` **Step 3**：原字节迁入封存 `judge_v3.py`（`56,861 B` + OS 只读锁）、补充盲区诊断器 `diagnostics.py`（异纹素去重 `G5`、Di Zenzo 单位迹多通道 + OpenGL MikkTSpace $O(2)$ 镜像手性传输、`288×288 -> 12× 144×144` `16 px` Halo 零差值审计）及 `P0..P2 / N1..N7` + 三颗反向毒丸校准套件，签发 `artifacts/gate_reports/step3_certificate.json`
* `[x]` **Step 4**：固化独立 WebGPU `bc7_bc5_multimode_tail.wgsl`（`14,620` 字符 + OS 只读锁）真卡 `GTX 1650 Ti` 硅片全模式 `0 ULP` 采样对齐、`16 px` Halo `0 Bytes` 乱序恒等、`gpu-lock.json` 多进程互斥与死进程自动回收压测，以及零泄漏 `MatSynth` 数据层（解析凸半球法线散度 `div_GL = +0.02082` 与 `4,445` 切片黑名单实扫），签发 `artifacts/gate_reports/step4_certificate.json`
* `[ ]` **Step 5（当前待执行）**：全量静态防作弊门禁 `verify_guardrails.py`、异地无 `PYTHONPATH` 裸跑隔离验收与 `v4.0-clean-foundation` 基建总封板，签发 `step5_certificate.json`
* `[ ]` **Step 6（`Gate 0`）**：全新 Codex 会话提交 `docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md` 算子、真实共享先验与 `0.08 ~ 0.25 bpp` 自由度预算契约源码前会审
* `[ ]` **Step 7（`Gate 1 -> Gate 2`）**：`MatSynth` 共享先验训练与高斯替换消融门禁（`Gate 1`）+ 4 张正交试金石窗口双进程黑盒与乱序宏块硬止损门禁（`Gate 2`）
* `[ ]` **Step 8（`Gate 3 -> Gate 4`）**：16 窗口冻结盲测 + `GTX 1650 Ti` WebGPU `<= 10.0 ms` 同构合成（`Gate 3`）+ Khronos 5 / Bistro 145 双账本 `.oprc.pak` 随机宏块流送封板（`Gate 4`）

## 二、 仓库文件白名单准入树（禁止任何未登记野文件入仓）

Git 追踪树仅允许以下路径（`.venv/`、`datasets/`、`artifacts/` 由 `.gitignore` 本地隔离）：

* 根配置与权威文档：`.editorconfig`, `.gitattributes`, `.gitignore`, `pyproject.toml`, `CMakeLists.txt`, `README.md`, `AGENTS.md`, `docs/MASTER_EXECUTION_PLAN.md`, `docs/ARCHITECTURE_AND_ABI_CONTRACT.md`, `docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md`（以及进入 `Step 6` 后的 `docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md`）
* C99 与着色器/探针：`csrc/oegproc_kernel.h`, `csrc/oegproc_kernel.c`, `runtime_wgsl/bc7_bc5_multimode_tail.wgsl`, `probes/bc_roundtrip_harness.js`, `probes/run_webgpu_bc_probe.mjs`
* 冻结基准清单：`benchmarks/v4_sources.json`, `benchmarks/v4_inputs.json`, `benchmarks/bc_tail_hardware_baseline.json`
* 核心 Python 包：`src/oegproc/{__init__.py, paths.py, bitstream.py, c_backend.py, oegproc_kernel.dll, gltf_io.py}`, `src/oegproc/geometry/{__init__.py, compiler.py, decoder.py}`, `src/oegproc/uv/{__init__.py, partition.py, seam_surface.py}`, `src/oegproc/data/{__init__.py, blacklist.py, matsynth_loader.py, v4_fixtures.py}`, `src/oegproc/bc_tail/{__init__.py, webgpu_bc.py}`, `src/oegproc/judge/{__init__.py, judge_v3.py, diagnostics.py}`, `src/oegproc/prior/*`, `src/oegproc/codec/*`
* 门禁与分阶段五维测试：`scripts/{verify_guardrails.py, run_stage_gates.py}`, `tests/{test_step1_workspace_and_fixtures.py, test_step2_c99_safety_and_fuzz.py, test_step2_geometry_and_uv_physics.py, test_step3_judge_and_diagnostics.py, test_step4_webgpu_bc_and_data.py, test_step5_abi_and_env_isolation.py}`（及算法期 `test_gate1_prior_ablation.py`, `test_gate2_3_blackbox_codec.py`, `test_gate4_scene_streaming.py`）

## 三、 五维工业级防 Demo 验证标准（每阶段必检）

任何阶段测试套件严禁只做 `shape / byte len` 冒烟检查，必须覆盖：
1. **物理与数学真值不变量**：3D 世界坐标包围盒相对误差、分裂法线夹角误差、连续 3D 切向量场跨旋转/镜像接缝传输残差 $\|T_{B\to A}\mathbf{v}_B - \mathbf{v}_A\|_2 < 10^{-3}$、解析半球法线散度符号、GPU 硬件采样 `0 ULP` 对齐。
2. **恶意输入与 C99 内存安全 Fuzzing**：500 轮随机截断、比特翻转、超大头部长度与零面积退化几何独立子进程模糊测试，断言 C99 `0` 段错误崩溃、`1,000` 次循环 RSS `0` 泄漏。
3. **裁判与诊断器反向投毒校准**：为每个诊断指标构造微扰作弊毒丸样本，验证“毒丸 100% 检出、干净样本 100% 放行”。
4. **跨进程黑盒与乱序随机访问确定性**：零 PyTorch 独立进程校验；算法阶段强制编码/解码双进程裸字节隔离，且正序、逆序、随机洗牌合成 `288×288` 宏块产出字节 `100%` 恒等。
5. **性能、显存水位与空间硬红线**：记录毫秒分位数、进程 RSS 与 GPU 瞬态显存峰值写入 `artifacts/gate_reports/stepN_certificate.json`。

## 四、 逐阶段执行细则与硬性过关判据

### Step 2.5：回炉加固 `Step 1 ~ Step 2` 五维测试并签发首张证书
* **必建文件**：`scripts/run_stage_gates.py`, `tests/test_step1_workspace_and_fixtures.py`, `tests/test_step2_c99_safety_and_fuzz.py`, `tests/test_step2_geometry_and_uv_physics.py`（完成后移除过渡冒烟文件 `tests/test_foundation_closure.py`）。
* **硬性验收指标**：
  1. `16/16` 冻结 `.npz` SHA-256 匹配、内部 5 张量无 `NaN/Inf`、坐标零越界、全套 `datasets/` 写操作 `100%` 触发 `PermissionError`；Git 工作区追踪体积 `< 3 MiB` 且全仓 `0 BOM / 0 CRLF`。
  2. `Strip-84`、`multipara_masked_nd`、`uv_jacobian3d`、`GEOM554 rANS`、`6-tap ARM rANS`、`BC5/BC7` 全导出符号 C99 ↔ Python 对拍一致；**500 轮截断/翻转恶意字节流独立子进程 Fuzzing `0` 次崩溃**（发现任何 C99 越界隐患必须当场修补 `csrc/oegproc_kernel.c` 并重编 DLL）；`1,000` 轮循环内存无泄漏。
  3. 在 `WetFloorSign_01`、`old_drill_press` 及 Khronos 多节点复杂场景 `DamagedHelmet.glb`、`ToyCar.glb`、`AntiqueCamera.glb` 上验证 `GEOM554` 解包三维坐标相对误差、法线角度误差、UV 误差与节点层级树完整性；在解析双展开网格与 `old_drill_press_0_reflection`、`vintage_radio_transceiver_0_reflection` 上验证 3D 切向量场跨 $O(2)$ 镜像接缝传输恒等式。
  4. 生成 `artifacts/gate_reports/step2_certificate.json` 并提交标签 `v4.0-step2.5-hardened`。

### Step 3：封存 `Judge V3` 与盲区诊断器反向投毒校准
* **必建文件**：`src/oegproc/judge/judge_v3.py`（原字节封存）、`src/oegproc/judge/diagnostics.py`、`tests/test_step3_judge_and_diagnostics.py`。
* **硬性验收指标**：
  1. `judge_v3.py` 精确 `56,861 B` 且 SHA-256 匹配；`P0/P1` 正样本全部放行，`N1..N6` 六类作弊负样本 `100%` 触发一票否决；真实 2K `.glb` 锁相区回归通过。
  2. **三颗反向毒丸 100% 捕获**：① 仅异纹素 `G5` 点对跳变毒丸；② `det = -1` 镜像边未翻转 `45°` 条纹/法线手性毒丸；③ `12× 144×144` 页 `16 px` Halo 重叠带单像素 `1 LSB` 篡改毒丸。
  3. 生成 `artifacts/gate_reports/step3_certificate.json` 并提交标签 `v4.0-step3-judge-calibrated`。

### Step 4：独立 WebGPU `bc7_bc5_multimode_tail.wgsl` 硅片级测试与 `MatSynth` 数据层
* **必建文件**：`runtime_wgsl/bc7_bc5_multimode_tail.wgsl`、`probes/{bc_roundtrip_harness.js, run_webgpu_bc_probe.mjs}`、`src/oegproc/bc_tail/webgpu_bc.py`、`src/oegproc/data/{blacklist.py, matsynth_loader.py, v4_fixtures.py}`、`tests/test_step4_webgpu_bc_and_data.py`。
* **硬性验收指标**：
  1. WGSL 独立文件（`14,620` 字符）哈希恒等；`GTX 1650 Ti` 真卡实测覆盖 BC7 Mode 4/5（全 4 种通道旋转反相关块）、Mode 6、常数退化块、文字边缘块与 BC5 全象限法线块，软件解回与 GPU 硬件采样 **`0 LSB / 0 ULP` 绝对一致**；相邻宏块 `16 px` Halo 物理块 `0 Bytes` 差异；双进程 `gpu_lock` 互斥压测零冲突；硬件 `timestamp-query` `P50 <= 0.80 ms, P95 <= 1.00 ms`。
  2. 解析凸半球高度场 DirectX 法线经 `matsynth_loader` 翻转后 3D 光照散度符号严格为正；穷举实扫本地 `4,000` 训练切片 + `445` 测试切片零考题混入，且 `is_blacklisted()` 对 `20` 项考题混淆变体名 `100%` 阻断。
  3. 生成 `artifacts/gate_reports/step4_certificate.json` 并提交标签 `v4.0-step4-webgpu-and-data`。

### Step 5：全量静态防作弊门禁与 `v4.0-clean-foundation` 基建总封板
* **必建文件**：`scripts/verify_guardrails.py`、`tests/test_step5_abi_and_env_isolation.py`。
* **硬性验收指标**：
  1. 异地 `%TEMP%` 清空 `PYTHONPATH` 裸跑 `.venv\Scripts\python.exe` 路由 `100%` 命中 `E:\oegproc_v4\src\oegproc`；喂入合成作弊 AST 毒丸片段（偷调 `judge_v3`、分块 DCT、资产名 `if-else`、`EEngine` 跨仓路径）验证 `verify_guardrails.py` `100%` 拦截；校验 `1.1/1.2` 容器二进制头部结构体。
  2. 运行 `.venv\Scripts\python.exe scripts/run_stage_gates.py --up-to step5` 一次性全绿通过 `Step 1 ~ Step 5` 所有套件，签发 `step5_certificate.json`，打上基建封板标签 **`v4.0-clean-foundation`**。

### Step 6 ~ Step 8：算法研发四阶黑盒门禁（全新 Codex 会话接棒）
* **`Step 6 (Gate 0)`**：仅输出 `docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md`，通过四项数学与预算会审后方可进入 `Step 7`。
* **`Step 7 (Gate 1 -> Gate 2)`**：
  * `Gate 1`（`tests/test_gate1_prior_ablation.py`）：导出静态先验 `<= 4.00 MiB` 并锁定 SHA-256，在 `datasets/matsynth_test` 同码率消融对照中显著击败高斯替换基线（标签 `v4.1-gate1-prior`）。
  * `Gate 2`（`tests/test_gate2_3_blackbox_codec.py --mode litmus4`）：在 `denim_fabric`、`mud_cracked_dry_03`、`WetFloorSign_01_0`、`old_drill_press_0` 四张试金石窗口执行双进程黑盒编解码 + 正/逆/乱序宏块逐字节恒等校验 + WebGPU BC 尾段 + 封存 `Judge V3` & `diagnostics.py`。必须 `4/4` 同时满足 `0.08 <= bpp <= 0.25` 且零否决通过（标签 `v4.2-gate2-litmus4`）；任一未过立即硬止损停机。
* **`Step 8 (Gate 3 -> Gate 4)`**：
  * `Gate 3`（`tests/test_gate2_3_blackbox_codec.py --mode full16_wgsl`）：零超参/零权重改动跑穿全部 `16` 张冻结窗口，并完成全管线 WGSL 真卡同构合成（`<= 10.0 ms`, `<= 24.0 MiB` 瞬态显存，标签 `v4.3-gate3-wgsl16`）。
  * `Gate 4`（`tests/test_gate4_scene_streaming.py`）：在 `datasets/khronos5` 与 `datasets/bistro` 生成双账本 `.oprc.pak`，通过不解压全图的单宏块 `O(1)` 随机文件偏移提取 -> WebGPU 合成 `248,832 B` 物理页压测及码率/渲染终审（`0.025 ~ 0.050 bpp`，`Bistro <= 7.00 MiB`，标签 `v4.4-release-ready`）。
