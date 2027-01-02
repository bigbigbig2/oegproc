# 测试、构建与验收执行手册

后续研究以 [唯一研究路线图](MASTER_EXECUTION_PLAN.md) 的实证问题、权限与决策门为准，生产仍遵守 [架构与 ABI](ARCHITECTURE_AND_ABI_CONTRACT.md)；本手册 Step 1–5 与后续 Gate 1/2 旧入口是 **现有 v4 兼容回归套件及证据**，不是新架构阶段，也不证明产品目标通过。旧详细执行口径原文保存于 [历史手册快照](archive/v4-20261225/legacy_contracts/STAGE_EXECUTION_AND_TEST_RUNBOOK.md)。

在当前仓根运行 PowerShell，使用 Windows x64、仓内 Python 3.12 `.venv` 和 `oegproc.paths` 解析路径。`--status` 首行应指向当前仓根。原开发设备 RTX 5060 8 GiB 与目标 GTX 1650 Ti 4 GB 分开报告。旧迁移环境的 FLIP 1.7 恢复过程见[历史依赖记录](../artifacts/gate_reports/workspace_consolidation_20261225/flip_dependency_restore.json)（依赖本机归档）。

先查本地证书状态。`scripts/run_stage_gates.py` 的 Step 5 输入指纹包含仓根和 `docs/` 顶层 Markdown。文档改动也可能产生 `STALE inputs`。按既有状态报告，治理检查不重签证书。历史计数及本机证据缺项见[研究历史](RESEARCH_HISTORY.md#2026-12-27-治理复核)。

## 新研究质量纪律与复核顺序

依据[研究协议](RESEARCH_PROTOCOL.md)的 R/V/D/P 分层，始终以完整场景真实 `0.025–0.050 bpp`（优先 `0.025`、上边界 `0.050`）和肉眼近乎无损为唯一目标，而非局部表格或中间费率点：真实成熟实现、完整实包及独立解码、实际费率、完整原生同尺度正常/必要挑战真实 A/B 视觉审阅、物理风险旁证、资源和工程合同。旧 Judge/V4 阈值及 Step 候选仅作历史诊断，不能否决当前视觉等效。未审阅不得自动判定；不要求原图逐像素或逐参数一致、不增设任意阈值；同重建边界/软硬件对拍等工程正确性仍严格。只有实际视觉、完整目标码率及其余现行产品合同验证后才可签发产品证书。

场景专用研究入口仍隔离于当前生产 CLI。实际执行记录应可逐项复核：合法源输入/哈希和冻结独立观测、场景级私有代码/模型/字典、各真实码流及绑定/索引/完整 Mip 成本、仅付费包的独立解码、真实物理渲染 A/B、场景净收益、读取/依赖/专用程序安全硬界和未测产品项。严格区分场景内源侧拟合与旧跨场景盲评；不可将专用权重装入免费全局包或逐材质权重，不重新运行历史 Step 当新研究验收。完整产品新接口/尾段仍需单独获批。

当前感知评估（单一 DISTS，离线且与产品 ABI 隔离）：

```powershell
# 在已有 CUDA/PyTorch .venv 中安装固定作者包；不得因此替换现有 torch
uv pip install --python .venv\Scripts\python.exe --no-deps DISTS-pytorch==0.1
.\.venv\Scripts\python.exe -B scripts/setup_dists.py
.\.venv\Scripts\python.exe -B scripts/evaluate_visual_quality.py --ref original.png --recon reconstructed.png --view "Pre-BC ordinary matched camera/light" --display-scale "1024x1024 rendered display" --out artifacts/gate_reports/visual_dists.json
```

- 输入为同相机、同照明/曝光/过滤/输出颜色空间的同尺寸 RGB 渲染图，不输入法线/粗糙度属性图或有标题的 A/B 拼图。默认 2 线程 CPU，只有用户允许、GPU 空闲时才显式 `--device cuda`，此时使用现有 `gpu_lock`。不强制使用旧 Judge 或运行全部历史诊断。
- 单幅整图最多 1,048,576 像素以约束特征工作集，超过则明确指定真实显示尺度的同尺寸图，或原生 `--tile 512`（分块面积加权 DISTS，另报逐块/最高分，仅同模式同尺度横比，不等同整图算法）。无隐式 256 缩图、无任意阈值。分辨率/工作集限制是离线工具配置，不是产品验收门。
- 实包账本可带 `--packet 路径`（可重复）和 `--logical-texels N`，附所有共享/私有/必要元数据实际文件；没有完整账本不得称场景实际 bpp。视觉观察用独立审阅 JSON 或标注未审阅。

## 基础测试

本轮场景共同容量研究入口为 scripts/research/k2_scene_capacity/，唯一协议见[容量与空间编码重审](research/20261230-k2-scene-capacity.md)。train.py qualify 做原版数值资格，smokeGPU 点测资源，train 按冻结输入/配置恢复。packet.py 生成全费M0实包，decode.py 无源且不导入PyTorch，verify_packet.py 对拍原模型及自身Halo。evaluation.py prepare/render/score 持独立私有观察，baseline.py 调原libjxl无损Modular建立同源Q16强容量对照。新增Python研究入口复用既有torch/NumPy/Zstd/DISTS/Blender/libjxl，无新增安装依赖。资格与局部M0一致性不签发品质、完整Mip/BC、C++/WGSL或目标GPU产品证书。

| 套件 | 覆盖 | 证据范围 |
|---|---|---|
| Step 1 | 仓内环境、数据只读、16 份夹具 SHA-256、源码卫生 | 4 项通过 |
| Step 2 | C99 与 Python 对拍、截断与翻转、RSS、五景几何、解析及镜像接缝、既有历史资产管线 | 当次用例数以证书为准 |
| Step 3 | Judge 哈希与校准 P0–P2、N1–N7，去重 G5、镜像手性和页边带反向校准 | 7 项通过 |
| Step 4 | WebGPU 纹理回读、物理页重叠、GPU 互斥、MatSynth 数据层 | 5 项通过，含下述负控 |
| Step 5 | 环境隔离、双原生库无 Torch 往返、容器篡改拒绝与全目录递归防作弊投毒校准 | 当次用例数以证书为准，算法来源 pending 单独列出 |

原始记录在 artifacts/gate_reports，文件名为 stepN_certificate.json、step3_judge_calibration_ledger.json、step4_webgpu_and_data_ledger.json。旧证书保留原值。HISTORICAL PASS 表示缺少新版输入指纹，不能用于当前阶段签发。MISSING 表示本机缺记录，STALE 表示指纹不符。--status 仅供查看，严格复核用 --verify-up-to。

### 旧阶段一资产管线（兼容基线）

阶段一生产入口由 tests/test_asset_pipeline.py 覆盖。它验证显式材质绑定、混合原生尺寸、MikkTSpace 逐角输出、无效作者切线修复、镜像寻址、多 primitive 来源归属、VAT1 解码和扩展贴图字节分账。该测试只提供模块证据，不单独签发阶段证书。

标准 SpecGloss 与 DDNA 以解析 4% F0 介质夹具检查颜色空间、作者因子、透明度、输出 Roughness 和 GLB 回读。DDS 独立解码参考用 DirectXTex `oct2024`（MIT，提交 `9260384a375e0b39e7b22c8c67fd0d060f0c948a`）的发布工具 `texconv.exe`，SHA-256 为 `a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad`。对 mip 0 用 `-m 1 -dx10 -ft dds -f R8G8B8A8_UNORM`，sRGB 源改为 `R8G8B8A8_UNORM_SRGB` 保持颜色编码。对照直接读取输出 DX10 DDS 的 RGBA 字节，Pillow 13.0.0 解码 `Paris_StringLights_01_ddna.dds`（256×128、43,876 B）和 `paris_bistroawning_fabric_01a_spec.dds`（32×32、1,540 B）的最大差均为 RGBA 各 0 LSB。此对拍覆盖两种实际 DDS 格式的原始码值。彩色 F0 拟合、DDNA 原作者渲染及不同 UV 域另行审查。

### 原生安装与 wheel

使用仓内构建与安装前缀。`$nativePrefix` 为变量，传给 CMake 时使用双引号保留路径中的空格。安装前缀包含两个 Windows DLL 和 `include/oegproc` 下的 C/C++ 头。包内 DLL 由正常 Python 入口加载，发布的 Windows x64 wheel 标签为 `py3-none-win_amd64`。GEOM554 和 MikkTSpace 可从独立安装目录验证。WebGPU 硬件测试使用仓内工作区入口与封存探针。

```powershell
$nativeBuild = Join-Path $PWD 'artifacts/tmp_probes/native-build'
$nativePrefix = Join-Path $PWD 'artifacts/tmp_probes/native-install'
cmake -S . -B "$nativeBuild" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$nativeBuild"
ctest --test-dir "$nativeBuild" --output-on-failure
cmake --install "$nativeBuild" --prefix "$nativePrefix"
```

### Step 4 已知负控

输入为原图金属度 ≤5/255 置零后经真实 BC 压缩的结果。历史四个试金石加一个钻床反射窗中，四窗通过。WetFloorSign_01_0 的边界 IoU 为 0.70135，LEAN 相对误差为 0.2059。原历史两个否决按原件复现，不自动否决现行视觉；实际可见影响单独审阅。

0 ULP 衡量同一批 BC 字节的软件解码和硬件采样。它不涵盖编码器模式选择的一致性。尾段 P50 ≤0.80 ms、P95 ≤1.00 ms。MatSynth 清单的 4,000/445 切片分属 800/89 套材质，名称交集为零。元数据扫描和抽样解码不能证明所有裁剪来源独立。

## 执行与复核

仓根 PowerShell 命令按用途选用。状态和复核只读。运行测试需要对应范围授权，累计套件需明确全量授权。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --legacy-v4 --verify-up-to step5
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py --strict
```

- 点测用仓内 Python 的 -m pytest 指定测试路径和用例名。单独执行 Step 3/4 的 pytest 不写正式账本。
- 显式历史 v4 复现才使用 `scripts/run_stage_gates.py --legacy-v4 --stage stepN` 或 `--legacy-v4 --up-to stepN`。保持旧证书前置与首败停止，仅复现历史合同，不签发当前视觉/产品结论。不得为推进新研究反复跑旧 Step 3/4 数值门。
- 新版证书检查套件、代码与清单指纹、DLL、解释器版本、测试计数和关联账本。范围为本仓文件，未对整个训练归档或驱动安装作证明。失败、中断或缺失证据不得继续签发。
- 运行前明确假设、指标口径、预计耗时与写盘量。记录适用的物理真值、安全、反向校准、独立解码、峰值资源和时延证据。没有测量的项标成未测。不得填零或改判。

## 工程范围

源树以 v4.0-step4-webgpu-and-data 追踪的文件、README 链接的技术文档、scripts/check_algorithm_sources.py、third_party/algorithms.toml 和 tests/test_governance.py 为基础。新增内嵌依赖在 third_party/src 下逐项登记源码与许可。仅在相应评审后扩展 src/oegproc/prior、codec、runtime_wgsl 和配套的脚本、测试。一次性探针放 artifacts/tmp_probes，区别可再生临时物与必须留存的实验来源/证据；仅确认无引用后清理临时物。

Gate 1 的 S0 曲线距离求值、S1 全局频带与局部 16×16 B Gabor/phasor 求值、S2 先验 v1 采样与先验 v2 方向多尺度局部合成、以及 S3 8×16 B 斜率二阶原始矩与 4×32 B canonical edge Halo 合龙均已进入零 OpenCV、零 PyTorch 客户端 `oegproc_asset`，可用 `gate1_operator_parity`、`tests/test_gate1_material_support.py`、`tests/test_gate1_material_band.py`、`tests/test_gate1_micro_prior.py` 和 `tests/test_gate1c_phasor_and_s3.py` 分别验证。可选的 `OEGPROC_BUILD_OFFLINE_MATERIAL=ON` 目标使用 OpenCV 4.6.0 的 core/imgproc 与仓内 msdfgen `f64` 参考边算子，`gate1_support_parity` 同时运行合成弱金属圆角、`12,800` 点 `msdfgen f64` 对比及含内孔多连通域抗噪回归。动态 OpenCV 依赖仅限离线构建环境，不进入客户端包。共享先验保留 v1 对照入口 `-B -m oegproc.prior.fit_micro --holdout`（`matsynth_micro_v1.oegprior`，`1,432 B`），升级版 v2 训练与留出评估入口为 `-B -m oegproc.prior.fit_micro_v2 --holdout` / `--eval-only`（`matsynth_micro_v2.oegprior`，`429,248 B`），只写独立的静态包并在冻结后对 89 材质 / 445 切片执行按材质配对留出密度与消融对照。字段、当前证据及待验范围见 [Gate 0 契约](GATE0_OPERATOR_AND_RATE_CONTRACT.md)。

Step 5 由 scripts/verify_guardrails.py 与 tests/test_step5_abi_and_env_isolation.py 执行。它验证异地清空 PYTHONPATH 后仍命中本仓，封存哈希、包内原生库、生产路径静态检查和治理测试。构建入口 `setup.py` 纳入证书指纹。CUDA 与 WebGPU 共用 `oegproc.bc_tail.gpu_lock`，默认锁文件位于 `artifacts/tmp_probes/gpu-lock.json`。算法来源登记中的 pending 项目保留为人工审查债务，不能用 Step 5 的静态通过替代来源批准。C99 变更须保留 -Wall -Wextra -Werror=implicit-function-declaration 及原安全测试。

## 旧实现入口与复现

旧 Gate 0/S0–S3 字节上限、C++20 黄金合成和封存 BC 实现仍原样存在。保持旧 `tests/test_gate2_ab_capacity.py`、`tests/test_gate2_p0.py` 与原 P0–P2 宏块上限断言，不因新自适应产品方向更改旧测试。历史原协议、旧质量/码率门、完整 P0/P1/P2 命令及源指纹见 [旧手册](archive/v4-20261225/legacy_contracts/STAGE_EXECUTION_AND_TEST_RUNBOOK.md) 和 [P0–P2 检查点](archive/v4-20261225/GATE2_RESEARCH_CHECKPOINT_P0_P2_20261225.md)。

### 整理、维护及局部回归的入口（不是完整 Step 或新压缩实验）

```powershell
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
.\.venv\Scripts\python.exe -B scripts/verify_guardrails.py
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_governance.py tests/test_step5_abi_and_env_isolation.py tests/test_gate2_p0.py
```

针对原先具体数值修正，经授权可追加 `tests/test_gate2_ab_capacity.py` 相应用例、既有 CTest 或真实 GPU 回读点测，不能据局部回归签发完整 Step、Gate 或新产品证书。`--strict` 对已有 11 项人工来源 pending 会报未完成；不以自动静态检查替代人工审查。已封存 Judge/BC 和两个 DLL 哈希、基准清单与源参考不得在整理性提交中变更。Git 变更检查 `git diff --check`；活动文档的本地链接、UTF-8/LF、归档清单哈希及可恢复标签独立核对。

### 2026-12-25 主线整理的历史局部验收

[整理回归账本](../artifacts/gate_reports/workspace_consolidation_20261225/regression_result.json) 记录原 15 项 CPU 治理/P0 回归、6 项既有 C++/GPU/BC 对拍回归全部通过（21/21），3 个已有原生测试程序通过。首次治理测试因原环境缺固定 FLIP 依赖出现 14/15；按原 pin 恢复后全量局部复核通过，失败原日志和修复来源保留。护栏通过，生产路径 42 个、0 违规，11 个来源条目仍待人工审核。目标卡性能、完整 Step 1–5、新自适应产品阶段、真实场景压缩率均未重新验收，五份原 Step 证书保持原字节及 STALE 状态。

**禁止混淆旧与新：** 旧 Gate 2 B 的连续名义 2044 B 不是序列化实包；旧 P0–P2 0/4、LN-R1 0/48、Image-GS 0/16 及 V4.1 A-ready 12/16 状态仍原样有效。A 的源可达性诊断不能替代 B、真实码率、GPU 宏块独立解码和整景。

## 独立研究与新生产候选的测试边界（尚未实现完整新产品）

新增模块、依赖和测试在本手册登记，选题和范围见[研究路线图](MASTER_EXECUTION_PLAN.md)。已完成的 K2 系列和 S2A 依各自协议归档。新研究按对应授权和预注册执行，独立科学 Pre 可在批准范围内与 BC 解耦。运行前写明假设、要证伪的现象、预期结果、输入 SHA、设备、预计耗时与写盘量、磁盘余量、超时和失败停机条件。临时探针在规定目录，保留原始证据。

| 新主线测试 | 必须记录，不可替代 |
|---|---|
| 源与尾段可达性 | V4/V4.1 分版本，真实 A0–A3、原封存 BC、独立参考；旧 Judge+Supplementary 数值只作诊断/历史证据，不作当前视觉否决；诊断高质量离线编码不是产品通过 |
| 表示能力／感知率失真 | 成熟作者原版、来源及关键分支对拍；全9实际文件和独立解析解码、原作者/baked分组、固定实际费率/同源显示与原生分母、典型及挑战视况连续DISTS与实际图、强基准及困难样本，原Judge/物理诊断并列；不以单辅助代理成为新科学否决门。独立Pre可研究，不冒充正式A/B产品验收 |
| 真实自适应码流 | 版本、头、索引、保真例外、共享数据、对齐、完整 payload 哈希；每块实际字节、异常占比、平均/最大/分位、固定分母和独立静态先验 |
| 安全与随机访问 | 独立无真值/无 PyTorch 解析，截断/篡改/恶意记录拒绝；正序、逆序、乱序请求，冷/热实际读取量、最大共享表访问及有限循环；不能隐式预整图 |
| 运行时输出 | C++20/WGSL 同构，逐通道、物理矩、真实 BC 页、16 px Halo 字节零差和 O(2)，所有 Mip/实际非对齐逻辑尺寸与变动 Aux 覆盖；无有效样本则明确未覆盖 |
| 真卡与场景 | RTX 5060 开发结果与目标 GTX 1650 Ti 分开。整链 P50 ≤10 ms、瞬态 ≤24 MiB，尾段、冷读与缓存成本分列。Khronos 五景、Bistro 和留出实包记录几何、材质、公共开销，按[路线图](MASTER_EXECUTION_PLAN.md)分别报告各目标的实际全费差距。 |

目前新表示码流、冷读硬界、运行时及全量验收不存在已注册的新产品证书。若实验证据缺失，报告“未测/未实现”而非通过、零耗时或零字节。

## 治理性整理的非侵入验收（适用于治理提交）

仅更新治理文档的任务不构成任何Step、Gate、K问题、算法、训练或生产实施。K0/K1等另获明确批准的独立研究按其冻结协议实际执行并单独记录。与干净master基线比对：

- 仅白名单活跃AGENTS、README和核心治理Markdown可变；git diff --check、git diff --name-only、git status --short --branch；生产/研究源码、依赖、测试、算法清单、冻结基准、旧Gate0、历史归档及PH1–PH3报告原样。
- 核查 ABI 第一至第三节、§0.3 三账本、历史 Gate0、冻结 Judge 源码及数值阈值、BC、参考封印及历史非治理文件；第四节现行品质语义按 2026-12-28 用户授权调整为视觉审阅；旧阈值在原 v4 归档合同和封存源码中原样保留。历史证据链接和原始产物不改变，不搬移目录。
- 检查UTF-8无BOM、LF、相对链接、单一活跃路线和授权/冻结数值一致。新断链须修复，历史缺失如有单列，不伪造。
- 只读状态、来源检查报告已有STALE与pending；文档审核不启动GPU、训练、算法、正式测试、全量Step或重签证书。不能把治理检查称为产品通过。

## 本地历史证据与脚本管理

本地 `artifacts/tmp_probes`、`gate_reports` 默认不进入 Git；已有历史追踪文件保留。必须保留原始路径、实际哈希与必要本地快照；任何将来承担研究/重放的活跃源码必须有可核的正式 `scripts/research/` 实现入口或源安全归档，而不是仅仰赖另一台机器的临时文件。安全归档不得外发原始源像素、未授权实际场景私有码流/权重或独立观察数据。只有重要可公开/获批证据逐项审核后正式纳入版本控制，不能批量提交未跟踪研究目录。归档存在与实际独立重放资格分开记录。


- `scripts/run_gate2_p0.py` 和 `scripts/run_adaptive_aplus.py` 保留为历史诊断的复现入口；不是新主线自动步骤。失效的原路径由历史标签和 [归档清单](archive/v4-20261225/manifest.json) 恢复。
- 原 v4/v4.1 清单继续保存在 `benchmarks/`；`datasets/` 只读。冻结参考、历史脚本、源码、模型、实包、BC 页和账本在原 `artifacts/` 路径保持不动。没有证据的产物不能冒充产品资格；已归档证据不能因整理分支而删除。
- root `master` 保留可验证稳定底座；新的实验在受控提交与唯一结果目录记录，历史用标签恢复。未授权不得全量重跑、增加分支、改基准、调阈值或更新远程。

## K2-IC1 独立研究复核

[冻结协议与结果](research/20261227-k2-ic1-structure-capacity-direct-uv.md)记录样本、假设、裁决和测量范围。研究代码位于 `scripts/research/k2_ic1/`。`common.py` 从 `oegproc.paths` 定位原有工作区并核对协议与输入。`capacity.py` 负责实包编解码，`measure.py` 只用于解码后测量，`tmc_adapter.cpp` 提供 MPEG 函数所需的数据接口。`direct.py`、`study.py` 分别驱动支线与主线。

依赖同一台已恢复工作区的 `.venv`、K2-B、K2-B3、K1-SG 和 S2A 研究代码、NREF 和 Bistro 输入、既有 CPU 编解码工具及实包。版本和 SHA 见 `artifacts/gate_reports/k2_ic1_20261227/inputs.json` 与 `tmc_source.json`。MPEG 准备使用 gh 只读获取锁定版本的源码和 COPYING，并用 MinGW g++ 编译离线可执行文件。所有派生数据位于对应 `artifacts/tmp_probes/` 和 `artifacts/gate_reports/` 子目录。新克隆缺少本机依赖时先核对原始证据。

复现时遵守协议授权和资源边界，在隔离的空输出目录指定本轮路径，保护已归档证据。以下为入口次序，各项均由仓根使用 `.\.venv\Scripts\python.exe -B` 调用，路径相对 `scripts/research/k2_ic1/`，每个模块限时 30 分钟。

| 用途 | 调用顺序 |
|---|---|
| 上游准备及测量工具自检 | `prepare_tmc.py` → `direct.py calibrate` |
| Direct 支线 | `direct.py first` → `direct.py encode` → `direct.py evaluate` → `inspect_uv.py`（有效区辅助图） |
| 结构与选种 | `study.py first` → `study.py encode` → `study.py evaluate` |
| 汇总核算 | `audit.py` 校验冻结清单、长度、CRC、SHA、回填闭合和配对统计，生成 `summary.json`、`paired.csv` 与 `manifest.json` |

两线均先锁定全部候选再独立评估。每份 `.ic1` 包含完整基础流，汇总按每个候选单独计费。研究脚本依赖完整帧 JXL，五视角误差差分限定在固定平面上，UV 的一级 box 过滤与硬件 Mip、真实三维运动及产品门分别记录。

### K2 场景共同表示能力研究

当前源集合、原算子身份、资源边界和运行前假设仅由[场景能力协议](research/20261230-k2-scene-capacity.md)定义。仓根使用 `.venv/Scripts/python.exe -B`，入口位于 `scripts/research/k2_scene_capacity/`。`bootstrap.py` 准备及共同预训练后，`train.py train --freeze-shared-decoder` 在全58源F32边界暂停。随后 `packet.py`、`verify_packet.py`、`decode.py` 生成实际包、独立对拍及原生输出。`evaluation.py prepare/render/score` 只处理冻结候选与独立输入，显式 `--group` 的原生点测在收据标明局部覆盖，默认完整队列要求全60成员。

直接九字段路径先运行 `g_dataset_qualification.py`，再由 `g_dataset.py` 分900秒可恢复片段准备付费coarse9及离线native cache。`noise_qualification.py` 保留原forward与原backward失败，显式corrected分支单列。`stable_noise_qualification.py` 分CPU/C++与 `--wgsl` 执行，后者依赖本轮实际安装的wgpu0.33.0、cffi2.1.1、pycparser3.12、rendercanvas3.1.2。全部GPU入口使用既有gpu_lock，不能与训练同时占用。原生输出、训练cache、权重与实际码流仅保存在本地允许artifact子目录。共同生成器后续源码及真实执行结果在唯一协议追加，不能将尚未运行的入口列为已验收。

联合16子单元先以`stereographic_joint_qualification.py`核实几何、稳定离散度及FP32/native9限定，再用`joint_source.py --owners 10 215`点测与省略`--owners`的全58owner源逆资格。`--output`必须为新的允许artifact目录。源能力读取既有只读native cache、逐实际块SHA核验，不访问私有视图，source inverse shape不能当免费运行时输入。依赖沿用NumPy/Zstandard，无新增包。该数值与源能力收据不签视觉或生产通过。

`joint_constants.py build`只读取已核实全源min/max审计及manifest，生成显式常量实包，`parse`分支仅需标准库。`joint_model_qualification.py`先CPU再`--gpu`，分别核对原MLP、独立联合几何/scalar、恒定字段、零sigma梯度及分块数值，GPU遵守gpu_lock。`joint_numpy.py`是后续source-free解码所用的纯NumPy算术，源loss/模型构造仍在离线端。实际VGG训练工作集需另做两owner点测，不能把小算子资格的显存数字称完整训练或生产峰值。

`joint_conditions.py prepare`复用既有native cache制作真实root10条件，独立运行时`Reader.query/bbox`只读付费目录。`joint_conditions_qualification.py`核对全60绑定的paid-only与有界读取。`joint_train.py --resource-only`隔离5/43原生tile并确认五项原loss/梯度及常量，随后相同源码去该开关按300秒片段运行，自动从同目录事务checkpoint续至8192实际更新。训练参数以9b89547协议为准，每次进程记录完整代码与条件身份。`joint_packet.py --checkpoint ... --conditions-manifest ... --constants-packet ... --output ...`将冻结状态转为全费目录，不能使用训练cache完成运行时解码。新增依赖为零，实际独立decoder与光学入口资格由后续收据记录。

`joint_packet_qualification.py --bundle ... --checkpoint ... --output ...`读取实际模型状态作独立对照，包含全60、288交集和-B/-I付费目录隔离。科学源权重只存在母进程，运行时子进程禁止Torch及未付费输入。运行时`joint_decode.py`提供≤288 bbox、≤1024原子组分批与256×128原生条带输出，收据仍为OEG_CAPACITY_NATIVE_M0_V1。`evaluation.py`新增的joint付费manifest分支只做实际文件费用、条件目录和全部物理语义核对，原光学consumer与旧G路径保持其对应版本行为。初始包数值资格不等于训练终点、视觉品质或生产认证。

`joint_source_diagnostic.py`只读已冻结initial/final源模型及57个预选native tile，复用原GSourceLoss，记录RMS/DC/常量/跨4×4边界与求解变化。完整联合patch分布资格依唯一协议c62c158及执行前单位澄清，venv精确依赖GeomLoss0.2.6和POT0.9.7.post1，先实际核原包源码/许可和二原子独立真值，再由`joint_patch_loss_qualification.py`执行有序physical patch信息及GPU资源资格。纯offline loss依赖不进客户端；该数值和信息资格不签任何材质视觉品质。

`field_scalar_reference.py`保留原SciPy/POT独立参考及直接sum-expit饱和限定。`field_scalar_qualification.py --stage cpu`、`--stage gpu`、`--stage source`依8c12183分别运行稳定固定均值算子资格，GPU入口使用gpu_lock。最终v4收据绑定NumPy/Torch正式源码和80位mpmath原方程真值，source仅读既有58个哈希选块并核raw SHA，不重扫全部源。调用`field_scalar.calibrate`或离线`field_scalar_torch.calibrate`返回p、校准logits与diag，BCE须用diag.interior排除mu端点占位logits。全source逆使用显式oracle，常量逐位覆盖，不能将其称为模型表达或压缩成果。源free客户端仅依赖NumPy，SciPy1.18.1、POT0.9.7.post1、mpmath及Torch只用于离线参照，原版源码/许可和实际版本由冻结收据核验。各段180秒、CPU2/RSS3GiB、GPU2GiB、输出32MiB及40GiB余量按协议保护，旧失败与胶水版本保留。

`field_model_qualification.py`依0008a89e核对未训练的共享原生leaf模型。先`--stage cpu`，再`--stage gpu`及`--stage gpu-source --owners 5 43`，GPU均经gpu_lock。`--stage source`覆盖冻结58源块/60绑定的实际model前后向、付费均值与最终常量，不建立optimizer。`--stage windows`核对两个负原点/周期288窗口的共同像素逐位一致，native noise每次最多256×16点，禁止先生成整288² noise张量。纯NumPy head使用optimize=False并检验256/13分块及非连续抽行。v1源任务错误调用64²全常量noise的失败保留，v2仅对付费CONST9使用显式零noise组合夹具，运行时全常量路线不需要G/noise。模型两文件与v1 GPU执行相同，CPU/source/windows按v2实际源码身份记录，不能重签旧收据。各片300秒、CPU2/RSS3GiB、GPU2GiB、产物32MiB、磁盘40GiB，未训练数值资格不代表真实材质能力或生产性能。

### K2-DT1 / CST / AC1–2　九场核心研究复验

反射地址RA1/RA2的历史入口与顺序见[原研究记录](research/20261230-k2-reflection-address.md)。encode、measure、upload、evidence对应RA1，author、trials对应RA2，净输出目录要求沿原实现。历史光学锥执行身份见[源码归档记录](research/20261230-k2-optical-cone-source-record.md)。本次提交只做静态检查及既有收据读取，未重启研究、训练、全量验收或大规模渲染。

仅本地Bistro源研究。CPU，仓根 .venv/Scripts/python.exe -B，各历史发射器使用原注册时间点的净输出目录。DT1见 [原生映射](research/20261230-k2-density-transport.md)，CST按anchor、compile_tables、assemble（调用cold）、optics、evidence执行，已付费域保留初次对拍和周期臂，CST历史代码身份以fit所列三件拟合时源码为准。AC1按analysis、carrier、views执行，若保留上次中断两份同前缀收据可按score_tail续完。AC2按projection、recover.py <元素目录> <compiled.json内的manifest摘要>、native_views、receipts；已完成实物单独校验用 `.venv/Scripts/python.exe -B scripts/research/k2_angular_carrier/receipts.py`，观察入口[判别依据](research/20261230-k2-angular-carrier.md)。业务源码和原运行时另按原依赖登记；独立页包读取复用第三方登记的原版GroupPacket和自带历史副本，历史assert保留导致只支持普通解释器。CUDA及产品验收另按合同。
field_source_scale.py按0008a89流式核完整58唯一源原生有效范围的physical10/F64中心矩，正确版本field_source_scale_v2显式保存std denominator并绑定v1原始统计及修正producer对拍。field_train.py --resource-only运行5/207完整OT与BCE前后向零更新资源点，正式无该标志按9b1c5bf采用原GeomLoss四尺度独立batched完整向量执行，8192实际更新、300秒片段、64步事务保存，默认field_training_v2及其匹配resource_v2。旧272步v1保持可恢复，不能混签为同一训练轨迹。field_source_diagnostic.py依eb290ed/dbb75e9严格读取既定SHA的v2源清单，正式只读initial和外部SHA锁定frozen8192，按同patch RNG做57源initial/final归因，无optimizer和私有评价；先CPU两源点测，最终GPU按锁、资源与完整实际收据执行。新包由field_packet.py冻结，field_packet_qualification.py实际全60/288与paid-only隔离，再由独立v5进行动态光学，初始管线资格不能替代最终包资格或视觉判定。
### K2 原PSGAN空间生成器前置资格

协议8c36b9b下，仓根使用 .venv/Scripts/python.exe -B scripts/research/k2_scene_capacity/spatial_original_qualification.py --stage cpu，随后 --stage gpu。GPU入口自动gpu_lock，发射器外timeout180秒，单段GPU2GiB/RSS3GiB、CPU2、产物32MiB及磁盘40GiB。--stage gpu --ieee 在独立cuda_ieee_report.json记录当前Torch显式IEEE API，不覆盖旧CUDA结果。原始源码与许可由upstream/famos/manifest.json核验。完整NetG nDep4/ngf80/nBlocks0及原weights_init隔离加载，nc3与nc9均用原eval冻结BN，不执行模板分支、原RGB loader或optimizer。

全局latent取native16格，style20普通广播，10通道既资格PCG3D高16位中心化uniform，W/H2K4K周期。逐层整数反推给出288每轴全相位上界23。reference是覆盖全部请求和guard的完整原版有限canvas，不是整幅4K物化。原GPU不同canvas形状间有约9e-4差异，显式IEEE重放保留此限定。已测CPU相同case、周期、重放及同形288 Halo32逐位相同。资格不代替完整九字段物理、任意窗口GPU一致性、C++/WGSL、24MiB或目标卡10ms。精确case、新建随机权重、SHA与实际执行源码副本仅在对应tmp_probes证据目录保留，不作为拟合成果。

### K2 完整空间共同表示的宽容量参考

按24c4406/4dd211a，先运行spatial_conditions.py prepare，10/215点测后全58事务准备，并执行spatial_conditions_qualification.py。新reader复用旧容器寻址，保normal3位、scalar源u-F64均值，完整cold账合并range/constant及依赖代码。随后spatial_model_qualification.py对原作者复制权重零条件强控制、独立SciPy SGEMM及全58固定源块进行资格。源码和算子资格均不代表实际材质品质。

43d7e36在拟合前封存F32 SGEMM跨provider超过native2e-6的反证，独立宽容量参考改用原Torch模型.double与SciPy dgemm、F64非线性，Tanh最后统一转F32再执行原物理接口。必须记录F32训练eval到该F64参考的真实差异及F64工作集/时延，不能声称F32客户端数值通过。全58资格及交集条件沿原注册，不放宽容差。

spatial_train.py --resource-only执行完整batch8混owner、原共享BN的前后向，optimizer更新0但BN running buffers会按原训练语义改变，报告变化并隔离该模型。通过后从fresh状态运行无该标志的300秒事务片，实际8192更新，lr/weight_decay1e-4、F32 IEEE/cuDNN禁用，64步及片末保存模型/共同BN/优化器/owner输入/完整RNG及样本前缀。GPU共用gpu_lock，5GiB/RSS3GiB/输出2GiB、磁盘40GiB底线。资源点默认180秒，完整样本不能缩为代理目标。最终权重全额付费、独立native9与v6动态光学在候选冻结后进行；生产GPU、C++/WGSL、BC/Mip/Halo仍需完整独立验收。

spatial_packet.py绑定不可变initial.pt或frozen_step_8192.pt构建OEG_SPATIAL_COMMON_BUNDLE_V1全费目录；spatial_packet_qualification.py以CPU2执行全58源/60绑定Tanh F32、UNORM9≤2e-6与有符号native9（标量≤2e-6、法线≤4e-6）对拍、288重叠/周期窗口、-B -I无Torch无源隔离子进程及Python -O负控。spatial_source_diagnostic.py在任何v6渲染前先`--cpu-dry-run`点测两源，再经gpu_lock只读对比initial.pt与frozen_step_8192.pt在57个固定源哈希选块上的SpatialSourceLoss与空间统计。实包内code/spatial_decode.py以≤180秒可恢复行事务导出无源原生M0，经evaluation.py prepare/render/score对接已冻结v6三维轨迹与官方整图DISTS。spatial_causal_ablation.py依协议25e62f9在固定诊断源块（默认215/5）执行五臂受控因果剥离（经gpu_lock，≤300秒、GPU≤2GiB、RSS≤3GiB、零私有视图读取），严格区分求解不足、逐像素对齐MSE平滑、decode_head硬4×4 RMS除算放大与非优化root10盒式均值信息丢失。

### K2-SC-VRP 场景编译耦合变率物理场研究

依协议6e9438e（[SC-VRP预注册协议](research/20270102-k2-coupled-variable-rate-physical-field.md)），入口位于`scripts/research/k2_sc_vrp/`。`sc_vrp_train.py`与整景流式编译器`sc_vrp_compile_scene.py`经`gpu_lock`分≤300秒可恢复事务段执行无BN `padding=0` `DCB`与零华夫格耦合`AdaLN`共享`FP16`解码器及多尺度金字塔潜码（含`v5_ycocg_bimodal`正交`YCoCg`+双模态微颗粒包络、自定界位平面`0x5655`与有效UV安全护城河掩码）联合SOAP拟合、渐进噪声→STE量化及100%块覆盖冻结`FP16`精修，输出`OEG_SC_VRP_BUNDLE_V1`全费目录。`sc_vrp_qualify.py`核验全账本闭合、GPU/CPU旋转周期`PCG3D`零位差、Torch与纯NumPy `≤5e-6`对拍、常量零位差、`288→272` `16px` Halo与负原点周期重叠零位差、`-B -I`无Torch零外部读取隔离及Python `-O`五项负控；`sc_vrp_wgsl_runtime.py`编译零警告C++20参考核`sc_vrp_cpu_ref.cpp`并在硬件WebGPU上执行四遍WGSL合成与封存`bc7_bc5_multimode_tail.wgsl`编码，核验C++20/WGSL/NumPy对拍、`12×144×144` BC7/BC5物理页象限内及跨宏块`16px` Halo零字节差、瞬态Scratch `≤24 MiB`与硬件`timestamp-query` `P50/P95`时延。实包内`code/sc_vrp_decode.py`导出无源原生M0并交由`evaluation.py prepare/render/score`执行独立`v6`三维动态光学渲染与整图DISTS评估。
