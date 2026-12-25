# 测试、构建与验收执行手册

后续研究以 [唯一研究路线图](MASTER_EXECUTION_PLAN.md) 的实证问题、权限与决策门为准，生产仍遵守 [架构与 ABI](ARCHITECTURE_AND_ABI_CONTRACT.md)；本手册 Step 1–5 与后续 Gate 1/2 旧入口是 **现有 v4 兼容回归套件及证据**，不是新架构阶段，也不证明产品目标通过。旧详细执行口径原文保存于 [历史手册快照](archive/v4-20261225/legacy_contracts/STAGE_EXECUTION_AND_TEST_RUNBOOK.md)。

当前实际工作区 `D:\oegproc`、运行环境 Windows、仓内 Python 3.12 + 原 `.venv`；本次局部回归发现迁移环境缺原 `requirements-original.txt` 中固定的 FLIP 1.7，已从官方 CP312 Windows wheel 校验 SHA 并以 `uv pip install --no-deps --no-index --offline` 恢复唯一缺项，详见 [依赖恢复证据](../artifacts/gate_reports/workspace_consolidation_20261225/flip_dependency_restore.json)。Torch/NumPy 及所有其他已有分发版本不变，不盲目重装整个原需求清单。命令均以仓根为基准。原开发测试设备 RTX 5060 8GiB 与目标 GTX 1650 Ti 4GB 不同，不能用新设备结果替代目标硬件验收。当前 Judge/BC 和原旧新参考保持冻结。

本次整理时，原 Step 1–5 证书均显示 STALE inputs，不覆盖历史证书。历史套件中的计数是既有记录，不是本次新证书；先读取状态，严格复核旧证书，区分历史、缺失、过期、失败和实际通过。原 P0–P2 等独立结果通过归档 [研究历史](RESEARCH_HISTORY.md) 查找。

## 新研究质量纪律与复核顺序

依据 [研究协议](RESEARCH_PROTOCOL.md) 的R/V/D/P分层，感知研究运行检查依次确认：冻结输入与开发/留出scope、成熟实现真实运行、完整存储文件及不依赖真值解码、实际率、同渲染条件视觉对照、物理风险旁证、资源与生产未满足项。NREF-1的现实有损U8与方向/分辨率控制为基本感知测量校准，可复用其已有证据（相同数据/代码/输入时）；不新造复杂Demo、不要求有损复现逐码精确、不追加未经校准的感知阈值，不因旧Judge单独物理veto否决独立视觉潜力。只有完整生产合同实际评估后才可签发正式产品证书；研究报告严格区别真正压缩率、视觉误差、物理诊断、待测硬件，禁止将诊断率误称为整景产品率。

## 基础测试

| 套件 | 覆盖 | 证据范围 |
|---|---|---|
| Step 1 | 仓内环境、数据只读、16 份夹具 SHA-256、源码卫生 | 4 项通过 |
| Step 2 | C99 与 Python 对拍、截断与翻转、RSS、五景几何、解析及镜像接缝、第一阶段资产管线 | 当次用例数以证书为准 |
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

输入为原图金属度 ≤5/255 置零后经真实 BC 压缩的结果。四个试金石加一个钻床反射窗中，四窗通过。WetFloorSign_01_0 的边界 IoU 为 0.70135，LEAN 相对误差为 0.2059。测试核对原始两项否决，变化须复核。此负控仅适用于基础测量。产品候选在同窗仍须零否决。

0 ULP 衡量同一批 BC 字节的软件解码和硬件采样。它不涵盖编码器模式选择的一致性。尾段 P50 ≤0.80 ms、P95 ≤1.00 ms。MatSynth 清单的 4,000/445 切片分属 800/89 套材质，名称交集为零。元数据扫描和抽样解码不能证明所有裁剪来源独立。

## 执行与复核

仓根 PowerShell 命令按用途选用。状态和复核只读。运行测试需要对应范围授权，累计套件需明确全量授权。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --verify-up-to step5
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py --strict
```

- 点测用仓内 Python 的 -m pytest 指定测试路径和用例名。单独执行 Step 3/4 的 pytest 不写正式账本。
- 正式运行用 scripts/run_stage_gates.py --stage stepN。前序证书逐一复核。--up-to stepN 从 Step 1 顺序执行，到首个失败停止。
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

### 本次主线整理的局部验收结果

[整理回归账本](../artifacts/gate_reports/workspace_consolidation_20261225/regression_result.json) 记录原 15 项 CPU 治理/P0 回归、6 项既有 C++/GPU/BC 对拍回归全部通过（21/21），3 个已有原生测试程序通过。首次治理测试因原环境缺固定 FLIP 依赖出现 14/15；按原 pin 恢复后全量局部复核通过，失败原日志和修复来源保留。护栏通过，生产路径 42 个、0 违规，11 个来源条目仍待人工审核。目标卡性能、完整 Step 1–5、新自适应产品阶段、真实场景压缩率均未重新验收，五份原 Step 证书保持原字节及 STALE 状态。

**禁止混淆旧与新：** 旧 Gate 2 B 的连续名义 2044 B 不是序列化实包；旧 P0–P2 0/4、LN-R1 0/48、Image-GS 0/16 及 V4.1 A-ready 12/16 状态仍原样有效。A 的源可达性诊断不能替代 B、真实码率、GPU 宏块独立解码和整景。

## 独立研究与新生产候选的测试边界（尚未实现完整新产品）

新增测试与真实验收按 [研究路线图](MASTER_EXECUTION_PLAN.md) 单独登记，旧冻结阈值和测试文件不能改判。K0–K4是证据驱动问题，当前K2已获独立高容量感知RD研究授权；独立科学Pre可按批准方案与BC解耦，生产B的既有前置门不受影响。所有真实运行先给范围、输入 SHA、预计时间/写盘量、设备、冻结规则、权限与失败停机条件。临时探针在规定目录，原记录不可覆盖。

| 新主线测试 | 必须记录，不可替代 |
|---|---|
| 源与尾段可达性 | V4/V4.1 分版本，真实 A0–A3、原封存 BC、独立对照版本；全部适用 Judge+Supplementary 与源误差；诊断高质量离线编码不是产品通过 |
| 表示能力／感知率失真 | 成熟作者原版、来源及关键分支对拍；全9实际文件和独立解析解码、原作者/baked分组、固定实际费率/同源显示与原生分母、典型及挑战视况连续FLIP与实际图、强基准及困难样本，原Judge/物理诊断并列；不以单辅助代理成为新科学否决门。独立Pre可研究，不冒充正式A/B产品验收 |
| 真实自适应码流 | 版本、头、索引、保真例外、共享数据、对齐、完整 payload 哈希；每块实际字节、异常占比、平均/最大/分位、固定分母和独立静态先验 |
| 安全与随机访问 | 独立无真值/无 PyTorch 解析，截断/篡改/恶意记录拒绝；正序、逆序、乱序请求，冷/热实际读取量、最大共享表访问及有限循环；不能隐式预整图 |
| 运行时输出 | C++20/WGSL 同构，逐通道、物理矩、真实 BC 页、16 px Halo 字节零差和 O(2)，所有 Mip/实际非对齐逻辑尺寸与变动 Aux 覆盖；无有效样本则明确未覆盖 |
| 真卡与场景 | RTX5060 开发结果与目标 GTX1650Ti 分开；P50≤10 ms、瞬态≤24 MiB，尾段/缓存成本分列；Khronos 五景、Bistro 和留出实包真实几何/材质/公共账本；达标质量下检验平均 0.25 bpp 阶段目标及长期 0.025–0.050 bpp |

目前新表示码流、冷读硬界、运行时及全量验收不存在已注册的新产品证书。若实验证据缺失，报告“未测/未实现”而非通过、零耗时或零字节。

## 治理性整理的非侵入验收（适用于治理提交）

仅更新治理文档的任务不构成任何Step、Gate、K问题、算法、训练或生产实施。K0/K1等另获明确批准的独立研究按其冻结协议实际执行并单独记录。与干净master基线比对：

- 仅白名单活跃AGENTS、README和核心治理Markdown可变；git diff --check、git diff --name-only、git status --short --branch；生产/研究源码、依赖、测试、算法清单、冻结基准、旧Gate0、历史归档及PH1–PH3报告原样。
- 逐字节对比ABI从“现行 v4 兼容与冻结物理接口（一至四）”到EOF及§0.3三账本、Gate0、冻结Judge、BC、参考封印、其他非治理追踪文件；旧研究证据链接和原始产物不改变，不搬移目录。
- 检查UTF-8无BOM、LF、相对链接、单一活跃路线和授权/冻结数值一致。新断链须修复，历史缺失如有单列，不伪造。
- 只读状态、来源检查报告已有STALE与pending；文档审核不启动GPU、训练、算法、正式测试、全量Step或重签证书。不能把治理检查称为产品通过。

## 本地历史证据与脚本管理

- `scripts/run_gate2_p0.py` 和 `scripts/run_adaptive_aplus.py` 保留为历史诊断的复现入口；不是新主线自动步骤。失效的原路径由历史标签和 [归档清单](archive/v4-20261225/manifest.json) 恢复。
- 原 v4/v4.1 清单继续保存在 `benchmarks/`；`datasets/` 只读。冻结参考、历史脚本、源码、模型、实包、BC 页和账本在原 `artifacts/` 路径保持不动。没有证据的产物不能冒充产品资格；已归档证据不能因整理分支而删除。
- root `master` 保留可验证稳定底座；新的实验在受控提交与唯一结果目录记录，历史用标签恢复。未授权不得全量重跑、增加分支、改基准、调阈值或更新远程。
