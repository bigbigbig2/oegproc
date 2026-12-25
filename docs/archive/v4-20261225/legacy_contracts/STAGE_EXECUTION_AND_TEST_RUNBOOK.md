# 测试与验收

产品路线以 `docs/MASTER_EXECUTION_PLAN.md` 的阶段一至阶段五为准。本手册中的 Step 1 至 Step 5 只表示测试套件。Step 5 是环境、ABI 和静态防作弊门，必须在阶段二正式材质实验前完成。

## 基础测试

| 套件 | 覆盖 | 证据范围 |
|---|---|---|
| Step 1 | 仓内环境、数据只读、16 份夹具 SHA-256、源码卫生 | 4 项通过 |
| Step 2 | C99 与 Python 对拍、截断与翻转、RSS、五景几何、解析及镜像接缝、第一阶段资产管线 | 当次用例数以证书为准 |
| Step 3 | Judge 哈希与校准 P0–P2、N1–N7，去重 G5、镜像手性和页边带反向校准 | 7 项通过 |
| Step 4 | WebGPU 纹理回读、物理页重叠、GPU 互斥、MatSynth 数据层 | 5 项通过，含下述负控 |
| Step 5 | 环境隔离、双原生库无 Torch 往返、容器篡改拒绝与全目录递归防作弊投毒校准 | 当次用例数以证书为准，算法来源 pending 单独列出 |

原始记录在 artifacts/gate_reports，文件名为 stepN_certificate.json、step3_judge_calibration_ledger.json、step4_webgpu_and_data_ledger.json。旧证书保留原值。HISTORICAL PASS 表示缺少新版输入指纹，不能用于当前阶段签发。MISSING 表示本机缺记录，STALE 表示指纹不符。--status 仅供查看，严格复核用 --verify-up-to。

### 阶段一资产管线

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

源树以 v4.0-step4-webgpu-and-data 追踪的文件、README 链接的技术文档、scripts/check_algorithm_sources.py、third_party/algorithms.toml 和 tests/test_governance.py 为基础。新增内嵌依赖在 third_party/src 下逐项登记源码与许可。仅在相应评审后扩展 src/oegproc/prior、codec、runtime_wgsl 和配套的脚本、测试。一次性探针放 artifacts/tmp_probes，结束清理。

Gate 1 的 S0 曲线距离求值、S1 全局频带与局部 16×16 B Gabor/phasor 求值、S2 先验 v1 采样与先验 v2 方向多尺度局部合成、以及 S3 8×16 B 斜率二阶原始矩与 4×32 B canonical edge Halo 合龙均已进入零 OpenCV、零 PyTorch 客户端 `oegproc_asset`，可用 `gate1_operator_parity`、`tests/test_gate1_material_support.py`、`tests/test_gate1_material_band.py`、`tests/test_gate1_micro_prior.py` 和 `tests/test_gate1c_phasor_and_s3.py` 分别验证。可选的 `OEGPROC_BUILD_OFFLINE_MATERIAL=ON` 目标使用 OpenCV 4.6.0 的 core/imgproc 与仓内 msdfgen `f64` 参考边算子，`gate1_support_parity` 同时运行合成弱金属圆角、`12,800` 点 `msdfgen f64` 对比及含内孔多连通域抗噪回归。动态 OpenCV 依赖仅限离线构建环境，不进入客户端包。共享先验保留 v1 对照入口 `-B -m oegproc.prior.fit_micro --holdout`（`matsynth_micro_v1.oegprior`，`1,432 B`），升级版 v2 训练与留出评估入口为 `-B -m oegproc.prior.fit_micro_v2 --holdout` / `--eval-only`（`matsynth_micro_v2.oegprior`，`429,248 B`），只写独立的静态包并在冻结后对 89 材质 / 445 切片执行按材质配对留出密度与消融对照。字段、当前证据及待验范围见 [Gate 0 契约](GATE0_OPERATOR_AND_RATE_CONTRACT.md)。

Step 5 由 scripts/verify_guardrails.py 与 tests/test_step5_abi_and_env_isolation.py 执行。它验证异地清空 PYTHONPATH 后仍命中本仓，封存哈希、包内原生库、生产路径静态检查和治理测试。构建入口 `setup.py` 纳入证书指纹。CUDA 与 WebGPU 共用 `oegproc.bc_tail.gpu_lock`，默认锁文件位于 `artifacts/tmp_probes/gpu-lock.json`。算法来源登记中的 pending 项目保留为人工审查债务，不能用 Step 5 的静态通过替代来源批准。C99 变更须保留 -Wall -Wextra -Werror=implicit-function-declaration 及原安全测试。

## 算法验收

以下为待执行设计，当前基础运行器只负责 Step 1–5。前置证据和人工确认齐备才推进。禁止削弱既有质量、字节或硬件判据。

| 研究门 | 通过条件 |
|---|---|
| Gate 0 | 会审算子、上游来源与对拍、自由度、逐流字节、随机访问及最坏资源 |
| Gate 1 | 来源严格检查及人工复核。冻结静态包与超参，记录 SHA-256。MatSynth 留出 89 材质 / 445 切片按材质配对，事先规定显著性判据。保留同码率高斯替换，增加二阶匹配对照和同预算重拟合。其他路线的等效证据需先经评审 |
| Gate 2 | 按 [研究规则](RESEARCH_PROTOCOL.md) 先 A/B 后 C。denim_fabric、mud_cracked_dry_03、WetFloorSign_01_0、old_drill_press_0 统一参数，4/4 每窗 ≤0.25 bpp、post-BC Judge 和补充诊断零否决。任一失败立即停止扩测 |
| Gate 3 | 同一冻结版本，16 窗回归、独立留出、完整 WGSL 与参考逐层对拍。真卡整链 P50 ≤10 ms、瞬态 ≤24 MiB。另列变动 Aux、镜像和特殊尺寸的实际覆盖 |
| Gate 4 | Khronos 5 与 Bistro 实包双账本、按需切片和随机流送，满足 [整景目标](MASTER_EXECUTION_PLAN.md) 与物理门 |

Gate 2–4 由编码端写真正的包，独立无真值、无 PyTorch 的进程仅接收计费字节、冻结资产和请求坐标。正序、逆序、乱序分别合成，核对物理页及重叠字节。现有 16 窗 Aux 均为常量，四窗没有镜像对。缺少适用样本时标记未覆盖。

### Gate 2 P0 diagnostic repeatability (physical-unit correction)

The frozen prior is trained on linear RGB and +Nxy/Nz (normal slope); Group B
surrounding fields are sRGB and UNORM XY, whereas S3 uses height slope
-Nxy/Nz. The v2 composition entry point converts base RGB to linear, adds
the prior residual, returns sRGB, and adds the negated prior slope in the
S3 height-slope domain before normalization. Prior bytes, Judge, BC shader,
record counts, optimizer, and thresholds are unchanged. This is a
single-variable composition hypothesis, not a quality-gate pass. The native
ABI exposes its semantics version and the Python wrapper rejects old DLLs.
The existing S3 denominator floor (Nz >= 0.18) is retained for this isolated
change; the prior's training horizon floor is 2/255. Their effect on
near-horizon slopes remains a separate hypothesis, not an altered prior.

P0 review sequence (explicit diagnostic runs, not Step certificates):

1. Rebuild and install the native library per the existing CMake procedure.
   Run the small analytical test `ctest --test-dir <native-build> -C Release -R gate2_physical_units --output-on-failure`.
   Verify PyTorch/native forward parity with the existing Gate 2 parity test
   when the original frozen fixtures and prior are present.
2. `.\.venv\Scripts\python.exe -B scripts/run_gate2_p0.py` records A0 raw
   self, A1 prep only, A2 raw through hardware BC, and A3 prep through
   hardware BC for the four litmus windows. `--window NAME` restricts a
   diagnostic; its ledger cannot certify the full four-window scope.
3. Add `--with-b` only for an authorized rerun of the fixed B fits. Record
   actual initial, post-L-BFGS and checkpoint C++/PyTorch parity, both pre-
   and post-BC Judge and supplementary findings, and region-specific errors.
   The same GPU mutex is held during the fit and nested hardware probe.
4. Each run writes a separate timestamped `gate2_p0_*.json` with source,
   fixture, prior, sealed hashes, hardware receipts, and scope. Interrupted
   runs remain incomplete. No old certificate or historical ledger is changed.
   Spatial diagnostics partition 16 px shared bands, 16 px transitions, corners,
   and unaffected interior, and report simple gradient-energy proxies rather
   than claiming regional PSD Judge equivalence.

The pre-existing 0/4 outcome belongs to the old composition experiment.
Re-run with the same original data, prior, and optimizer settings before
drawing a corrected-model conclusion, and keep Group C blocked unless the
actual B gate passes. A3 alone must not be attributed solely to BC.

#### Native hard-sampling parity correction (P0)

When an actual post-BC WFS candidate hit a 0.151618183 forward mismatch,
the run stopped at the unchanged absolute 2e-6 tolerance. A dedicated
frozen-prior regression independently reproduced 0.29052848 error: the
C++ prefix accumulation of raw archetype weights and the Torch normalized
parallel accumulation put a fixed uniform draw on opposite sides of a
one-ULP boundary. The Torch hard path now uses the original C++ sequence;
the smooth surrogate retains its gradients. Straight-through selectors
also now produce their exact hard value before differentiation. The
regression checks the full actual native prior grid, with a float32-scale
relative bound only for unbounded intermediate slopes, and unchanged
absolute 2e-6 in physical [0,1] outputs. No frozen Judge threshold changed.
A later independent P2 drill post-BC candidate showed a discrete 0.111378
mismatch across six values. ABI v5 removes the remaining possibility of
CPU/GPU hard threshold drift by calling the native CDF and all 32x3 GSM
thresholds from the same existing native functions. Only the smooth Torch
surrogate defines gradients. No prior pixels or weights are replaced. On
any parity error the ledger includes the exact seed, roughness bin, origin,
and f32 latent hex for deterministic diagnosis.

### P1 controlled hypothesis: canonical shared stochastic detail (experimental)

The P0 denim evidence showed a strong drop in high-frequency gradient energy
in fully shared edge/corner regions, beyond the interior loss. Isolate
whether S3 closure erases too much stochastic detail. Reuse the already
frozen v2 MatSynth analysis and synthesis, not a noise substitute:
`extract_crop_trees`, `infer_macroblock_latent_i8`, native
`oegproc_eval_micro_prior_v2` (including its actual native grid entrypoint).
The fixed shared latent has no gradient, so Torch caches the actual native
grid only offline. This also removes a 2.68e-6 dark-sRGB cancellation parity
failure observed at a full denim L-BFGS checkpoint. The 2e-6 tolerance is
unchanged; a failed run is retained as incomplete evidence. A subsequent
candidate showed that even with the exact native prior grid, 3.04e-6 of
cancellation error remained in a near-black shared corner. ABI v4 therefore
uses one identical native S3 composition function in both the full reference
and the offline exact-forward bridge. The bridge receives only the actual
native grid generated from the encoded latent, never source pixels; its
analytic Torch straight-through backward remains differentiable. The full
native evaluator still generates every detail from the prior/latent/seed
on demand, without a grid or neighboring payload input.
A single source-derived latent is duplicated in each internal S3 record;
only complete source-valid trees are used. No Judge or phase-lock data
enters the encoder. The shared prior has globally addressed pixels and a
fixed seed namespace; its roughness bin derives from the shared material
base. Constant source channels suppress the shared residual.

For nominal Group B accounting, the 64 B S3 entropy reserve is occupied by
62 signed latent bytes (indices 61/62 fixed zero) and a 16-bit enable/channel
mask, retaining the original 320 B S3 slot and 2,048 B macro maximum.
The diagnostic ABI v3/v4/v5 expands the in-memory parameter struct only, and v4 exposes the same native S3 kernel to the offline fitter. No
serialization, additional weights, pixel map/indices, or neighboring
payloads are introduced. This is an experimental alternative, not a
modification of the Gate 0 accepted bitstream. S3 blend remains
`w00 * interior + (1-w00) * shared`; apply shared detail in the same
linear-RGB/normal-slope physical domains as P0. No new spatial support
beyond the existing 8 px prior.

Run fixed baseline `--with-b` and then `--with-b --shared-micro` with
the same four frozen windows, seeds, optimizer and physical loss. Record
actual C++ versus Torch parity and real BC7/BC5 zero-byte Halo before
interpreting quality. Expect higher edge/corner gradient-energy ratios
and a reduction in HF PSD vetoes without harming lock or LEAN/render.
If this does not translate into the unchanged four-window Judge pass,
retain it as research evidence, not an accepted operator. Do not proceed
to Group C until all four actual B results pass. No GPU budget conclusion
can be drawn from this unported experimental branch.

### P2 controlled hypothesis: source-only native structure candidate selection

P0's S0 encoder ranks metallic/luminance/roughness by a source Sobel heuristic
and accepts the first successful stream. A real native diagnostic suggested
that a successful but poorly selected geometry can conceal representation
capacity: the fixed OpenCV Otsu/PCA alternative set can produce substantially
more informative actual SDF partitions on some source windows. This is
only a candidate-ranking observation, not a Group B pass or an upper bound.

Test independently of P1 (mutually exclusive CLI switches). The fixed
candidate set is linear luminance, UNORM normal X/Y, AO, roughness,
dielectric-floor metallic, and first principal component across source
fields, both polarities of each Otsu partition; use OpenCV's Otsu and PCA, original real C++ 320 B fitting, and
actual client SDF. Rank only by two-level explained source variance on
valid core texels. Include the baseline stream and preserve all original
ring/segment limits; no fixture names, Judge metrics, evaluation masks,
pixel payload, expanded support, or additional bytes enter the encoder.
Use the winning native stream in the actual full continuous Group B
operator, same learned prior, physical loss, Adam/L-BFGS, post-BC STE,
C++ parity and real WebGPU tail; do not judge the hypothesis by the
support ranking alone. Record baseline and every native candidate rank.

Run `python -B scripts/run_gate2_p0.py --with-b --s0-native-search`.
Compare all four unchanged litmus windows and all G1/G2/G3 vetoes against
P0 and P1. A failure only rules out the tested candidate selection/solver
configuration; it does not prove 0.25 bpp impossible. After two distinct
failed hypotheses, follow RESEARCH_PROTOCOL's stop-and-review rule and
keep C serialization and later GPU/product gates blocked.
