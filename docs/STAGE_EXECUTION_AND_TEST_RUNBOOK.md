# 测试与验收

产品路线以 `docs/MASTER_EXECUTION_PLAN.md` 的阶段一至阶段五为准。本手册中的 Step 1 至 Step 5 只表示测试套件。Step 5 是环境、ABI 和静态防作弊门，必须在阶段二正式材质实验前完成。

## 基础测试

| 套件 | 覆盖 | e058f57 记录 |
|---|---|---|
| Step 1 | 仓内环境、数据只读、16 份夹具 SHA-256、源码卫生 | 4 项通过 |
| Step 2 | C99 与 Python 对拍、截断与翻转、RSS、五景几何、解析及镜像接缝、第一阶段资产管线 | 6 项历史通过，新增点测独立记录 |
| Step 3 | Judge 哈希与校准 P0–P2、N1–N7，去重 G5、镜像手性和页边带反向校准 | 7 项通过 |
| Step 4 | WebGPU 纹理回读、物理页重叠、GPU 互斥、MatSynth 数据层 | 5 项通过，含下述负控 |
| Step 5 | 环境隔离、ABI 与静态防作弊 | 7 项通过，算法来源 pending 单独列出 |

原始记录在 artifacts/gate_reports，文件名为 stepN_certificate.json、step3_judge_calibration_ledger.json、step4_webgpu_and_data_ledger.json。旧证书保留原值。HISTORICAL PASS 表示缺少新版输入指纹，不能用于当前阶段签发。MISSING 表示本机缺记录，STALE 表示指纹不符。--status 仅供查看，严格复核用 --verify-up-to。

### 阶段一资产管线

阶段一生产入口由 tests/test_asset_pipeline.py 覆盖。它验证显式材质绑定、混合原生尺寸、MikkTSpace 逐角输出、无效作者切线修复、镜像寻址、多 primitive 来源归属、VAT1 解码和扩展贴图字节分账。该测试只提供模块证据，不单独签发阶段证书。

### Step 4 已知负控

输入为原图金属度 ≤5/255 置零后经真实 BC 压缩的结果。四个试金石加一个钻床反射窗中，四窗通过。WetFloorSign_01_0 的边界 IoU 为 0.70135，LEAN 相对误差为 0.2059。测试核对原始两项否决，变化须复核。此负控仅适用于基础测量。产品候选在同窗仍须零否决。

0 ULP 衡量同一批 BC 字节的软件解码和硬件采样。它不涵盖编码器模式选择的一致性。尾段 P50 ≤0.80 ms、P95 ≤1.00 ms。MatSynth 清单的 4,000/445 切片分属 800/89 套材质，名称交集为零。元数据扫描和抽样解码不能证明所有裁剪来源独立。

## 执行与复核

仓根 PowerShell 命令按用途选用。状态和复核只读。运行测试需要对应范围授权，累计套件需明确全量授权。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --verify-up-to step4
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py --strict
```

- 点测用仓内 Python 的 -m pytest 指定测试路径和用例名。单独执行 Step 3/4 的 pytest 不写正式账本。
- 正式运行用 scripts/run_stage_gates.py --stage stepN。前序证书逐一复核。--up-to stepN 从 Step 1 顺序执行，到首个失败停止。Step 5 套件尚未落地。
- 新版证书检查套件、代码与清单指纹、DLL、解释器版本、测试计数和关联账本。范围为本仓文件，未对整个训练归档或驱动安装作证明。失败、中断或缺失证据不得继续签发。
- 运行前明确假设、指标口径、预计耗时与写盘量。记录适用的物理真值、安全、反向校准、独立解码、峰值资源和时延证据。没有测量的项标成未测。不得填零或改判。

## 工程范围

源树以 v4.0-step4-webgpu-and-data 追踪的文件、README 链接的技术文档、scripts/check_algorithm_sources.py、third_party/algorithms.toml 和 tests/test_governance.py 为基础。新增内嵌依赖在 third_party/src 下逐项登记源码与许可。仅在相应评审后扩展 src/oegproc/prior、codec、runtime_wgsl 和配套的脚本、测试。一次性探针放 artifacts/tmp_probes，结束清理。

Step 5 由 scripts/verify_guardrails.py 与 tests/test_step5_abi_and_env_isolation.py 执行。它验证异地清空 PYTHONPATH 后仍命中本仓，封存哈希、包内原生库、生产路径静态检查和治理测试。算法来源登记中的 pending 项目保留为人工审查债务，不能用 Step 5 的静态通过替代来源批准。C99 变更须保留 -Wall -Wextra -Werror=implicit-function-declaration 及原安全测试。

## 算法验收

以下为待执行设计，当前基础运行器只负责 Step 1–5。前置证据和人工确认齐备才推进。禁止削弱既有质量、字节或硬件判据。

| 阶段 | 通过条件 |
|---|---|
| Step 6 · Gate 0 | 会审算子、上游来源与对拍、自由度、逐流字节、随机访问及最坏资源。设计记录槽位为 docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md |
| Step 7 · Gate 1 | 来源严格检查及人工复核。冻结静态包与超参，记录 SHA-256。MatSynth 留出 89 材质 / 445 切片按材质配对，事先规定显著性判据。保留同码率高斯替换，增加二阶匹配对照和同预算重拟合。其他路线的等效证据需先经评审 |
| Step 7 · Gate 2 | 按 [研究规则](RESEARCH_PROTOCOL.md) 先 A/B 后 C。denim_fabric、mud_cracked_dry_03、WetFloorSign_01_0、old_drill_press_0 统一参数，4/4 每窗 0.08–0.25 bpp、post-BC Judge 和补充诊断零否决。任一失败立即停止扩测 |
| Step 8 · Gate 3 | 同一冻结版本，16 窗回归、独立留出、完整 WGSL 与参考逐层对拍。真卡整链 P50 ≤10 ms、瞬态 ≤24 MiB。另列变动 Aux、镜像和特殊尺寸的实际覆盖 |
| Step 8 · Gate 4 | Khronos 5 与 Bistro 实包双账本、按需切片和随机流送，满足 [整景目标](MASTER_EXECUTION_PLAN.md) 与物理门 |

Gate 2–4 由编码端写真正的包，独立无真值、无 PyTorch 的进程仅接收计费字节、冻结资产和请求坐标。正序、逆序、乱序分别合成，核对物理页及重叠字节。现有 16 窗 Aux 均为常量，四窗没有镜像对。缺少适用样本时标记未覆盖。
