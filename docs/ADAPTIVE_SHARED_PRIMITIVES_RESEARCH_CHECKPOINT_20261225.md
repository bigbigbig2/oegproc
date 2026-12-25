# Adaptive Shared Primitives：R0–R8 研究证据账本（2026-12-25）

> 研究分支，不是产品证书。预注册协议见 [ADAPTIVE_SHARED_PRIMITIVES_RESEARCH_PROTOCOL](ADAPTIVE_SHARED_PRIMITIVES_RESEARCH_PROTOCOL.md)。本次严格执行用户批准的 R0–R8；仅在表示能力门禁成立时才推进 R4/R6/R7/R8。已知试金石不能删除，Judge 和 BC 冻结，零逐材质神经权重等红线不变。

## R0 — 研究隔离及历史复核（完成）

- 分支 `research/adaptive-shared-primitives-v1` 从 `research/gate2-verified-p0-p2` 的 `6a5e012` 建立；`master` 仍为 `5661a03`，先前 LN-R1 为 `7ddbd98`。预注册与 A+ 代码提交 `5661c5e`；不推远端。
- 已复查 AGENTS、完整研究历史、v3.1/JVQ1/SCM1/B2/v4 P0-P2、LN-R1 和 v4 独立路线报告；新机理是作者内容自适应显式空间分配、等字节固定位置对照及场景精确重复共享，不重新包装 stride16/32 单一网络。
- 四窗输入与 prior preflight 通过，原 P0/P1/P2 ledger 与已有哈希核验一致，静态 42 文件扫描 0 违规。Judge SHA256 `2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3`；BC tail `557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae`；资产 DLL `ab521a9248167eb18ed11b3b00645d4a86c34ad1ef4df0852a7a68538ff205df`；offline material DLL `9cee26b02aa1e74b2697efabc46c866f736c1381356da38b8d0215336e9637fd`。原环境、DLL、数据和历史档案均保留。
- 研究设备 RTX 5060 sm_120 / 8 GiB；工程原 CPython3.12.13、Torch2.14.1+cu130，GPU 由原工程互斥锁保护。所有额外源码、环境、原始结果均在 artifacts 下。

## R1 — A+ 源数据与物理可达性（完成；WFS 阻塞保留）

账本 `artifacts/gate_reports/adaptive_shared_r1_20261225/r1_Aplus.json`，SHA256 `0c517ae12f78c14f39cd4b06a883460eb015cbfd8671caff8794a4ec53ba0934`。UTC 04:02:41.812–04:13:21.060（10m39s）。

原 A0/A1/A2/A3 共 16 张重建映射 SHA 均与历史 P0-P2 一致。新增 4 窗 × 2 初始化，512²×9 float 稠密场，原源物理损失、80 Adam、45 L-BFGS、80 post-BC Adam；最后阶段事先固定 0/20/40/60/80 点，每个点真实 WebGPU BC，按源物理损失选择，不向求解提供 Judge 或评价掩码。每个最终密集场 NPY 已独立核对哈希。全部 40/40 halo audit、硬件/软件 BC 解码差值 0。稠密场是可达性诊断，不是码流。

| 窗口 | 原 A 控制 | A+ raw | A+ prepared |
|---|---|---|---|
| denim_fabric | 通过 | 通过，实际物理损失 2.213879 | 通过，2.213879 |
| mud_cracked_dry_03 | 通过 | 失败，仅 G3 LEAN cov 约 0.325>0.160 | 同失败 |
| WetFloorSign_01_0 | 四个控制均失败 | 失败，损失 0.823778；边界 IoU 0.5646、checkerboard 9.665、LEAN 0.3754、G5 0.1206 | 失败，损失 0.782057；IoU 0.5779、checkerboard 9.946、LEAN 0.3192、G5 0.1383 |
| old_drill_press_0 | 通过 | 通过，1.10840 | 通过，1.10017 |

A+ 4/8 通过，2/4 窗全通过。WFS A0 原图自比较 G3 金属漏值 0.0196>0.0050；A1 预处理去漏却 G1 锁定边界 IoU 0.7887<0.880；A2 原图 BC 再增加 LEAN cov 0.2059>0.160；A3 预处理后 BC 的 IoU 0.7013、LEAN 0.2059。A+ WFS 两个起点最终去除了漏值 veto，但几何锁定、频谱、物理协方差和接缝仍失效。可见源数据与物理边界/BC 的冲突、源物理代理目标与独立评价间的非充分性。尤其 mud 原 A 通过而 A+ 失败，说明降低优化代理目标并不保证保持质量。有限优化未找到可行解，并非数学不可达证明；不能据此改 Judge 或省去 WFS。

## R2 — 官方 Image-GS 实际运行（完成作者算法验证）

官方 MIT [Image-GS](https://github.com/NYU-ICL/image-gs)，固定 `03088368d42684fb54225c981cfd94b58cc0393a`；model.py SHA256 `89767620f68ae713e3c14293fc08f18354d025b5054a283de6b7467fb16ed5ac`。官方 fused-ssim MIT 固定 `98126b7781f9e563234c92d2bf08ee0994f4f175`（作者发布时相邻版本）。

隔离环境为 `artifacts/tmp_probes/adaptive_shared_r1_20261225/image_gs_env`：Python3.12.13、Torch2.8.0+cu128、torchvision0.23.0、NumPy2.0.2；本地 CUDA12.8.93 工具链由 NVIDIA 官方 redist 12.8.1 清单校验下载，MSVC19.44。原 .venv 未更改。官方 gsplat CUDA、fused SSIM 两个 native SM120 扩展均编译成功；仅 setup.py Windows 编译/链接兼容修改，不动 CUDA/Python 核心算法。扩展 SHA：

- gsplat csrc.pyd：`103c5e5c055e9df1841744113b1c27db9dee97c2304d36bbf55a726c80737718`
- fused_ssim_cuda.cp312-win_amd64.pyd：`5533292b1f2dd7a2f80c3b0ce41c65f49c089cf163ce54860e3105f5b751a4b4`

原始开发集 80 global rows 全部独立 SHA 验证；按源统计和固定排序四类各预选三个窗口，首窗作为初始实验，其他八个为预注册 reserve。传入 512²×9 原九通道的无损 PNG，作者 loader roundtrip 字节一致，未用冻结评测资产调参或训练。固定 seed 20261225，原作者 gradient + random 初始化、learned positions、4 次每 500 步渐增、topK=10、L1+fused-SSIM、原 LR 衰减及停止策略。唯一省掉的是 checkpoint 额外评价 LPIPS 预训练指标（未下载权重）；作者损失、优化和停机路径不使用 LPIPS。原 MS-SSIM/FLIP 保留。

R2 pilot directional_0 G1：作者原执行路径真实跑满 10,000 步，144→180→216→252→288 图元；作者 elapsed 103.56884s、PSNR 22.63788、SSIM 0.8318；峰值 GPU 分配 184,812,544 B。是真实作者 CUDA 渲染和反传，不是简化 demo。默认连续优化达到预定上限，不证明已经收敛。另运行作者 12-bit STE 量化前向，连续场与量化场 MAE 0.0357946、10.7407% 标量绝对差 >0.1、最大差 1.0、两场 PSNR 19.528 dB。该 smoke 只证明实际量化前向运行；没有 QAT 训练、没有独立码流证据，不将理论 48,384 bits 或 PyTorch checkpoint 文件尺寸当作真实压缩。量化扫描/真实码流须等待表示能力门禁。

所有源码版本、许可证、适配前后 SHA、工具链和构建记录见 `artifacts/tmp_probes/adaptive_shared_r1_20261225/r2_provenance_and_r3_policy.json` SHA256 `d306db6506946b356d54e163b42c9e6b54f49eab37371f3b82ccd4c405dfb757`，`build_imagegs_native.log`。输入选择 `author_inputs/selection.json` SHA256 `a52671208192ee00d4a6b761b71d25866d29078c6ac03f408d78d3fa553fcaa9`。R2 pilot `igs_author_runs/directional_0_G1/run_ledger.json` SHA256 `10ede58011fd081fc6c19b527864f828eb53755f04bd2542ec18c091bc42c846`，原始输出、量化前向输出、完整日志和实际检查点同目录。

## R3 — 同名义预算表示能力（预注册协议；最终结果见下）

`run_author_suite.py --stage initial` 运行 smooth_0、directional_0、metal_0、complex_0，每个在全部四个候选完成后独立使用原物理目标、真实 sealed BC 和完整适用 Judge 及补充指标。G1/G2 288（每宏块平均72）图元，G3 332（固定位置，平均83，省去2×12bit位置），G4 2304（平均576）图元。头及索引64 B + 量化元数据112 B + 物理矩128 B =304 B。G1 72×24+304=2032 B；G2 相同点数固定位置实际名义 72×21+304=1816 B；G3 83×21+304=2047 B；G4 576×24+304=14128 B。全部是 whole-window 容量诊断，连续属性未序列化、支撑未限制为8px，更不是每块实际包。G4 不属于产品码率。

R3 扩大条件预先写入 provenance：初始窗至少 3 个原图或预处理 BC 控制 A-ready 且 G1 相较同名义预算 G3，真实 post-BC 源物理目标更低、独立 Judge 不增加 veto 数；至少 1 个 A-ready G1 全部适用质量门禁通过。否则停止同机理盲目扩展；A-ready 不足时可仅核对八个固定 reserve 的 A 控制，不能将其作为 G 候选自选或调参。不存在 3D seam fixture 的训练域窗口不能替代真实四试金石 B。最终结果及门禁决定见下，保留此处预注册口径。

## R5 — 实际场景精确复用（完成独立统计，非产品共享码流）

`artifacts/gate_reports/adaptive_shared_r1_20261225/r5_exact_reuse.json` SHA256 `8e39fa9684e6edfe7efaf8a8ed0211364ace6929b442c84a9598f6e0a72b94b3`，源统计脚本同目录 `r5_exact_reuse.py`。UTC 04:06:41–04:17:03（10m21s）。真实 glTF 材质加载器 canonical 九场、严格同原生尺寸/采样语义/UV transform、完整 288 含16 Halo、SHA 精确比对；D4 变换候选应用法线 XY O(2) 符号/方向变换，再对候选完整九场逐字节重验；不是相似度特征推测。

| 场景 | 严格宏块 | 字面重复（base mip） | D4 新增 | 整幅九场+语义重复 |
|---|---:|---:|---:|---:|
| Khronos5 合计 | 1,232 | 6（ABeautifulGame） | 0 | 0 |
| Bistro | 14,412 | 1,262（8.76%） | 0 | 10个重复整材质，共625个宏块 |

Bistro 使用254个材质；严格覆盖213个，另41个严格分析之外（9混合原生尺寸、15未著纹理、16不足完整256网格、1 material212：1024原图 + 2048 emissive 导致当前 loader canonical 扩张；明确排除，不偷换原生尺寸）。所有 D4 可疑类重验 88 个完整代表后无额外重复。Bistro 14,412 个基准索引共 115,296 B；若原来每请求 8B 索引+2040B 负载并能让重复者直接指向同一负载，gross 上界 1,262×2040=2,574,480 B（约2.455 MiB），严格覆盖 texel 的名义 0.25 bpp 降为约0.228194 bpp，尚未扣新格式、共享例外等实际成本。直接 offset 的每次真正冷请求仍需要自身索引+目标负载；未实现共享格式、缓存或量化，所以未实测冷读缩减。长目标 0.025–0.050 bpp 对应全体平均约205–410 B/宏块，精确重复远不足单独达成。

Bistro 338 个唯一 image index 中331个编码内容，重复引用221个本来共享 index；编码源重复39,148,060 B 是源资产层指标，不是 OEG 压缩收益。UV base bbox+16 像素保守覆盖诊断：Bistro 1,045、ABeautifulGame 88 个宏块未覆盖，但未完成实际多 Mip/过滤链安全证明，**禁止据此删除**。整幅 canonical 九场+语义完全哈希一致的625个重复宏块相对可行；实际产品 Mip 与其他非九场材质附属数据还须验证。单宏块 base-mip 重复也不等于全链 Mip 安全。

## R3 — 最终同预算实验结果（完成，停止产品推进）

实际完整 ledger：`artifacts/gate_reports/adaptive_shared_r1_20261225/r3_author_initial.json`，SHA256 `6b745e66d866e0155434ca22f60ffd515adfda69321ab176ed2def0a86f6e55b`。UTC 04:22:18.445–04:39:22.637（17m04s；包含对 R2 pilot 原始冻结运行的哈希复用、15个另外完整训练和原始 BC/Judge）。总计16个真作者训练候选，全部记录成功；1个运行达到10,000步上限（不是收敛证据），其他15个作者 LR schedule 自身停机。未缩减核心实现或因反馈调整参数。开发域没有真实三维接缝样本，只算适用质量门限，任何结果不能替代四试金石 B。

以下数值均来自冻结独立 ledger；物理损失越低越好，PSNR 仅作者图像指标，非质量证书。A-ready 定义：原图 BC 或预处理 BC 至少一项完整适用质量通过。

| Developer window | A raw / prep | G1 pre→post; veto pre→post | G2 | G3 | G4 |
|---|---|---|---|---|---|
| smooth_0 | pass / pass | 0.8991→0.9023; 4→4 | 0.9565→0.9598; 4→3 | 0.9572→0.9607; 4→4 | 0.8515→0.8556; 4→4 |
| directional_0 | fail / fail | 24.0644→24.3242; 6→5 | 74.2544→74.2809; 9→9 | 57.4778→57.5401; 8→8 | 3.8325→4.7219; 3→2 |
| metal_0 | fail / pass | 20.1774→20.1900; 6→6 | 20.7651→20.7742; 7→7 | 20.6849→20.6932; 7→7 | 17.5922→17.6462; 6→6 |
| complex_0 | pass / pass | 14.0776→14.0809; 11→11 | 14.5788→14.5795; 12→12 | 14.6493→14.6485; 12→12 | 8.8343→8.8666; 7→7 |

| Developer window | G1 PSNR / steps | G2 | G3 | G4 |
|---|---|---|---|---|
| smooth_0 | 40.33 / 4300 | 39.31 / 4200 | 39.31 / 4200 | 41.30 / 4200 |
| directional_0 | 22.64 / 10000 | 17.29 / 5400 | 18.43 / 6500 | 36.26 / 6400 |
| metal_0 | 27.93 / 5000 | 27.12 / 4500 | 27.26 / 4900 | 29.75 / 4500 |
| complex_0 | 22.29 / 4400 | 19.57 / 4100 | 19.74 / 4100 | 28.16 / 7700 |

### 决定性质量与模型机制

- G1 相比 G3，在 smooth / directional / metal / complex 的真实 post-BC 物理损失分别降低 **6.08% / 57.73% / 2.43% / 3.88%**。在3个 A-ready 窗上都保持或减少独立 Judge veto 数。内容自适应位置确实有可测的局部收益；不能否定整个空间自适应表示类别。
- 然而 **16/16 的连续作者场在 BC 前已不能通过完整适用 Judge，BC 后仍 0/16**；G4 高容量 0/4。smooth 原 BC 通过，作者 G1 即使40.33dB也有径向 HF 衰减20.24dB>2.8、各向异性0.718>0.085、掠射镜面0.0482>0.040，8倍点数 G4 仍有相同类问题。因此失败不是单一 BC 瓶颈。G1 四个窗均有 G2 径向衰减和各向异性 veto，G4 四个窗仍有各向异性 veto。
- directional 原图和预处理 BC 都有径向2.81dB>2.80 与各向异性0.1779>0.085，故虽 G1 相比 G3 损失降57.73%，不作为 A-ready 通过证据。G4 作者 PSNR 达36.26dB，G2 各向异性0.2070>0.085 和 G3 金属泄漏0.1412>0.0050 仍阻塞；其源物理损失 3.8325→4.7219 表明 BC 也有附加损伤。
- metal 原 BC 金属漏值0.0275，预处理 BC 通过。G1 边界 IoU 0、梯度余弦0.4745、径向衰减31.51dB、金属泄漏0.1765；G4 即使更高容量仍 IoU0.2483、径向衰减22.44dB、泄漏0.1333。complex 原 BC/预处理 BC 均通过，G1 锁定边界 IoU0.0048、径向33.18dB、checkerboard19.974、LEAN cov0.3432，G4 仍有 IoU0.2681、checkerboard35.930、LEAN cov0.1708 等7条 veto。高自由度显著恢复部分源信号，但并没有形成达标场。
- 作者优化忠实使用原原始九通道/L1+SSIM，而非本工程约束物理目标；G1 未裁剪场的超 [0,1] 标量比例为5.87%/8.96%/6.29%/10.12%，表明作者图像目标、物理合法性及渲染表示之间有差距。此实验不将现有优化未收敛、物理训练目标不足、连续表示能力不足混为数学不可能。更大容量有收益，某些 A 控制本身也失败；后续如考察另一物理约束机制，必须提出新假设，而非扫描已失败的同机理码率。
- RGB/Normal XY/AO/Rough/Metal/Aux 的原始九通道 Pearson 矩阵已保存在证据 ledger（常数通道标 null；仅共同定义的非对角元素可比）。下面是源与连续/BC 后的平均绝对相关系数差，越低越好：自适应在 directional 优势强，但并非普遍优于固定位置的相关性恢复，说明源物理标量目标优势不足以代替跨场关系诊断。


| Window | G1 pre / post | G3 pre / post | G4 pre / post | comparable pairs |
|---|---|---|---|---|
| smooth_0 | 0.0929 / 0.0887 | 0.0524 / 0.0540 | 0.0808 / 0.0736 | 6 / 6 / 6 |
| directional_0 | 0.0247 / 0.0403 | 0.1419 / 0.1214 | 0.0039 / 0.0580 | 28 / 28 / 28 |
| metal_0 | 0.1203 / 0.1177 | 0.1151 / 0.1068 | 0.0832 / 0.0794 | 28 / 28 / 28 |
| complex_0 | 0.2311 / 0.2282 | 0.1325 / 0.1503 | 0.0246 / 0.0766 | 21 / 21 / 21 |

### 重放、实际 BC 字节、局部性

`artifacts/gate_reports/adaptive_shared_r1_20261225/r3_verified_evidence_initial/evidence.json` SHA256 `e439bd4e662721eb1750de0006914ae75849ccede081f9f3425278799d2d14f3`；独立重放所有24种冻结 A/G 输出，真实 BC payload SHA 和物理映射 SHA 均完全一致。48个保存文件（24个 post-BC raw9 float32 和24个 BC pages，合计250,386,432 B）重新逐文件哈希校验；原 pre-BC 场在各 author run 与原始源目录。原始评价 120/120 halo audit，硬件/软件 BC 最大差0。所有 halo 校验由于一个全窗场裁出4个规范宏块，并不是4个独立局部码流重建的 halo 黄金证据。BC bytes 只是尾端的真实 BC 页，**不是 OEG 压缩宏块**。

对原作者 checkpoint 使用**未更改的作者 gsplat native CUDA 投影**而非重写高斯公式：下表是 G1 中 num_tiles_hit>0 的有效投影数量、原生投影 culling 半径 >8px 数、原生半径中位/最大、中心严格归属四个256核心的点数（其余在512边界之外），以及将原生外接方形半径加16px tile余量后的宏块288潜在交叠候选数量。后者是保守候选统计，并非每像素 topK 真正有效贡献集；不能据此谎称精确必读列表。原生投影半径本身真实运行，可直接评估未经重设计移植的局部约束缺口。


| Window | radius>8 / valid | median/max px | four core counts | outside | conservative 288 square counts |
|---|---|---|---|---|---|
| smooth_0 | 272/277 | 52.0/397 | [64, 83, 56, 59] | 26 | [142, 145, 120, 125] |
| directional_0 | 270/280 | 160.0/16808 | [68, 65, 69, 68] | 18 | [196, 202, 188, 196] |
| metal_0 | 265/279 | 35.0/352 | [82, 64, 64, 60] | 18 | [156, 138, 122, 118] |
| complex_0 | 283/286 | 14.0/5509 | [67, 80, 62, 58] | 21 | [128, 135, 121, 112] |

**直接移植的 ABI 缺口：** G1 有1090/1122个有效原生投影半径超过8px（97.1%），smooth/metal/complex 的归属宏块分别有83/82/80个中心超过名义72配额，且各窗有18–26个位置在512范围外。不含边界共享和溢出记录的全窗总点数无法证明任何一个真实宏块 ≤2048B。高容量 smooth G4 甚至观察到 native 投影半径达到 int32 最大值 2147483647，说明原算法不具备本工程固定有界足迹。若在现有8px紧支撑红线内，72个半径8px圆盘不重叠的面积理论上也仅约22.1%完整256宏块；纯局部高斯不可能直接承担整个底场，必须另有解析底场或非局部机制，而后者需明确 ABI 决策。此几何面积计算不等价于对所有可能多模式表示的不可能性证明。

### R3 预注册决策

A-ready=3（smooth、metal-prepared、complex）；G1 相较 G3 的实际源物理损失和 veto 数有利条件满足3/3，但 G1 完整适用质量通过0/3（全4组也0/4）。**扩展条件未满足；停止同机理继续拟合，不执行 reserve G1–G4，不扫描量化/码率。** A-ready 已达3，因此原条件下也无需运行 reserve A-only；未删除 directional 或其他失败资产。决策数据见 `artifacts/gate_reports/adaptive_shared_r1_20261225/r3_gate_decision.json`，条件规则与任何评价之前记录的 provenance 一致。

## R5 — 逐级 Mip UV 余量补充（完成保守需求统计）

补充独立 ledger `artifacts/gate_reports/adaptive_shared_r1_20261225/r5_per_mip_uv_bound.json` SHA256 `dbcf299dd95ccee265672c8f9415276301bcaf3d861c0b64c338905048cc317a`。实际读取六场景几何（所有 mesh 恰一个 primitive），在同一严格材质集合逐级原生 mip w×h 上用 UV0 包围盒+两侧16个本级像素、真实 clamp/repeat/mirror 像素寻址；超域、缺失、非平凡 texcoord/transform 一律保守全覆盖。各 LOD 均计入；宏格含不足256的尾砖。CPU 4.06s，无删除或 resample。

- Bistro：20,868个全级宏格，1,261个在保守请求界外，其中 mip0 1,033、mip1 195、mip2 31、mip3 2，mip4及以下为0；base 1,033较先前1,045更保守，因为精确按原生像素寻址、包括端点并对缺失数据整图覆盖。
- Khronos5：A Beautiful Game 1,395个全级宏格，界外102（base88）；AntiqueCamera186、Helmet93、Lantern93、ToyCar29 共0界外。仍未测真实运行时 LOD/各向异性、geometry seam 请求及实际 mip pack，**安全可省略承诺为0**，不把估算加入精确重复节省。同源全幅九通道哈希+工程 descriptor 语义相等只是强候选，descriptor 采用现有工程量化/舍入字段，额外扩展纹理、emissive、实际产品过滤和原源精度尚不能由这份统计证明。
- 精确字面复用的8.76%不足以把整个场景推至0.025–0.050 bpp；以现有严格 Bistro 重复比例、8B 索引为示意，目标要求每个唯一负载平均约216–440B，而不是2040B。真实落盘、几何/容器/其他依赖还会增加成本，不能把这条估算当整体码率证书。
- 此第一轮未试近似原型复用，不能根据精确重复的低命中率否定未来具物理一致性的原型分解；也不能将精确重复上界、界外格和源 DDS 文件节省相加制造虚假收益。

## R4 / R6 / R7 / R8 — 按门禁未实施

| 阶段 | 状态 | 原因 |
|---|---|---|
| R0 | 已完成 | 研究隔离、协议和校验 |
| R1 | 已完成诊断 | 4/8 A+ 过，WFS仍阻塞，非数学不可达 |
| R2 | 已完成官方算法核验 | 实际源码/CUDA/优化；量化为作者前向 smoke，不是QAT/产品 |
| R3 | 已完成初始实验、门禁未通过 | 16组0过；局部性和名义预算也不符合直接移植 |
| R4 | 未实施 | R3未达到预注册门禁，不堆叠 M0–M5 或引入 DiffVG/PPTBF/Wang |
| R5 | 已完成本轮独立统计 | 精确复用/逐级UV保守统计；实际别名、冷请求和运行时Mip并未实现 |
| R6 | 未实施 | 无新表示完整 B 证据；未写实际 OEG packet、rANS、C++ 黄金解码/恶意流 |
| R7 | 未实施 | 无前置，未移植新 WGSL/四角镜像、GTX1650Ti 10ms/24MiB 未实测 |
| R8 | 未实施 | 无前置，未发16窗/留出/整景/真实体积产品证书 |

R4/R6/R7/R8 不是环境失灵，而是明确遵守失败停止条件。无产品包、真实新宏块字节或真实整景压缩率通过证据；只把实际 BC 页称为实际尾端数据，不拿它冒充 OEG packet。基线所有产品契约原样保留。

## 架构决策建议（不是继续盲试的授权）

1. **不推荐将作者全窗 Image-GS 单独作为 OEGPROC 主攻路线或直接移植。** 这次与 LN-R1 不同，是明确有位置自由度收益的官方显式图元验证；但源物理目标优势无法满足 G1/G2/G3，8倍容量仍不通过，且有真实8px局部性/记录分配缺口。仅将内容自适应位置保留为未来稀疏局部残差候选，须有一个固定新物理假设和独立可达性证据后才重启。否则只是换名重试。
2. **先解决画质可达性的架构根因，再谈压缩。** WFS 的原图自比较金属漏值、预处理改变确定性边界、BC/LEAN 之间有冲突；A+ 未解决，且 mud 原A过但高自由度物理损失优化损坏LEAN，说明现有代理损失的最小值不是达标的充分条件。先审视源材料物理语义与可保持的硬锁定结构，设计只基于原始物理数据的分项/约束式可达性验证；保持 Judge 不变，不猜其掩码，不改评测资产、不增加同一失败目标的步数。若工程原始参考与绝对合法约束本身需要变更，必须由用户明确做产品合同决策。
3. **保留多模式方向，但不能将一个全场稀疏图元当底场。** 无隐式全图读取的低阶物理底场 + 明确硬结构/边界记录 + 局部残差 + 已核查条件微结构先验，才可能覆盖平滑、确定性和随机分量。与旧 S0/S3 的真正新假设应是多物理属性硬边界结构本身一致表达/共享，而不是重新命名旧固定距离场或平滑掩盖接缝；只有源可达性和单个关键瓶颈证据清晰，再选择 DiffVG 等作者算法做一次独立可证伪验证。不能提前把所有模块试一遍。
4. **场景精确复用作辅助，不作主突破。** 保留直接索引候选，先证明实际 Mip/边界和冷访问成本；只有物理等价的近似原型可产生新增收益，需真实计费和独立验证。已有真实场景的精确复用份额不足以独立达成整景低码率。
5. 若用户坚持同时支持任意困难源材质、冻结质量、严格2048B冷读和0.025–0.050 bpp平均码率，当前证据不支持可行路线，不能承诺绝对达成。更值得讨论的产品红线调整是**质量不放宽、常见宏块维持2048B目标，对经证明不适用的困难内容提供显式可计费的可变码率逃生路径/高保真等级**，而不是现场降低 Judge 或隐性增读。若硬上限不可放宽，只能重新评估适用范围和平均码率目标；必须由用户确认，不能自动实施。

## 复现与审计入口

- `scripts/run_adaptive_aplus.py`（原工程 .venv，新的唯一 `--tag`；保存现有 ledger，不覆盖）。
- `artifacts/tmp_probes/adaptive_shared_r1_20261225/run_image_gs_author.py`、`run_author_suite.py --stage initial`（冻结环境与日志，已完成 runs 重用需哈希核验；重复实验要使用新隔离目录和预注册，不覆盖结果）。 `r2_provenance_and_r3_policy.json` 包含作者源码/依赖/编译指纹及原决策。
- `capture_r3_frozen_evidence.py --stage initial`、`audit_author_locality.py --stage initial` 为实际冻结输出重放和作者 native projection；结果已保存，不再重复覆写。
- `artifacts/gate_reports/adaptive_shared_r1_20261225/r5_exact_reuse.py` 和 `artifacts/tmp_probes/adaptive_shared_r1_20261225/r5_per_mip_uv_bound.py`，均CPU读原始场景，另开输出才可复跑。
- 完整训练/配置/源码 SHA/实际时间/硬件/原始输出在 `artifacts/tmp_probes/adaptive_shared_r1_20261225/igs_author_runs/<label>_<mode>/` 及 `igs_launch_logs/`。全部正式质量、频谱、结构、halo、真实尾端数据与决策账本在 `artifacts/gate_reports/adaptive_shared_r1_20261225/`。


## Final source and guardrails fingerprints

- Original full verify_guardrails: passed=true; source_errors=0; existing pending_algorithm_reviews=11 (not new approvals); production DLL ownership and original Python isolation passed; 42 static production files, 0 violations; Judge/BC seals and both DLL SHA unchanged. The non-escalated run was interrupted after no output; the normal authorized temporary isolation check independently completed successfully, with the exact final JSON stored below. This is not a product certificate.
- \`scripts/run_adaptive_aplus.py\`: \`3eb18bbc9b5622eed722dc74662a259ac368dc093802463507ad3338971a1dab\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/run_image_gs_author.py\`: \`31620ffe5794099ca061eb15499ba4e7a277dc55ae0b85ce7fb4fbed00e1041b\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/run_author_suite.py\`: \`b1e450c022f253e7328d860ddfe22973ffd9d86bf97642d182bb13dc619992d2\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/capture_r3_frozen_evidence.py\`: \`ae7e49f8f73a3dd05858adb7d63888ae221a10c7d340dba88757534fa33f1406\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/audit_author_locality.py\`: \`7c8bb707a8c987d590d39df4dddae9889f6327d375e00052f1f6267d1dd753c5\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/r3_reserve_a_controls.py\`: \`bcd9773656b0f4e6d031e099ee093aa8687b3a56bfea38e8a69909de85080305\`
- \`artifacts/tmp_probes/adaptive_shared_r1_20261225/r5_per_mip_uv_bound.py\`: \`9ad9e3d31f228474d940bff49bad69dd16e81c55ec012890d1329be770a826e0\`
- \`artifacts/gate_reports/adaptive_shared_r1_20261225/r5_exact_reuse.py\`: \`b9187d5ed10fd4d399a5266e28df36bccfee466d6fec059957bd807722f6ae75\`
- \`artifacts/gate_reports/adaptive_shared_r1_20261225/r3_gate_decision.json\`: \`66be2730cce7bd5a3ad2e7c0b2ee03af8bad16857ff08ac04a4507984973418b\`
- \`artifacts/gate_reports/adaptive_shared_r1_20261225/final_guardrails.json\`: \`7caf924303e45d3d91e16f1345209e33eaab57082ffee6667a208ec0dcdbed25\`
