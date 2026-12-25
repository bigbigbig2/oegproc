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

## R3 — 同名义预算表示能力（先记录协议；正在运行初始四类对照）

`run_author_suite.py --stage initial` 运行 smooth_0、directional_0、metal_0、complex_0，每个在全部四个候选完成后独立使用原物理目标、真实 sealed BC 和完整适用 Judge 及补充指标。G1/G2 288（每宏块平均72）图元，G3 332（固定位置，平均83，省去2×12bit位置），G4 2304（平均576）图元。头及索引64 B + 量化元数据112 B + 物理矩128 B =304 B。G1 72×24+304=2032 B；G2 相同点数固定位置实际名义 72×21+304=1816 B；G3 83×21+304=2047 B；G4 576×24+304=14128 B。全部是 whole-window 容量诊断，连续属性未序列化、支撑未限制为8px，更不是每块实际包。G4 不属于产品码率。

R3 扩大条件预先写入 provenance：初始窗至少 3 个原图或预处理 BC 控制 A-ready 且 G1 相较同名义预算 G3，真实 post-BC 源物理目标更低、独立 Judge 不增加 veto 数；至少 1 个 A-ready G1 全部适用质量门禁通过。否则停止同机理盲目扩展；A-ready 不足时可仅核对八个固定 reserve 的 A 控制，不能将其作为 G 候选自选或调参。不存在 3D seam fixture 的训练域窗口不能替代真实四试金石 B。本记录最终结论待四类全部独立评估。

## R5 — 实际场景精确复用（完成独立统计，非产品共享码流）

`artifacts/gate_reports/adaptive_shared_r1_20261225/r5_exact_reuse.json` SHA256 `8e39fa9684e6edfe7efaf8a8ed0211364ace6929b442c84a9598f6e0a72b94b3`，源统计脚本同目录 `r5_exact_reuse.py`。UTC 04:06:41–04:17:03（10m21s）。真实 glTF 材质加载器 canonical 九场、严格同原生尺寸/采样语义/UV transform、完整 288 含16 Halo、SHA 精确比对；D4 变换候选应用法线 XY O(2) 符号/方向变换，再对候选完整九场逐字节重验；不是相似度特征推测。

| 场景 | 严格宏块 | 字面重复（base mip） | D4 新增 | 整幅九场+语义重复 |
|---|---:|---:|---:|---:|
| Khronos5 合计 | 1,232 | 6（ABeautifulGame） | 0 | 0 |
| Bistro | 14,412 | 1,262（8.76%） | 0 | 10个重复整材质，共625个宏块 |

Bistro 使用254个材质；严格覆盖213个，另41个严格分析之外（9混合原生尺寸、15未著纹理、16不足完整256网格、1 material212：1024原图 + 2048 emissive 导致当前 loader canonical 扩张；明确排除，不偷换原生尺寸）。所有 D4 可疑类重验 88 个完整代表后无额外重复。Bistro 14,412 个基准索引共 115,296 B；若原来每请求 8B 索引+2040B 负载并能让重复者直接指向同一负载，gross 上界 1,262×2040=2,574,480 B（约2.455 MiB），严格覆盖 texel 的名义 0.25 bpp 降为约0.228194 bpp，尚未扣新格式、共享例外等实际成本。直接 offset 的每次真正冷请求仍需要自身索引+目标负载；未实现共享格式、缓存或量化，所以未实测冷读缩减。长目标 0.025–0.050 bpp 对应全体平均约205–410 B/宏块，精确重复远不足单独达成。

Bistro 338 个唯一 image index 中331个编码内容，重复引用221个本来共享 index；编码源重复39,148,060 B 是源资产层指标，不是 OEG 压缩收益。UV base bbox+16 像素保守覆盖诊断：Bistro 1,045、ABeautifulGame 88 个宏块未覆盖，但未完成实际多 Mip/过滤链安全证明，**禁止据此删除**。整幅 canonical 九场+语义完全哈希一致的625个重复宏块相对可行；实际产品 Mip 与其他非九场材质附属数据还须验证。单宏块 base-mip 重复也不等于全链 Mip 安全。
