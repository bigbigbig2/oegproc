# 阶段一：物理可达性与真实率失真基线（PH1-20261225，冻结协议）

**性质：独立诊断，不是产品 Gate B/C/D、不是新自适应编码器。** 用户已授权从主路线图阶段一开始。唯一主线 `master` 起点 `32a05eb02a85cc4b55c1d4f3bca21ce69389821d`，不另开分支。谨遵 [现行ABI](../ARCHITECTURE_AND_ABI_CONTRACT.md)、[研究协议](../RESEARCH_PROTOCOL.md) 与 [历史证据](../RESEARCH_HISTORY.md)。本阶段同时解决两个相互独立的问题：实际 BC 编码可达性与不同开发域材质的真实保真字节代价。即使独立离线 BC 可达，也不能自动替换封存实时尾段或开启产品 B。没有训练、网络设计或量化自适应产品搜索。

## 1. 封存与证据边界

- Judge V3 SHA256 `2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3`、现行实时 BC SHA256 `557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae`、原 V4 清单与 datasets、V4.1 独立参考 seal `9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827`（16 窗）保持。原 V4/V4.1 完整真实 A 对照 `v41_paired_full_a_controls.json` SHA `6453b6c44162027660d92db9140c4b8adc4b04468672051b8af7bd733087a311`、最终既有 A 决策 `59558b2eef7086b739e2886f351649d1f210320715ac66696600ba52bc005efa` 只读。原源和新源不混合、不删除失败窗。A1 新参考 16/16、封存尾段 A-ready 12/16 的已知结论仍有效。
- 旧架构的单网格潜码、Image-GS、F1 连续源校正和 V4.1 离散源校正均不重复；本阶段不把诊断参数改成产品预算。每个逻辑 256² 核对应平均 2,048 B/0.25 bpp、长期 205–410 B/0.025–0.05 bpp 均只作目标参考。
- 编码、候选包和固定全局策略先完整冻结并校验哈希，再由独立 evaluator 读同一原始参考、有效 UV 和真实补充诊断。不开 Judge 优化、来源名/坐标/评价 mask 特判，不按结果挑选超参或省去失败资产。保持原 GPU 互斥锁、计算设备 RTX5060 / 8GiB，原 .venv 不给本阶段装新依赖；额外轮子及编译仅保存在研究 artifacts 隔离目录。目标 GTX1650Ti 延迟/显存未测，所有诊断不能作为性能证书。

## 2. H1：成熟标准 BC 编码器的真实格式可达性

独立使用同一标准 BC7/BC5、相同原生 U8 九通道输入、真实 288² 宏块和 12×144² 页；验证原专有实时尾段是否是当前四个独立 veto 的足够根因，**不宣称数学格式上界**。原 A0/A1/现行封存 BC A2/A3 的旧 V4 和新 V4.1 结果均完整保留；新的独立编码器只对纠正物理源后的 V4.1 全16窗执行，旧 V4 作为已经实测的不变对照而非再次复制带源污染的实验。所有 16 窗均执行 A2 原 U8 与 A3 固定原 P1（Metal<=5置0，其他字节不变），不得删除困难者。

三项事前固定、全窗相同的标准 BC 候选：

| 编码方案 | Plane0 RGB/Aux BC7 | Plane1 XY BC5 | Plane2 AO/Rough/Metal BC7 |
|---|---|---|---|
| DX 全平面 | DirectXTex CPU 全模式 | DirectXTex CPU BC5 | DirectXTex CPU 全模式 |
| RGBCX/BC7ENC 全平面 | bc7enc 作者高质量线性码值 | rgbcx 作者 HQ | bc7enc 作者高质量线性码值 |
| H 固定物理组混合 | DirectXTex CPU 全模式 | rgbcx 作者 HQ | 同一源已真实封存 BC 的原 Plane2 |

H 是针对原独立因果分组已知 Normal 和 RGB 失败，而保留已有物理专护 ORM 的统一策略；不按资产、样本名、Judge 结果或单块裁判选择编码器，不是逐窗后验择优。原 BC shader 不修改。每个逻辑候选完整记录，若两个候选对同一 fixture 的完整 BC payload SHA 与 bytes 精确相同，允许复用同一独立结果，记录逻辑数量与真正不同结果数量。不把跨家族不同通过结果当已实现统一可编码产品。

来源固定：

- Microsoft [DirectXTex oct2024](https://github.com/microsoft/DirectXTex/releases/tag/oct2024)，MIT，commit `9260384a375e0b39e7b22c8c67fd0d060f0c948a`，官方 `texconv.exe` SHA `a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad` 与仓中先前使用 DDS 参考完全一致。实际 binary help 确认 `-nogpu -bc x -m 1 -dx10`，BC7 CPU 最大模式、BC5 CPU 固有默认。输入显式 R8G8B8A8_UNORM DX10 DDS、无改尺寸、无额外 mip、无 sRGB 转换；三平面映射与现行页完全一致。
- [Richard Geldreich bc7enc_rdo](https://github.com/richgel999/bc7enc_rdo) commit `b9438627eef73a1157e84201b6fa6eb2ffd6d9f0`，源码 ZIP SHA `e4b9328266568c8c345186bc246328b2dc6a248660b8c56d22e0771f00f83090`，选 MIT。未改作者算法，MSVC2022+OpenMP只做有界块并行，适配器搬运固定 4×4 RGBA/128bit，调用 `rgbcx::encode_bc5_hq(...,0,1,4,16,BC4_USE_ALL_MODES)`（作者支持0–32搜索半径，固定16不扫描），`bc7enc_compress_block_params_init_linear_weights`、最大 uber 4、partition 64、关闭估计 filterbank、原作者支持的模式，不声称该作者支持全部 BC7 模式。适配器与上游源码清单见 `artifacts/tmp_probes/adaptive_phase1_20261225/format/encoder_build_provenance.json`，实际 exe SHA `ff857c7671420c31ebb6ae0f8442413f161325184e10af91efc7673f461d4088`。
- 原有 `run_webgpu_bc_tail_batch(reference_bc_blocks=...,skip_tail_encode=True)` 真正上传完整标准 BC bytes、同一原版 WebGPU textureLoad，不使用替代手写压块代码或改封存 shader。Pillow 全 BC7 模式 CPU 解码和仓内已有 nvidia_turing BC5 软件公式独立对照硬件值。先用合成非平凡纹理做输入 DDS roundtrip、单独 144 page 与整全局块编码同字节、实际 GPU 全模式/BC5、Halo 等验证；若不一致必须标记测量/实现阻碍并修复对拍，不能据此否决架构。具体运输脚本 SHA、单位实测、编译源码 SHA 在完整真实 A 开始前单独冻结清单，不能看真实结果后改参数。

执行时保持 512² 原窗外扩边缘复制 16px、原整块 4×288² 及四子页坐标。可对同一全局 544² U8 平面固定编码一次，然后对齐 4×4 块切出各 144² 页，前提是独立页面编码逐字节对拍成立。每个模组 248832 B 真实 GPU BC 页（不是 OEG 包）。逐组以实际读取 BC bytes 获取 512² 核，原 Judge、去重 G5、O(2)、真实 Halo 全报告。硬件/软件对拍若不精确零差，记录实际误差与独立解码情况，绝不拿错误结果充当通过。固定所有源选择和输出文件后在独立评价阶段读取 Judge。最多 96 个逻辑独立方案/窗/预处理组合，实际因合法字节去重可能更少。

**H1 判据：** 分别报告每个固定政策的 16 窗 A-ready（raw/prep 实际完整质量任一项可达）、当前4失败窗分项，以及组合存在性诊断（跨族并集并非编码选择算法）。如果有独立标准字节可通过，证明该源、Judge 与格式条件下存在实际可达点；如果仍有失败，只否定本次政策/求解/源，不证明所有标准 BC 均数学不可达。无论结果，都不替换原 BC、不开产品 B；若考虑新尾段，必须另审实时质量/性能/ABI。

## 3. H2：开发域实际率失真保真代价

固定旧 Adaptive R2 事前标定的 `smooth_0/1/2`、`directional_0/1/2`、`metal_0/1/2`、`complex_0/1/2` 12 个 512² global 开发窗，各3个，同 MatSynth train corpus SHA 划分720 train/80 dev；不读取冻结16窗作为率模型开发数据，不注入新评测内容。当前完整复核80个历史 dev global 九通道缓存行、12/12历史原文件及 raw/P1 prep SHA；历史 selection SHA `a52671208192ee00d4a6b761b71d25866d29078c6ac03f408d78d3fa553fcaa9`、源审计 `2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988`。这些是开发样本，只具全UV有效的2D材质语义，没有真实3D接缝/反射夹具；明确标记未覆盖，不能替代产品评测。

复用成熟开源、实际字节而非简化模型：

- Esri [LERC](https://github.com/Esri/lerc) 官方 `pylerc 4.1.1`（tag v4.1.1 → `8b32de31d3b023454fd402b0c0460431ae5435a6`，Apache 2.0；发行二进制不声称逐字节由此源码重编），Windows 官方 wheel SHA `8aa86728a77f0a132d2ec549a17ca007cc4011304616f36e2337a072b077d7a0`，独立原 Lerc.dll SHA `10b119718fbd5c3f73c31c1284245642d77804c123d8b72443753cd567fe3b82`，原 wrapper SHA `f034b7f504334bcdaae856fd6936d7e837e397bfccf5593eac07ea84795ca3cb`。按官方最大编码误差（U8 codes）固定 e=0,1,2,4,8,16,32；RGB/NormalXY/AO/Rough前7通道联合，Metal/Aux联合严格无损（固定独立物理组）；无物理目标拟合，无导入考卷。
- 原仓 `zstandard 0.26.0 / libzstd 1.6.0`，level9整9通道无损作为成熟对照；各统一 packet 布局一致。非产品压缩后备流，不声称比神经方法优越，也不是最佳率失真数学下界。
- 原 P1 prep Metal<=5置0，其他场保持原值；真实参考始终原 raw9。全窗口统一 544 边缘复制，5×5 canonical bands [32,224,32,224,32]，每宏块的9个 region blob 独立完整复制随包，不依赖邻包或原源、不偷省共享边角；每scene4×8B真实索引，实际macro头、长度、两个blob、CRC及对齐全部落盘计入。冷取一个包计自身8B索引+实际主包，不能隐式读相邻；仅离线Python诊断解析，非 C++/WGSL 产品合成。按 512² 原生 core 四宏块实包总字节计算九通道总 bpp；重复信息成本不省略，未包含额外 Mip/场景几何等，因此不当整景证书。
- 诊断传输代码 `artifacts/tmp_probes/adaptive_phase1_20261225/rd/rd_packets.py` SHA `a1ffcdfc4fe9e230f8ec68b2f70b517585ac189fceb29874fc64b3a7d961ce40`；依赖账本 SHA `7ab51af94169f75de8054a3ac1d0a55942cd124894fa438fbe839bd9abdbb848`；合成独立解码和8/8恶意输入拒绝、LERC误差0/1/2/4/8/16/32及Metal/Aux0差、Zstd无损、跨宏块32px重叠字节0差单元账本 SHA `9c64bc29627e5bc0c423b8151564efc75fdb654018c3724b04b4027b057b31b4`。全部 12×8=96 个 scene包，384 个真实宏块，完整冻结并独立重新从包解码，记录所有长度/哈希、上下界误差和 Halo。合成实测是实现正确性而非画质。
- 对固定12个 dev 原图执行 A0–A3（现行封存 BC），每个已冻结 RD 包以前/后BC完整适用 Judge、真实GPU解码/软件差与 Halo 评价。若同一窗、同一预BC 4×288 字节完全一致（比如 e0 与Zstd、source A3），可复用独立实际 evaluation，记录精确去重和实际调用；不能凭预算或 Judge 事后选择候选。同原 raw 比，与 A-ready 条件分开报告。非 A-ready 的开发窗只能说明源/尾段额外局限；pre-BC 诊断足以分辨 representation error，但不能冒充 post-BC 通过。对每组报告**固定档中实际通过的最小测试率**、失败率、实际误差、所有异常，未找到时标记无已通过点；禁止外推通用必要率或统计平均替代一票否决。无需用更多误差档重复试探。

**H2 判据：** 所有实际包/选择预先固定、独立解析、证明真实字节和重叠；以同一参考、同一完整适用门记录至少一个真实保真点或明确有限失败，原 A-ready 全体与各材料类分别披露。0.25 bpp/长目标只作比较；这不是新自适应表示的证明。

## 4. 执行上界、产物与停止条件

源核验、官方二进制/上游作者源码、编译/单元/运输适配先完成，预注册本文件后才真实全量编码。固定独立假设 H1（编码容量）与 H2（实际本地率代价）绝不扫同机理额外参数。预计完整 CPU编码/真实 GPU独立评价 15–30 分钟（受实际设备/吞吐影响），证据及实际字节 <3 GiB；固定批次与超时，失败/中断留不完整账本。CUDA/WebGPU互斥锁；CPU RD独立并行，但不并发争用 GPU。在 `artifacts/tmp_probes/adaptive_phase1_20261225/{format,rd}` 保存源码/依赖/包、在 `artifacts/gate_reports/adaptive_phase1_20261225` 保存冻结指纹与独立评估；不修改原数据、Judge/BC、旧账本、主线算法及源注册。历史11项人工来源待查不冒充产品复核。完整结果追加本研究文档，更新唯一 [研究历史](../RESEARCH_HISTORY.md)，不再另开分支。若上述证据/实现条件不成立，停机归因；阶段一研究结束后提交下一方向决策，**不自动开始阶段二或新产品 B**。

---

# 阶段一实际结果（PH1-20261225，独立诊断完成）

上文为提交 `8232091d1f8a677ea7069cc03d064d2c08d36a9a` 的预注册原文；原始完整文件 SHA `26933e7389813be058821a8b7f2cac0721875e67749a1a1ddc395b08e720ae05` 已保存在 [冻结协议副本](../../artifacts/gate_reports/adaptive_phase1_20261225/preregistered_protocol.md)。源、候选族、切块、误差档和选择规则均按冻结协议，未按 Judge 结果二次调整。下文仅追加真实结果，**从未修改原生产 BC shader / Judge / source reference / ABI，也没有真实新 OEG 压缩产品**。

## H1：标准 BC 物理格式能力

| policy | A2 raw | A3 prep | Any A-ready | New vs sealed | Regression vs sealed |
|---|---:|---:|---:|---:|---:|
| sealed v4.1 | 9/16 | 12/16 | 12/16 | 0 | 0 |
| DX_full | 9/16 | 10/16 | 10/16 | 3 | 5 |
| RGB_full | 8/16 | 9/16 | 9/16 | 2 | 5 |
| H_DX_RGB_sealedORM | 12/16 | 15/16 | 15/16 | 3 | 0 |

固定统一 H 策略保留原专护 ORM，替换颜色 BC7 和法线 BC5 的成熟 CPU 参考，从原封存 A-ready 12/16 增加到 **15/16**，真实恢复 Mud、WFS、Vintage0，原12个通过窗没有退化。两套通用全平面编码虽恢复部分困难窗，但各自也使原5窗退化，实现质量不能仅由一般码值误差或更多模式保证。此固定混合为目前同格式可达性证据，不是实时替代方案；源定量比较只用于独立评价，不是编码选择。

四个原 A3 失败窗的真实关键指标：

| Window / metric | Original sealed A3 | Fixed H A3 | Threshold | Result |
|---|---:|---:|---:|---|
| mud_cracked_dry_03 / lean | 0.21754 | 0.06009 | <=0.160 | PASS |
| WetFloorSign_01_0 / lean | 0.18025 | 0.12188 | <=0.160 | PASS |
| vintage_radio_transceiver_0 / iou | 0.87218 | 0.92593 | >=0.880 | PASS |
| vintage0_reflection / o2_lab_de_p95 | 2.41910 | 1.46330 | <= 1.2 | FAIL |
| vintage0_reflection / o2_slope_mean_jump_p95 | 0.29047 | 0.13172 | <= 0.12 | FAIL |
| vintage0_reflection / o2_lean_cov_jump | 0.55131 | 0.17501 | <= 0.08 | FAIL |

实执行：108个不同成熟平面编码，96逻辑页组合因完全相同源码流去重后66组实际独立GPU结果，162个真实文件共718,426,368 B已逐个SHA核验，330/330 BC Halo，软硬件核心差0。官方DirectXTex CPU 全544 BC7 单平面壁钟中位13.727s（38个），rgbcx HQ BC5中位0.664s（16个）；这不是目标1650Ti实时尾段计时。DX prepared Plane0 实际mode7 22,409块（当前封存主要4/5/6），但未做逐模式因果消融，不能断言mode7本身造成通过。

电台0镜像缝的常规 Judge 与 Halo 已通过，但独立 O(2) 8 个实际样本的色差、斜率、协方差仍有三项 veto；幅度明显下降仍未达到门限。以上三个新增通过窗证明在**同真实 BC 格式、现有物理页布局**下存在实际编码字节使其通过，原封存编码器的质量是直接瓶颈之一，不能认为这些窗由 BC 格式容量数学决定。剩一窗此批固定方法未解决，不证明标准格式整体不可达。下一步若考虑尾段改进，应以现有成熟参照作为真实黄金，对各物理组和 O(2) 源切架做联合有界编码设计，禁止读取 Judge 缝采样去特判。CPU 参考速度不是目标卡运行时，V4.1 原封存 A-ready 依然 12/16，产品 B 严格不开放。

## H2：12 个固定开发窗实际独立包率失真

实际包96个，83,260,366 B，共384个独立宏块；独立真实封存BC/原Judge共87个不同pre字段与87个不同post字段，逻辑192个RD pre/post及48个A控制通过同字段逐字节去重，87×4真实宏块GPU压块。证据174个 NPY、348真实宏块软件解码逐值复核、435/435 Halo全部逐字节通过。当前开发A-ready 10/12; 固定真实包 pre/post完整适用品质 51/96 / 44/96; 至少一档实际 post品质达标 10/12; 其中 A-ready窗有达标点 10/10; 所有字节最小测试率 0.759766 bpp；真正过完整适用品质的最低已测率 2.766174 bpp；A-ready独立开发窗内最低已通过测试点 2.766174 bpp.

| profile | Actual bpp min / median / max | Pre pass | Post pass | Post pass in A-ready |
|---|---|---:|---:|---:|
| lerc_0 | 4.674 / 37.622 / 53.822 | 12/12 | 10/12 | 10/10 |
| lerc_1 | 3.957 / 40.402 / 56.957 | 9/12 | 8/12 | 8/10 |
| lerc_2 | 2.766 / 33.751 / 48.896 | 7/12 | 8/12 | 8/10 |
| lerc_4 | 1.926 / 27.536 / 41.031 | 7/12 | 5/12 | 5/10 |
| lerc_8 | 1.355 / 21.691 / 33.603 | 4/12 | 3/12 | 3/10 |
| lerc_16 | 0.901 / 16.416 / 26.683 | 0/12 | 0/12 | 0/10 |
| lerc_32 | 0.760 / 12.073 / 20.386 | 0/12 | 0/12 | 0/10 |
| zstd_0 | 3.585 / 37.824 / 62.407 | 12/12 | 10/12 | 10/10 |

| Window | A0/A1/A2/A3 | A-ready | Lowest fixed post pass profile | Actual bpp | Actual mean B/logical macro |
|---|---|---|---|---:|---:|
| smooth_0 | P/P/P/P | PASS | lerc_2 | 13.5092 | 110667.2 |
| smooth_1 | P/P/P/P | PASS | lerc_2 | 2.7662 | 22660.5 |
| smooth_2 | P/P/P/P | PASS | lerc_8 | 6.6882 | 54789.5 |
| directional_0 | P/P/F/F | FAIL | none | N/A | N/A |
| directional_1 | P/P/P/P | PASS | zstd_0 | 14.0342 | 114968.2 |
| directional_2 | F/P/F/P | PASS | lerc_4 | 41.0306 | 336122.8 |
| metal_0 | F/P/F/P | PASS | lerc_0 | 41.9073 | 343305.0 |
| metal_1 | F/P/F/P | PASS | lerc_8 | 20.1320 | 164921.8 |
| metal_2 | P/P/F/F | FAIL | none | N/A | N/A |
| complex_0 | P/P/P/P | PASS | lerc_8 | 22.7138 | 186071.5 |
| complex_1 | P/P/P/P | PASS | lerc_2 | 47.2948 | 387439.2 |
| complex_2 | P/P/P/P | PASS | lerc_4 | 38.8280 | 318079.0 |

| Group | A-ready | With any passing fixed post | Among A-ready | Lowest passing bpp in A-ready | Extreme e32 median coded bpp (not quality) |
|---|---:|---:|---:|---:|---:|
| smooth | 3/3 | 3/3 | 3/3 | 2.7662 | 0.7671 |
| directional | 2/3 | 2/3 | 2/2 | 14.0342 | 14.0171 |
| metal | 2/3 | 2/3 | 2/2 | 20.1320 | 12.7977 |
| complex | 3/3 | 3/3 | 3/3 | 22.7138 | 16.7390 |

上述数据只是 LERC+Zstd 及真分区帧的固定诊断范围，不是数学必要率或各种生成式表示的上界/下界。A-ready 不是实际包通过的充分条件；原封存 BC 控制失败的窗单列源/尾段问题，该窗的压缩失败不直接归为表示容量。开发域 2D 没有真实3D缝对、反射样本覆盖限定；所有实测率同时披露真实重复区和帧头，不能外推正式整景/目标硬件。

### 字节成本启示（纯现有实包分账，未追加候选）

- 96 个完整诊断包均未达到 0.25 bpp（与品质无关仅检查真实字节）；4×8 B 索引与每块固定 88 B 局部帧开销使每场景诊断包有 384 B framing（平均 96 B/块），长期目标平均 205–410 B/块时，诊断帧本身就占约 23–47%。这不是新 ABI 的合理头部，实际设计必须消除重复描述。
- 9,346,410 B 是实际重复 canonical region payload 已逐字节计费，不是新共享算法已经实现的节省。12/12 开发窗中，已有 7 窗的 Metal/Aux 两通道为全域常量，现行 LERC 诊断仍对这组使用重复 region header，约 0.107666 bpp（约882 B/块）：甚至单个常量通道组的通用帧成本就超过长期全通道目标。可见共享显式常量/材质轻头的必要性；不能把该诊断所需字节当成信息熵下界。
- 三个金属开发窗的 LERC Metal/Aux 严格无损分流实际为 5.6049–8.8221 bpp（未含其他七通道及 framing）；这是本通用分区编码器的真实代价，强烈支持明确编码确定性材质分区与复杂度分级方比复制密集图更有价值，但尚未证明哪种新表示达标。
- 简单与方向/金属/复杂类别的实测成本显著不同，支持场景级自适应预算的必要性；只是提高困难块允许上限远不足以达成最终平均率。要让大量普通块真正代价极低，必须先从场景/材质层级消除字段、结构和描述冗余，再研究生成丰富微结构；不能直接继续增加单一神经 latent、字典、BC 源校正或扫更高误差档。

## 阶段一决定（非产品签章）

两个固定研究问题均已完整执行、独立审计。实际标准格式可达 15/16 是相比既有封存尾段 12/16 的实质突破；剩余 O(2) 是明确独立瓶颈。原封存尾段和原 Judge 保持冻结，现有产品 B 仍不满足前置。H2 的实际保真率远非阶段平均 0.25 bpp 和长期 0.025–0.050 bpp；此处不能把诊断率当最低可能，也不能宣称全局低率目标已被否定。

推荐下一次会审：①保留 BC7/BC5 格式和物理页，按实际可达黄金对照制定**独立、版本化实时物理尾段及 O(2) 一致性**设计，不把成熟 CPU 压缩程序直接在线移植；需另行授权并真正测目标 GTX1650Ti。②按主路线图阶段二，先做真实场景/材质级常量、独立通道及结构原型共享的信息与真实字节账（含各级 Mip、索引、共享读取、例外与跨块重复成本）；新机制先独立无损/同物理品质证伪，之后才研究近似原型、统计生成和自适应组合。两问题可以作为独立设计议题，不将任何一个成功冒充另一项。没有启动阶段二、训练新模型或实现新产品包；下一阶段由用户审定。

## 结果与护栏证据 SHA-256

- [format_encoding_frozen.json](../../artifacts/gate_reports/adaptive_phase1_20261225/format_encoding_frozen.json) `5a287d7522cd0d3eeba5e9e4f4f41e81ae49027f2d1ed4b712a098d879792bf1`
- [format_quality.json](../../artifacts/gate_reports/adaptive_phase1_20261225/format_quality.json) `8fecf772af4f5a5bd4b2a6bf7c199ab824485526117ff7d128b18116ea967330`
- [format_decision.json](../../artifacts/gate_reports/adaptive_phase1_20261225/format_decision.json) `e2f34625d31328604b5edf93c3273ea35cdad91def221d50e8e7d47ab4cd5168`
- [format_independent_audit.json](../../artifacts/gate_reports/adaptive_phase1_20261225/format_independent_audit.json) `c53ee1d54197facc5ee0f124bf125c3832c46b9f9cf2aaa6bfc35f0220334fb7`
- [format_result_analysis.json](../../artifacts/gate_reports/adaptive_phase1_20261225/format_result_analysis.json) `9ac12c36418dd934de4e09781045e028917282162fbbf1cc886c28af39c661b1`
- [rd_quality_frozen_plan.json](../../artifacts/gate_reports/adaptive_phase1_20261225/rd_quality_frozen_plan.json) `011fa64eca8cefc2aa4371ef2fdba5559ac8935d0d04c06ca46edbe9f69c8ddb`
- [rd_quality.json](../../artifacts/gate_reports/adaptive_phase1_20261225/rd_quality.json) `cdf39371c556e3a2ebb42b8aab06d8413fa9c73d5596cac6c09459a9f58ce024`
- [rd_quality_independent_audit.json](../../artifacts/gate_reports/adaptive_phase1_20261225/rd_quality_independent_audit.json) `022e03e0b0c1fd811f102eb9c0bc25ea02096aed3af9b04ab973da93e9494b40`
- [rd_packet_cost_diagnostics.json](../../artifacts/gate_reports/adaptive_phase1_20261225/rd_packet_cost_diagnostics.json) `8f3a569d81b82072054152c3f9b941adaac96959854cf1d9b0c0497065f413c9`
- [phase1_final_guardrails.json](../../artifacts/gate_reports/adaptive_phase1_20261225/phase1_final_guardrails.json) `241dd9ff88fdfd04c0fe9bb718532550270cc0090ab5df992384d00ce017b8ed`
- [phase1_final_decision.json](../../artifacts/gate_reports/adaptive_phase1_20261225/phase1_final_decision.json) `d7a9c673d7286952f5b86bf8d29fcfe9220b572b3d94aa88534e86a62b40b44e`
- [preregistration.json](../../artifacts/gate_reports/adaptive_phase1_20261225/preregistration.json) `de9cd7ed1dbea1d26a93c017dff08b13e301017ea2df3d184f3d81eb7da06fd9`
- [preregistered_protocol.md](../../artifacts/gate_reports/adaptive_phase1_20261225/preregistered_protocol.md) `26933e7389813be058821a8b7f2cac0721875e67749a1a1ddc395b08e720ae05`
- [ledger.json](../../artifacts/tmp_probes/adaptive_phase1_20261225/rd/full12/ledger.json) `d2f0a31b5554686b90549c7df540ea8a4a98f81da407b59d740ec6b521ffe7c9`
- [independent_audit.json](../../artifacts/tmp_probes/adaptive_phase1_20261225/rd/full12/independent_audit.json) `caec794d58e005e650750ccdf2c7aadf7d826b616dae5e50926b696d67050cd1`
- [rd_packets.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/rd/rd_packets.py) `a1ffcdfc4fe9e230f8ec68b2f70b517585ac189fceb29874fc64b3a7d961ce40`
- [run_rd_quality.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/rd/run_rd_quality.py) `3bc7bc60f11d45654cbafe8cab566a49d55150b2ab584917d38f211c3f3478a5`
- [audit_rd_quality.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/rd/audit_rd_quality.py) `b8ec5481c2c8533bbe3c4cb648a719f2c396f788e45ec8fb81661dd431115dae`
- [format_transport.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/format/format_transport.py) `d646c43c631cf213246f792ead8f5d23e2c3761c898ea5afd2113a52e1e4d97c`
- [encode_real_format.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/format/encode_real_format.py) `b0fc3eab9fff2b34f0309c57e4bc674aaebe40bca2986ef89a4d640874ad2994`
- [evaluate_format.py](../../artifacts/tmp_probes/adaptive_phase1_20261225/format/evaluate_format.py) `d350f6f86a7be7509f16469316831082638d792be08250c95549864ae905b573`
- [unit_report.json](../../artifacts/tmp_probes/adaptive_phase1_20261225/format/unit_report.json) `8aabb25022a3a07534b926ec64a0844ba1f7621684f46622cea2d3c1f5460aa7`
- [encoder_build_provenance.json](../../artifacts/tmp_probes/adaptive_phase1_20261225/format/encoder_build_provenance.json) `1667c854e9885d9d785125ee06e57d3a778c96516998e5c472cbabbfc7aab740`

原整理快照的117个非重构代码/配置/冻结文件与59份旧账本逐字节核验一致；生产42路径静态扫描0违规，11项既有人工来源审查仍pending。新算法仅进入artifacts研究诊断，不登记为生产已批准实现。实际 H1 源CPU编码 UTC 2026-12-25T08:08:45.219321+00:00 – 2026-12-25T08:13:51.050757+00:00；H1 独立GPU/Judge UTC 2026-12-25T08:14:18.041409+00:00 – 2026-12-25T08:20:30.014589+00:00；H2 独立GPU/Judge UTC 2026-12-25T08:13:16.899118+00:00 – 2026-12-25T08:26:55.595001+00:00

---

# 阶段一补充协议（PH1-FU-20261225，2026-12-25 用户授权）

原 PH1 研究、冻结副本、文件 SHA 与结论保持不变。补充研究不启动新表示/训练/阶段二，不更改 V4/V4.1、原 WGSL、Judge、阈值、旧账本、输出格式或跨页合同。分别验证最后的 O(2) 跨切架物理可达性与成熟真实 WebGPU 同格式编码器能力。当前原封存产品 A-ready=12/16，原独立固定 H=15/16；冷读/整链/目标卡不能从尾段诊断推导。现有电脑 RTX 5060；GTX1650Ti 未连接，不能认证目标硬件。新生产尾段未授权替换。

## H3：由几何确定物理边界的有限标准 BC 候选联合选择（离线诊断）

- 历史 H 颜色 DX、法线 rgbcx、ORM 原封存恢复三窗；剩余镜像窗三项 O(2) veto。既有单物理组因果证据表明颜色与法线各自产生误差偏置，非 Halo；几何变换不一定轴向，不能翻 BC5 索引或复制两侧纹素。源两侧实际属性可不同，不强制纹素或统计完全相等。禁止重做离散源校正。
- 唯一新机制：冻结原 H、DX_full、RGB_full、原封存的相同 raw/prep 源真实 BC 页；候选每个颜色/法线 4×4 块分别按固定三标签（H对应块、另一成熟编码器、原封存）取值，重复标签保证同实际字节，ORM 永远 H。源编码入口仅取原始九通道字节、冻结 GEOM554 几何、原生尺寸/UV 原点/材质 ID 和已有标准 BC 候选原始字节，不访问评判器、采样、掩码或前次质量分数。使用现行 decode_geometry_pak 与 edge_samples 按0.5 pixel间距采样全部真实共享边，选择 det<0 的边，无此边时精确保留 H。整数五成双取最近 texel；A 侧固定4px间隔且半径≤8px圆形格点作邻域，B侧用 Tuv^T 反运输，超界丢弃，按 canonical 4×4 block 建立对；每个几何对应及邻域点计权，合并有向块对，同块两侧不能独立选择。坐标由几何而非裁判获得，不能用裁判缝采样或 patch 半径。固定全部16窗、raw及prep，无哈希/名称特判。
- 独立标准 BC 解码获得每候选16纹素。颜色使用线性光 RGB 和 Aux 的真实4×4平方源误差及4×4平均误差跨缝一致（不使用 Judge 特征）；法线按现有物理 XY→坡度空间计算源误差，包含一阶坡度与二阶未中心化矩，按对应原源坡度能量与 roughness^4 规范化。B→A 使用 F Tuv F（F=diag(1,-1)）；约束源差值误差而非属性相等。每节点 unary 为源拟合误差；pairwise 为平均误差/二阶矩跨缝差异平方，按几何邻域采样频次加权，两类损失取平均后等权。总 unary 不超过 H 的源拟合损失（独立数值容差），canonical节点标签全局唯一；非O(2)相关节点保留H。复用成熟 SciPy 1.18.1 HiGHS MILP，节点one-hot、pair相容边际约束；每plane 30s上限，只接受可证明最优且源目标严格下降的候选（平价保留H），否则记录并退回H。微型穷举、T正交运输、canonical页一致性单测；本离线选择不认证在线有界，选择/依赖映射额外成本不能隐藏。
- 全部32逻辑页组合先生成并冻结实际页、选择账本、脚本和SHA，之后独立用现有标准 BC 硬件 textureLoad 和完整冻结 Judge，比较H的A2/A3，记录变更块数、source unary/pair、标签、几何对应、优化状态、全部门及Halo。成功需固定策略16/16、原H通过15无回退且软硬件差0；部分恢复或未过按边界报告，不调整候选、阈值、几何采样、范围或物理归一。没有有界在线执行证明不得称产品A。

## H4：成熟 Intel ISPC WGSL 移植的真实实时可达性

- 固定 MIT 上游 hasenbanck/block_compression（Intel ISPC kernel → WGSL）commit 975d5fa163373f3d91d4be95a7b7a87c3802123a，ZIP SHA 168fc08ab3c66a5e09d6fe9af54c063973414f64a5bcf18c29aa65ceea0d6dc8，BC7 WGSL e3cdaf4e65ba5e9fb9607a0ef34de13b0b3da433f8cbbc747b3ca8481eafc6b1、BC5 WGSL 3d1147da938b80a1282df65e1849c08e75a0ec84aa3e30be44b5638e68b23f26。作者原算法和固定 preset，不重写，仅 transport / 原子页布局适配。显式 rgba8unorm；两固定策略分别 BC7 P0 全 RGBA 作者 alpha_basic 或 alpha_ultrafast、P1 原默认 BC5、P2 原封存 ORM。synthetic 544 whole vs 16 个144独立页和真实硬件读取已通过（synthetic.json e2a58302ee9c5e015a0b5f73a0e549e81e07f204286a1a9526c3eb77f1e4a634），只验证入口与传输，不判真实品质。
- 真实16窗 × raw/prep × 两固定策略=64逻辑标准页组合。先构建、保存并SHA冻结全部真实候选；之后独立使用原textureLoad与完整Judge；同一策略完整评价所有窗，不按样本选preset。记录真实BC mode、字节数、实际页一致、硬件精确与全部veto；旧H、原尾段对照。目标无回退且16/16；仅允许两固定preset，不按样本扫参数。
- GPU timestamp-query 实测真实输入每宏块4页P0+P1编码 P50/P95（固定24轮/3热身）；P2未合并则分别披露，不能把P0/P1当完整尾段；记录编译耗时、不含上传、真实GPU设备和实际工作集（静态字节明确非驱动峰值），与原3平面封存对照。目标卡不可得，不伪造数据或推算通过。若两preset不能兼顾品质与实际实时预算，按本实现和配置限定否定；无同构整链及GTX1650Ti证据不得宣称产品A/B通过。

执行：在 artifacts/tmp_probes/adaptive_phase1_followup_20261225 与 artifacts/gate_reports/adaptive_phase1_followup_20261225 隔离本轮，原证据不变，GPU mutex串行；冻结协议SHA/提交和两个机制的源码/参数/单测后执行真实候选生成，候选全部冻结后独立评价。预计15–35 min、额外≤2 GiB；每浏览器操作固定超时，MILP每plane 30s，记录失败/停止及未测范围。两项不同机制均未达目标即停机复审；不启动阶段二、不改产品门或源参考、不推远程。


---

# 阶段一补充实际结果（PH1-FU-20261225）

上文补充协议在 master 提交 d16c441cad4eef0b0dbe6d77ef392eac7b32f9d4 冻结，独立[协议副本](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/preregistered_followup_protocol.md) SHA 0eefb80f5fbbccbc91e09772922d83e3cb36effd368324be179c8ab76f5f8e61。原 PH1 报告（b3229e7c28d70636672b8e026acd79e7756ea1af）保持为本文件逐字节前缀；原 PH1 决策、其源码、有效证据和产品 A=12/16 不变。没有启动阶段二、训练、新码流或替换封存 BC。融合 L0–L3 分层物理材质场纳入主 [架构与 ABI](../ARCHITECTURE_AND_ABI_CONTRACT.md) 及 [路线图](../MASTER_EXECUTION_PLAN.md)，不另开分支/平行路线图。

## H3：源几何驱动的联合物理候选选择

已执行原几何独立采样、真实候选标准 BC 块选择和独立物理验收；同一规则覆盖全部16窗的 raw/prep，无利用评判采样坐标、掩码以及评判分数，所有原 ORM 平面保持字节一致。源算法使用 SciPy 1.18.1 / HiGHS MILP，12个独立三节点穷举微型问题与线性运输/重叠字节单元通过；实际12次有镜像几何的 plane×控制求解 status 0 / gap 0（最慢0.516 s，仅离线），其余13窗精确保留 H。独立验证32个页组合、512实际144页、557,568 canonical 4×4 块位置（每位置3平面）、105,984重复页位置逐字节相同。所有候选都来自已冻结成熟 BC 实际字节，非自编近似 BC。选择不具在线有界证明，求解最优只在当前有限候选、物理代理目标和邻域内成立，不证明标准格式界限。

| 窗口（raw/prep源一致，仅列一组） | 反射几何采样 / 节点 / 边 | 改变 canonical P0/P1 块 | 源联合目标 P0/P1相对下降 |
|---|---:|---:|---:|
| old_drill_press_0_reflection | 1768 / 737 / 2345 | 554 / 28 | 42.3% / 30.5% |
| vintage_radio_transceiver_0_reflection | 37 / 45 / 92 | 36 / 31 | 60.3% / 31.7% |
| vintage_radio_transceiver_1_reflection | 173 / 95 / 262 | 78 / 61 | 33.9% / 38.5% |

实际 H3 A2=12/16，A3=15/16，A-ready=15/16，与 H 通过集合一致（新增0，退化0）；32逻辑候选实际22个不同整窗 GPU textureLoad+完整 Judge，独立核验54文件实例、239,475,456 B，110/110 Halo，软件/硬件最大差0。

| 最后电台镜像缝（prepared A3） | 原固定 H | H3 | 门限 | 结果 |
|---|---:|---:|---:|---:|
| O(2) Lab 色差 p95 | 1.4633 | 2.2341 | ≤1.20 | FAIL |
| O(2) 坡度均值 p95 | 0.13172 | 0.14401 | ≤0.12 | FAIL |
| O(2) LEAN 协方差 | 0.17501 | 0.05776 | ≤0.08 | PASS（新增该单项通过） |
| O(2) 结构各向异性 | 0.03814 | 0.01419 | ≤0.10 | PASS |

完整 Judge 与 Halo 通过，但两项独立 O(2) veto 尚在。源物理联合目标大幅改善不保证独立完整品质：当前有限块候选与几何邻域代理使二阶矩一致性显著改善，而颜色/均值失真仍大。不得用优化器最优或单项 LEAN 通过冒充完整通过，按预注册停止该机制，不修改采样、阈值或选择规则。原独立固定 H 仍为较好的总体基线，H3 仅提供几何驱动方向的部分因果证据。

H3 实际证据（SHA-256）：

- [source_frozen.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/source_frozen.json) 0598b883ef849a7bd31543c5af14cf5027c056f71866ec8b3189f9eed19986d6
- [implementation_frozen.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/implementation_frozen.json) 1cd1adc3746360aa8db5bec17d4115a112d277decab643cb28d9a0c1747c54f6；[synthetic.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/synthetic.json) c8b0bc86d01578ef5a3285206723088a4fa2317b1710a2f8828abf34b0d0c53a
- [geometry_independent_audit.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/geometry_independent_audit.json) 8b8950a49c416b3d301bf60aae6c69eee6a505d052743e17feba5824f95e7fa3
- [quality.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/quality.json) 0d43238497d855583c4697048ffe89bb814c53615efe4fcb4dbbffef0e22abfa
- [independent_audit.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/independent_audit.json) 4d715d4442685ca20542400fc70fbdf2a945f2b05d641d9936ef71c93cf4d0e5
- [decision.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/o2/decision.json) c6525c67f973458d3b6fde97de33b756ea8da58d7ad069770bf822891b813c06
- [source_h3.py](../../artifacts/tmp_probes/adaptive_phase1_followup_20261225/o2/source_h3.py) f68859e3a7dfbc1cdafef9f9fd46f58b5d1a3e4c83eb0fb1f3dfd9c373b6618b；[evaluate_o2.py](../../artifacts/tmp_probes/adaptive_phase1_followup_20261225/o2_validation/evaluate_o2.py) ef2462a90203f4bd9a6e578832b653ade18f8c4cb7f40f170d178b6d35cc2e1b

## H4：成熟 WGSL GPU 编码（两固定 preset）

复用 [hasenbanck/block_compression](https://github.com/hasenbanck/block_compression/tree/975d5fa163373f3d91d4be95a7b7a87c3802123a) MIT 的真实 Intel ISPC kernel WGSL 移植，保留原始 BC7/BC5 shader 未做算法简化。合成前置验证48个独立页与全域切片字节一致，两组合10/10 Halo、九通道软件/硬件0差。实际全16窗32源控制的两方案64逻辑候选先冻结，之后44个不同真实GPU输出完整 Judge（严格相同实际 BC 字节去重）；768个真实独立物理页对544全域切片逐字节相同，220/220 Halo、软件/硬件0差异，116证据文件680,496,780B独立复核。原封存 ORM 保持字节一致，128个原封存宏块重跑输出与旧实际页 SHA 一致。

| 固定策略 | A2 raw | A3 prep | A-ready | 相对原封存12 | 相对固定 H 15 |
|---|---:|---:|---:|---|---|
| 原封存 | 9/16 | 12/16 | 12/16 | 基线 | — |
| 原离线 H | 12/16 | 15/16 | 15/16 | +3，零退化 | 基线 |
| H3 几何选择 | 12/16 | 15/16 | 15/16 | +3，零退化 | +0，零退化 |
| H4 alpha_basic | 10/16 | 13/16 | 13/16 | +1，零退化 | +0，退化2 |
| H4 alpha_ultrafast | 10/16 | 13/16 | 13/16 | +1，零退化 | +0，退化2 |

两 H4 策略均新增 vintage_radio_transceiver_0 相对原封存通过，但相比 H 均回退 Mud、WFS，剩余 radio0_reflection 仍有3个 O(2) veto（普通 Judge 与 Halo 无 veto）：basic 色差1.2173、ultrafast 2.2809（门限1.20），两者坡度0.29047（门限0.12）、LEAN协方差0.55131（门限0.08）。不能因色差接近阈值或在不同策略中选单项较优即修改规则、按窗口混搭或宣称过门。

真实设备 RTX 5060（driver 581.80，8151 MiB），WebGPU adapter Blackwell，底层 WebGPU API 未直接暴露，不能把 WebGL D3D11 renderer 当成 WebGPU 后端证据。每宏块4页，P0/P1合计8个独立 dispatch，每组24轮含3热身；raw/prep两平面严格相同源码值才复用。原三平面封存重跑128真实宏块比较；时间均为 GPU timestamp-query 的编码部分，不含上传、读回和源生成。

| 编码策略 | 真实宏块 | P50范围 ms（跨宏块） | P50中位 ms | P95范围 ms | 范围 |
|---|---:|---:|---:|---:|---|
| 原封存 RTX | 128 | 0.162304–0.194944 | 0.192896 | 0.165120–0.204960 | 全三平面 |
| H4 alpha_basic RTX | 64 | 3.834688–4.122400 | 3.991152 | 4.081792–4.329888 | 仅P0/P1 |
| H4 alpha_ultrafast RTX | 64 | 0.323584–0.349920 | 0.347088 | 0.324832–0.352288 | 仅P0/P1 |

原目标尾段 P50≤0.8ms/P95≤1ms 在 GTX1650Ti 上；basic 两平面在 RTX 已超该值，ultrafast 时间可参考但完整三平面、真实材质合成、C++同构、实际驱动瞬态峰值、目标 GTX1650Ti 均未验收。真实四窗批逻辑显式分配37,972,288B（不是单请求工作集）；单宏块两平面显式资源约829,872B（非驱动/整个链峰值）。不能据此认证整链≤10ms、瞬态≤24MiB 或冷读上限。H4 两固定 preset 未达到品质及实时联合条件，依预注册停机，不替换 H 或原生产尾段，不扩大成对所有 GPU BC 编码器的否定。

H4 实际证据（SHA-256）：

- [synthetic.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/synthetic.json) e2a58302ee9c5e015a0b5f73a0e549e81e07f204286a1a9526c3eb77f1e4a634
- [h4_code_freeze.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/h4_code_freeze.json) 428d87574a3a1cb53a40d6953bf7891f79039cae01ff72d333916c14b797c306
- [h4_encoding_frozen.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/h4_encoding_frozen.json) 54376d0eac495d4b819988123a3a45e97747aa34c0d7265cdde1b2eb50c895c2
- [h4_quality.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/h4_quality.json) 4423025733179e4aa9923a186ef855f3619cd9affb96089377377a30bcd72bf8
- [h4_independent_audit.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/h4_independent_audit.json) e86d5fcd39cc471b4b247f4591fd1ea013fb68382eb97b3fe652dfba7262300c
- [h4_decision.json](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/wgpu/h4_decision.json) 95e07890db880faefaf8e5ce04900e2c66dea0d177cc462573e1b8c43662b31a

## 补充阶段一最终决策

**授权的研究已完整执行，产品物理 A 仍未通过。** 两独立补充机制均没有达到预注册16/16且零回退目标：H3证实有限源几何联合选择可改善部分 O(2) 物理矩，但完整门不成立；H4证实可复用 WGSL 的同格式硬件运输和实际 GPU 速度，但固定配置不维持 H 品质。原最佳固定 H 仍15/16，原封存仍12/16，产品 B 不开放。不按考卷再扫同机制、源校正、候选混搭或阈值调整。原阶段一 H2 的真实RD结论不变。

合计补充96逻辑标准BC结果、66实际不同GPU完整Judge结果，330/330 Halo，170文件实例919,972,236 B独立审计，均非 OEG 存储包；H3实际评价 UTC 08:47:03–08:51:20；H4 编码 UTC 08:47:06–08:49:00、独立评判08:49:18–08:55:34。复核117旧非重构跟踪文件、59原始账本及 PH1证据SHA，生产42路径0违规，11项既存人工来源审查仍 pending，原BC/Judge、源参考全部未改。

建议会审：将**独立表示研究**与产品物理尾段研发分开，不放开品质原则。继续阶段二需用户授权，独立以固定真实源、逐属性常量/共享、跨通道因子分解为首要机制，明确独立 pre/post 物理和原 H 诊断对照、同品质真实计费；产品 B 仍禁止。实时尾段保留同格式成熟参考，未来如提出与本次有限候选不同、可证伪的机制，先约定可用目标 GTX1650Ti 与完整链验证路径，不因新压缩研究而隐去这项产品门。无 Stage2、无训练、无新ABI、无新生产尾段。

[补充最终决策](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/followup_final_decision.json) SHA 8d5d213c6a3c3f5cd78b9243d68571a2d336e025cfcb83d403b14f375ef2020c；[最终护栏](../../artifacts/gate_reports/adaptive_phase1_followup_20261225/followup_final_guardrails.json) SHA 241dd9ff88fdfd04c0fe9bb718532550270cc0090ab5df992384d00ce017b8ed。
