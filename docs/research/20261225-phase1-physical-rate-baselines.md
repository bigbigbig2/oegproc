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
