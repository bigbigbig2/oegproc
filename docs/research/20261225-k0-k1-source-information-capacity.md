# K0–K1：源真值、信息可替代性与真实场景容量

## 预注册协议（2026-12-25；待执行）

用户已批准当前 K0/K1 独立研究。基线 master 12936192787ba60efe66f725e468368a10baf40e。仅 K0 来源/评价范围审计、K1 信息容量及来源/结构的可替代性研究；不改变生产合同、冻结原始 V4/V4.1、Judge、loader、ABI、BC、A/B产品门。K2/K3/K4、大规模训练、生产 GPU 或新架构均未获本轮授权。不启动新 BC；完整适用 Pre 独立评价，Post-BC、3D O(2)、真实生产 Mip/GPU 明确未新认证。所有固定规则在新品质结果之前冻结；任何超出协议变更需独立审查，不能按 Judge 选编码或修改指标。

## K0：物理来源真值 / 评判可达范围

问题：已有两个 MatSynth 同名原始 Tar normal_dx 标签与官方 GL/DX 实际方向矛盾是否能在独立来源重复观察？不更改原始训练、开发、留出或冻结数据。核对冻结 loader、源转换、A0–A3 既有实证、Judge/补充诊断对 Aux、透明、扩展、Mip 与真实几何缝的覆盖，区分物理真值与评测/输出可达性。K0 不替代独立 K3。

- 两已核实的 acg_metal_walkway_004、acg_solar_panel_004 官方配对作为已知检查，重核原证据 SHA、不算新独立样本；跟踪原Tar的真实normal PNG、官方zip/API元数据、文件和许可。
- 新增有限4个样本（四个 train Tar 各一个，最多考虑每tar前三候选）；只按原metadata名称 acg_ 与可明确解析的 ambientCG 官方ID、既有开发/冻结评测和先前两个已核实案例剔除规则、固定 SHA256('K0-NORMAL-V1|'+canonical_name) 排序决定候选。先固定各tar前三名单并保存，最多试前三片，按序选取官方可合法获取同一1K-PNG版本 GL 与 DX 配对的第一个；官方不可获取/同版不对应记拒绝，禁止依照相关性/结果替换；无可用列未测。训练材质不成为 K1 bank 或训练数据更新。
- 官方源获取仅从作者/ambientCG API与官方资源链接，不下载其他区域或权重；许可和文件身份先核。复制至新隔离目录、总下载预算200 MB，CPU-only，网络/来源障碍照实记录。复用SGF保存的 acquire_verify/audit_handedness/audit_alignment 的固定读取、OpenCV IMREAD_UNCHANGED、原16-bit源及1K→512 AREA/round8规则；原GL/DX R/B相等且G互补±1个16bit码为必要控制；记录R/G/B的 Pearson/RMSE，X相关>0.8、Y与一方向绝对相关≥.8且另一方向相反、偏好RMSE比≥2才给该窗方向证据；低变化/版本歧义/未对齐＝不确定。无旋转/翻转/搜索最优对齐。原 loader 255-G 的实际转换路径独立比对，仅可提出新源版本建议，不自动翻转。
- 复核旧A0/A1/A2/A3必需文件/哈希以及原产品/独立H证据。对所有适用限制明确报告源自比较、预处理、BC误差的历史归因，原参考及Judge不变。
- 决策：独立来源确认可确定其方向，若来源不一致仅标记有证据的样本/需要隔离的族，不外推全库。缺源不等于正确。有实证可以提出独立修正版评审但不实施。预计5–12min CPU+网络，峰值约0.5GB，200MB新增下载硬限；仅如来源障碍不启动额外搜索/规模。

## K1：跨源完整材质的可替代性 / 私有信息成本 / 整景覆盖

根本假设：存在足够比例的真实材质，可以从另一独立材质的已有信息直接替代或廉价修正。本次是全9、真实不同材质绑定、原生512窗的**有限有向接受矩阵和实际条件残差账本**，非旧 MIR（同源相位/锚点）、H6（通道低秩）、H7（粗原型）或SGF（精确块）同机制重跑。不重新调参/训练，不声称所有作者不可替代；互不接受也不证明不存在第三个合格代表。

### K1a 六景真实分布及保真传输基准

冻结 PH2 canonical_physical_census 与 H5 scene_plan / encoding_frozen / independent_audit 以及 SGF 作者closure现有码流；基于全部六景276材质，共同显示逻辑面积按实际原生尺寸逐材质计（不同属性采样/UV格不齐另列，绝不把共同显示格等同任意属性独立原生纹素）。逐全9联合计算所有材质与256逻辑核常量/非恒定、严格halo可知、原生共格/非齐、透明语义、场景占比，边缘实际面积计。实际现有 H5 及 SGF 源保存包做SHA、大小、头/索引/引用/共享及现有作者Mip账本独立核验；源RGBA transport数字与合格九通道码率区分。真实整景实际源包保留为高成本保真回退成本，不等于 Post 产品门或新生产编码。

### K1b 真实样本与冻结选择

- 新样本使用同六个真实场景的 native共同采样、共格/尺寸≥512，可由现canonical loader以原尺寸抽取的完整512²非重叠内部窗口，UV/尺寸不齐、余边、<512、无法确认的源独立未测桶；禁止缩放补齐。Bistro 及非Bistro 5景分别报告实际覆盖与面积权重。真实源样本并非整景认证，MatSynth方向情况未知不作为本次donor。
- 固定12目标：非Bistro 5景各一；Bistro 7，按预定义原材料属性分层（Aux=opacity 2，非opacity且六个物理字段组中非恒定组≤2 取2，非opacity且>2取3），每目标不同材质；若不足记录空缺，余量按固定hash顺序取其他Bistro符合且未选材质，保留分层不足信息。对 eligible 完整512窗口，以 sha256('K1-TARGET-V1|'+scene_relative_path+'|'+material_index+'|'+y+'|'+x) 升序挑选；选到同材质时剔除重复后取下一。源侧信息仅来自冻结 canonical census；记录全集窗口/实际面积、未覆盖部分、全部候选选择/排除。是确定性分层诊断，不宣称抽样无偏总体估计。
- 固定8个独立donor：Bistro同三层各2；ABeautifulGame和AntiqueCamera各1（目标材料不参与bank）；只选不同材质绑定、排除目标与donor共有的实际源图身份/SHA及重复材质来源；不足在相同源侧约束内按 hash 的其余未选Bistro或非Bistro候选补足，否则记缺失。donor哈希seed K1-DONOR-V1；不得使用Judge或相似度结果替换、扩充bank。记录逐样本源资产/绑定/实际图片SHA、坐标、源raw9 U8、P1准备SHA、尺寸；生产参考与数据不修改。对于语义/源有疑点的样本必须记录，不默认为真值。
- 用现有 glTF loader 与 verify_h5.scene_entry/sample_quant 物理值映射（只对已预定原生切片使用，不改变 loader / canonical mapping），RGB、Normal XY、AO/R/M/Aux，沿历史 U8 对照与固定 P1 Metallic<=5 清零；Raw、P1均独立评价，P1是历史固定源诊断而非全库物理数据修复。原作者source和baked区分；作者图不存在不反推可逆性。

### K1c 免费Oracle、付费与强基线

在任何新的 Judge 结果之前锁定8donor bank、源侧选择及全部实际付费包/输入SHA。源侧只计算9通道均值、标准差、水平/垂直有限差分均方能量的固定特征，bank per-feature 标准化（零方差正地板，明示实现；固定最小标准化L2，平局按ID），选择一个最近donor每target。任何源侧特征不读取评测掩码、结果或阈值，无按结果重新找donor/优化。

1. 免费全9 donor原样替代 12×8 矩阵——最多96组完整适用Pre；Raw及P1自检逐target，Aux exact另记；只解释有限候选接受情况，不决定合法包。此为二维512窗全active、pairs/mirror缺席取不可适用，不报告真实几何缝/Halo/BC硬件。M/opacity来源不同标记。
2. 付费 bank donor各实际AMF exact_best（仅调用成熟 exact菜单 constant/Zstd/Esri LERC/官方 CharLS，复用已有实现和原版独立对拍证据）。依据唯一已冻结source-only选定donor，使用既有 h6_h8 signed-int16 LERC 残差在7通道固定 e8，M/A exact，另做 e0 全字段精确验证/真实付费对照，无增加档位。
3. 直接强对照：同规范区域真实 LERC direct e8 / M/A exact，AMF exact_best 同7/全9真实包。可以用 exact_best 的真实成熟菜单而非自行写复杂压缩算法。直接e8 与残差同约束相比较，失败不计作同品质替代；若二者均过门比较完整实际字节，另列e0和真实最大误差。固定完所有包以后才独立解码和Judge；按同门及固定样本统计、不按Judge选生产模式。
4. 每样本复用已有25 canonical regions、4独立288×288请求、CRC/边界/index、乱序/重复/规范Halo、实际字节读取/最大依赖。仅新封套/索引等胶水自研，使用已复用的成熟算法与现有区域函数，绝非替换生产ABI，封套要自描述/独立真值free解码。512样本外侧使用原研究固定edge clamp，只证明该窗口内部重叠/外侧诊断，不冒充真实全场景邻接。Bank实际文件、每个引用、索引、头、对齐、CRC、残差记录全部计算，活跃bank唯一项完整付费+全8 bank及已拥有donor条件成本分别列（后者仅诊断，不假定实际场景已拥有）。真实完整文件长度、SHA、读取范围。
5. 复用 phase2 mip_chain/encode_mip/decode_mip 的12矩浮点诊断Mip侧车（对真实解码的目标各候选按既有fixed chain，索引/长度/CRC等真计，能独立解析验证），与真实作者Mip账本严格区分；仅诊断，不作为实际标准BC生产Mip。若未实现/未测如实写，实际含Mip证据与base各自报告；不得以丢Mip/漏bank获得声称的产品率。
6. Judge唯一隔离入口 scripts.run_gate2_p0.evaluate / maps_from_float，固定完整适用品质，Evaluator不产生编码参数。文件与源哈希核对，actual pack independent reader；独立复审费用和结果。无真实seam pairs不能冒称G5/O(2)覆盖，无硬件/BC不能宣称Post或product。

### K1d 预注册有限决策与停止

- 免费原样替代至少2目标且覆盖≥2明确分层只是有限存在信号；零边/单向边均非等价关系，不能否定一切生成/变换后共享。自检异常归因source/metric，另列适用范围。
- 比较同门直接LERC e8及AMF exact_best、同源e0成本，若同门且活跃bank全付后净节省≥20%、覆盖足够，可形成下一问题；无原样通过且残差无实付净收益，结束本固定donor机制，不超参扫描。完全未测区域仍源回退且付费，不以样本平均代替完整真实场景；实际完整场景源守恒账本、面积、分层样本诊断率分开，标记真实未测面积，含失败/混采样/余边，不能从现源包金额按样本节省比例扣除。仅实际重编全包/全适用品质才报告合格整景率。本次限定机制研究，不承诺证明0.25或长期目标。
- K1a/样本提取/实包/独立评价顺序，CPU-only；2–4有限worker、cv2线程1、排除重复全float保存；预计 15–35min（来源I/O、成熟编码及评判速度相关），新增结果预算≤3 GiB，独立小阶段设时间限制；异常/超时保留能复核的部分，不新增搜索。用户授权仅K0/K1。不得自动启动 K2/K3/K4 或PH4。
- 工程保护：唯一master；只在 artifacts/tmp_probes/k0_k1_20261225/{k0,k1_scene,k1_matrix} 和 artifacts/gate_reports/k0_k1_20261225 对应子目录写新文件，严禁覆盖旧证据。来源算法已有研究 provenance/许可重用并固化执行源码SHA；新的胶水源码、实际包、报告、来源凭证、SHA清单和可复现命令保留。完成后在本记录追加真实结果、独立审计与停止决策，不重写本协议。原生产代码、冻结门、已有历史与证书保持。

## 复用入口与预注册输入指纹

下列路径/SHA是现地读取的实际输入，不运行旧脚本的主程序覆盖旧输出；后续实际复用的第三方文件、版本、许可及证据在独立冻结记录补齐，禁止将新算法源码未查当成成熟实现。

- src/oegproc/data/matsynth_loader.py — SHA-256 b16d0f6ebaf7d667f6b56d00b68d7554b4de43e21d46cd1359c70bc1af6b3e65
- src/oegproc/gltf_io.py — SHA-256 a45e17c07e5cf32aa48b56866609741fd62ec9df74125f06d2401dc036e6d19d
- src/oegproc/judge/judge_v3.py — SHA-256 2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3
- src/oegproc/judge/diagnostics.py — SHA-256 7e5676ac26bf6f5af34b2a2bee6c6de56e196939262de9d9a19e6e9900e15be8
- scripts/run_gate2_p0.py — SHA-256 e383f67a1dccea110a17cf4f99145bd22cb48cc6594a8d4cb5841efd47e06e74
- runtime_wgsl/bc7_bc5_multimode_tail.wgsl — SHA-256 557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae
- benchmarks/v41_physical_source_v1/seal.json — SHA-256 9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_height/source_handedness_diagnostic.json — SHA-256 191c0d6560d313727bdd090f498575f3782ec7ce68750f90f96a8bd5a894df76
- artifacts/tmp_probes/adaptive_phase3_20261225/sgf_author_height/acquire_verify.py — SHA-256 0d56a58aa9339e1eb0c072174cd0990ed2ab3a97975c3a8339a994d2c39b2263
- artifacts/tmp_probes/adaptive_phase3_20261225/sgf_author_height/audit_handedness.py — SHA-256 01ceef9b309f6ab8d219e617133057c99fc9e0f1cd8613736580c6f83d3ef6b1
- artifacts/tmp_probes/adaptive_phase3_20261225/sgf_author_height/audit_alignment.py — SHA-256 212a93ce6c0e51da54cc6a9cf3548f688c6477d15652dc2c40804852a3c74968
- artifacts/gate_reports/v41_physical_source_20261225/v41_paired_full_a_controls.json — SHA-256 6453b6c44162027660d92db9140c4b8adc4b04468672051b8af7bd733087a311
- artifacts/gate_reports/adaptive_phase2_20261225/scene_census/canonical_physical_census.json — SHA-256 51c950c922ae714c7c8fb998b4a41b5e426e618e1c86a08bc0f98d6412211c88
- artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_scene_plan.json — SHA-256 b43c26ec16a88f45a46633758fa1c17056c499d39429b498e452da19ca5c2c10
- artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_encoding_frozen.json — SHA-256 c19f676e3fab99530ccf0a8c82bcc43394fd35e0dd8ccae03cfe63d6aa21794e
- artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_independent_audit.json — SHA-256 24ca27971d4266e7117101d06a564c03f032b77c405b91ef97aa82711e760331
- artifacts/tmp_probes/adaptive_phase2_20261225/h5_native_pack/verify_h5.py — SHA-256 1031886f71e5e1b9b554c005fbf1a6194db0395431a81c17e8a13f030df522ae
- artifacts/tmp_probes/adaptive_phase2_20261225/common/phase2_packet.py — SHA-256 f9abe60e5927124cf0767bb49be3bb3338a9bbe6c326d25267d920819a0c34cb
- artifacts/tmp_probes/adaptive_phase2_20261225/h6_h8/h6_h8_codec.py — SHA-256 5518693f0a25e7eb611ada847001acc3cc5322c5a639f4307cb401816cbb095a
- artifacts/tmp_probes/adaptive_phase3_20261225/amf/amf_codec.py — SHA-256 dd19aaabd42c27343d8e4adb3bef8471c782b749d2f353387c44c61d9aabd83c
- artifacts/tmp_probes/adaptive_phase3_20261225/amf/charls_codec.py — SHA-256 2b3bf49a0befa76b21ed991058ccadd55847f077a66c00798916ea27abf80997
- artifacts/gate_reports/adaptive_phase3_20261225/amf/charls_provenance.json — SHA-256 40f135c4c3093dcfd06d31953220d168cf66ffed534e224d57eafe34ee520c82
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/closure_synthetic.json — SHA-256 99eb3064fb69697355935d54aa81fcf994e0b86c182818397ad3e09bae0105f2
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/final_decision.json — SHA-256 46f8c6b12582c53341fb5604dc4d233319fb58cffb60a21d69902c83376ffea2
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/final_guardrails.json — SHA-256 16451c0a791db67db6f2529686e8b8b94284a0a8ff06a6230177dc2f0859700f
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/independent_audit.json — SHA-256 60f8a683055a2a409aca3d76f82e679a675884199018e49c20f2c04e04fa63cd
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/judge_reuse.json — SHA-256 34fea0fea789828a488241678bd430fcb34ddf43e2af06873ed7346912ff79e2
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/metadata_draft_rga.json — SHA-256 0d2d9872c7cb49881e5a91c7dd2b09505a0f66bedf9b855220edc017139ae3b8
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/metadata_plan.json — SHA-256 5671702bee58bfb534653c56a619989abae25d7d96e07a7a42679ec902127025
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/pack_frozen.json — SHA-256 fbfecd8584fe24230a9f9422b018065daf42ef5e6b53774ea2bda85c0d550a03
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/reproducibility_manifest.json — SHA-256 c9c7ede371152463a5186cc427007b89354c57526c7ffb80f751edd4501fc783
- artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/synthetic.json — SHA-256 0d6e0c2b7c46177e2b450b2693e6e17efec97aed1ef6107d38e7151a39da6d46


---

## 实际执行结果与最终决策（2026-12-25）

本协议于 master 24c3e1e4112df4b78aa9229b2bc36618e7225dff、SHA256 24d20997b3dcecb6a49478b6bd2b2c45fb450b4b957c239b3301a5240ab4eb7d 冻结。K0/K1的有限预注册研究已完成并停止。**本轮无新全景合格生产码率，未证明0.25 bpp；未开启K2/K3/K4、PH4或改产品门。** 原最终 [冻结协议快照](../../artifacts/gate_reports/k0_k1_20261225/preregistered_protocol.md)、[总决策](../../artifacts/gate_reports/k0_k1_20261225/final_decision.json) SHA 860e4453e62005f877648be443b71fe91df937e0c53205282ff609fd5c149f30、[14份新研究源码归档](../../artifacts/gate_reports/k0_k1_20261225/research_source.zip)、[可复现全清单](../../artifacts/gate_reports/k0_k1_20261225/campaign_reproducibility_manifest.json) SHA 2184ada143b2f5af79b25d21e20e256099424b1cbc58bb5cbdc9bb4537f73d4a（200个实际证据文件222,801,433 B，不含manifest本身）。历史源/包在原路径只读核对。

### K0：源法线方向与物理真值

依据冻结候选排序，四个train TAR各第一顺位官方可用1K GL/DX配对，原16-bit二者R/B完全相同、G互补最大1码；实际62,854,417 B下载（官方CDN跳转白名单障碍保留原失败，依据旧官方运输证据更正允许域后原名单重试；未按测量结果更换候选）。原Tar真实normal_dx PNG与官方同名图在固定 native AREA 下的结果：

| 新源 | Y相关 GL | Y相关 DX | GL/DX RMSE (U8) |
|---|---:|---:|---:|
| Tiles089 | +.986299 | −.986299 | 3.318 / 34.519 |
| Metal037 | +.933098 | −.933093 | 1.099 / 4.711 |
| MetalPlates011 | +.988534 | −.988534 | 1.894 / 22.512 |
| WoodFloor014 | +.952697 | −.952695 | 1.668 / 7.425 |

4新/4、2旧/2（MetalWalkway004 GL+.993493、SolarPanel004 GL+.879866）均满足冻定方向控制。独立OpenCV从原Tar/zip重新计算6/6数值逐项匹配；旧 loader 仍对这种 local DX 标签执行255−G，与已观察原像素方向矛盾。新样本不在历史80开发材质；四个来自固定源选择的独立实际训练TAR。该结果明确支持**六个对应源的标签/预处理方向异常，非整个MatSynth的随机总体统计**。不改原loader、源、参考，也不反推所有历史率或相对对照失效。[实际来源](../../artifacts/gate_reports/k0_k1_20261225/k0/normal_source_results.json) SHA f31aea82038950675b6386349ed3c9fcbb3a4a7e78ec79b15d173f4efc6309ad；[独立重算](../../artifacts/gate_reports/k0_k1_20261225/k0/scene_contract/normal_independent_recheck.json)。

历史实证静态复核 438/438 文件2,129,219,964 B（32 fixture、4 seals、2 ledger、136 A实际输出及H/H3/H4 264独立评估引用），全实际SHA/字节匹配。旧 A0/A1/A2/A3 6/15/5/12、新V4.1 13/16/9/12；原A=12/16、B关闭，独立H/H3/H4不替代生产。[历史与评测覆盖审计](../../artifacts/gate_reports/k0_k1_20261225/k0/historical_A_and_coverage_audit.json)。

**真实场景源语义也需要独立区分：** 六景234/276材质（1,030,750,208共同显示逻辑纹素，90.407%）实际使用SpecGloss/DDNA→canonical MR，并非与作者原参数必然物理等价；21材质传输、2 volume、1 clearcoat、1 sheen、23 alpha MASK/BLEND、16有emissive绑定。现冻结Judge没有完整透明/扩展物理覆盖，2D无实缝/镜像的窗口G5/O(2)不可适用；4/8/16矩统计非生产Mip。真实K1窗T06的原有效specular vs MR F0投影线性RGB RMSE .0330478（仅物理投影差，不是完整BRDF/覆盖验收）。[源语义清单](../../artifacts/gate_reports/k0_k1_20261225/k0/scene_contract/scene_semantic_coverage.json) 及 [20窗F0诊断](../../artifacts/gate_reports/k0_k1_20261225/k1_scene/source_semantics.json)。参照 [Khronos glTF 2.0规范](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)、[KHR_materials_specular原始规范](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_specular/README.md)，这类原始独立F0和扩展应单独审计；K1仍保留当前canonical比较合同，非原作者全工作流重建证明。

### K1a/K1b：真实整景来源面积与冻结样本

| 已核实范围 | 实际结果 |
|---|---:|
| 六场景、材质数 | 6 / 276 |
| 共同显示逻辑纹素 | 1,140,117,504（Bistro 92.826%） |
| 同采样/尺寸共格面积 | 1,025,429,504（89.9407%） |
| 完整原生对齐512²候选 | 3,907窗 / 1,024,196,608（89.83255%） |
| 非齐及不足完整窗等未测区域 | 115,920,896（10.16745%） |
| 全九通道整材质常量 | 8,835,072（0.7749%） |
| 全九通道联合常量宏核 | 689核 / 43,372,544（3.8042%） |
| 严格可知全九通道常量Halo | 553核 / 34,459,648（3.0225%全场） |
| Aux opacity语义 | 100,794,368（8.8407%） |

重核18个实际已有H5(control/shared)/SGF-A场景包的全文件SHA/长度/头/索引/元数据/载荷与固定冷读，Bistro真实作者Mip sidecar 506,142,472 B/3,570 levels通过原文件及索引核验。SGF-A base 1,882,756,302 B；含已有作者Mip 2,388,898,774 B（共同显示分母诊断率13.21096/16.76247 bpp，源RGBA与绑定保真运输，**不是完整九通道合格场景生产率**）。这是真实源回退成本，不可凭抽样节省直接扣减。 [完整费用与面积](../../artifacts/gate_reports/k0_k1_20261225/k1_scene/scene_capacity_audit.json)。

按冻结实际分层与SHA顺序，12target+8独立donor 20个真实512²窗口全部配额满足无替换，逐实际源图编码/解码hash复验；12×8 source identity交集0，8个donor内部28对交集0，全部实际raw9 NPY 47,188,480 B，[源冻结](../../artifacts/gate_reports/k0_k1_20261225/k1_scene/source_frozen.json) SHA 7649630d75b0e6fb92005f228dc1cbcc7e406733d2b470422065caca473213bc。实际目标面积3,145,728，仅0.27591%共同显示总体，既非全部候选窗，也不是無偏总体估计；余下候选和非eligible必须明确未测、真实回退付费。

### K1c：完整适用独立 Pre / 真实码流

编码先于任何独立Judge，复用Esri LERC官方int16残差、Zstd、CharLS成熟 AMF exact_menu、既有canonical region/物理矩/Mip及对拍实现；新代码为source-only固定选择、封套/索引、独立Reader与评判胶水。原版依赖和真实源码SHA记录保留，未从头重写复杂算法。[码流冻结](../../artifacts/gate_reports/k0_k1_20261225/k1_matrix/pack_frozen.json) SHA 059f5512236b9c094744aac8c86d10699ff086ef7dd3f139a60793a595481a52。

| 固定评价 | 完整适用 Pre 通过 |
|---|---:|
| Raw源自比较 | 9/12 |
| 固定P1准备源自比较 | 12/12 |
| 免费全9 donor交叉替代 | 0/96（并要求Aux精确仍0） |
| 直接LERC e8 | 3/12（T04/T08/T09） |
| donor残差e8 | 0/12 |
| donor精确残差e0 | 12/12 |
| AMF exact_best | 12/12 |

96 oracle按非opacity且>2组0/64、opacity 0/16、非opacity且≤2组0/16。全部实际168次独立评判（96交叉+24自验+48付费），160.562s；[独立Judges](../../artifacts/gate_reports/k0_k1_20261225/k1_matrix/judge_matrix.json) SHA dbf9d000cdaf8db2ac6de8b2a6d9849dc20fc6bd39cbd62c719f87ead76bce3d、[补充计费](../../artifacts/gate_reports/k0_k1_20261225/k1_matrix/supplementary_accounting.json)。Raw T01/T03/T06 本身即G3_DIELECTRIC_METAL_LEAK(0.0196>0.0050)；历史P1清零相应55,614/19,649/6,430个非零≤5金属码，固定准备源全部过门；另T05/T12改变128/346个低码但原自验通过。P1是固定历史物理诊断而非作者真值修正；实际M/A精确相对P1、Aux始终相对raw精确保持，独立记录跟raw的M差。新反例支持区分源自身物理准入与压缩表示失真；不能仅由该现象断言具体污染机制。

以12窗3,145,728逻辑纹素为分母、所有局部base文件字节含固定头/索引/CRC，5个实际活跃bank付费（1,836,868 B含索引）或8项全量2,191,475 B：

| 方案 | 局部base B | 条件bank已拥有 bpp（仅诊断） | 活跃bank付费 base bpp | 全bank付费 base bpp | 活跃bank+真实付费诊断Mip bpp |
|---|---:|---:|---:|---:|---:|
| 直接LERC e8 | 3,462,487 | 8.80556 | 8.80556 | 8.80556 | 28.27208 |
| donor残差e8 | 4,978,808 | 12.66176 | 17.33316 | 18.23497 | 75.03671 |
| donor残差e0 | 10,745,130 | 27.32628 | 31.99768 | 32.89949 | 66.18634 |
| AMF exact_best | 4,078,880 | 10.37313 | 10.37313 | 10.37313 | 44.56179 |

e8 donor无任何同品质配对，**不报告虚假同品质净节省百分比**；即使免费bank，e8残差比direct实际局部大43.80%仍无一个合格。真正同品质对照e0与AMF exact 12/12逐码同一P1；免费已有bank仅残差成本2.6343×direct exact，付活跃bank3.0847×，全bank3.1716×，12个目标无一免费e0 donor局部比同源exact更小。相应诊断Mip的e0与direct exact逐码矩场一致，各13,443,530 B单列；不能把诊断矩作为原作者真实Mip。严格U8误差≤8不代表物理保真：T07 donor e8棋盘16.008>1.45、LEAN mean slope .7398>.045、LEAN cov 50.7351>.160，实际严重失门。

在冻结非重叠候选3,907窗的已知分层人口面积内，以各层选中样本实际局部base成本均值加权得到**仅成本诊断** direct e8 6.53137、donor e8 9.07820、donor e0 21.97710、exact_best 7.98921 bpp（未扩展bank成本、不代表未抽样材质、包括失败项，无全场景估计/置信保证）。0.25目标要在真实全域品质下证明，当前未测余1,136,971,776纹素与不同采样/边界不能省账。当前样本与PH1/2/AMF旧困难窗不同，不将数字直接当总体最低率或理论下界。

### 独立审计与停止判定

- 20源实际raw/P1、固定特征及供体匹配独立重算通过，目标和donor源SHA交集0；8 bank、bank目录、48真实base包及48诊断Mip侧车（432级）共105个实际文件82,688,346 B全部独立SHA/长度/二进制索引/CRC核验；首尾两目标×四模式8次独立Reader重检一致。所有目标真实四宏冷乱序/重复/内部规范Halo对照，4合成损坏例拒绝，不等于生产安全检验；最大冷读实际 direct e8 210,975 B、donor e8 443,293 B、donor e0 613,275 B、exact_best 245,747 B（仅各自样本极值，未计生产完整链）；不声称真实跨源全景Halo/BC。 [独立码包审计](../../artifacts/gate_reports/k0_k1_20261225/k1_matrix/independent_audit/packet_audit.json)。
- K0：输入标签与真实方向的根因风险已获强独立信号。后续需要**单独授权**的源广覆盖验证、正式版本化修正/权威物理参考治理；不得用翻转后的结果改判旧冻结样本。保留现有相对/字节证据，真实全9作者语义/实际源工作流与canonical参考独立。
- K1：预注册免费替代及有意义真实同品质付费收益均未达到；停止当前全分辨率固定donor选择+有界LERC残差机制，禁止扫相似度/参数。本次只否定已兑现的固定机制与有限bank，不否定所有跨材质结构、作者生成源、共同代表或其他新范式；无条件信息论下界。实际整景合格率仍未证实。K2强参考是否开始须结合可信源范围与新授权，不自动开始，也不启动K3/K4/PH4。
- 现行生产代码、原始数据、原参考/V4.1封印、Judge、BC、ABI、产品门和旧研究数据均未改变；K0静态/来源，K1独立Pre。新合成对照/研究实测并非旧生产Step重签。仅独立科学问题研究完成，不宣称全产品达标。
