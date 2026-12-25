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
