# V4.1 物理源参考检查点（2026-12-25）

独立研究分支 `research/v41-physical-source-v1`，起点 `ad74eed`、预注册 `0ecfb2a`；用户已授权另建立参考版本。原V4冻结16窗、source/inputs清单、几何、分支、Judge V3、BC、ABI均不变。AGENTS规定 datasets只读，新锁定参考存独立 `artifacts/gate_reports/v41_physical_source_20261225/reference/`，不修改旧路径。质量评价**尚未开始**，构造已先冻结。

## V41-0/V41-1：完整12源、16窗已验证并冻结

官方 [Poly Haven CC0](https://polyhaven.com/en/license) 同资产原生2K或4K文件与API。总88个实际来源文件、940,168,022 B，76个官方下载、12个复用上轮已核实的源；下载每个size/MD5/SHA256，独立重读SHA均一致，UTC06:12:14.444–06:14:09.641（1m55s）。
原manifest的9组所有源文件历史SHA逐一匹配；原缺失旧source manifest的old_drill_press、retro_multimeter、vintage_radio_transceiver获官方4K glTF及纹理、MD5/SHA和全部旧裁片确切匹配，不声称得到未提供的历史全源文件SHA。旧16窗每一raw RGB/Normal XY/AO/Rough/Metal/Aux均用原CV2 8-bit真实读入在原native coords上100%逐像素重建，不存在缺源或按评分挑图。旧几何/UV/原接缝不从新glTF重建，全部保留冻结原数组；原材质映射和默认factor核对通过。Retro两材质同三纹理绑定、其中玻璃alphaMode=BLEND，仍保留既有Aux unused=0/原材料metadata语义，不把新独立alpha评估引入既有九场合同。

所有新源使用对应官方无损PNG，既有无损ARM原文件复用；同API组件和原生尺寸，无resampling，U8原值，16bit唯一整数最近舍入 `(v+128)//257`，颜色保持原sRGB编码，物理图原线性含义。Quatrefoil原8bit无损ARM与同官方16bit独立Metal最近舍入后75.44%码相同、最大差1码，按预注册优先原无损打包图，不能声称独立高位图精确相等。其余6个可核实独立Metal与packed B全图逐码精确。新参考全部16个，原active/pairs/mirror/geometry dtype、shape、array SHA不变、native/origin/split/materials保留；确定性npz固定zip时间与压缩布局，重读验证通过。新source_sha明确为新raw9字节哈希、并保留 legacy_source_sha256，非偷换原字段意义。全部16先冻结，另单独两项(WFS、can_rusted)只替换真实Metal的因果诊断，其他8场严格相同；它不是V4.1正式参考。

| 固定窗口 | 原有效区Metal非零数 | 新无损有效区Metal非零数 | 旧非0对应新0 |
|---|---:|---:|---:|
| denim |0|0|0|
| quatrefoil |262141|262141|0|
| wood |0|0|0|
| leather |0|0|0|
| mud |0|0|0|
| rock |0|0|0|
| rusty painted metal |0|0|0|
| WFS |37355|0|37355|
| can rusted |157134|115749|43854|
| drill |115633|78583|37187|
| drill reflection |32759|11018|21886|
| retro |51636|52|51584|
| vintage0 |85974|7828|78146|
| vintage0 reflection |77598|9846|67752|
| vintage1 |108231|49656|58578|
| vintage1 reflection |105923|64216|41726|

这是真实来源/转换统计而非质量。新无损源16bit经U8固定量化，小非零可能舍为0；不能把每个新0对应旧非0一概称为色度伪影，但WFS/can已有精确JPEG机制因果实证。所有原窗口完整保留，不能借此宣称B压缩通过。

### 新锁定参考可审计SHA

- `reference/seal.json` **`9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827`**
- `reference/v41_inputs.json` `7d0d75ce9fffc844e74b66bc9ea1b5102cc397ca14302d634d06a2b3abcc859f`
- `reference/v41_sources.json` `406e67e1b50ddf89ed6cb33e6ad8f4e61ea492e7ce3f42f92582c2ee4e2b5b31`
- `reference/causal_metal_diagnostics.json` `f4de1bfe01bf2ef1adcc5e2e0fddb9ff3d7e274b6ef64f9019dfd96bf026b3dd`
- `v41_source_identity_and_freeze.json` `c94fb2825030d0ff46bdfd48ff90a883f22936909a0616f83628469a3cd183fa`，实际UTC06:16:31.978–06:16:52.399。包含逐源bitdepth、shape、原ABI/拓扑SHA、每窗新旧raw变化及单通道统计。
- 上游 `artifacts/tmp_probes/v41_physical_source_20261225/source_api_ledger.json` `bd0882334c12de51efe323281868a9e2574db4d7488e2e78da25c3788bf87468`
- `download_plan.json` `02387add40019fb1eb2f2a3b29d820fdde8b71d0de6f37a7b299d2522665d965`
- `download_ledger.json` `6628e143b5b6b82e12a17b3e9ec77ad2d5738c2a14e93c5c7f58d37c39097d7e`
- `download_v41_sources.py` `d50bf81d2fc283ff936ec544617af61276a39be4cf53d966d20cdb802ee61278`，`construct_v41_reference.py` `2b71d926f6476231922a01dbf3780228696949975a30b15a0d847613ad144c05`

## V41-2：A控制预设（在上面冻结后才开始）

旧V4、V4.1固定配对16窗和两个单Metal因果，总34窗口各A0/A1/A2/A3。真实封存BC原输入2次/窗口，原Judge全面评估、完整Supplementary & Halo；旧已知四窗真实BC fingerprint须与上轮账本完全一致；新旧各自原源作参考，永远单列。固定有效条件：V4.1全部16至少一个真实A2/A3完整质量过，才能转新物理/表示研究。若仍存在真实A可达性失败，按预注册证据决定独立的UV源有效面积加权物理约束研究或停机；绝不擅自改变新冻结版本，也不对困难窗口降低Judge。保留每次真实BC数据及原字段，所有源先冻结再评价。

## V41-2：完整原A控制完成（旧/新相互独立，未打开B）

真实运行 UTC06:19:44.858–06:34:34.077（14m49s），固定旧16、新16、WFS/can两个单Metal诊断共34个源窗，136个完整独立A评价、68次实际封存WebGPU BC。已知旧四窗 A0–A3 maps与真实A2/A3 payload哈希全部和历史R1严格一致，全部冻结参考先核对。正式判分如下（逐项完整原Judge+supplementary+真实Halo通过才记过）：

| 版本 | A0原源自比 | A1仅原预处理 | A2原图真BC | A3预处理真BC | A-ready至少A2/A3一项 |
|---|---:|---:|---:|---:|---:|
| 原V4 |6/16|15/16|5/16|12/16|12/16|
| V4.1源版本 |13/16|16/16|9/16|12/16|12/16|
| 单Metal因果（仅2窗，不是新基准） |1/2|2/2|0/2|1/2|1/2|

| 窗口 | 原V4 A0/A1/A2/A3 | V4.1 A0/A1/A2/A3 |
|---|---|---|
| denim |过/过/过/过|过/过/过/过|
| quatrefoil |败/过/败/败|败/过/败/过|
| wood |过/过/过/过|过/过/过/过|
| brown leather |过/过/败/败|过/过/过/过|
| mud |过/过/过/过|过/过/败/败|
| rock |过/过/过/过|过/过/过/过|
| rusty painted metal |过/过/过/过|过/过/过/过|
| WFS |败/败/败/败|过/过/败/败|
| can rusted |败/过/败/过|败/过/败/过|
| drill |败/过/败/过|败/过/败/过|
| drill reflection |败/过/败/过|过/过/过/过|
| retro |败/过/败/过|过/过/过/过|
| vintage0 |败/过/败/过|过/过/败/败|
| vintage0 reflection |败/过/败/败|过/过/败/败|
| vintage1 |败/过/败/过|过/过/过/过|
| vintage1 reflection |败/过/败/过|过/过/过/过|

不是降低考题难度：原源自比、源预处理、原BC都明显改善，但A-ready总数相等且失败构成变了。Quatrefoil/brown leather从旧败变新版过；mud/vintage0从旧过变新版败。完整新源A1 16/16说明物理源本身可达，但BC真实损失仍独立阻塞。原A-ready及新版结果不能合并成16/16。新source修复不等于任何压缩通过。

### 决定性WFS对照

| WFS证据 | A0/A1 | A3真实BC IoU | A3 LEAN cov | A3 veto |
|---|---|---:|---:|---|
| 原V4 |败/败|.70135|.20586|G1、G3|
| 原V4仅置换已验证官方真实Metal |过/过|1.00000|.20582|仅G3|
| 完整V4.1 |过/过|1.00000|.18025|仅G3|

只换真实Metal且其它8场逐像素不变即恢复锁定边界，严谨因果支持此前JPEG源伪金属结论。不调原Judge，不改变新冻结参考；单字段对照不用于产品。新版WFS门禁剩真实BC5物理矩，阈值仍.160。Can_rusted三版本A-ready均过，官网真实弱金属仍存在；原floor处理可通过，新版不能将其一概当假金属。

其余三个新版失败：
- mud：A0/A1过，真实BC LEAN .2175>.160；因源无损Normal保留原真实细节，旧V4过不能为新源作证。
- vintage0：A0/A1过，真实BC G1 IoU .8722<.880。
- vintage0_reflection：普通Judge通过、真实Halo通过，但完整O(2)补充缝彩差2.4191>1.2、斜率跳变.29047>.12、LEAN跳变.55131>.08，不能忽略补充门限。

全部四未ready窗固定8物理组因果恢复诊断（未用于fit，混合场不是实际codec）：Mud/WFS只要NormalXY经BC即触发唯一LEAN veto，RGB+Aux或ORM单组均过，恢复原Normal而保留RGB/ORM真实BC亦过；vintage0只要RGB+Aux经BC即触发唯一IoU，Normal/ORM单独均过；vintage0_reflection RGB+Aux单组触发O2彩差，Normal单组触发O2斜率和LEAN跳变，ORM单独过。独立BC7颜色与BC5法线瓶颈都已定位，不能用法线校正声称解决颜色或整体缝。

源原始LEAN raw moments的全部16窗面积加权诊断（所有非空UV块，独立源物理指标，非Judge）：
- Mud实际A3全活动域有效协方差trace 1.329416→1.550943；5尺度面积均值/协方差综合物理量 .101914，恢复Normal单组 .000938、仅恢复rough .101655；全域矩误差 .164258→仅恢复Normal .000310。
- WFS trace .266064→.278937；面积矩物理量 .024933，恢复Normal单组 .002014、恢复rough .024928，真实BC剩法线瓶颈。原上一轮70%条件忽略大量有效UV；本次独立面积诊断不再忽略部分覆盖块。
- vintage0/reflection 的法线矩可能改善，但另外RGB因果证据独立，不能将此解释为全部四窗解决假设。

新source原精度补充检查：16窗原16→8bit最近舍入法线/metal最大误差≤0.5码。某些原生高位法线接近切线，round导致少数U8 XY出盘（vintage0 35个中34个原精度在盘内）；来源准确与U8合法几何间仍有量化边界，不改冻结新参考、原采样语义或Judge。Metal真值低码、原高位>0舍零和alpha未评价范围均列账本。源物理数据图按glTF/材质data texture的线性UNORM含义取值，记录PNG gamma/sRGB tag但不把颜色gamma用于Normal/ARM数值；BaseColor保持encoded sRGB。

### 独立证据

- `v41_paired_full_a_controls.json` SHA256 `6453b6c44162027660d92db9140c4b8adc4b04468672051b8af7bd733087a311`.
- `v41_a_independent_audit.json` `11e9f8f803049a6d6fbdeef204d8117c5cd35a2debc88e71800b7f74abb59666`；真实保存136个文件709,428,224 B逐文件SHA与payload校验、68组保存BC软件解码实际HW核心差0、340/340真实Halo审计。所有Halo仍只表示同一全窗源裁分正确，不是OEG局部独立重建证书。
- `v41_a_gate_decision.json` `4e8d9a8153ab224c20e9d22cbeedabccabed1419e02c1d2544fd511b31ec526a`：V4.1 A-ready12/16，不可开B。
- `v41_a_guardrails.json` `7caf924303e45d3d91e16f1345209e33eaab57082ffee6667a208ec0dcdbed25`：原完整guardrails、来源校验、原DLL/原prior、42正式源0违规，原11人工审查待定不作产品审批。
- `v41_native_precision_audit.json` `5645958d17339dc7e2d91856d4b8808bf28018ff746669040626b54c9d668a58`。
- `v41_source_mass_moment_diagnostics.json` `563a791443a5c2aead2bf1bca9b0e499ab7990b3530d03382373f6a2ae294da6`。
- `v41_failed_A_causal_groups.json` `fcbc18f9dbba996777425c266163f0b94fc41f14787a81cb7b28d2583abc1bd5`。
上述均在 `artifacts/gate_reports/v41_physical_source_20261225/`。全部原V4 SHA及新参考seal在评测结束后再验证无变化；源新V4.1小清单等值副本单独Git跟踪于 `benchmarks/v41_physical_source_v1/`（与已封存reference/对应文件SHA完全一致），新fixture/原源仍是独立artifacts，datasets不变。

基于独立Normal证据，准予用户已授权的下一条**仅BC5的面积加权离散源逆校正**A诊断，预注册另文。不给BC7独立颜色问题开后门，不声称能解决全部4窗；不跳B。

## V41-3：封存BC5下受限离散源校正（独立A诊断，完成）

按 `V41_BC5_DISCRETE_SOURCE_FEASIBILITY_PROTOCOL.md` 一次性执行。用现有精确BC5前向和LEAN原矩、Torch成熟矩阵特征分解；不是自写BC编码器，也不是重复F1的连续Adam/STE。4×4有限候选（原输入、一次XY残差反馈、局部斜率均值/协方差对齐），原源trust、有界局部红黑选取及全有效UV面积加权。保留原粗糙度及其余7个源字段。单位检查tile roundtrip、局部梯度代价对全局差、部分有效UV协方差NumPy独立对照、trust和有限值全部通过。实际选取只使用原源，未读Judge结果或裁判遮罩、评估几何缝；16窗全部先冻结，再独立评估。没有依据逐窗评估结果回改源选择。密集choice map只属离线研究证据，绝非允许的宏块码流。

实际16组候选全部由原封存WebGPU BC执行（RTX5060、原GPU互斥锁）；13组采用候选，另外3组沿用逐字节相同的原A3评估。5个物理尺度4/8/16/128/512的每项均值/协方差、逐点斜率及梯度守卫全部非劣才采用，不因为综合分下降覆盖单项退化。下表候选总分为独立源物理矩误差（不是Judge/压缩率），LEAN为最后经独立Judge的值，拒绝行保持原A3。

| Window | Source A3 | Source candidate | Relative improvement | Frozen selection | Judge LEAN old → selected | Full pass |
|---|---:|---:|---:|---|---:|---|
| denim_fabric | 0.008611 | 0.007964 | 7.51% | discrete | 0.00590 -> 0.00577 | PASS |
| quatrefoil_jacquard_fabric | 0.024144 | 0.021164 | 12.34% | discrete | 0.01643 -> 0.01567 | PASS |
| fine_grained_wood | 0.004227 | 0.004135 | 2.18% | discrete | 0.00248 -> 0.00248 | PASS |
| brown_leather | 0.016100 | 0.014077 | 12.56% | discrete | 0.01362 -> 0.01258 | PASS |
| mud_cracked_dry_03 | 0.101914 | 0.096108 | 5.70% | discrete | 0.21754 -> 0.20546 | FAIL |
| rock_pitted_mossy | 0.019499 | 0.016511 | 15.32% | discrete | 0.04946 -> 0.04245 | PASS |
| rusty_painted_metal | 0.006129 | 0.005639 | 8.00% | discrete | 0.00265 -> 0.00236 | PASS |
| WetFloorSign_01_0 | 0.024933 | 0.023486 | 5.81% | baseline_A3 | 0.18025 -> 0.18025 | FAIL |
| can_rusted_0 | 0.013628 | 0.012461 | 8.56% | discrete | 0.03808 -> 0.03434 | PASS |
| old_drill_press_0 | 0.005675 | 0.005309 | 6.45% | discrete | 0.00482 -> 0.00481 | PASS |
| old_drill_press_0_reflection | 0.005389 | 0.004963 | 7.90% | discrete | 0.00926 -> 0.00926 | PASS |
| retro_multimeter_0 | 0.003858 | 0.003426 | 11.20% | discrete | 0.00244 -> 0.00163 | PASS |
| vintage_radio_transceiver_0 | 0.030845 | 0.025109 | 18.60% | discrete | 0.05273 -> 0.04613 | FAIL |
| vintage_radio_transceiver_0_reflection | 0.011518 | 0.010761 | 6.58% | discrete | 0.04004 -> 0.03695 | FAIL |
| vintage_radio_transceiver_1 | 0.011622 | 0.009294 | 20.02% | baseline_A3 | 0.03610 -> 0.03610 | PASS |
| vintage_radio_transceiver_1_reflection | 0.022959 | 0.020943 | 8.78% | baseline_A3 | 0.13633 -> 0.13633 | PASS |

候选整体源指标相对下降（包含3个拒绝候选）：mean 9.84%, median 8.28%; 13个真正采用候选：mean 9.45%, median 8.00%. 两类预像离散块选择计数（含拒绝候选，仅离线证据）：original 234,325, feedback 261, covariance-affine 27,558.

实际计算 UTC 2026-12-25T06:39:54.981039+00:00 - 2026-12-25T06:43:04.741892+00:00；独立审计完成 UTC 2026-12-25T06:45:19.951777+00:00。实际BC5与精确前向最大差 5.96046448e-08；真实硬件与独立软件解码核心最大差 0.0；全部原Plane0/2 payload逐字节一样，按源信赖域重建输入、检查另外7个源字段不变、记录量化非法码情况；96个证据文件逐个SHA校验共 221,720,576 B, 80/80 Halo.

独立审计及实际A门禁证据（SHA256）：
- `artifacts/gate_reports/v41_physical_source_20261225/v41_bc5_discrete_feasibility.json` `967971cbded781fadaca90412d496fe44408d9108a73f11a3e01e45bb8363096`.
- `artifacts/gate_reports/v41_physical_source_20261225/v41_bc5_discrete_independent_audit.json` `cb3033a61ecfedb27749c35c0f40bb090987833cb5382eded12c7f99ed461221`.
- `artifacts/gate_reports/v41_physical_source_20261225/v41_final_A_feasibility_decision.json` `59558b2eef7086b739e2886f351649d1f210320715ac66696600ba52bc005efa`.
- `artifacts/gate_reports/v41_physical_source_20261225/v41_final_guardrails.json` `241dd9ff88fdfd04c0fe9bb718532550270cc0090ab5df992384d00ce017b8ed`.
- `artifacts/gate_reports/v41_physical_source_20261225/v41_bc5_discrete_unit_checks.json` `013aa3e2a1e707034e4ff7dfe2df1df0a7de33b8f945685201e7afae2a255eaf`.
- `artifacts/tmp_probes/v41_physical_source_20261225/run_v41_bc5_discrete_feasibility.py` `2c68ca5742036b5f75a8fdd18f575eb9ce8ccc225784cd53affd023e077d83f1`.
- `artifacts/tmp_probes/v41_physical_source_20261225/check_v41_bc5_discrete_units.py` `1186002cfc58c4dac3df6b1f63b8d5de6d2b9ae7a2a7d80311039d49d3272e4b`.
- `artifacts/tmp_probes/v41_physical_source_20261225/audit_v41_bc5_discrete_feasibility.py` `80b037e116baa33b58ea770315682a1c5db956b6549df91e48fa24b71823fbd0`.

### 完成判断

- 受限离散源机制不是完全无效：原F1全拒绝，本轮对16/16真实BC源综合指标有改善、13/16严格守卫通过，协方差对齐是主要块级选择。**但它不能在固定BC尾段下解决当前A门禁。**12/16完整品质通过，0新增、0原通过退化。V4.1参考保持冻结；本轮输出不是替代参考。
- Mud的Judge LEAN从0.21754下降到0.20546，离0.160仍差0.04546；不能将源矩改善等同于Judge过关。WFS候选综合分虽降，128/512尺度源均值变差，必须拒绝，原LEAN保持0.18025。vintage1及其reflection也因512尺度均值变差拒绝，未对拒绝的候选做选优Judge。
- vintage0 G1锁定边界IoU 0.87218<0.880，RGB+Aux原实际BC页一字节未改；vintage0_reflection独立O2色差2.4191>1.2、斜率0.28989>0.120、协方差0.55132>0.080，仍失败。普通Judge与Halo通过不能覆盖supplementary veto。两个问题的RGB独立因果证据在V41-2，法线修正不是它们的充分解。reflection旧斜率0.29047、LEAN 0.55131，候选不具实质改进，甚至后者有极小独立评价退化。
- 最后A决策：原A2/A3与冻结候选的实际A可达联合仍12/16，`allowed_to_consider_B=false`。未生成B、没有2048 B OEG包或编码产品验收，未开启R6/R7/R8、未修改ABI、8px约束、Judge阈值、BC尾部、训练集或旧数据。不能据这一步断言BC标准格式绝对不可能；只是证明本算法、原封存编码器下，这轮受限源校正不足。
- 守卫全通过，原Judge/BC SHA不变，生产42文件静态扫描0违规，原算法人工复审待项仍保持11项，未伪造产品签章。原V4/新V4.1参考保留。

### 下一项研究决策（建议，未执行；需独立授权）

停止在当前一个封存编码器上反复扫源、加大网络/训练码率；首先区分**标准BC5/BC7格式的容量上限问题**和**当前特殊封存实时编码器搜索/失真分配问题**。保留V4.1已证实真实的源、所有16窗、完整原Judge+dedup/O2/halo、BC标准格式和页/块布局，用已有算法清单中的Microsoft DirectXTex固定版本（现有证据用途为独立DDS解码；拟议独立标准编码实验不应冒充封存BC）。可预注册`texconv` BC7 CPU完整模式（官方`-nogpu -bc x`）及成熟标准BC5 CPU压缩路径，固定格式、UNORM/sRGB、无mip/resample、分组RGB+Aux/Normal/ORM、同一真实页边界和独立解码、真实GPU采样。参见 [DirectXTex 官方Compress文档](https://github.com/microsoft/DirectXTex/wiki/Compress) 与 [Texconv官方参数](https://github.com/microsoft/DirectXTex/wiki/Texconv)。先静态核查固定oct2024版本实际参数，后单独执行，不应因当前wiki选项直接假定旧二进制支持。这个**标准格式可达性对照不是数学上的全局上界、不是速度合格、也不是产品原A通过**，不得因它通过而自动启动B。

若独立成熟标准编码器在四个失败窗通过，说明还有标准格式可达空间，下一步才考虑显式授权的新尾段设计（保留格式/ABI、独立验证实时预算和GPU一致性）；如果也失败，不可武断宣称数学不可达，应继续查看成熟更高质量端点/选择器方法及O2规范化的物理表示是否有新证据，且只在一次预注册反证内推进。如果证据仍无可达空间，再由用户决定是否接受尾段格式/精度/ABI或验收目标的实质调整。**本轮未改动、未替换、未运行任何新BC尾段**。保留B为不可进入状态。
