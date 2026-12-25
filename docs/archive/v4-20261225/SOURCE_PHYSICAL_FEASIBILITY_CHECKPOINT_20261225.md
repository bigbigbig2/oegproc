# Source Physical Feasibility v1：F0 来源追溯与因果诊断（2026-12-25）

预注册 `docs/SOURCE_PHYSICAL_FEASIBILITY_PROTOCOL.md`；研究分支 `research/source-physical-feasibility-v1`，起点 `ae4af41`，协议提交 `50f83f9`。本研究绝不更改冻结参考、Judge、BC、2048B/8px ABI 或任何其他红线。

## 关键新证据：WFS 的弱金属源数据是有损打包纹理污染

官方 [Poly Haven Wet Floor Sign 01](https://polyhaven.com/a/WetFloorSign_01) 为塑料标牌，CC0 [许可](https://polyhaven.com/en/license)。原 `benchmarks/v4_sources.json` 中5个文件从同一官方 URL 重新取得，每个 size/MD5/SHA256 逐一精确匹配；当前官方 API 的原 JPG/glTF 记录也逐一匹配旧 manifest。全部保存到独立研究 artifacts，未改变 datasets。
官方同资产、同2048²分辨率 lossless 16-bit ARM PNG、独立 Metallic、Roughness、Normal、Diffuse PNG 下载，核对官方 size/MD5、自算 SHA256。相同坐标的 ARM rough 16-bit 与独立 rough PNG 逐像素精确相等；JPEG/无损 rough 配准的 Pearson 0.97936、MAE 0.006284。

| 源数据 | 金属通道 |
|---|---|
| 官方独立 Metallic PNG | 全部 4,194,304 像素严格0 |
| 官方 packed ARM PNG 的 B | 全部 4,194,304 像素严格0，与独立 Metallic 完全一致 |
| 原冻结来源 packed ARM JPEG 的 B | 1,470,156 / 4,194,304 像素非零，码值0–49；JPEG 4:2:0 色度采样 |
| 冻结 WetFloorSign 裁片有效区 | 103,121像素，37,355非0；32,463个0<m≤5，4,892个m>5 |

更重要：官方旧 JPG 精确哈希匹配后，在冻结 origin(y,x)=(1536,1024) 取原生512裁片，Metal=B、Rough=G、原 Normal XY、Diffuse RGB 均与原 fixture 对应通道**逐像素100%一致、最大码差0**。对应当前官方无损金属裁片严格全0。这是来源层实证，不是由算法拟合或 Judge 回推的猜测。原冻结源把 JPEG 产生的金属假变化保留进物理场，其中仅≤5清除还遗留4,892个有效区伪金属码。本证据说明参考源与真实材质属性不一致；并非证明冻结 Judge 的所有可能合格解数学不存在，也未证明不同源版本的其他属性完整等价。官方无损源仅用于来源审计，**绝不传入求解、替换评价引用或更换冻结资产**。

依据 [Khronos glTF 2.0 metallic-roughness 定义](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)，源线性 RGB 的 Cdiff=C(1-m)，F0=0.04(1-m)+Cm；m=0时 F0=0.04 固定。在 WFS 弱金属区域严格清零时，直接源 F0 改变量最大0.011318、均值绝对0.003094；漫反射能量直接变化最大0.012102、均值0.003381。一般不能在原 ABI 下同时逐点保持两者。另观察到 WFS 有5,226个有效 rough 原数值低于.03、1个有效原 Normal XY 超出单位盘。不能通过剪枝困难区域制造通过结果。

## 原 BC 和物理组独立归因

四窗×原图/预处理共8组实际封存 WebGPU BC，重建 maps SHA 和 BC payload SHA 均与原 R1 账本严格相等；40/40实际Halo审计，HW/SW差值0。另四窗各10种冻结物理组替换诊断，非产品包、不参与任何编码选择。

修正上轮标题表：denim/mud 原 A0–A3 均通过，old_drill 原 A0/A2 因金属泄漏败、A1/A3 过；WFS 四原 A 均败。A+ 两个 drill 候选仍均过，前报告其诊断统计4/8不变。

| WFS 因果对照（prepared为源基准） | G1锁定边界IoU | G3 LEAN协方差相对误差 |
|---|---:|---:|
| prepared源，无BC | .7887 | .0000 |
| 仅RGB+Aux经过BC | .7887 | .0000 |
| 仅Normal XY经过BC | .7887 | .2058 |
| 仅AO/Rough/Metal经过BC | .7013 | .0005 |
| 全部三组经过BC | .7013 | .2059 |
| 全部BC但诊断恢复原prepared rough | .7013 | .2058 |
| 全部BC但诊断恢复原prepared metal | .7887 | .2059 |

Raw→prepared 的实际 BC 只改变 rough（62,916个样本）和 metal（73,552个样本）；其它7场逐样本相同。由此明确：源伪金属及其BC耦合是边界IoU问题，BC5 normal失真是LEAN问题；二者不是单一聚合目标能保证解决的同一机制。即使恢复原 normal，仍不能解决源伪金属锁定边界；即使恢复 prepared metal 仍不能通过冻结IoU。混合控制仅用于独立因果归因，不是真实编码器能读取源图的输出。

## F1 实现细化（候选执行前冻结）

`artifacts/tmp_probes/source_physical_feasibility_20261225/f1_implementation_contract.json` : SHA256 `39c28c0cb47f8b34176439e48d2ed1c497b57e1a68d2e25bbabc743bc635f32a`。源物理投影及约束矩机制不依 F0 判分调参。原封存代码 plane0=RGB+Aux；plane1=XY+rough；plane2=AO/rough/metal；P1/P2只区别RGB，因此 N/NR物理组拟合输入、目标及前向完全相同，可重用同一个冻结正常/粗糙校正场，全部 P1/P2 检查点仍分别真实完整BC并核验。源输入法线不合法才先最小单位盘投影，NR源 rough低于.03才合法夹紧；trust 以合法anchor计，单独统计非法源最小投影。N严格保留原rough输入，对所有方法step0保留原始物理投影基线。预注册候选选择依据完全独立源真实BC矩目标+多物理非劣保护，不读Judge。只有固定单方法全四窗过质量门禁才扩展16窗或面向B的独立假设。

## F0 完整证据

- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_wfs_source_audit.json` SHA256 `bdcb134bfed6d9278531653b80adf0d0adba20f07ad82faca190f88e7d369f44`
- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_causal_diagnostics.json` SHA256 `46e886e125550999bf62cbb46d226526d0eb7de20a1468138a312e259d0ca260`，实际运行 UTC04:57:02.846–05:00:01.555（2m59s）
- `artifacts/tmp_probes/source_physical_feasibility_20261225/wfs_source_provenance.json` SHA256 `1896de4a69cbeec36da7ef46700a4684c543b4de0c74e40867b9e167f2e55428`
- `artifacts/tmp_probes/source_physical_feasibility_20261225/wfs_lossless_provenance.json` SHA256 `a189c17830ec329c2ef2938a386576fc5295f3f03e601d46a392a5852b4fb776`
- `audit_wfs_source.py`、`run_f0_causal_diagnostics.py`、实际原文件、无损来源文件、完整 BC重放场与页及manifest均同研究 artifacts。

后续 F1 为保持旧冻结评价完全不变的兼容性研究，而非将已确认的 JPEG 伪金属编码为真实材料推荐。最终应由产品方明确是否在未来**另建版本化的物理合法源参考**；旧冻结历史必须保留，未授权不得做任何替换。

## F0 补充：JPEG 污染机理复现和另一真实资产的独立核实

不是只比较两个不同格式的文件。用官方同源16-bit lossless ARM（B全0）按四舍五入转U8，复用 Pillow/libjpeg 读到的原 JPEG quantization tables 与实际采样（JPEG components: Y 2×2、Cb/Cr各1×1，4:2:0），固定三种因果对照，不改变任何原文件。不假定源编码器版本一致。实际结果：

| WFS受控源压缩对照 | 全图非零Metal | 有效区非零Metal | 有效区>5码 | 与实际原JPEG有效区逐码相等 / Pearson |
|---|---:|---:|---:|---:|
| 实际原冻结JPEG | 1,470,156 | 37,355 | 4,892 | 100% / 1 |
| 从全零B的官方ARM重压、原量化表4:2:0 | 1,461,137 | 37,428 | 5,067 | 89.5967% / .934164 |
| 同量化表打包4:4:4 | 1,303,517 | 32,495 | 2,109 | 60.3776% / .437499 |
| 全零Metal独立灰度JPEG | 0 | 0 | 0 | 不适用相关系数 |

第一种重压平均相差仅0.211412个U8金属码，在没有任何原始金属信息的情况下复现原JPEG伪结构与泄漏水平。4:4:4仍不能消除打包色彩变换和量化污染；独立全零金属通道压缩则严格无漏。结合原官方文件精确原哈希、冻结裁片完全相等、官方无损同资产两个金属场全0、rough高相关配准，强有力地证明**源打包JPEG会产生非材质真实金属结构**。它不是对源JPEG生成器逐字节重建的宣称。

只按 manifest 元数据选择唯一另一件 ARM JPEG 模型 can_rusted，非按评价结果择样。官方原 manifest ARM JPEG 源哈希核实、当前API同一原JPEG MD5核实，官方同2K packed ARM PNG 的B与独立Metal PNG完全相等；原 can_rusted_0 (y,x)=(512,512) 的 rough与metal均逐像素100%相等于原JPEG。无损真实介电零值有效纹素78,471个，原 JPEG中37,214个非0（47.42%），8,669个>5/255（11.05%），最大码84；整个源 metallic JPEG/PNG Pearson 0.97552。不能因 can_rusted 是金属对象就把原应为零的锈区色度污染当作真金属；此为第二个实证，不表示所有素材均同一问题。现有 v4_sources manifest 七组 ARM PNG、两组 ARM JPEG；另外 old_drill_press、retro_multimeter、vintage_radio_transceiver 三个 source key 没有对应原文件 manifest（冻结fixture仍在、哈希正确，不等于缺失fixture）。如果后续要做全16窗来源审计，须取得这三个源的可验证原始无损文件/版本，或通过独立官方数据与原裁片的精确对应追溯，不能猜源。

WFS法线源 JPEG 与同2K官方无损源原图对应：有效区完整三分量单位长度平均绝对误差分别0.015827与0.001020，JPEG XY越界1个、无损0个；粗糙度低于既有.03最小值的有效区JPEG5,226、PNG8,067，说明此项不能都归因于JPEG，原作者确实有低粗糙度数据。不存在为过门限而静默剪切原参考的许可。

另基于原 UV 有效区，直接量化旧物理目标沿用的70%块覆盖筛选：

| 窗口 | 4px覆盖有效源质量 | 8px | 16px | 128px |
|---|---:|---:|---:|---:|
| denim |100%|100%|100%|100%|
| mud |100%|100%|100%|100%|
| WFS |97.11%|89.46%|78.57%|25.13%|
| drill |97.28%|94.78%|87.76%|47.89%|

WFS 128尺度只有2/16块满足70%，这会忽略其大量不规则UV区域，是独立于JPEG金属污染的物理代理目标覆盖缺口。不能据此确定全部LEAN评价误差原因，更不能利用Judge掩码补录；它给出下一轮源有效面积加权矩约束的可证伪方向。本次不改变任何预注册参数。

附加实证：

- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_wfs_jpeg_recompression_causal.json` SHA256 `d0b46c55591de0255f4ecad19729d2969e17624da78564c270bbf9ae11813e61`。
- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_can_rusted_source_audit.json` SHA256 `fa2b9a3ce59b42b590d89706a6b46ea5602b1fd7f00495540e74589133d6b369`。
- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_wfs_source_normal_roughness_audit.json` SHA256 `a5cca7d2332b3bcfbbe8f079859779620de0c8e0ed69ae4fd2a36fe718fdc63a`。
- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_source_uv_scale_coverage.json` SHA256 `deb9926e99b7a0c6291990168e08b70de12dc3c751f786ed2c9d09cd666705a1`。
- 可视证据图 `artifacts/gate_reports/source_physical_feasibility_20261225/f0_wfs_source_visual_evidence.png` SHA256 `f9b3776e18afc7e0f004416ce07c64e19c5934b668abf19a4cc219ee67623211`；同标准色标展示实际冻结 JPEG 金属场和官方无损全零场及真实UV有效区域。已人工视觉检查。无损源从未进入编码器或评价参考。

## F1 完整物理投影与分组矩约束验证（完成；两项新机制均未打开门禁）

预注册方案不变。运行 `run_f1_split_source_feasibility.py`（SHA256 `5d56b47c4a6d9c9af3d7d231569804f8ab11cd2e65c6d3d30cf6b1e9ce5c2494`）；实际完整 ledger `artifacts/gate_reports/source_physical_feasibility_20261225/f1_split_source_feasibility.json` SHA256 `0639c1e60144c028130787319d473575b423991c9d26b4b166046dd42ac05866`，UTC 05:01:10.782–05:10:44.242（9m33s）。RTX5060、原 .venv、原BC和Judge；4窗×N/NR共8次固定80步真实STE优化，按照独立前向物理组等价复用到P1/P2，未重复训练同一输入，64个非零检查点及8个未校正基线均各自真实完整BC重放。所有24个方法/窗口源选择先冻结，再调用独立完整Judge；最终由于精确拒绝更新与输入相同，只有6个独立选中场，其他18项通过输入与实际payload哈希完全相等复用评价，不能把同一输出重复计为独立研究通过。

### H1：漫反射能量保持的物理投影

P2用既有 glTF sRGB线性变换，在原有 (0<m≤5/255) 区投影到严格零metal并保持 Cdiff。其它物理场及未改像素精确不变。WFS弱金属总81170像素中改变243510个RGB标量（含UV inactive）；最大 Cdiff保持误差4.3703e−8，故实现确实符合源漫反射代数关系，但F0最大必然差.011318。结果：

| WFS | BC前 G1 IoU | BC前 checkerboard | BC后 G1 IoU | BC后 LEAN cov | BC后 checkerboard |
|---|---:|---:|---:|---:|---:|
| P1 原普通清零 | .7887 | 通过 | .7013 | .2059 | 通过 |
| P2 精确Cdiff补偿 | .7268 | 69.428 | .6829 | .2059 | 64.080 |

G1及G3原门槛不变，G2 checkerboard 上限1.45。P2 不仅未打开门禁，还将原 JPEG 伪金属扰动的能量补偿引入原本整体平滑的原色，数值地保持了污损参考的漫反射，却损坏了独立频谱与锁定结构。**不能靠把源JPEG假金属的损失从一个物理场转移至另一个物理场来称作合法修复。** 因此H1排除本机制作为修复路径，而非否定所有潜在物理投影。

### H2：分组矩约束和源非劣保护

固定物理组、每4×4源块trust region、原LEAN raw moments及原Adam/BC STE均实际执行；所有候选点保留真实硬件路由。以下记录未筛选前真实BC矩目标的最佳值（越低越好）；不能把被源非劣保护拒绝的值当作实际选中或通过结果。

| 窗口 | 原P1/P2实际矩目标 | N最佳非0点 | NR最佳非0点 | 实际各方法选中 |
|---|---:|---:|---:|---|
| denim | .009801 | .006677 | .007996 | 全step0 |
| mud | .043491 | .011165 | .011606 | 全step0 |
| WFS | .009827 | .030642 | .030266 | 全step0 |
| drill | .004950 | .029850 | .029584 | 全step0 |

全部64个非零实际BC检查点均存在源非劣约束违反，16个逻辑闭环方法全部选中原投影step0。denim/mud的某个矩标量虽然下降约31.88%/74.33%，实际逐像素斜率和源法线梯度受损；保守非劣机制正确保护原通过场，避免上轮A+对mud的LEAN损害。WFS和drill最好的非零点甚至不能改善原实际矩标量。WFS 128px尺度仅2个有效面积≥70%块，引入的源代理均值可能低估稀疏区域重要性；证据仅支持这组固定80步/局部trust与目标的失败，不等价于任何可行解的不可能性证明，不继续通过提升步数、信赖区、评价反馈或扫描权重来抢指标。

| 固定机制 | denim | mud | WFS | drill | 全四窗 |
|---|---|---|---|---|---|
| P1 | 过 | 过 | 败 | 过 | 否 |
| P2 | 过 | 过 | 败 | 过 | 否 |
| P1_N | 过 | 过 | 败 | 过 | 否 |
| P1_NR | 过 | 过 | 败 | 过 | 否 |
| P2_N | 过 | 过 | 败 | 过 | 否 |
| P2_NR | 过 | 过 | 败 | 过 | 否 |

24项逻辑结果18过，但未取得任何新增完整四窗的方法，三窗通过是有效基线得到保护，不是新压缩方法突破。WFS六方法均败，不能挑选其它窗代替。

### 独立审计和工程状态

`artifacts/gate_reports/source_physical_feasibility_20261225/f1_independent_audit.json` SHA256 `0404fea504eaaaca47afae4314b41859e4d7402847b0eef6df3daab4e93182b2`，独立复构全部72个真实BC检查点入参并验证预字段SHA、184个文件的逐文件SHA（910,547,968 B）、原真实BC payload；实际保存的BC页经工程独立软件参考解码，512核心与实际硬件字段最大差0；360/360 Halo一致，真实 plane0/plane1/plane2 分组字节断言全部完毕。N未变更plane0/plane2，NR未变更plane0，P1/P2同物理校正的plane1/plane2每个检查点精确相等。仍是全窗单一场裁出的规范Halo，不能当局部独立OEG有界解码证明。无CRC/真实2048B新码流或产品证书。

`artifacts/gate_reports/source_physical_feasibility_20261225/f2_gate_decision.json` SHA256 `9dee4d6bb10be8168ed08d757f18adff56fbce4b71099a6e6cc5bffe1bb5ac2a`。六固定方法全四窗均未通过；F2 16窗扩展门禁否。不开始B、空间图元新变体、多模式组合、真实码流或WGSL，也不执行可变码率逃生路径。此研究轮次先决瓶颈已找到、两种固定新机制均未解决旧合同兼容性，停止同路线试参。

`artifacts/gate_reports/source_physical_feasibility_20261225/final_guardrails.json` SHA256 `ba29ec37dbd1cbdfd414a5697d711b5130905b21c099032ce1a02fb59e9c4e9f`。四窗及原prior预检通过；原工程完整guardrails通过，0 source errors，42个正式生产源0违规，原12月25日Judge、BC、生产和离线DLL原SHA不变；原11项人工算法审查仍pending，不作产品审批宣称。

## 下一个需要用户明确授权的架构决定：另建可追溯物理源参考版本

**本轮价值不是找到0.25bpp解，而是证明评测上游存在真正的物理语义污染。** 若仍把成体系的打包JPEG色度伪金属当源确定性结构，同时把具备物理含义的介电金属零值作为硬约束，V4旧合同会继续将源污染、BC量化及材质表示能力混在一起，浪费后续研究时间。P2失败也说明为了兼容错误参考而转移伪信号不是可靠方案。

建议下一轮单独建立 V4.1 物理合法源参考（独立版本、非覆写），但**目前未创建/替换、需要用户授权**：

1. 保留现有V4 16窗，所有SHA、旧Judge、旧报告和历史基线不变。明确新源参考版本不是放宽质量门槛。先锁定原源manifest、官方lossless源版本和逐文件指纹；WFS、can_rusted已有来源实证。核实所有其它材质及三个未列原始源manifest的资产，需取得原工程/电脑的可验证无损源或同官方文件与冻结裁片的独立配准证据，不猜数据。
2. 建立统一导入规则：材质数据图用原始无损ARM/分立通道，RGB保持sRGB契约，normal/rough/metal/AO按实际线性物理语义导入；原生尺寸、原512裁片坐标、原UV、三维缝样本与盲测/回归划分保留。raw9固定确定性8bit表示仍用既有接口，记录原16bit→8bit规则；不针对材质改Judge、删除结构或挑窗口。对于仅有JPEG且无法确定作者金属/粗糙度真实值的输入，标为“来源不确定”，不能自动假定全零或伪造无损真值。
3. 预注册两个独立对照：旧源只换成经验证的真实Metal物理字段的因果诊断（不成为新产品参考），以及完整官方无损源一致转换的新版本；新版本须统一制定、冻结后才调用同一原Judge。旧V4与新Q数据版本的质量证据分开报告，不混合制造通过。
4. 原Judge V3、BC尾端、全部门槛及2048B/8px ABI原样保留。先跑新旧独立A0/A1/A2/A3，检查真实BC、全16窗、反射/不规则UV与接缝。如果WFS来源污染解除后Normal/LEAN仍失效，才针对新数据研究有效面积加权（不丢弃70%以下部分覆盖源区的物理贡献）的独立受约束矩求解，不重复本次失败输入信赖界/标量机制。
5. 只有新版本A可达性有完整证据，再重启B表示研究；仍需独立可证伪的多属性边界/共享结构表示，并保留已验证的低阶物理场。**来源正确不保证极限压缩能够实现**，旧A-ready窗在此前B/GS中仍有充分失败证据。不能以新基准更干净就宣称原码率通过。
6. 暂缓讨论可变码率逃生路径作为第一修复：改变码率并不能使伪金属参考物理正确。等来源和真实BC可达性明晰，再在质量不放宽前提下讨论硬上限或困难材料适用范围。此项仍需明确用户授权。

若要求连新参考版本也不得建立、始终在旧V4原JPEG参考下研究，应先取得对该源物理矛盾的明确合同决策；不能继续盲目训练或偷偷改Judge。保留旧基准、另建物理真实参考是目前优先建议。

## 实验脚本审计入口

- `artifacts/tmp_probes/source_physical_feasibility_20261225/audit_wfs_source.py` SHA256 `d732f2c94d355bff622edc72f9d8280ad8879d86d386f4d833a78dd415f03c31`
- `audit_other_manifest_arm_jpeg.py` SHA256 `66b2288fdbbc16693eddf638ec890ba9ed98d8bb67fb7fcdfe22a2fa53cb285b`
- `audit_jpeg_causal_recompression.py` SHA256 `eac1feadd78674958ea3e7c262308966d24964cdfec66d538d0f5593d20cb6df`
- `run_f0_causal_diagnostics.py` SHA256 `d4ceab78eec15ef611225918fbf076afc37837fb78ce50a9cf2f015c6b44a252`
- `run_f1_split_source_feasibility.py` SHA256 `5d56b47c4a6d9c9af3d7d231569804f8ab11cd2e65c6d3d30cf6b1e9ce5c2494`
- `audit_f1_and_gate.py` SHA256 `0c8df424adfdca308f462ed72b67fd0b0e57c85e61ac96a219a280848b959171`
- 全部F0/F1源、真实BC分块、原始矩、源选择和独立评价可审计记录位于 `artifacts/gate_reports/source_physical_feasibility_20261225/`。复制完整研究目录到新的唯一tag再复现，禁止覆写冻结ledger。除研究文档外，本轮不改原生产代码、不推远端。
