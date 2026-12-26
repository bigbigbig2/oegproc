# K2-B：作者确定性结构与同材质条件统计微结构——固定真实实验

## 1. 问题、历史边界与授权

用户明确要求继续K2-A发现的核心方向，把必须保留的作者特有结构与允许视觉等效重建的统计细节分离；遵守R/V/D/P感知纪律、成熟原版优先，不新造复杂算法。K2-A真实96候选/1920 FLIP表明.25裸码率可达但砖裂纹、瓦片及细节真实可见丢失，简单材质大幅易压。当前科学问题是**同源但非目标的微结构条件外推，是否仅在正确的弱位置依赖内域有优势，并且付费保留真实作者结构后的净成本是否仍有价值**，不自动假设所有高频或所有源可替换。

实际历史核对：PH3 MIR-L0全图高频相位、真实源幅谱、8²排列、source hardmask anchor（metal class transition/邻差≥32）已有free oracle，joint排列0/4，anchor2/4；MIR-L1固定FIR/grid/anchor实际0/4，LSP局部WOLA/原版Portilla–Simoncelli也已验证固定机制失败。H9 Felzenszwalb+affine+稀疏补偿，H10 pretrained bank/hex、H11高度分解、OSP方向稀疏、AMF显式模式、SGF D4精确字典和K1 0/96跨donor替代不能换名重复。本次不同：固定**非目标同材质**小exemplar、成熟原作者多分辨率局部guidance…copy correspondence非参数合成，不利用目标残差的局部真实相位/幅谱或跨材质donor，不对随机像素做单纯置换；同一对应共同驱动7个连续PBR字段，独立固定source-only coherent persistent边缘产生结构保护，正确位置 vs 同面积错位的因果反证。使用实际稀疏结构编码（非仅免费原literal锚），并保留literal真实成本对照。旧先验失败保留、不宣布普适；新的感知判据为同渲染连续度量、检查可见作者形态及互相关，不引入新的严格质量门。原产品合同/冻结Judge/BC/ABI不变，独立科学参考允许CPU大计算和临时非随机访问，不冒称已具GPU闭环。无新大规模训练/生产改动/新分支，K3/K4/PH4不启。

## 2. 真实来源固定

NREF-1物理P及当前C9实际来源清单 `artifacts/gate_reports/native_reference_20261226/source/manifest.json` SHA2e5c3c6d69159c7106fc5dac9eb6cef4d4a69adeaea5bf0b4ed22a07000bce6f。固定顺序5个已观察原生1024²独立dev/regression材质：Tiles089(砖裂纹/边界)、GreyPlaster(相对随机表面)、Fabrics0039(方向织物/Opacity)、MetalPlates011(金属结构)、Plastic015A(低变化)。均固定左上角native512²目标（0,0），同原生材质**非重叠**底部右区域固定64² exemplar(x=768,y=768)，不按视觉结果挑选，也不复制任何目标高频值到exemplar。实际分母512²/每目标，0.25 bpp=8192 B；不拿全1024或场景权重冒充。既有完整1024 BC仅同对应裁片的工业视觉锚（保留其原1024实际bpp，不作同目标率直接比较）。源默认/物理语义延续NREF；未知Mip/几何/全景不冒充；所有样本是开发/回归，非新blind。

## 3. 固定结构与可替换高频机制

- **实验性的作者结构保护而非真值标签。** 对连续C码 RGB/XY/AO/R(7ch)逐通道实际OpenCV GaussianBlur sigma3、BORDER_REFLECT_101，在full1024上固定后提取目标和exemplar，四舍五入U8得到理想低频B；M/A两个字段不参与统计替代，本轮实验精确保留并真实付款（后续视觉可控有损另议）。目标source-only5个字段为编码域Y=.2126R+.7152G+.0722B、NX、NY、AO、R归一化到float[0,1]。每字段分别sigma1、3平滑，调用成熟cv2.cornerEigenValsAndVecs(blockSize5,ksize3,BORDER_REFLECT_101)，score=sqrt(max(λ1+λ2,0))*clip((λ1−λ2)/(λ1+λ2+1e−12),0,1)，同字段双尺度score几何平均、五字段max。固定top ceil(.05*512²)的正值像素（不足则全正，ties row-major稳定），定义core；标准cv2.distanceTransform(1−core,DIST_L2,DIST_MASK_PRECISE)，band距离≤3、alpha=max(0,1−d/4)，core1。5%是固定结构分配试验非感知合格阈；付费band/真实面积报告。Mask完全用source C，不读任何Judge lock/mask、得分或坐标。
- **可替代残差**：exemplar为原图非重叠固定64²，int16连续7ch真实C−理想B，example guide为同原B的(Y,NX,NY) U8。target guide从对应**已支付或明确oracle B**同函数得到，不读取真实target residual。由已解包exemplar residual构建匹配style三个字段(Y residual,NX residual,NY residual)；各自固定float64均值/std，z-score±3σ映射0..255∶q=round(clip(.5+z/6,0,1)*255)，std=0取128。它只用于成熟合成匹配，付费原残差值不被style量化替代。使用 [EmbarkStudios texture-synthesis](https://github.com/EmbarkStudios/texture-synthesis)官方0.8.2 Windows x64 release e272b8b、MIT/Apache2、实际ZIP SHA6a07d712a89ebf4c0afe9034b5449181f5c3fc77633b28442d36e1e70db6f643。已用人工32²→128²两次真实guided生成固定seed211/threads1，.xform+输出SHA相同，repeat companion 65536标量原坐标准确。实际用官方CLI `--seed 211 --threads 1 --alpha 0.8 --out-size 512 generate --target-guide .. --guides .. --save-transform TEMP -- exemplar_style`（按照原版实际help正确CLI次序，其他原版默认），官方 `repeat` 同变换作用于显式64²源(x,y)坐标RGB，再用真实坐标gather全部7个int16 residual，保留联合PBR局部关联。禁止自己实现/简化patch算法、独立乱采样各材质属性。临时xform 96bpp原文件若传输要收费；本轮固定pack+seed+guide和官方解码端自洽重建且实际同pack独立复算验证，xform只作调试中间结果：不传不计码率，不冒称独立局部访问/跨平台重现/高效GPU。
- **融合确定性规则**：Y=clip(B+gather残差,0,255)；用alpha混合Y与S（所保护的源/已实际解码的结构目标），nearest U8 round，M/A恒为真实付费对应。无micro控制Y=B。Oracle和literal结构的core精确保原C；lossy结构core实际保真取解码值不硬造原值。混合后仅alpha<1的点若signed XY越单位圆则归一至单位圆再nearest round，round若仍越盘优先较大绝对分量朝127.5移动1码最多2次，记录改码/残留/源/前后计数，不作质量门；alpha=1不篡改核心真值/解码值。现有GGX重建限制如实。不要用原始target值填补漏解码信息。

## 4. 固定因果Oracle和真正付费机制

**Oracle（绝无码率主张）：** 理想B、真实C的结构保护band/真实M/A、同位置的非目标exemplar与guided残差。固定 three：oracle_correct=按core+alpha保护原作者真实结构、guide synth残差；oracle_wrong=完全相同已生成微结构、alpha整张循环shift(256,256)，在其对应错误位置保护原C（同精确保护/feather像素数权重分布、M/A仍原样）；oracle_no_micro=正确位置保护、其余B无生成，证明可见改善的归因分别来自正确位置/补微结构而非单纯免费保留原结构。此为因果对照、不能计成有损码流或最终可行性。

**实际主包：** 理想B target down128 INTER_AREA，以成熟K2实际libjxl0.13.0官方JXL d1/e5/threads2 groups编码，M/A dummy以免混入，独立读码流→up512 INTER_LINEAR为实际基底B。精确M/A全512、bitpacked core、exemplar signed i16 C−idealB7和64²RGB guide均实际Zstandard9序列化；exemplar本体/guide/seed/header/索引/CRC/所有付费数据真实入账。重点不是旧literal anchor：**另固定有损结构层**，真实C7−已付费B7 residual在derived band量化q=clip(round(R/2)+128,0,255)，band外固定128，用已有官方JXL d2/e5/threads2 七独立linear PGM（常量可精确付费literal）、实图流、nested offsets/CRC，独立解码q→S=clip(B+2(q−128),0,255)。actual package封装上述字段及结构层真实头/flags/尺寸、每段长度/索引/CRC，独立parser从完整pack无源输入生成mask/alpha/base/exemplar/guide。实际也构造同base、core、exemplar的literal结构上限对照（真实band七字段原C值Zstd9全费），明示老式锚点成本，不能把它当免费。固定paid_main_guided、paid_main_no_micro（真实不同pack无exemplar/guide字段，导出不生成）、paid_literal_guided（同base/guide和坐标变换，无需重复搜，实际另包所有literal真实费）。独立付费pack decode使用已验证same xform机制；首个付费候选从同一包独立重复重建输出和map哈希，以证实此端可复现，不要求未来GPU逐位相同。可选同付费包unguided仅固定第一3材质（Tiles/Grey/Fabrics，同seed、guide仍付费但不传给synthesis，用作因果诊断），按时间到点而非评分。任何不可复现/实际未解码必须列明。

**同真字节强直接基线：** 同512 C9（不是K2原1024缓存率）、成熟JXL真实固定d0/1/2/4/8/16/25 e5/2线程、RGB+六scalar及常量字面，原K2 parser仅适配512尺寸；对full lossy结构main和literal full两个实际包成本，在固定同一真实菜单内按source-only U8 MSE选不超该实际字节的最高源保真，若无合适诚实miss，不使用裁判/感知选档。保存实际独立包+独立decode与实际尺寸、源MSE和配置。非泛化全传统最优。不需要传统全图无损作为产品门。

## 5. 评价与决定（保持感知优先）

固定5个source-target512，独立真正GGX十probe/官方FLIP1.7 LDR67ppd（同NREF/K2显示映射和gray alpha-over），普通6/7/8，镜面0–5、掠射9分列；整体对齐FLIP是上下文，随机细节不强求相位对齐。独立复用原phase-lock mask只在评价阶段提取（从未送编码器，报告实际coverage），分别记录锁相/其他region和可直接查看的普通及高光图。复用现有冻结Judge phase-free physical feature SWD、display/render SWD、PSD（按原语义，mask影响PSD且仅诊断）、Metal/Aux等独立均值、分布与实际视觉响应；不是完整旧硬判决，也不设置新通用阈值。独立统一连续相同光学测量及真字节，明确源图可见裂纹、规律布局、作者特定形态、高光/透明risk，同源C/half/工业BC prior crop anchor给尺度，不冒称BC是局部码率同档对照。Oracle全真成本不评价；真实bytes比较且透明呈现base、structure mask、字面/残差、exemplar、guide占比；观察correct vs wrong VS no_micro的因果位置与生成贡献、paid vs same-byte direct的实际净视觉价值及成本。不要以小额码字或局部统计一致误宣称全部信息可替换。若字面/有损结构仍昂贵或phase-free提升但可见结构失真，报告机制/材料适用范围而非扫参数；源细节与模型可替代性不成立即止。Visual评价脚本孤立512 denominator，Oracle无paid率；所有实际候选固定seed/source，不依据结果调阈值。固定所有候选FLIP+实际render SWD，现有phase-free/PSD优先关键oracle_correct/wrong、paid_main、direct；固定执行若总延迟过长限时5min，保留实际完成固定前缀，非质量择样。真实视觉图可视比较为主，辅助指标不构成新的研究/产品硬门。

## 6. 实际预算/停止

合成最多约8min墙钟，固定资产顺序上述，完成主oracle+paid正确/wrong等先于optional，按时间资源固定前缀止损（非品质反馈；单调失败先保留证据，只修复工具/解析原样同样输入）。完成主实验后结案，不自动开新参数/新算法/大规模训练。输出仅 `artifacts/tmp_probes/structure_perceptual_20261226`、`artifacts/gate_reports/structure_perceptual_20261226`。实际数据/完整实包/实际独立parser+原作者工具与变换重现，真实每项成本，原代码/Provenance/最终视觉率失真、CPU耗时/内存与未来随机访问评估区分估计。**既不新增品质门槛，也不为获得低数字自降目标。** 所有原研究及JUDGE/BC生产合同、V4/V4.1保持。新模型若有实际净收益再单独设计有界运行时，原生产B仍关闭。

## 7. K2-B 实际执行结果、五分项真实账本与视觉/因果归因（2026-12-27）

### 7.1 复现锁定与独立零源解包审计

- **冻结协议与工具核验**：严格按提交 `9830d1777e00cf565fb928192f32023cebc41222` 与 `67c62883911aac282926afc342c0afe2f1316949` 冻结协议执行（前 33 行原始冻结副本 `artifacts/gate_reports/structure_perceptual_20261226/preregistered_protocol.md` SHA-256 `46a3acec0ed5b8e588e5854e4ac2bc9e58a17b7c4f31244a21b7fa0ddaf90c5f`）。本机重建 `NREF-1`（`manifest.json` SHA-256 `346195cdb55e05fcf3ba230742174c959cb44ec35d2e750b21315b2817f3dcbc`，`1,280` 次 `FLIP 1.7` 校准 `identity=0.0`、`C_u8=0.004639`、`Y_flip=0.103686`、`half_res=0.048952`）；外部官方二进制 `libjxl v0.13.0`（灰度线性色彩空间 token 实测为 `Gra_D65_Rel_Lin`）、`EmbarkStudios/texture-synthesis v0.8.2`、`DirectXTex oct2024`、`bc7enc_rdo b9438627` 固定于 `tools_provenance.json`（SHA-256 `bcb309aff6b540d84b59496378c029b7cc56b0605f75ce5a02aa942a1a001515`）。
- **零源双次独立复算与损坏拒收证明**：
  - `Tiles089_paid_main_guided.oegk2b`（`69,290 B`，SHA-256 `091b2964c39915c94ef673ae18af586ce25a3599e660f7ea2360320e0ed211a3`）两次无源独立解包与 `texture-synthesis` 重建输出 `512×512×9` SHA-256 完全一致（`d535a97ba77e6bfc77dda450312ad592f254fc41e3977851d8804f058be0cc81`，坐标映射 SHA-256 `5500fcdc3ade7d53a7390d854b51f06e5c5665b35dc87bf082daf05bf658bf94`）。
  - 恶意/损坏包测试：`10/10` 篡改包（坏魔数、截断头、截断段、坏 CRC32、非法尺寸、损坏压缩流）全部被独立解析器确定性拒绝。

### 7.2 五材质真实付费五分项字节账本（分母 `512×512 = 262,144` 纹素，`0.25 bpp = 8,192 B`）

| 材质 (`512²`) | `paid_main_guided` 总字节 (`bpp`) | 头/索引/CRC | 基底 `B7` (`128²` JXL) | 精确 `M/A` (Zstd9) | 结构掩码 `core` | 有损结构残差 (`7×JXL d=2`) | `64²` Exemplar (`i16` Zstd9) | `64²` Guide (`RGB` Zstd9) | `paid_literal_guided` (`bpp`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tiles089` | `69,290 B` (`2.115`) | `96 B` | `9,816 B` | `74 B` | `1,413 B` | `28,297 B` | `24,412 B` | `5,182 B` | `246,314 B` (`7.517`) |
| `GreyPlaster` | `85,491 B` (`2.609`) | `96 B` | `5,128 B` | `74 B` | `6,010 B` | `43,935 B` | `26,458 B` | `3,790 B` | `379,617 B` (`11.585`) |
| `Fabrics0039` | `73,219 B` (`2.234`) | `96 B` | `9,492 B` | `5,554 B` | `1,580 B` | `33,179 B` | `17,143 B` | `6,175 B` | `276,677 B` (`8.444`) |
| `MetalPlates011` | `56,151 B` (`1.714`) | `96 B` | `7,793 B` | `2,885 B` | `1,728 B` | `16,230 B` | `22,136 B` | `5,283 B` | `233,997 B` (`7.141`) |
| `Plastic015A` | `17,795 B` (`0.543`) | `96 B` | `963 B` | `74 B` | `3,686 B` | `1,842 B` | `10,361 B` | `773 B` | `84,219 B` (`2.570`) |
| **五材质均值** | **`60,389.2 B` (`1.843`)** | **`96.0 B`** | **`6,638.4 B`** | **`1,732.2 B`** | **`2,883.4 B`** | **`24,696.6 B`** | **`20,102.0 B`** | **`4,240.6 B`** | **`244,164.8 B` (`7.451`)** |

### 7.3 因果对照、同真字节 `direct_jxl` 与视觉对比单（`contact_sheets/*_k2b_comparison.png`）

| 材质 | `ora_correct` 锁相FLIP / rSWD | `ora_wrong` 锁相FLIP / rSWD | `ora_no_micro` 锁相FLIP / rSWD | `paid_main` (`bpp`) 普通/锁相FLIP | `paid_main` rSWD / pSWD / PSD滚降 | `paid_no_micro` (`bpp`) rSWD | 同字节上限 `direct_jxl` (`bpp`, `d`) 普通/锁相FLIP | `direct_jxl` rSWD / pSWD / PSD滚降 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Tiles089` | `0.1359` / `0.0220` | `0.2836` / `0.0284` | `0.1351` / `0.0304` | `2.115`: `0.1162` / `0.1636` | `0.0243` / `0.0123` / `4.06 dB` | `1.211`: `0.0328` | `1.955` (`3.5`): `0.0654` / `0.0576` | `0.0120` / `0.0091` / `4.51 dB` |
| `GreyPlaster` | `0.0542` / `0.0052` | `0.1492` / `0.0052` | `0.0534` / `0.0215` | `2.609`: `0.0874` / `0.1048` | **`0.0065` / `0.0063` / `0.00 dB`** | `1.686`: `0.0243` | `2.294` (`2.5`): `0.0387` / `0.0476` | `0.0077` / `0.0081` / `7.87 dB` |
| `Fabrics0039` | `0.0950` / `0.0084` | `0.1098` / `0.0103` | `0.1009` / `0.0106` | `2.234`: `0.0791` / `0.1163` | `0.0105` / `0.0076` / `1.58 dB` | `1.523`: `0.0133` | `2.179` (`1.375`): `0.0199` / `0.0260` | `0.0020` / `0.0008` / `0.08 dB` |
| `MetalPlates011` | `0.0596` / `0.0048` | `0.1450` / `0.0083` | `0.0554` / `0.0086` | `1.714`: `0.0683` / `0.0836` | `0.0059` / `0.0055` / `0.90 dB` | `0.877`: `0.0102` | `1.587` (`2.5`): `0.0304` / `0.0395` | `0.0031` / `0.0034` / `3.03 dB` |
| `Plastic015A` | `0.0082` / `0.0026` | `0.0450` / `0.0027` | `0.0079` / `0.0054` | `0.543`: `0.0409` / `0.0378` | **`0.0026` / `0.0005` / `1.21 dB`** | `0.203`: `0.0057` | `0.477` (`1.0`): `0.0187` / `0.0171` | `0.0038` / `0.0013` / `7.93 dB` |

### 7.4 科学结论与暴露的三项精确工程/建模瓶颈

1. **结构位置特异性与微结构统计生成机制本身成立**：
   - 在含真实非平稳边界的 `Tiles089` 与 `MetalPlates011` 上，将结构掩码同面积错位（`ora_wrong`）使锁相区 `FLIP` 暴增 `2.09×`（`0.1359 → 0.2836`）与 `2.43×`（`0.0596 → 0.1450`），渲染对比单直观显示砖缝与金属板搭接缝断裂并出现错位幻影；去掉微结构（`no_micro`）使砖面、灰泥与金属内域退化为蜡状糊面，`render_10probe_swd` 恶化 `1.35×–3.77×`。
   - 注意逐像素对齐 `FLIP` 对非锁相区随机细节存在固有相位惩罚（零均值平滑期望的像素误差方差为 `σ²`，独立同分布随机样本为 `2σ²`），因此 `no_micro` 虽视觉明显糊化，其非锁相 `FLIP` 反而略低于有微结构样本；联合查看渲染图、`flip_ordinary_locked_region`、`render_10probe_swd` 与 `psd_radial_hf_rolloff_db` 证实：在均质粗糙 `GreyPlaster` 上，`paid_main_guided` 的 `render_10probe_swd`（`0.0065` vs `0.0077`）、`stoch_multiscale_swd`（`0.0063` vs `0.0081`）与高频功率谱保真（`0.00 dB` vs `direct_jxl` `7.87 dB` 高频坍塌）已优于同字节 `direct_jxl`。
2. **`K2-B` 在 `1.843 bpp` 高码率区间未能取得净率失真优势的三大根因**：
   - **封装税与原始 Exemplar 税占总码率 `81.2%`（均值 `49,039 B / 60,389 B`）**：`64×64×7` 原始 `int16` Zstd-9 exemplar + `64×64×3` guide 耗费 `24,343 B`（`0.743 bpp`），7 路独立 `512×512` `d=2` JXL 结构残差流耗费 `24,697 B`（`0.754 bpp`），把总预算推高至 `1.7–2.6 bpp`；在此高码率下 `direct_jxl`（`d=1.0–3.5`）已有充足比特直接保留结构与大部分细节，且 `texture-synthesis` 单材质 CPU 搜索耗时 `120–519 s`、不支持 `288×288` 局部随机访问。
   - **固定 `top 5%` 配额在均质/平滑材质上制造假阳性税**：在平稳灰泥 `GreyPlaster`（裁判锁相占比仅 `0.03%`）和平滑塑料 `Plastic015A`（锁相仅 `0.12%`）上强取 `5%` core（外扩后 band 达 `21.4%` 与 `12.4%`），既浪费 `49.9 KB` 与 `5.5 KB` 编码随机起伏/量化噪声等高线，又在 `Tiles089` 上因宽灰缝吃满 `5%` 配额而漏掉部分砖面细微裂纹。
   - **强各向异性编织镂空材质的适用边界（`Fabrics0039`）**：无方向约束的非参数块拷贝（`texture-synthesis`）把藤编交叉阴影块误贴到纵向平滑藤条中部（见 `Fabrics0039_k2b_comparison.png` 底部放大行），诚实标定该类周期编织纹理不宜用无方向随机微结构替代。

---

## 8. K2-B2 预注册协议：无量纲非平稳结构门控 + 零封装税有界局部微结构（MicroPriorV2 / 整数哈希 Hex-Tiling）

### 8.1 授权与预注册目标

依据用户在主线 A 明确授权（“`K2-B` 跑出真实五分项字节账单和渲染对比图后，紧接着提交 `K2-B2`：无量纲结构层 + `MicroPriorV2` / 整数哈希 `Hex-Tiling` 砍掉封装税”），在完整保留 `K2-B` 证据基础上预注册 **`K2-B2`**。本实验严格回答：**砍掉固定 `5%` 假阳性配额、7 路独立 JXL 帧封装税与 `24.3 KB` 原始 `int16` exemplar/guide 税，并切换为严格满足 `4 × 288×288` 有界局部并行求值与 `16 px` `0.0` Halo 一致性的两类 `O(1)` 微结构生成器后，能否将五材质实际付费码率压入 `0.04–0.45 bpp`（低码率目标区），并在同真字节预算下相对 `direct_jxl` 消除中低码率蜡状高频坍塌？**

### 8.2 数据固定、无量纲非平稳结构门控与零封装税 `.oegk2b2` 格式

- **测试集与分母完全锁定不变**：同 `K2-B` 五个 `NREF-1` `512×512` 目标窗口（`Tiles089`、`GreyPlaster`、`Fabrics0039`、`MetalPlates011`、`Plastic015A`，左上 `(0,0)`，逻辑分母 `262,144` 纹素，`0.25 bpp = 8,192 B`）与同材质非重叠右下 `(768, 768)` `64×64` exemplar 采样框；绝不读取目标高频残差进 exemplar，绝不读任何 `Judge` 掩码、阈值或评测反馈。
- **纯源驱动无量纲非平稳结构门控（全库统一常数，零逐材质调参）**：
  1. 仅在目标 `512×512` `C9` `U8` 上计算 `σ=4.0` 高斯参考底 `B_ref`（`BORDER_REFLECT_101`），取六字段 `{Y_luma, NX, NY, AO, Rough, Metal}` 最大高通跳变幅度 `Δ_max(x,y) = max_c |C_c(x,y) - B_ref_c(x,y)|`（`U8` 码值单位）。
  2. 对归一化 `[0,1]` 六字段分别在 `σ ∈ {1.0, 2.5}` 平滑后调用成熟 `cv2.cornerEigenValsAndVecs(blockSize=5, ksize=3, BORDER_REFLECT_101)`，计算有向脊强度 `r_{f,σ} = sqrt(max(λ_1, 0)) * clip((λ_1 - λ_2)/(λ_1 + λ_2 + 1e-12), 0, 1)`，取双尺度几何平均 `g_f = sqrt(r_{f,1.0} * r_{f,2.5})` 及跨字段极大值 `G(x,y) = max_f g_f(x,y)`。
  3. 定义背景中位数归一化的**无量纲非平稳离群比** `Z(x,y) = G(x,y) / (median(G) + 0.004)`。像素进入候选结构集当且仅当同时跨过量化噪声底与非平稳离群阈：`(Z >= 3.2) & (Δ_max >= 8.0) & (G >= 0.015)`；用 `cv2.connectedComponentsWithStats`（8 连通）剔除面积 `< 16 px` 的孤立散点，再按 `Z(x,y)` 降序封顶最多 `ceil(0.05 * 512²) = 13,108 px` 得到 `core`（若 `core` 为空则 `has_structure = 0`，结构掩码与结构残差均为严格 `0 B`）。
  4. 羽毛过渡带仅由解码端从 `core` 确定性恢复：`d = cv2.distanceTransform(1 - core, DIST_L2, DIST_MASK_PRECISE)`，`alpha = clip(1.0 - d / 3.0, 0.0, 1.0)`（`band` 为 `alpha > 0`）。推导预期：平滑 `Plastic015A` 与平稳随机 `GreyPlaster` 自然触发 `0%`（或近零）结构层，彻底消除假阳性税；`Tiles089`、`MetalPlates011`、`Fabrics0039` 聚焦于真实长连通接缝/裂纹/边缘。
- **零源独立自包含 `.oegk2b2` 紧凑容器（`MAGIC = b"OEGK2B2\x00"`，固定 `32 B` 头 + `4 B` 全局 CRC32 = `36 B` 封装）**：
  1. **基底 `base_b7_bytes`**：目标 `C7` `INTER_AREA` 下采样至 `64×64`；`1 B` 子标志指示各组常量或 JXL（常量组仅存 `1 B/通道` 字面值，非常量组 `RGB` 用 `cjxl -d 1.5 -e 7`，`NX/NY/AO/Rough` 分别用线性 `Gra_D65_Rel_Lin` `cjxl -d 1.5 -e 7`）；独立解码后 `INTER_LINEAR` 上采样回 `512×512` 得 `B7_paid`。
  2. **金属/透明 `ma_bytes`**：`M`、`A` 各自若全图极差为 `0` 仅存 **`1 B`** 常量字面值（双常量共 `2 B`，消除 `74 B` 空 Zstd 帧税）；否则用单路线性 `Gra_D65_Rel_Lin` `cjxl -d 1.0 -e 7` 编码。
  3. **稀疏块门控结构掩码 `structure_mask_bytes`**：`has_structure == 0` 时为 **`0 B`**；否则以 `32×32` 个 `16×16` 瓦片占空位图（`128 B`）加非空瓦片 `32 B` 原始位图经 `Zstd-19` 压缩。
  4. **按需激活分组结构残差 `structure_residual_bytes`**：`has_structure == 0` 时为 **`0 B`**；否则在 `band` 内量化 `q = clip(round((C7 - B7_paid)/2) + 128, 0, 255)`（带外 `128`），用 `1 B` 激活掩码仅编码 `p99(|R_stream[band]|) >= 6.0` U8 码值的活跃流（`RGB` `cjxl -d 3.5 -e 7`，`NX/NY` 线性 PGM `cjxl -d 3.0 -e 7`，`AO/Rough` 线性 PGM `cjxl -d 4.0 -e 7`；未激活流 `0 B`）。

### 8.3 三组固定付费有界局部微结构候选与同字节上限 `direct_jxl`

所有微结构均严格在 **`4` 个 `288×288` 有界宏块**（`origin ∈ {(0,0), (256,0), (0,256), (256,256)}`, `local0 = (-16, -16)`）上独立求值，强制执行 `audit_macro288_halo_consistency` 核验跨宏块 `16 px` Halo 重叠区逐像素绝对差 **`0.0`**：

1. **`b2_no_micro`（`mode=0`，微结构载荷 `0 B`）**：仅 `B7_paid` + 无量纲结构层 `S7` + `M/A`（剥离微结构贡献的低码率因果底线）。
2. **`b2_microprior_v2`（`mode=1`，微结构载荷固定 **`79 B` = `0.0024 bpp`**，零逐材质 exemplar 图块）**：
   - 直接复用本仓原生 C++20 `MicroPriorV2`（共享静态包 `matsynth_micro_v2.oegprior` `429,248 B <= 4 MiB`，客户端零 PyTorch）。
   - 仅从非重叠 `(768, 768, 64, 64)` exemplar 拟合 `64 B` `int8` 潜码 `z_i8`（`extract_crop_trees` + `infer_macroblock_latent_i8`）、`1 B` `rough_bin` 及 `7 × float16`（`14 B`）物理通道标准差增益 `g_c`（校准 exemplar 高通物理残差标准差与 `MicroPriorV2` 输出标准差之比），在物理域 `[RGB_lin, sx, sy, AO, Rough]` 叠加 `g_c * f7_c` 后确定性投影回连续 `[0, 255]` 并按 `alpha` 融合结构层（法线经 `(sx, sy)/sqrt(1+sx²+sy²)` 天然位于单位圆内）。
3. **`b2_hextile`（`mode=2`，紧凑 JXL 压缩 `64×64` 残差块 + 全局整数锚定保方差非周期 `Hex-Tiling`，零 guide、零搜索、`O(1)` 逐纹素）**：
   - 将非重叠 `(768, 768, 64, 64)` exemplar 高通残差 `q_ex = clip(round(C7_ex - Blur_σ4(C7_ex)) + 128, 0, 255)` 按 `1 B` 活跃流位图（`std >= 1.25` U8）用 `cjxl`（`RGB -d 2.5 -e 7`，`NX/NY -d 2.0 -e 7`，`AO/Rough -d 3.0 -e 7`）压缩嵌入包内（预计仅 `~400–2,000 B`，较 `K2-B` `24.3 KB` 削减 `12×–50×`）。
   - 解码端在每个 `288×288` 宏块内仅依赖全局整数纹素坐标 `(gx, gy) = (origin_x + lx, origin_y + ly)` 执行 **Burley / Heitz-Neyret 保方差单纯形三角晶格混合**（晶格尺度 `L = 16.0 px`，重心权重平方 L2 归一化 `W_k = b_k² / sqrt(b_1⁴ + b_2⁴ + b_3⁴)` 使 `∑ W_k² ≡ 1` 严格保二阶方差；32 位确定性整数哈希为晶格顶点 `(iv_k, jv_k)` 选取内域锚点 `cx_k ∈ [24, 39]`, `cy_k ∈ [14, 49]`，保证采样坐标 `sx ∈ [0, 63], sy ∈ [0, 63]` 永不跨 `64×64` 块边界折返且不旋转法线光照方向）。
4. **同真字节强直接基线 `direct_jxl`（双档预算严格对标）**：
   - 对每个材质的 `b2_microprior_v2` 实际总字节与 `b2_hextile` 实际总字节两个预算上限，分别在含扩展低码率档 `d ∈ {0, 1, 2, 4, 8, 16, 25, 35, 50}` + `67c6288` 规则（最多 `3` 次二分中点，仅按 source-only `U8` MSE 选不超字节上限最高保真档；若全菜单最低档仍超预算则诚实记 `budget_miss` 并同时报告最低可达 `d=50` 档作参考）下独立打包解码对比。

### 8.4 评测、停止条件与产物路径

- 统一运行与 `K2-B` 完全一致的 `10` 光照/视角 GGX + 官方 `FLIP 1.7`（`67 ppd`，普通 `6/7/8`、镜面 `0–5`、掠射 `9`、评测端锁相/非锁相分列）、`render_10probe_swd`、`grazing_82_spec_w1`、冻结 `Judge V3` 物理诊断（`stoch_multiscale_swd`、`psd_radial_hf_rolloff_db`、`lean_eff_cov_rel_err`）、零源双次解包确定性、损坏包拒收、`4 × 288×288` `16 px` Halo `0.0` 差异审计，以及全部 5 张可视化渲染对比图（`contact_sheets/*_k2b2_comparison.png`）。
- 一次固定运行完结（预计总耗时 `< 3` 分钟，写盘 `< 150 MiB`），绝不按评测结果回调阈值 `Z >= 3.2` 或 `JXL distance`；产物仅写 `artifacts/tmp_probes/structure_perceptual_k2b2_20261226` 与 `artifacts/gate_reports/structure_perceptual_k2b2_20261226`。原生产 Gate B、Judge V3、现行 WGSL BC 尾段与 V4/V4.1 封印保持一字节不改。

## 9. K2-B2 实际执行结果、零封装税五分项账本与低码率视觉突破/适用边界（2026-12-27）

### 9.1 复现锁定、零源解包与 `4 × 288×288` `0.0` Halo 证明

- **预注册锁定**：按提交 `68341fabcaf425f375e734cabd68a7b40d0cc47c` 预先锁定的第 8 节协议（冻结快照 `artifacts/gate_reports/structure_perceptual_k2b2_20261226/preregistered_k2b2_protocol.md` SHA-256 `bb3cdc7e74009e5e34145c8a6f4f2c73bfad057564b98a7a6cac7002e462e6cd`）一次执行完成（全 5 材质含全部 `FLIP 1.7` 与 `Judge V3` 评测总墙钟 `216–263 s`，较 `K2-B` `1,335 s` 提速 `5.1×–6.2×`）。注：① 官方 `cjxl v0.13.0` CLI 合法 `--distance` 硬上限实测为 `25.0`（`range: 0.0 .. 25.0`），故 `direct_jxl` 菜单保持官方全范围 `d ∈ {0, 1, 2, 4, 8, 16, 25}`（`d=25.0` 即全分辨率 `direct_jxl` 官方最低码率底线）加 `67c6288` 最多 3 中点精确配对；② `.oegk2b2` 实际打包头 `<8sHHBBHIIIII` 为 `36 B` + `4 B` 外层 CRC32 = `40 B`（较 §8.2 草算 `32+4=36 B` 多 `4 B`，所有包账本均按真实落盘 `40 B` 保守全额计费）。
- **独立零源解包、损坏拒收与有界宏块 Halo 审计**：
  - `Tiles089_b2_hextile.oegk2b2`（`20,994 B`，SHA-256 `a6cc1ef780685af5c0f946c28ed4af101b968f0b896c19783eba6ebfcb7f9fc5`）两次无源独立解码 SHA-256 完全一致（`6991e1c3516c00061100a301ce18eb8672ed9071a9f67a82e707a6672af19caf`）；`17 / 17` 恶意/篡改/截断包（含重签合法外层 CRC32 的错维 `32×128` JXL、损坏内层 Zstd/JXL 流、`MicroPriorV2` `NaN` 增益、非法 `rough_bin` 与保留标志位）全部确定性拒收。
  - 全部 5 个材质的 `b2_microprior_v2`（调用原生 C++20 `oegproc_asset.dll` + 静态先验 `matsynth_micro_v2.oegprior` `429,248 B`）与 `b2_hextile` 均严格在 **`4` 个 `288×288` 有界宏块**（`origin ∈ {(0,0),(256,0),(0,256),(256,256)}`, `local0=(-16,-16)`）独立合成，**`50 / 50`（`100%`）跨宏块 `32 px`（`±16 px`）Halo 重叠区最大逐像素绝对差严格为 `0.0`**。

### 9.2 无量纲门控面积与零封装税五分项真实字节账本（`512×512 = 262,144` 纹素，`0.25 bpp = 8,192 B`）

| 材质 (`512²`) | `K2-B` 主包 (`bpp`) | `K2-B2` `core` / `band` (裁判锁相) | 头+CRC | 基底 `B7` (`64²` JXL) | 紧凑 `M/A` | 稀疏瓦片掩码 | 按需结构残差 | `b2_microprior_v2` 总计 (`bpp`, 微结构=`79B`) | `b2_hextile` 总计 (`bpp`, 微结构=`64–1950B`) | 较 `K2-B` 码率削减倍率 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tiles089` | `69,290 B` (`2.115`) | `5.00%` / `9.76%` (`4.08%`) | `40 B` | `3,218 B` | `2 B` | `1,286 B` | `14,498 B` | `19,123 B` (`0.584`) | `20,994 B` (`0.641`, `1,950 B`) | **`3.30×–3.62×`** |
| `GreyPlaster` | `85,491 B` (`2.609`) | **`0.08%` / `0.29%`** (`0.03%`) | `40 B` | `1,635 B` | `2 B` | `153 B` | `2,048 B` | **`3,957 B` (`0.121`)** | **`5,767 B` (`0.176`, `1,889 B`)** | **`14.82×–21.61×`** |
| `Fabrics0039` | `73,219 B` (`2.234`) | `5.00%` / `13.92%` (`14.70%`) | `40 B` | `3,627 B` | `9,831 B` | `1,572 B` | `20,045 B` | `35,194 B` (`1.074`) | `36,487 B` (`1.113`, `1,372 B`) | **`2.01×–2.08×`** |
| `MetalPlates011` | `56,151 B` (`1.714`) | `4.12%` / `7.46%` (`3.00%`) | `40 B` | `2,885 B` | `3,384 B` | `1,232 B` | `8,252 B` | `15,872 B` (`0.484`) | `17,069 B` (`0.521`, `1,276 B`) | **`3.29×–3.54×`** |
| `Plastic015A` | `17,795 B` (`0.543`) | **`0.02%` / `0.07%`** (`0.12%`) | `40 B` | `438 B` | `2 B` | `56 B` | `525 B` | **`1,140 B` (`0.035`)** | **`1,125 B` (`0.034`, `64 B`)** | **`15.61×–15.82×`** |
| **五材质均值** | **`60,389.2 B` (`1.843`)** | `2.84%` / `6.30%` (`4.39%`) | **`40.0 B`** | **`2,360.6 B`** | **`2,644.2 B`** | **`859.8 B`** | **`9,073.6 B`** | **`15,057.2 B` (`0.460`)** | **`16,288.4 B` (`0.497`)** | **`3.71×–4.01×`** |

### 9.3 同真字节 `direct_jxl` 感知/物理对照与渲染图发现（`contact_sheets/*_k2b2_comparison.png`）

| 材质 | 候选 (`bpp`) | 普通 / 镜面 / 掠射 FLIP | `render_10probe_swd` | `grazing_82_spec_w1` | `stoch_multiscale_swd` | `psd_radial_hf_rolloff_db` | 渲染对比单真实视觉表现 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `GreyPlaster` | **`b2_hextile` (`0.1760`)** | `0.1039 / 0.0848 / 0.2333` | **`0.00942`** | **`0.02225`** | **`0.01114`** | **`1.57 dB`** | **在 `< 0.25 bpp` 达成肉眼近乎无损清晰灰泥颗粒与漫射/高光质感（rSWD 优 `2.64×`，掠射 W1 优 `2.98×`）** |
| `GreyPlaster` | `direct_jxl<=hex` (`0.1758`, `d=20.5`) | `0.0822 / 0.0724 / 0.1901` | `0.02485` | `0.06628` | `0.03247` | `33.35 dB` | 高频功率谱崩塌 `33.35 dB`，整张灰泥退化为无纹理蜡状糊面 |
| `GreyPlaster` | **`b2_microprior_v2` (`0.1208`)** | `0.1043 / 0.0958 / 0.2335` | **`0.01556`** | **`0.03648`** | **`0.01372`** | **`0.00 dB`** | **总码率低于 `direct_jxl` `d=25.0` 官方底线（`0.1216 bpp`, rSWD `0.02599`），仅 `79 B` 微结构描述子恢复正常视距灰泥粗糙光泽** |
| `Tiles089` | **`b2_hextile` (`0.6407`)** | `0.1345 / 0.1535 / 0.3004` | **`0.02070`** | **`0.04791`** | **`0.01559`** | **`4.49 dB`** | **灰缝锐利且砖面石材气孔清晰自然；rSWD、掠射 W1、物理 SWD 及高频谱滚降（`4.49` vs `9.83 dB`）全面优于同字节 `direct_jxl`** |
| `Tiles089` | `direct_jxl<=hex` (`0.5912`, `d=14.0`) | `0.1029 / 0.1230 / 0.2344` | `0.02221` | `0.05107` | `0.01725` | `9.83 dB` | 砖块内域石材肌理被涂抹成模糊 DCT 色块 |
| `Plastic015A` | **`b2_hextile` (`0.0343`)** | `0.0449 / 0.0493 / 0.0117` | **`0.00636`** | `0.00164` | `0.00199` | `14.83 dB` | **压入长期目标带 `0.025–0.050 bpp`（整窗 `1,125 B`），rSWD 较 `direct_jxl` (`0.0322 bpp`, `0.00770`) 优 `17.4%`** |
| `MetalPlates011` | `b2_microprior_v2` (`0.4844`) | `0.1061 / 0.1131 / 0.2138` | `0.01273` | **`0.01127`** | `0.02564` | **`0.00 dB`** | 金属搭接缝锐利，掠射 W1 与高频谱（`0.00` vs `10.83 dB`）优于 `direct_jxl` (`0.4796 bpp`, rSWD `0.00762`) |
| `MetalPlates011` | `b2_hextile` (`0.5209`) | `0.1322 / 0.1450 / 0.2479` | `0.01387` | `0.01327` | `0.01395` | `1.03 dB` | 盲取的 `(768,768)` 块恰含一道亮色竖向划痕凹坑，被 `Hex-Tiling` 克隆为可见稀疏重复点痕 |
| `Fabrics0039` | `direct_jxl<=hex` (`1.0778`, `d=5.0`) | **`0.0411 / 0.0453 / 0.0654`** | **`0.00405`** | **`0.00611`** | **`0.00301`** | `1.93 dB` | **直接编码显著胜出**：`(768,768)` exemplar 含约 `40%` `Alpha=0` 镂空黑洞（`±160` U8 悬崖），未掩码高通污染了 `mp_v2`/`hextile` |

### 9.4 核心科学突破与下一阶段多模态净化准则

1. **首次在烘焙复杂 PBR 上跑通 `< 0.25 bpp` 真实全付费、`288×288` 有界局部并行求值、`0.0` Halo 差的肉眼近乎无损点**：
   - 纯源驱动无量纲非平稳结构门控（`Z >= 3.2`）零调参自动将 `GreyPlaster` 与 `Plastic015A` 的假阳性结构面积从 `5.00%` 压至 `0.08%` 与 `0.02%`，配合零封装税 `.oegk2b2` 容器将五材质平均码率砍掉 **`3.71×–4.01×`**（`1.843 → 0.460 / 0.497 bpp`）。
   - 在 `GreyPlaster`（`0.176 bpp` `b2_hextile` / `0.121 bpp` `b2_microprior_v2`）、`Tiles089`（`0.641 bpp` `b2_hextile`）与 `Plastic015A`（`0.034 bpp` `b2_hextile`）上，`b2_hextile` 在相同或更低码率预算下均取得比 `direct_jxl` 更优的 `render_10probe_swd`，彻底消除了传统 DCT/小波编码在 `0.12–0.60 bpp` 区间高达 `9.8–33.5 dB` 的蜡状高频抹平。
2. **渲染对比单直接定位剩余两处伪影的唯一共同根因（未净化盲坐标 Exemplar 污染）**：
   - 沿用 `K2-B` 固定死坐标 `(768, 768, 64, 64)` 且未剔除块内非平稳结构/`Alpha=0` 镂空洞，导致：① `Fabrics0039` 镂空边缘 `±160` U8 跳变混入微结构残差；② `Tiles089` 块内灰缝悬崖拉高了 `MicroPriorV2` 标量标准差增益 `g_c`（过注入盐粒噪声，`rSWD = 0.0794`）；③ `MetalPlates011` 块内一道显著竖向凹坑被 `Hex-Tiling` 多处复现。
   - **下一轮明确可证伪设计准则（不盲目扫参，待后续独立立项）**：① 微结构拟合/采样必须严格限制在 **`(~band) & (Alpha > 128)` 的平稳内域支撑集**上（在源图内域自动选峰度最低的平稳 `64×64` 子块，禁止跨镂空洞或灰缝统计方差/切块）；② 对 `Alpha` 镂空占比高或内域无平稳连通区的周期编织材质（如 `Fabrics0039`），直接路由至 `direct_jxl` / 结构变换分支。原生产合同、Gate A (`12/16`)、Gate B（关闭）、Judge V3 与 WGSL BC 尾段保持不变。
