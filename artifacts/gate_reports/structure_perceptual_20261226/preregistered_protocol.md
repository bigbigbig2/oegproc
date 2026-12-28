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
