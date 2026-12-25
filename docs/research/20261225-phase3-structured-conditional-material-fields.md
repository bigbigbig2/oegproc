# 阶段三：确定性结构、条件微结构与真实稀疏补偿（PH3-20261225）

本阶段获用户明确授权，承接阶段二已冻结的 L0 结论。仅主分支 master，不开启新分支；全部候选隔离在 artifacts/tmp_probes 与 gate_reports。冻结 Judge、生产 BC、V4/V4.1 物理参考、ABI、门、既有历史保持；原 Gate A=12/16，Gate B 关闭。本阶段不启动大规模训练、不进入阶段四。GTX1650Ti 缺失，只能报告实际 RTX5060 或明确估计。目标仍场景平均0.25 bpp、长期0.025–0.050 bpp，困难宏块可超2048 B。阶段二最终决策 SHA 7dbaa7c1c5f428ba9986fd2db5d2d0e9b04c13fcc3edb6825dd1e5a29bf4ea5a；研究完成凭据 SHA adfb766e25799200f77dcd6f8a2006a50dd17f7f2cfa0bdce5c26bb8a79ac436。阶段二 H5 六景严格共享6.99%/含作者Mip5.60%；H6/H7仅局部选择性收益、H8多尺度失败。不得继续扫旧秩、字典或单一神经解码器。

## 1. 试验窗口、实际字节及停止原则

沿用阶段一真实开发12窗口和阶段二 source_audit.json（SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988），四类 smooth/directional/metal/complex，各3窗口，全部固定、不按质量选择。源 prepared 保持原有金属码≤5归零控制；原 raw 独立评估。仅可读取作者源纹理及独立开发数据，不得读取评判采样坐标、掩码、考卷或最终分数决定参数。先固定各候选算法、参数、真实分区接口，后进行 source-only 编码及合成/独立解码测试；冻结全包、SHA 与逐窗口完整九通道实际输出，再启动 Judge/GPU。每材质采用512²逻辑 core、edge clamp padded544²、canonical cuts=(0,32,256,288,512,544)，25区分配且每宏块只查9区，不依赖邻宏块、无整景预解码。Mips 按阶段二实付12物理量诊断存储9级（仅保守比较、不代表生产格式）；真实共享bank上限暂256KiB（场景数据全计费），局部描述上限256KiB，单record4MiB、偏移及CRC计费。真实序列化后以新reader冷请求、非顺序逐宏块、规范Halo、独立Mip读取校验；记录最大冷读取、工作集、依赖深度和可移植性。预读、快照与码流尝试全不改生产。原封存BC与H（DirectXTex颜色+Aux、rgbcx HQ BC5、封存ORM）固定，实际GPU及软件一致、Halo；Pre、原Post、H Post独立完整适用Judge，开发窗无三维几何的O(2)/G5不能冒称产品通过。已有阶段二 raw/prep、direct_e0/e4/e8 严格相同场与BC页、Judge结果可按实际完整源/码流SHA独立重验后做原样对照，不用假设相等；新候选全部真实GPU和独立Judge。不改变任何门。固定整组同品质门净节省为必要成功证据；每窗同门槛局部收益单列、不以事后选择拼装整景。无净收益/品质失门时停止同机制，不机械扫参。对固定候选和成功/失败场全面记录实际编码、字节、源码来源、许可及审计。

## 2. H9：确定性多物理区域拓扑及源硬边保护

历史 P2 单二元 Otsu/PCA/320B 曲线/SDF、Gaussian 图元以及 PH2 数学低秩不是本机制。区别：真实多物理连通区域拓扑直接作为编码数据，局部结构域独立物理仿射显式拟合，确定性边界不依靠连续图元近似，边缘源值必须可被付费保留。采用成熟 scikit-image 0.26.0（Felzenszwalb/Huttenlocher IJCV2004 [作者实现与论文](https://cs.brown.edu/people/pfelzens/segment/)，[官方发布](https://pypi.org/project/scikit-image/0.26.0/)）；安装364个带哈希RECORD一致，wheel CP312 win64 SHA abed017474593cd3056ae0fe948d07d0747b27a085e92df5474f4955dd65aec0；BSD-3-Clause及随附许可文件 SHA c0ae0d653416915f77a6364eef489ab59fcb319514a806422285cb4359657c5b。native graph/label 文件 SHA e3d50274a4d80ad2fb61d2f1a05a9f3fa9210997b00128d4165fd48fb2adcdeb/d4721b8283744e7711ab36c434986fd08bd700bff66742801079de3b5acaa8c4。离线 stock felzenszwalb（scale100,sigma0,min_size64）逐 canonical 区，在七物理场线性RGB、坡度自然±5.45归一、AO、rough^4及prepared continuous Metal/255执行；stock label 对(graph_id, Metal类别0/1..254/255)用4邻域连通拆分。每region连通拓扑按行使用(length:uint8,label:uint8)真实连续跨度，Zstd9实压；最多128标签且≤HW/64、跨度≤HW/16，否则拒绝结构。固定 SciPy 1.18.1 linalg.lstsq 以区域(1,x_norm,y_norm)为每个七物理属性拟合独立 affine，实际 int16 Q10 写入；秩不足或溢出固定退均值。解码不跨标签插值；计结构/系数/索引。Metal/Aux 始终原 prepared 无损。

源硬边在整个 padded544 原源场上计算相邻差，与canonical分区本身无关：prepared Metal类别差异或七软U8任一相邻绝对差≥32时标记两侧端点，将端点所在本region 8×8块标为 exact。以上是独立源定义，不使用 Judge；paid候选对 exact 组逐码精确，其余块若预测最大绝对误差≤4则省略，否则 signed int16 LERC e4。每region按row-major记录 uint16 tile ID 和实际组元数据；每组 active8² delta 以[8*n,8,7]合并为一条真实 LERC int16 e0/e4，不按块反复加假头；两组独立、显式空组、索引/长度/数据计费。exact组精确还原。源边跨canonical cuts 亦不漏，解码器只读实际流不访问原mask。

固定三个profile：
- l1_predictor_only：仅图拓扑+仿射及精确MA，无软误差保证，仅诊断；结构拒绝时单物理均值，计实际字段及拒绝。
- l1_sparse_e4：图拓扑、源硬边精确保留与付费补偿，全软U8最大误差≤4。
- direct_sparse_e4：零预测、同硬边、同组及tile索引规则，全软U8最大误差≤4；结构拒绝时 l1_sparse_e4 退该region direct_sparse_e4 并记录，不能把fallback当结构收益。
原PH2整区直接 e4 为额外真实控制。12窗×3；无需运行时 graph 分割，仅跨度写出/有限 affine/成熟残差解码。任何超限拒绝、回退比例、真硬边源码精确度、付费量、局部错误和同品质收益均报告。

## 3. H11：高分辨率法线可积高度场与非可积付费例外

原材质法线一般不保证积分成连续高度；不将法线统计简化为普通图像低通。历史 S2/Haar/图元不是本机制。科学问题：共享的标量高度是否代替两通道法线的确定性信息，并且不可积部分是否足够稀疏、实际减少真实字节。利用成熟离线 SciPy sparse.linalg.splu / SuperLU 直接求解固定梯度最小二乘；参考 [Agrawal 等 ICCV2005 normal gradient integrability](https://www.cs.cmu.edu/~ILIM/projects/IM/aagrawal/iccv05/surface_reconstruction.html)、[SciPy splu](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html)。不采用 FFT/DCT、不在运行时解全局方程，不假设原始存在免费高度图。MatSynth tar只有六属性图，未提供高度源；高度全部从当前合法 NormalXY 推导和付费。

逐 canonical region 在 PH2 同一物理 slope(-xy/nz, clip xy±.98, nz≥.18)域，使用与 np.gradient(edge_order=1)相符的中心差分/边界单侧差分构造稀疏 D_x,D_y；固定 gauge 顶左 z=0（对 normal equation 增加单点约束），用 scipy.sparse.linalg.splu 计算 (D_x^T D_x+D_y^T D_y+gauge)z=D_x^T s_x+D_y^T s_y；求解后减均值、实际量化至1/256高度单位，使用 int16 若可容纳否则 int32，写dtype标志，Zstandard9实际压缩，解码仅局部 np.gradient 中心/单侧差分、单位法线反变换到U8 XY。不按窗口改参数。SciPy1.18.1 runtime/dist 一致；1,536 带SHA安装RECORD逐文件匹配；SuperLU .pyd SHA 44a265b0bf2b4c6e278799a0de9a34fd7cfffd595cb8733736765402781e18bc；license SHA f0f5c56b298ec9795df1199edc328a987242716d14a1bde6813112e22dc15f99。其余7原通道完全一致，用同一真实 LERC e0 流（MA常量可显式常量），对照同样计费。全部 predictor actual 真实物理误差均记录，不要求或宣称完美可积。

固定四个 profile：
- normal_direct_e4：普通 NormalXY LERC e4，其余7通道完全一致，匹配对照。
- height_predictor_only：完整标量高度q，仅按梯度反建法线，无软误差保证，其余7精确。
- height_dense_e4：相同高度预测，实际 signed int16 LERC normal residual e4，加回clip U8。
- height_sparse_e4：相同高度预测，只对 max(|normalXY_src-pred|)>4 的二维位置传真实 bitmask (packbits, Zstd9)和原始双码值 (Zstd9)，其他位置保留预测。所有例外数、bitmask、长度、两码值均计费；加回后的 normalXY 最大误差≤4。若无例外，真实头部+空组显式计费；不按最终Judge选择稀疏/密集。
H11 与 H9 的 L3 对照分别测试逐像素法线精确例外和受硬边约束8²补偿，检查真实字节和同品质收益；解码不调用稀疏求解器、源图、全局场。真实高度预测误差、求解残差、非可积比例、各块拒绝/量化溢出、冷读取和完整物理评判均记录。只在证明固定候选同品质净收益的情况下建议后续开发；失败即停止当前机制。

## 4. H10：作者 Hex by-example 条件多属性微结构

区别于历史 S2/Gabor/Haar/SCM1 单一程序基、H7 8×8 平均/原型网格与 LN-R1 单一解码器：使用真实训练材质的保留方向性高频残差 exemplar，作者有界三采样 Hex 机制在8px低/中频物理场上构造新细部，跨通道共用局部地址与权重，而不是重播每材质大张纹理。采用 Morten Mikkelsen 原作者 [Practical Real-Time Hex-Tiling](https://github.com/mmikk/hextile-demo)（JCGT2022）固定 commit 43c3ed7e18e1e4539fa9323f72d5e2a65147ebb3，MIT LICENSE blob16dd868cd2cfddac6dd1634c80efa6cde037604b，hextile-demo/hextiling.h blob efde9801cfbc84eb4ed8da9669d8f0103f6f7eef。保存原作者源码、license、Git blob/内容SHA和适配差异，实际复用 TriangleGrid/MakeCenST/hash/bumphex2derivNMap/hex2colTex 对应真实函数、g_exp=7、fallOff=.6；固定 rotation=0 保方向；保留作者三角和坡度对比权重，七软通道在同一地址应用相同权重（线性 RGB、坡度XY、AO、rough^4），不分别随机。使用全局 p/32，中心相对位移最大32/(2√3)=9.238px，随机锚点10..21限制32² exemplar 域；作者 sin-hash CPU实际确定性验证，不冒称跨 GPU 位级一致。多通道适配并非原论文直接九通道实现，应单独验证不夸称。

只使用固定历史 MatSynth720 训练组 global 缓存，逐row SHA与loader provenance/黑名单，开发12窗及冻结考卷不进入 bank。每训练材质固定5个32²对齐位置(64,64),(64,416),(240,240),(416,64),(416,416)。构造同8px Q1024物理粗均值残差，统计7 RMS +21跨通道相关+7×2方向×4滞后(1,2,4,8)自相关描述；训练描述标准化后固定 SciPy kmeans2 K32/seed42/20迭代，选最近真实训练patch而非平均原型。标准化clip±4、round(*31) int8；32×32²×7=229,376B raw bank 含元数据/Zstd实际计费，≤256KiB；不把只在离线拟合使用的描述计算冒充免费运行时表，真实所有运行时必要数据付费。目标开发材质只用自身合法源低/中频场和源残差描述选单材质bank ID；真实hex合成后以源侧物理统计拟合一次坡度2×2协方差根匹配和其他5通道尺度/bias，零方差显式退化；全部实际 float32 descriptor、引用和场源数据付费。每canonical region 8px物理粗均值 Q1024 + Zstd真实流、global origin、MA精确码流，外16px ghost在同一首末32px region内复制解码后的真实边界16/527，绝不读取源。base与hex相同粗场及付费补偿契约。

固定四个profile、48逻辑候选：
- l2_base_pred：8px粗场预测，无软误差保证，MA精确。
- l2_hex_pred：同粗场+固定bank/实际hex联合微结构，无软误差保证，MA精确。
- l2_base_e4：base真实 signed int16 LERC U8残差 e4，最大软码误差≤4。
- l2_hex_e4：hex真实同型LERC残差 e4，最大软码误差≤4。
比较微结构合成的物理质量、相同真实残差封装净收益及付费 Mip 后成本，全部bank摊销。运行时每像素3个有界例图取样+权重+物理域变换，无全场迭代；bank/descriptor容量、实际读取和目标硬件风险单列。不得以仅统计改善代替全部适用独立Judge，不做参数扫描/选最终分数最优的bank。不复用未审查license的IPOL quilting (AGPL) 或不明许可直方图实现。H10 不等于可直接替换原 S2 / 生产 WGSL；本轮只验证它的实际代表能力与成本。

## 5. 本轮主线与同步验证

H9（三个）、H10（四个）、H11（四个）共11个固定profile×12窗口=132个实际逻辑候选；允许 SHA 确认完全相同输出后合并实际质量计算，但不省略任何候选真实包与字节。source-only 代码和数据分开封存，阶段二原级别实包对照另计。三机制各独立、局部边界共用规范，阶段三不以预先选择方案成功为目的。候选质量不足时记录代表误差与两个独立固定 BC 的附加误差，不更换尾段/物理源、不调门禁。工程原保护件117、59原ledger、15归档文档、PH1+PH2封印、同一master均复核。独立原型源码实际封存，附明确执行流程和完成后单一研究记录；最终根据实际同品质/实际资源成本选择下一阶段研究或暂停，下一阶段另需用户审批。

# 阶段三重新授权后的核心可行性优先研究（2026-12-25，MIR-L0）

用户新授权明确纠正此前过早全面构建候选与GPU/全量RD的做法。上一轮 H9/H10/H11 协议与已经生成的中间证据保持不变，停止在未完成状态，不继续跑原132候选。H9 36源侧候选实际完成、结构58/300 region；H11四个实际包完成，固定整体基础28.997(直接 normal e4)、34.565(高度预测)、37.197(密补)、36.643(疏补)bpp；从字节本身无整体突破，不冒称完成Judge。H10作者Hex原型及合成验证完成，训练bank未启动/未完成，不自动恢复。原冻结报告前缀4dd001f83549327070eb17671ede39707ab009837204c57cada8b4d908962316及PH2完整SHA保持。

## MIR-L0：Material Information Replaceability Study，最小因果实验预注册

优先验证核心假设：在不改变硬属性且保留部分重要源信息时，能否仅改变高频相位/空间排列仍过冻结完整适用Pre-BC Judge？先不开发新生产编码器，不跑GPU或BC。若从源免费取得全幅谱/局部联合样本等条件下都难以替代，则单纯同幅谱或统计生成不够；如果通过且替代量实质，才依据类别和机制规划小型真实码流。该实验是离线Oracle，不收费的输入仍需全部披露，不提供理论或实际压缩率。不声称性能、全景、O(2)/三维接缝或产品通过。

固定四材质：原阶段二12窗中按每类别编号0取 smooth_0 / directional_0 / metal_0 / complex_0；在任何新评判前固定，不按原始分数择选；唯一源码源审计 artifacts/tmp_probes/adaptive_phase1_20261225/rd/source_audit.json SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988；全部独立开发数据（非冻结验收16窗），raw原始参考与prepared既有金属码≤5归零保留。原PH2的252开发候选失败计数：Pre-BC 各 veto (可重叠) azimuth PSD anisotropy 76、checker spike26、grazing BRDF20、radial HF14、boundary IoU11、macro Lab7；原生产及H Post的anisotropy均97，边界39与17。故核心是空间方向、频谱、局部非平稳与BRDF关系，而非简单像素MSE。结果详见阶段二真实账本，不能反过来按评判采样位置选择Oracle替换区。

来源依据：[Oppenheim/Lim, The Importance of Phase in Signals, IEEE 1981](https://dsp-group.mit.edu/wp-content/uploads/2024/11/ImportancePhaseSignals_1981.pdf)（相位承载位置/结构信息）、[Heeger/Bergen SIGGRAPH1995](https://www.cns.nyu.edu/labs/heegerlab/content/publications/Heeger-siggraph95.pdf)（方向子带响应统计）、[Portilla/Simoncelli IJCV2000](https://www.cns.nyu.edu/pub/Lcv/portilla99.pdf)（高阶跨尺度/方向联合统计，不能只匹配二阶幅谱）、[Olano/Baker LEAN I3D2010](https://userpages.cs.umbc.edu/olano/papers/lean/)（坡度矩可线性过滤但不是全部GGX空间/尾部信息）。本试验仅复用 NumPy 2.5.5/SciPy 1.18.1 FFT、RNG、统计成熟数值函数，不移植论文复杂迭代算法。全幅FFT仅此明确获批的高成本离线Oracle诊断；**不在生产编码器或运行时全图FFT；无DCT**。Scipy已验证版本/安装RECORD/许可（见H11前置审计）。一切Oracle使用全原始源、不可假装可随机访问或真实低码率，所有高频相位的生成seed固定20261225，禁止试多个种子择优。

固定11 profile/四个小样本，最多44次独立完整适用Pre Judge：
- `prep_control`、`physical_roundtrip7`：精确prepared、七物理软通道域往返控制；确保域变换本身失败不误归因替代。
- `normal_phase_hi4`、`normal_phase_hi8`：只改变物理坡度高于1/4、1/8 cycles/texel的频谱相位，保留低频复系数，全频复幅值，两个坡度以同一相位旋转保全互谱；seed由固定随机实高斯场的FFT相位确定、维持Hermitian。
- `color_phase_hi8`：线性RGB三通道同相位旋转；`ar_phase_hi8`：AO、roughness^4同相位旋转；其它属性、MA保持。
- `joint_phase_hi8`：上述七软物理通道同相位（完整互谱/协方差保留）；`independent_phase_hi8`：每软通道独立种子序列、单通道幅谱不变，破坏相对互相位；用于分离跨通道关系对品质的作用。
- `normal_perm8`：每固定8×8 source cell 将完整原U8法线双码作为同一条样本置换，精确保持局部法线联合样本/坡度均值、二阶矩/高阶统计，位置与空间相关性失去。
- `joint_perm8`：每固定8×8 cell 把全部七软U8作为向量共同置换，保原地块联合分布、不保具体位置和与MA的空间关系。
- `joint_anchor_perm8`：同一固定随机排名，在原prepared源相邻任一软码差≥32或Metal类别0/1..254/255变化的两端固定为真实锚点；其它像素只在同8cell同原exact MA组合内共同置换；保持源定义硬边、分区及局部联合样本。锚点全部源侧固定，不访问Judge；锚点密度、可替代面积及未变更比例实际披露，不把高锚点比例视作成功。Perm每块共同具体源样本全部是免费oracle真信息，绝不是低码流。

物理域 = linear sRGB、slope=-clip(xy,±.98)/max(sqrt(max(1-||xy||²,1e-4)),.18)、AO、max(.03,rough)^4，原MA不变；FFT复谱幅值/低频误差/互谱实际独立数值验收，逆物理映射float32、夹域造成的统计变化/被夹比例与roundtrip单列；最终输入实际float32，perm精确U8再归一Float32。测source侧实际置换像素比例、各通道RMSE、各尺度(1/2/4/8/16/32) slope矩、频带原能量、相位后幅谱和互谱差异、源硬边锚点比例。各替换全部生成、SHA冻结；然后独立评判入口只读取字段与原raw参考，active全窗、不带三维pair或mirror，不读取Judge坐标参与替换。利用原完整evaluate及Supplementary frozen，记录所有 veto、指标及源对照。结果首次回报仅是小规模机制信号；下一步若多样本显示可替代，有证据再预注册少量真实付费锚点/统计表示或强负证据进一步归因，而不是循环调整随机seed、频率或门。若回转控制自身失门，相关 phase结果须限定解释。GPU/BC及Level1、2、3必须基于显著潜力逐级，不自动进行。保持唯一master，不更改生产、Judge、旧合同和原参考。

## MIR-L1：有界联合谱因子 + 真实坡度锚点的最小实际表示（新机制）

MIR-L0 44次冻结Pre Judge已完整执行（矩阵 SHA 7d4f8ee7975d692922d7d741802a5610fcf221d233e403c6d5b56078d19f30b9；源Oracle冻结 f45c9cd3d2ec1b822c9397f13d5a4deae9b04ad7cc7c5e0dbbdfb0db7b459c56）。四类窗口prepared/物理往返4/4；N高频相位hi4/hi8均2/4（smooth_0/metal_0，metal_0两个坡度AC能量hi8替代84.1%/81.8%且原全源谱免费），color hi8 2/4且smooth_0常量不得冒称实质替代；AR 1/4；共软7相位1/4，独相位0/4；N或joint无条件8²置换0/4（方向PSD）；硬边/MA位置保护的joint置换2/4（directional_0/metal_0，但源锚点约74%/49.4%、实际替换20.2%/29.1%，不可免费）。无需继续重复普通全局幅谱/无向局部统计实验，核心信号：部分法线精确微结构相位可被替代；跨属性相对相位和局部空间条件很重要；完整剩余属性尚未验证低码率。不同相位导致局部masked/Hann PSD变化不是全局原幅谱不保。此结果不是压缩率/M1全场景认证。

**一次小型真实码流机制**，固定以上4真实代表性窗口，不再训练或扩大过去实验；首先只压缩 NormalXY，其余七通道原prepared严格保留并全部实费。将空间确定性低场、源拟合的紧凑联合谱因子、少数真锚点明确分工，区别于历史固定Gabor/Haar、逐材质神经权重及全幅FFT Oracle；在真实材质源谱可简化时，借一个有限支撑滤波器消除大量逐纹素相位信息，同时保法线间互谱结构及局部真实约束。理论依据：[Galerne/Leclaire IPOL2017 Gaussian texture inpainting](https://www.ipol.im/pub/art/2017/198/)（BSD2，条件Gaussian协方差公式）/[Galerne等 IPOL2011 random phase](https://www.ipol.im/pub/art/2011/ggm_rpn/)（GPL3+仅理论阅读，不引入其代码），成熟数值复用 SciPy FFT/signal.convolve2d/correlate2d/linalg.eigh/pinvh、ndimage gaussian_filter/map_coordinates，NumPy Philox RNG/Box-Muller（固定计数器）。不将整幅频谱或每源图权重当免费先验，不手写复杂求解器。仅离线source fit使用全幅 FFT；decoder **无FFT**，固定短卷积与有限局部修正。

固定 4 profiles（16代表窗），不扫参：
1. `normal_direct_e4`：direct NormalXY 真实LERC max-code4，7其它通道全精确，统一真实区域封包控制。
2. `normal_grid16`：原source slope 在合法物理域按sigma4、nearest、truncate4成熟Gaussian低通，固定在坐标8,24,..,504每16px采样（32²×2）Q1024 int16真实Zstd、双线性插值；其它全精确；无随机细节。
3. `normal_fir15`：同固定粗场，在actual coarse decode后的source slope residual去均值，从512² FFT源数据仅离线拟合共同高频谱因子：每频率以模最大坡度分量作相位pivot，F_i乘pivot共轭归一，并除sqrt(N)；高频互相位保留。DCF置零，逆FFT/fftshift后固定截取15×15中心（radius7），每通道去DC，实际int16 taps及float32 scale付费。固定全局SEED=20261225，NumPy Philox计数器以每绝对坐标两64bit整数映射Box-Muller白噪声，固定stride1024和原点+32，局部source-free convolution2d valid两输出；用source residual与实际量化filter生成残差的2×2 covariance根匹配（SciPy eigh、固定特征值floor1e-8）及bias一次拟合，全float32付费。禁止根据Judge选种子/截取size。生成区有界。
4. `normal_fir_anchor32`：同一真实粗场、FIR、协方差/均值修正；固定源真实坡度锚点(x,y)=(16+32i,16+32j)，16²×2 Q1024 int16实际Zstd，384–? 实际长度实报（未压缩1024B/512²，即0.03125bpp，仅该字段）。以实际量化+taps和L求有限协方差函数 C(d)（SciPy correlate2d，radius14），对每个固定anchor以 C(d) pinvh(C(0)) [source_qslope(a)-prediction(a)] 条件修正，实际仅一个锚点可覆盖任何像素（stride32>2*14）且无全局求解；退化情况显式记录且锚点位置按其已付费源量化值写回；不依赖任何邻宏块或source自由信息。NDF/BRDF非线性仍待独立评价，不能把二阶匹配当成功。

全部Normal生成物经确定性单位法线反变换、实际U8四舍五入，其他七源值严格无损；区域原点与码流元数据真实计入。每material独立真实包（header,profile, shared model actual data index/CRC, 25 canonical region record索引/offset/CRC和原7的LERC e0；direct另含normal LERC e4），沿用PH2 core512²/padded544²/cuts(0,32,256,288,512,544)，每宏块只读9 canonical records +一个实际全付费material descriptor；model decoder按规范逻辑位置切片，边界外取实际clamp source-free重建、重复/非顺序宏块验证和zero Halo；不使用full-image decoder。总base实包bpp，normal独立子载荷bpp（只为归因，绝不代替全九通道base率），cold读及share bytes真实计入；同data/格式直接e4公平控制，历史PH2更强同品质基线另比较。Mip先不复制阶段二密集诊断；本Level1只计**实际base包**（明确未包括独立运行时Mip、不冒称完整场景率）；可以从实际独立重建用同Physical moments基准验证4/8/16/32/128尺度，下一机制如同品质高收益才做尺度感知筛选。不运行产品GPU：只有出现多窗实际同品质数倍normal净收益且有场景目标潜力，再做Level2/GPU；如全部低率候选品质失门（或其他通道已超目标）停止机制，不再机械扫参数/码率。全pack+解码器+实际字段+SHA冻结再运行Judge；使用相同完整适用Pre评判，原生产与H历史对照不冒称新产品已验证。阶段三不改变生产红线，不开分支。

## MIR-L0 实际结果与失败归因（本轮第一关键里程碑）

四个真实开发窗口、44次完整适用Pre-BC Judge（非三维验收）。源生成仅27.984s，四worker独立评判55.359s；生产BC/GPU未运行。实际Oracle完整float32九通道保存并逐文件SHA冻在 oracle_fields_frozen.json（f45c9cd3d2ec1b822c9397f13d5a4deae9b04ad7cc7c5e0dbbdfb0db7b459c56）；完整Judge及 Material Class × Attribute × Frequency × Representation × Physical Metric 实际矩阵 judge_matrix.json（7d4f8ee7975d692922d7d741802a5610fcf221d233e403c6d5b56078d19f30b9），每行有source-only频谱/物理域逆变换/源锚点/6层有效坡度矩、G1/G2/G3与补充原判。完整结果：

| 固定干预 | smooth_0 | directional_0 | metal_0 | complex_0 |
|---|---|---|---|---|
| prepared / 七场物理往返 | 通过 | 通过 | 通过 | 通过 |
| N相位 hi4（>1/4 cycles/px） | 通过 | checker | 通过 | checker、render、grazing |
| N相位 hi8（>1/8 cycles/px） | 通过 | checker、aniso | 通过 | checker、render、grazing |
| RGB 相位 hi8 | 通过（常色无实质替代） | G1边/色、G2、render | 通过 | G1边/色、Lab |
| AO/Rough 相位 hi8 | 通过 | checker | render、grazing | grazing |
| 七软场共同相位 hi8 | 通过 | G1、G2、render | render、grazing | G1、G2、render、grazing |
| 七软场独立相位 hi8 | checker | G1、G2、render | render、grazing | G1、G2、render、grazing |
| N 8²联合样本置换 | aniso | aniso | aniso | aniso |
| 七软场8²联合置换 | aniso | G1、aniso、render | G1边、aniso | G1、aniso |
| 七软场8²真实硬边/MA保护置换 | aniso | 通过 | 通过 | G1 boundary |

第一项真正可替代的因果证据是 Normal 高频相位，而非所有高频值可免费替换。hi8 对smooth_0两坡度AC能量替换32.2%/13.4%、92.91%像素发生>1码变化，metal_0为84.1%/81.8%及80.35%；两者完整Pre均过。normal谱幅/互谱误差在理想Oracle域约1e-16、最终实际物理坡度互谱最大相对误差~2e-8（metal），原有硬属性完全保持。两个通过样本不是全部复杂场景，且还利用全真实频率幅值/低相位、未改七场，**没有真实低码率证明**。directional_0 同样极小全局幅/互谱偏差却 checker=4.9472/aniso=.1204；complex_0 checker=1.8737/grazing=.06798。由于原G2计算依赖源stoch区域与Hann窗，乘局部窗的频谱是复谱卷积，而不是原全图幅谱。全局功率谱保持并不保证局部包络/锁区外方向统计，不能仅以phase或一个全局频谱统计宣称充分。complex_0高频相位后8²局部有效协方差相对漂移约.1206，空间非平稳至关重要。

第二项反证：精确保留8²内联合normal sample/坡度原始矩或完整七软场sample分布，仍在4/4材质方向频谱失败（N置换aniso .3047/.7674/.2925/.5459）。G3从逐texel Cook–Torrance nonlinear probes形成分布，不能只靠一二阶坡度矩；roughness只在有效cov加入 .5 E[r⁴]I，无论怎样改粗糙度都不能代替dev anisotropy/坡度均值。metal_0 N相位hi8 grazing .00194，而七场共相位 .15674；AO/Rough独自扰动已 .1563，说明粗糙度与法线/材质空间关系尤其敏感。smooth共同相位pass、独立phase checker=1.8259（共同1.4352），提供相对相位/跨域一致性具体信号，不过不能仅凭此一对窗否认其它统计机制。G1照原位置要求 Lab/metal硬边及梯度；Aux虽不直接进当前主Judge仍属9通道 ABI，不能省略。真实几何O(2)/Halo/BC独立问题保留。

### 源锚点实际保真成本（辅助L3诊断，不是完整码流）

对预注册的同一 source-defined hard edge mask，实际无损压缩bitmap及其上七软原码向量（Zstd9，header、length、count、CRC真实计费，独立完全恢复）：
- smooth_0: 锚点0，实际仅头/压缩空stream 0.001953 bpp，仍因缺方向组织未通过普通置换。
- directional_0: 锚点74.02%，**仅锚点**13.52832 bpp；保护后实际改动20.22%且Oracle过。
- metal_0: 锚点49.42%，仅锚点18.64810 bpp；保护后实际改动29.10%且oracle过。
- complex_0: 锚点43.72%，仅锚点19.12723 bpp；保护后改动53.24%仍边界 IoU=.85373<.88。
源码和4个真anchor流及独立证据 anchor_cost/anchor_cost.json（c6edb61ba9ea75c6c1e8dea005220fcb7c6d67b6bb26411489b567b6e711f237）。源MA、未锚定像素、其它产品开销未计入，绝不是完整压缩器。不能将字面保护大量真值冒称极低码率；实际应探索非常稀疏真锚点约束条件谱场，而非逐源边点密集保留。此数据只是可复核的一个真实实现成本，不是 Shannon rate-distortion 下界；当前无已知真实源概率模型、门槛非单一MSE、可接受编码等价类复杂，不能由本次Oracle阴性结果推出数学不可达。

## 国内外成熟技术筛选与与历史差异

- [IPOL Random Phase Textures 2011](https://www.ipol.im/pub/art/2011/ggm_rpn/) 原作者 C GPL-3.0-or-later：多通道共相位严格保互功率谱，是有效Oracle思想，未把GPL代码引入生产；全图谱和原源幅值不免费、无界全图计算不适合运行时。
- [Gaussian Texture Inpainting IPOL2017](https://www.ipol.im/pub/art/2017/198/) 作者 BSD-2-Clause：Gaussian kriging给定真实锚点产生条件样本，适于检验少量空间相位约束；原作者全局协方差求解不是运行时。MIR-L1独立采用其条件公式，以量化有限支撑FIR协方差给出局部、source-free、无全图求解的不同子机制。不会冒称原IPOL算法直接GPU版。
- [Portilla–Simoncelli原论文/完整高阶统计](https://www.cns.nyu.edu/pub/Lcv/portilla99.pdf)，[IPOL2021 BSD3成熟C++](https://www.ipol.im/pub/art/2021/324/)：跨方向/尺度幅值与相邻相位高阶统计。MIR阴性表明可能必要，但全图迭代不是有界解码；灰度/RGB算法不能冒充九通道物理生成，不因知名度加入生产。Heeger–Bergen多尺度对应类似限制。
- [LEAN](https://userpages.cs.umbc.edu/olano/papers/lean/)；[LEADR](https://hal.inria.fr/hal-00858220/en)；[Han等频域normal滤波](https://www.cs.columbia.edu/cg/normalmap/)；[Glint antialiasing作者MIT源码](https://github.com/ASTex-ICube/aa_real_time_glint)：坡度矩可跨Mip线性聚合但NDF/尾部/遮挡不保证；球面法线分布频域卷积不是空间FFT。LEADR源码带MERL成分需单独许可；不替换生产GGX/Judge。本轮MIR-L1将真实描述符计算footprint物理矩与真实源/实际样本对照，不把预期统计当实际作者Mip。
- [NVIDIA NTC原论文](https://research.nvidia.com/publication/2023-08_random-access-neural-compression-material-textures) / [RTXNTC SDK原始实现](https://github.com/NVIDIA-RTX/RTXNTC)：真正的多属性、多Mip随机访问工业参考，但每材质优化MLP并存权重，与零逐材质权重红线冲突；论文按BPPC（每通道）口径，不能直接当本工程九通道bpp。SDK低端硬件建议load时transcode及特定硬件加速，不能视为GTX1650Ti冷合成证明。此前共享MLP已经0/48，不照搬此路线。
- [Adobe 半程序卷积材质先验](https://research.adobe.com/publication/a-semi-procedural-convolutional-material-prior/) 与 [MATch DiffMat](https://research.adobe.com/publication/match/)：支持结构引导、多通道属性耦合与可编辑生成，但优化参数/图选择、图程序与引导所有信息需付费并独立随机访问；只作为潜力方向，不将漂亮材质图的渲染相似等价Judge。程序化/基元若无法编码真实独有结构，即退场。
- 原工程冻结Judge源码审计（judge_v3.py 943–992 G1；338–530、994–1017 G2；532–717、1026–27 G3）表明位置锁定与局部统计的明确区别；实际粗尺度对齐128²矩，细尺度4/8/16平方窗在128内分布；AO/Aux当前不是G1主项不能据此省略。G5/O2/Halo为独立几何关系。用户要求的量级突破应聚焦空间条件化联合谱和硬语义信息成本，而非再进行固定码本/低分辨率MLP量力扫描。

## MIR-L1 实际付费结果、MIP诊断与核心架构复审

16个固定四窗/四profile base码流共12,582,199 B，真实编码及独立冷解码合计12.703s、全适用独立Pre Judge 16次合计17.110s。实际pack_frozen.json SHA 2a53f445b15238862b37c1825668506b7bd5d050bd4ea41f063d5e748b40602d，judge_matrix.json SHA 69b0f1a07c9837686515acbe630274b860dd3f6c1eb4810103ecb62c66ed8bfc。64次独立macro冷请求+16次重复请求，规范Halo全部0差，其他七通道原prepared完全精确，MA精确，输入码流、U8/float32 core、4页sheets均实际记录，未启动任何新BC/GPU。模型真实源码 slope_model.py SHA 30f0f345a19c98480d374b6561da7a7c4a770cc3d34260625178de06c2bf38b8；75个独立region vs whole bit exact、256量化锚点准确、18非法流拒绝、flat退化；合成 slope_synthetic_verified.json SHA 014dbb27687e7e6eec035a592011ca040c7ec9ee78dff4e08765f6b592ab4762。真实容器 mir_packet.py SHA 664ab6634f7e03b08c3e81ef151ea06814b097bd727973e02d9ce988bb527147；四model pack合成与35畸形流拒绝、独立区验证均通过（synthetic_model/report.json SHA b01c4af8bc4670e12ce9d7612fa360f62b71f98abd5a4c3688ac57508e7cbf30）。

| 固定四窗实包 | Normal付费子部件 B | Normal子部件 bpp | 全9实际base B | 全9 base bpp | Pre过门 |
|---|---:|---:|---:|---:|---:|
| normal_direct_e4 | 553,907 | 4.225975 | 3,554,559 | 27.119133 | 2/4 |
| normal_grid16 | 5,606 | .042770 | 3,006,258 | 22.935928 | 0/4 |
| normal_fir15 | 9,351 | .071342 | 3,010,003 | 22.964500 | 0/4 |
| normal_fir_anchor32 | 10,727 | .081841 | 3,011,379 | 22.974998 | 0/4 |

所有profile实付other7均2,997,044 B（22.8656 bpp），全部包索引/metadata各3,608 B；Normal字段3种低码流比direct省约99×/59×/52×，但**没有同品质过门**，不能称压缩突破、也不能把子字段码率冒充每纹素完整九通道。Normal_Direct_e4本身只有smooth_0和complex_0过门、directional_0和metal_0高频checker/方向频谱失败；正规Pre对照prep 4/4通过（MIR-L0）。原PH2强基线最低完整三路径过门基础3.992 bpp仍保留为既有真实证据，不存在新的达标码率。实际全9成本约15%下降，不满足同品质及0.25bpp。该小试验没有全场景码率估计、Mip生产认证或新Post-BC结果。

| 已付费FIR真实窗 | Normal子bpp FIR / anchor | G2角向偏差 FIR / anchor（≤.085） | G2 checker FIR / anchor（≤1.45） | G3 grazing FIR / anchor（≤.040） |
|---|---|---|---|---|
| smooth_0 | .10727 / .12552 | .1326 / .1325 | 3.4528 / 3.8900 | .02622 / .02279 |
| directional_0 | .03223 / .03244 | .3268 / .3316 | 1 / 1 | .00852 / .00841 |
| metal_0 | .06375 / .07449 | .0979 / .0987 | 1.702 / 1.752 | .00225 / .00223 |
| complex_0 | .08212 / .09491 | .2618 / .2616 | 1.0903 / 1.0849 | .06563 / .06551 |

Grid16 单独失去真实HF能量（rolloff大19.59–97.97dB）；FIR将4窗该项恢复到0–.31dB，但4窗角向全部不通过，同时complex仍失BRDF。真实metal_0源残差cov和FIR实际协方差已拟合到~1e-11绝对差（pack fit审计），但角向/空间频谱仍失败：并非简单“噪声能量不足”或全局协方差拟合错误。固定15tap支撑高频响应和16px粗场无法保证原图局部谱峰、包络/空间位置；有限anchor条件仅修正局部坡度，不足以修复方向统计。基于冻结机制停止而非增加tap数、格点、锚点或换seed扫参。这个机制真实码率潜力巨大但品质被证伪；不能把它改名后当成功。

### Mip：统计期望可局部求值，但无法自动等于实际作者物理响应

从真实FIR/anchor有限协方差 C(d)、mean和条件C0求 slope原始二阶矩期望，不落盘独立密集F32 Mip；48个固定尺寸(8/16/32/128)局部footprint调用与whole统计诊断对应位置≤1e-9，12模型实际描述符的header+descriptor冷读194–4,165 B；expected_mip_moments.json SHA a1a788262d081dc90288b4c0b7e0e57ff8afb1aa98284ceb0dc96951e358e6ac。8²尺度 source 有效坡度cov相对偏差（比较同原/source-exact roughness）：
- FIR期望值 smooth .0070, directional .0044, metal .0015, complex .1108；实际重建对应 .0074/.0045/.0017/.1191。
- 条件anchor期望值 .0069/.0044/.0015/.1107；实际重建 .0073/.0045/.0017/.1191。
这是明确的部分可解析多尺度证据：真实付费模型可以从同一描述符生成 slope期望矩，无需另外存储整套F32 Normal矩阵。却不是产品Mip：当前expected只是统计期望，固定随机一次实际样本、U8 clip、GGX尾部和实际作者Mip可能不同；对比roughness采用两基包中同原精确rough source 值，未来粗尺度其他属性如何低代价得到未解决；当前查询内部仍按footprint样本范围计算，256/512 footprint的有界快速聚合、所有九通道与实际GPU性能待后续。Level1只支付真实base，未宣称完整含Mip bpp。历史PH2 21实包359,618,580 B密集moment-Mip占574,678,304B的62.58%，是保守验证付费成本而非不可突破数学下界。无需继续把这一昂贵诊断格式当产品Mip格式。

### 量级目标与新表示范式（阶段三核心技术复审，未改正式生产架构）

M1首次观察到部分高频Normal位置/相位可替代的强信号（固定两真实类、全适用独立Pre），但只有免费全幅谱与真实低相位存在的Oracle；不等同低成本替代。M2的付费机制在Normal上低于0.1bpp但0/4品质、全九22.94–22.975bpp；不能声称同品质净收益、M3低于1/0.5bpp完整证据、M4 0.25bpp或M5 0.025–0.050bpp路径已证明。当前已知强基线仍最低3.992bpp（三路径同过门单窗，非数学下界）。局部真实锚点稀疏看似低成本，却未挽救已有表示；密集硬边literal锚点实付13.53–19.13bpp，故L3有吞噬所有收益的真实风险。保留原始物理品质、空间结构、随机访问、原BC及设备目标无法靠单一高压缩生成器自然兼得。

**不同的建议范式：按源信息必要性决定模式的“局部联合方向谱/结构约束材质场 + 稀疏异常”**，不是僵硬串联L0–L3四层各压缩一次，也不是继续把整个法线交给短滤波器或通用网络。以确定性空间相位锚定硬边、语义和局部方向carrier，真正可替代的部分以受局部联合方向频谱、跨属性统计及必要真实稀疏信息约束的随机场表示；各材质/各属性、频带有不同模式，无法预测部分实际fallback计费。潜在实质差异是将源**可接受等价类**内的微纹理具体相位作为可以消除的信息，保局部谱/包络而非均一全局场；不要求每个pixel逐点重建高频，保留真正位置依赖的信息。Mip以同一表示的局部NDF/坡度期望与确定性几何覆盖生成，单独独立证明真实环境BRDF。维持全局先验4 MiB等红线、无逐材质神经权重；源私有物理数据与所有稀疏event引用计费。

下一项最小新机制建议（需要架构复审后明确授权，不在本轮自动启动）：
1. 反事实局部方向谱及锁边条件：采用成熟复数steerable pyramid/Portilla–Simoncelli（独立许可源码需审查）作为**仅Offline Oracle**，严格保护源硬结构但不将全部源边免费，验证全局phase失败的directional/complex是否因非平稳方向包络、高阶跨尺度联合统计而能被替代；不按Judge择参数，先两个此前难样的固定极简对照，若没有明显潜力停止。
2. 有希望才验证实际**稀疏定向频谱/局部条件token直接描述代替稠密图**，需与此前失败的SCM1/Gabor和MIR-FIR有可区分证据：保source-derived局部方向峰/联合频谱、真实确定性相位/锚点及例外，而不是增加同一FIR tap或者MLP。若局部源包络/锚点字段本身超过目标，快速终止；小模型仅承担有证据可替代的条件分布，避免把复杂结构交给随机生成。
3. 攻坚颜色/粗糙/AO独立基础成本；本轮其余7精确成本22.87bpp，即使Normal零字节也远高于0.25。必须评价跨属性结构和真实近/远端响应，不能盲目用Normal子字段99倍压缩乘所有字段。独立评判、同品质全量计费后才能泛化。
4. 报告场景fallback面积的现实约束：若普通块.05bpp、困难块4bpp，欲全景.25需困难块面积≤5.06%（简单线性预算，未含共享开销）；若困难块24bpp则≤.835%。长期.025–.05bpp对困难块要求更严。只是预算敏感性例子，真实资产分布需计全场景。任意复杂原作者材质并承诺超低平均并非无条件可满足，若困难信息范围广，需要明确产品适用范围/自适应预算（由用户批准），不降低Judge。
5. 原生产BC尾段独立保留产品A=12/16、B关闭，未启动新GPU或阶段四。若新表示取得可观同质率失真且多个材质低于阶段预算，再进入标准GPU实际尾段、O(2)/Halo、GTX1650Ti冷合成/瞬态认证。当前研究核心Checkpoint完成、H9/H11既有成本负证据与本轮固定FIR机制被证伪，按连续独立假设停止规则转架构复审；不以完成研究为技术目标达成，也不无限实验。

### 独立交付

原工程 artifacts/gate_reports/adaptive_phase3_20261225/mir_l0 与 mir_l1，实际44 Oracle及16实包、源码、完整字段/源护边实包、物理矩报告及judge矩阵，完整保留。mir_final_decision.json SHA 0dc4edb05189da6de7041fa46c1ead81b27cee276f4134afe6a7415b709b8930；mir_final_guardrails.json、mir_reproducibility_manifest.json、mir_research_source.zip SHA be16e198806ea2cbb267890cc64b44d5581b6349499ce78193a513eb15203eaf。源码包含新MIR实验/独立decoder/合成测试/独立评判/审计及冻结协议，需结合原工程已验证数据/依赖缓存复现。独立核验117保护代码、59旧账本、15历史归档、完整阶段二证据SHA及阶段一报告SHA；产品原Judge/BC seal与隔离通过。另实际现有治理/P0/ABI 15/15回归通过（6.82s）。保持唯一master；不修改原源、原评判、尾段、生产ABI或门。未训练、未运行GPU、未冒称MIR阶段产品认证。

# MIR-L0 局部方向谱与高阶联合结构复审后研究（2026-12-25，最新用户授权）

上一轮 MIR最终决策 0dc4edb05189da6de7041fa46c1ead81b27cee276f4134afe6a7415b709b8930（master 12f4518）。核心Oracle法线高频相位2/4；短FIR/锚点实包0/4。最新用户授权继续复审推荐，严格成熟开源优先。本次只针对**不同假设**：局部非平稳联合方向谱、空间结构条件和高阶跨尺度统计是否解释全局相位Oracle在难窗失败。选上一预注册中两个真实反例 directional_0/complex_0（故是反例选样，若有正信号须进一步隔离代表性泛化）。原source_audit.json SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988，raw参考、prepared（原金属码≤5处理）不变，保持其它七原属性。只做高成本离线oracle，披露全部源值；不宣称低码率、全场景、实际运行时Mip/GPU/BC。唯一master，产品A仍12/16、B关闭、原BC/Judge/ABI/源封印不变，不开启阶段四、不恢复H9–H11批量或H10训练。

## LSP-WOLA：局部谱反事实（2个固定候选×2难窗）

区别于全图相位和短FIR：实际保源局部方向谱及normal互谱并重叠合成，查看空间非平稳性。成熟复用 SciPy1.18.1 signal.windows.hann(64,sym=False)+fft.rfft2/irfft2、NumPy；来源/安装哈希/许可证证据见MIR/H11。无DCT、无生产全图FFT。NormalXY按既有物理坡度域。64² analysis/synthesis WOLA、stride32、反射pad32、sqrt(periodic Hann)外积，重叠后除实际sum(window²)。每patch windowed F_x,F_y 修改radius>.125 cycles/px：同一seed20261225真实Gaussian FFT归一的单位相位屏（所有patch共用屏，避免邻窗独立phase抵消，保跨窗相对phase关系，不冒称自由随机完整重构）；低带保持复系数、高带两坡度保双幅谱/互谱。记录实际叠加重分析局部幅谱、跨功率、低复phase、12-bin方向及全图实际频谱漂移/物理逆转换影响；合成后不宣称频谱仍严格一致。若失败伴随局部谱显著漂移只能归本WOLA实现，不能否定局部谱信息可替代性。
- local_normal_phase_hi8_wola：上述源局部联合相位替代，仅Normal更改；
- local_normal_phase_hi8_wola_anchor：与上候选严格相同WOLA输出，仅将原MIR-L0 source-defined hardmask 两侧原prepared NormalXY码值恢复；其它7原属性不变。真源边定位由相邻任一软通道Δ≥32或Metal类别变化确定，不读Judge锁区/坐标。实际付费mask packbits+Zstd9、ordered XY码Zstd9、header/CRC独立精确恢复；仅部分anchor流，非完整表示成本。报告源保护覆盖、有效替换、实际价；不得以密集真源保护结果冒充低码率。
先合成identity WOLA/COLA、Hermitian/低复系数/双坡度互谱相对差<1e-9、固定seed实际一致、anchor精确；再两固定源共4oracle实际float32、SHA冻结后原完整适用独立Pre Judge；无三维seam pairs/Mirror、无BC，旧MIR全图phase和prep为严格既有对照。预计秒至30s源生成。不做窗/种子/频带扫描。源幅/anchor等信息均free oracle。另独立高阶对照以真实成熟PS原算法、源码许可证及实际参数和浮点ABI证据冻结后执行，不以简化算法冒充成熟PS。

## LSP-PS：成熟 Portilla–Simoncelli 真实高阶统计反事实（局部条件对照，两个难窗）

独立于固定WOLA：源内局部功率/相位组织可能不足，而作者PS基于复定向金字塔的高阶联合统计（跨尺度、方向、相位、幅度及直方图约束）是否更好保物理信息？另验证用真实源局部非平稳坡度条件能否挽救PS高频重生成。只做上述两个固定困难开发窗，原完整适用冻结Pre-BC Judge不改；若失败停止该独立机制，不调整种子、尺度或迭代。无生产全局FFT，原算法均作为离线free-source Oracle。其它真实源数据免费披露，不承诺实际bpp或独立运行时解码。

**成熟来源** [Vacher/Briand IPOL2021 PS实现](https://www.ipol.im/pub/art/2021/324/) version1.0，SWHID dir bb5b550b698ae830fdfb9da77424699950b71482。官方下载 ZIP SHA 2000fd886374859191bafd265d678f4d510750840724dfa6c01d7b6655b1a97f；网站软件元数据BSD-3-Clause，zip License.txt实际BSD双条款文本，连同完整原许可保留；MT19937外部BSD3；原source_file_sha256.json SHA 3fd1b3d7332c7beed155f830ab5884c9054f57ebcb454989368055fe01ec4c55。官方FFTW3.3.5 Win64 ZIP SHA cfd88dc0e8d7001115ea79e069a2c695d52c8947f5b4f3b7ac54a192756f439f，DLL SHA 42ca18fff35dd12890e04478bc990005b3969cb744f6843976bd436ccd7f0a4c，GPL仅用户本地隔离研究、不能未经许可/源审查并入生产。实际MinGW GCC8.1 C++11 O3/OpenMP4，原11翻译单元未改，实际编译27.95s；薄平面float ABI bridge ps_float.cpp 内容SHA由下列真实build审计固定；真实build审计 SHA 1c16257c34cf1f3aac75c42f0d2fe616421e576617e8b638d9a1b09a36cfd209；ps_float.exe SHA 774f35df4103b64fd9c189f49fe5aac41aa98466b875d7d6e33ab7d41eaa5358。原始CLI会降2通道为1，低特征值彩色也会整体灰度；为避免伪联合，调用原3通道平面float PS ABI（不自写合成），禁止PNG8位裁剪/降阶。采用原默认S4 K4 I50 Na7 全C1..C4约束，seed固定20261225（MT19937），-e0/-a0 fixed，512²满足4尺度。实际合成256²非退化3通道测试50迭代一次45.80s、finite及完整彩色统计保持，须重复seed证据通过才真实运行。两实际512²源预计共6–8min，单窗实际若超过600s明确停止，不能缩迭代冒充原算法。

源输入严格使用物理坡度sx/sy及rough⁴ (与MIR源域相同)，固定每通道源侧μ, std, max|v−μ|，scale=min(20/std,112/maxabs)，原3通道处理 x=(v−μ)*scale+128，float32 planar C,H,W、严格16..240近似容差，无clip、无8bit，实际归一协方差最小特征值≥.01才允许完整3ch，否则记录不兼容、不得退灰度。输入/输出真实 little endian float32 raw shape (3,512,512) 各3,145,728B、记录所有归一参数、SHA、程序日志及实际耗时；逆仿射回物理域（output不提前clamp）。每窗仅运行一次固定完整PS、无选seed/参数。固定三种基于同一个真实合成输出的profile（不是另起PS迭代）：
- ps_normal_hi8：源所有属性不动，仅将物理坡度两通道高频radial>.125 cycles/px成分替换为真实PS输出高频（FFT实际复谱融合），低带原复系数保留。粗糙度原source不动，明确联合PS输出与原rough anchor跨属性关系可能变化。
- ps_joint_hi8：同低带原相位，对坡度及rough⁴三通道同时应用成熟PS实际高频联合场；其它六原属性保留。实际f32物理逆映射，rough⁴/clamp漂移独立记录。
- ps_normal_conditioned_hi8：与ps_normal_hi8同一真实PS slope residual高频，另由合法源条件充分的局部坡度均值/2×2联合cov correction（SciPy ndimage.gaussian_filter sigma8, reflect, truncate3；NumPy eigh fixed eigen floor1e-8：source cov root × generated cov inverse root，局部μ复原）；然后重新高通投影一次保持源低频复杂系数严格原样；记录矫正前后局部均值/协方差漂移和实际方向谱/高频幅值漂移。该附加条件为明确的**源免费Oracle**，不是作者PS原码流或实际低码率。低带复系数误差/源幅/跨谱/clip/物理inverse verify；所有端到端float32字段实际冻结SHA。全部源信息免费；三个profile×2窗共6个新真实成熟算法Oracle，每窗原PS原算法只有一次输出。评判一次转换实际整体字段；局部PS结果若仍失门，不能排除其他高阶模型/有界局部条件，只证伪本明确机制，不继续扫迭代、种子、grid、phase阈值。只有获得多窗实质品质信号才建议独立付费表示；保A/B关闭和原硬件要求。

## 局部谱研究意外源信息基线修正（LS-ZB，非新生成算法）

源侧已实际发现 directional_0 512²全NormalXY只有39个联合码对；成熟Zstd9完整精确源XY真流0.011505 bpp（377B，含header/CRC），而 complex_0有6923联合码对、精确流8.35745bpp。按真实锚点拆分的完整精确来源流反而 .018494 / 8.573151 bpp，参考 normal_cost/normal_cost.json SHA a4cb16bd29e58c2f25c48e49933f86cec3c46fe959c724050e5e10e90a4fd3ee。这与冻结旧LERC e4 normal的1.5228/7.8751bpp不是相同实际访问口径；某些方向性材质Normal本身具有可无损压缩的强重复结构，不应强制生成；极低子字段实际率也不能冒充完整9通道。故只在两个已固定困难窗建立**成熟精确字节基线修正**，不做新的参数扫描或独立生成假设：
- exact_normal_zstd_other7_lerc：借鉴MIR-L1相同25区封包（512²逻辑、544²规范pad、每宏9独立region、真实头/索引/offset/CRC），其它7继续LERC e0，NormalXY每区改为成熟Zstd9 lossless真实packed U8流，实际头/CRC及normal组件成本真实计入。
- exact_joint9_zstd：同一区/索引/布局，每区全9原prepared U8直接用Zstd9实际无损帧，不生成额外Normal/Aux元数据；联合帧完整实际base计费，不将其拆分理论子通道码率。
只两源×2真实包，全部prepared精确、规范Halo0差，实际冷读范围、实体码流、独立reader、SHA与原始字段逐字节验证；原完整适用Pre Judge prep已实际通过，可在实际源完全相等时复用原结果，不因无损而冒充原raw/生产Post/3D认证。若无法证明全部真实精确则不得复用。两个窗仅作解释信息复杂度，不代表场景bpp。以真实数值与MIR-L1固定 normal_direct_e4 base/other7控制比较，结论必须注明其e4可能失门而精确对照真实保留。生产Mip未存、未认证。若超低Normal成立，作为选择性直接精确模式，不推翻PS局部/高阶的独立物理Oracle研究，不调整任何Judge/ABI/静态包/产品门。

## LSP-WOLA 实际局部反事实结果及真实精确源信息成本

两个困难开发窗4个真实float32九通道Oracle冻结（oracle_fields_frozen.json SHA b21cb41da038bc07a962172c4ceee38ffdb300decf11f427613eabc60f268edc；wola_oracle.py SHA 74de9fa4f3d1562672e91813a0260d4e8fe65b91d19057d59e0c4ecd2ada5a1e；合成验证SHA 62fa7a4b4e089c84a75521f5f2370d2f62e705105de785d4bcb4594f6a22c0fc）。源实际生成2.937s；重叠identity/COLA误差1.388e-16/6.661e-16，实际pre-patch复低/幅值/互谱<1e-9，双坡度谱替换动作真实。评价实际完整Pre Judge矩阵 judge_matrix.json SHA e73f5f8fb02133495681b0d7214dfd436e8646343a1e5ab7d827d7d39a814ab1，无BC/GPU行为：

| Oracle | directional_0 | complex_0 |
|---|---|---|
| 原MIR全局Normal相位hi8 | false: checker4.9472, aniso.1204 | false: checker1.8737, grazing.06798, render |
| WOLA局部phase hi8 | false: HF3.91dB, checker3.430 | false: HF3.98dB, checker2.477, LEAN cov/aniso, grazing.0667 |
| 同WOLA + 源Normal硬端点保护 | false: checker1.528>1.45，其余全适用门通过 | **true：完整适用Pre通过** |

WOLA在每patch FFT操作前后理想谱数值保持，但重叠回到真实空间再分析出现显著局部幅谱漂移：p95双坡度相对L2 directional 无anchor.7023/.9465、加anchor.3817/.4714；complex无anchor.5890/.5968、加anchor.4233/.3972。实际物理逆映射前后局部amp近乎一致，主因重叠一致性/局部边界，而不是量化误差。因而**不能**把该失败解释成严格局部谱保持本身失效，也不能把带anchor正例解释为纯统计足够。无需继续扫窗口和种子。关键新信号：此前complex_0全局Normal高相位失败，现在局部phase+真实源硬边保护完整Pre通过，实际Normal改超1U8的像素55.73%；方向性窗口保护后实际更改8.58%，checker显著恢复但仍严格失败。两窗真实NormalXY锚点（不是七属性全码成本）：directional194046/262144=74.02%，mask123B、源值419B、头28B合计570B (0.017395bpp)；complex114619/262144=43.72%，mask15,691B、真实源值165,852B、头28B合计181,571B (5.541107bpp)。其他七字段完全源精确，实际位点精确保护。以上真实锚点部分仍不等于完整表示；complex唯一过门依赖全源幅谱+高成本字面锚点，是低码率前的物理可达性信号。

具体异常为 directional_0 在 NormalXY 源硬边覆盖很高却非常便宜，进一步实际精确Normal源信息诊断（normal_cost/normal_cost.json SHA a4cb16bd29e58c2f25c48e49933f86cec3c46fe959c724050e5e10e90a4fd3ee）：
| 源窗口 | 全Normal联合U8码数 | 512²全Normal Zstd9实际精确bpp | 按源硬边及非硬边分流的完整精确bpp |
|---|---:|---:|---:|
| directional_0 | 39 | **0.011505** | .018494 |
| complex_0 | 6923 | 8.357452 | 8.573151 |

均为真实头CRC实流及独立全源Normal精确读回；全512源粒度、未计其它七属性、原Mip与随机访问索引。结果说明同一属性中的方向性重复结构可以具有极低字面编码成本，而复杂Normal必须保留多得多原信息。过去统一LERC e4 Normal率不能直接作为所有材质最强基线：source-specific成熟无损模式可能比生成更强，须按真实有界封包复核。密集anchor保护的字面成本并不单调依赖覆盖面积，生成模式不能强制替换所有Normal。由于整套九通道色彩/粗糙等成本仍高，不能宣称发现全材质超低码率。原方向窗历史prepared Pre过、两Post失败于HF(2.81dB)/aniso(.1779)，complex_0历史三路径皆过；即使完整精确Normal源也不能消除既有BC瓶颈。

### 原作者PS描述符的预算风险（源码静态审计，不是实付码流）

从官方IPOL src/constraints.cpp allocate_stats 和 ps_lib.h 常量直接计数：固定N_pyr=4、N_steer=4、Na=7、nz=3，pixelStats6、pixelStatsPCA2、N_SMALLEST5。若直接逐数组保存所有已分配浮点通道/方向/父子/相关、含PCA 9+9+3，合计6,213 float =24,852B（512²三属性0.75842 bpp，256²则3.03369 bpp）。这只是该真实成熟实现在上述参数的**原样f32内存载荷估算**，包含冗余/对称/可能未使用元素、未压缩/未计低频原位及其它属性，不是数学下界或实际文件；原算法并未输出压缩码流。即使高级oracle品质过门，仍需真实编码这些必要统计、低频结构与条件场，且全局迭代不能直接用于运行时。避免把免费原始统计或高成本迭代当下一阶段产品结果。

## LS-ZB 真实无损独立区域基线修正结果

四个实际完整base包合计3,806,951 B，实际编码＋严格独立region/宏读核验0.625s。pack_frozen.json SHA 6322cdcb6f3d6c4197ed45eaaa4c2208dc695ab49c37f2199bd3bc72325750c7；exact_baseline.py SHA 372b60a281449ff5d6d2fdfd5a137c6e8239dfac7f1dc434eb10a8c8ada09497；双实际合成包及16畸形拒绝SHA 8156be9500df09d5fb2ea5456cbe059de990f4c419604c30cd180711a94efa3f。每材质25真实region、4次独立随机顺序宏冷读+1重复，共16冷+4重复；全部prepared九通道逐码精确、实际float32重建SHA与原MIR prepared原评判场相同、真实Halo零差。split的7属性全部LERC帧与MIR-L1原直接e4对应帧逐字节相等，包元数据均902B；联合帧不伪造Normal分配统计。

| 窗口/模式 | 真实Normal子字段 | 全9实际base bpp | 全9实际bytes | 最大macro冷读B |
|---|---:|---:|---:|---:|
| directional_0 原MIR direct e4 | 49,899 B/1.52280 | 24.06409 | 788,532 | 旧实际账本 |
| directional_0 exact normal Zstd+7 LERC | 3,426 B/.104553 | 22.64584 | 742,059 | 218,967 |
| directional_0 exact joint9 Zstd | 不分配 | **20.75821** | 680,205 | 208,796 |
| complex_0 原MIR direct e4 | 258,051 B/7.87509 | 35.23123 | 1,154,457 | 旧实际账本 |
| complex_0 exact normal Zstd+7 LERC | 280,902 B/8.57245 | 35.92859 | 1,177,308 | 331,731 |
| complex_0 exact joint9 Zstd | 不分配 | 36.84628 | 1,207,379 | 343,967 |

**directional_0取得真正的精确直接模式率失真改进**：Normal局部真源无损比旧有损LERC e4少14.56倍，且旧direct e4在Pre失门、新确切prepared对照原完整适用Pre通过；全9真实base split减5.89%、joint减13.74%。与旧PH2 21候选中最低directional_0适用Pre过门的physical_e4 base24.20001 bpp相比，joint9的20.75821亦低14.22%（明确旧base含Mip record index不同口径，均未代入完整Mip数据）；这是源结构导致独立直接编码的优势，而非WOLA/PS生成成功。整图Normal真实源377B与局部canonical 3426B相差9.1×：真实随机访问粒度使frame、重复空间和索引开销上升；不可把整图.011505bpp误当局部.104553bpp。复杂窗新精确模式比旧LERC e4昂贵，且PH2 direct_e8已于20.14374 base三路径适用全过，因此新精确模式不是普遍胜A。源方向窗prepared原Pre过而原生产/H Post失败（HF2.81>2.80、anisotropy.1779>.085），complex旧prepared三路径已过；exact模式完整源相等不改变这些历史评判，未重新跑任何GPU/BC，仍无实际产品Mip/目标性能证书。全场景0.25仍未达，其他7字段非常昂贵。应该以每属性实际可压缩性决定不同mode，而不对所有法线使用统计生成。

## LSP-PS 实际原作者高阶统计验证结果（无简化）

官方IPOL原版执行器真实编译完成（27.95s、原634文件逐字节独立复核、MinGW/官方FFTW，本地研究隔离）。256²、三通道、原50轮、固定seed两次真实执行45.797/45.787s，产物逐字节相同SHA f03e0575ed4e312d5e8379f0517572313d9bbc77ef97010817839e274b2db1c3；synthetic_verified.json SHA 0b1ea8d602a1cc9eb4e81c037b3a14949c7e3af95f3432936ec6e34f69ba8438，实际作者License SHA 74bcc96310ea9052cca38c6e2b0a84010b3c5041306341597ed70b5baa8b5e01，bridge真实SHA（build审计）5dcc845c3f102c6c797b983e8a76ccca26371459c17fc9a0ddb0d68af1c8c27 以build_audit元数据实际字节为准；原算法没有改写，入口仅真实float ABI弥补原CLI双通道/灰度问题。

两实际512²三通道原PS全50轮无重试：directional 180.8153s，complex 180.7903s，合计361.606s（6.03分钟）；归一实际协方差最低特征值200.338/77.988，均保真三通道。各真实planar 3,145,728B output SHA 83d0aefaec8aaaedc4fbc632488d751c18ff6fb01f9817cfd956331f85830258 / e3f300c1af9206000f6da7402180ef9646cd7268aca73006628869a01a5cc1cf；ps_source_frozen.json SHA 84e0e364d9d11773d399873e6516f06432682fb2f2c1a0742c7bb12f43a3fbda，输入/输出/日志/源归一精确可复核。Intel Core Ultra5 230F 10逻辑、固定4FFT threads，实际每2s采样RSS峰值下界209,874,944B/213,823,488B；ps_process_sampling.csv SHA 3b1f7196b74704cdba7e5402e15021da08e298a01cb6914ef00b27289c2e4178（不冒充生产GPU或确切峰值）。PS高级别计算与全部原source stats属于明确离线Oracle，不可用作生产10ms/GPU证明。

沿同一真实原生PS输出形成6个实际固定物理field（低带复系数保留误差~1e-16），合成5.078s，oracle_fields_frozen SHA 6ee2e97fd9b79bf57571192f6ae28c655cb3b878f96d2b3e7c8d877ee49e4991；实际完整适用 Pre Judge 6次，12.875s，judge_matrix SHA b113ba2929157c3d04cbbeda3bf30d44d513e9affc8663d256b835cb0507b062：

| Oracle | directional_0 | complex_0 |
|---|---|---|
| 作者PS实际Normal高带替换/保rough | checker3.065/aniso.2408失门 | checker5.458/aniso.1649/grazing.04512失门 |
| 作者PS实际联合Normal+rough高带 | checker3.065/aniso.258失门 | checker5.458/aniso.1649/render.0403/grazing.06859失门 |
| 同PS Normal高带＋源局部坡度cov条件 | HF5.367dB/aniso.2803失门 | checker5.179/aniso.1590失门；**grazing .0392通过，G3通过** |

**成熟高阶PS本次0/6，完整适用Pre无通过。** 真实高频替换实际幅谱相对L2约1.08–1.17，说明以其原视觉纹理高阶统计作物理Normal重建，并没有精确保留必要的源方向谱。不得把该结果扩大成“所有高阶统计无效”。在complex_0加真实局部cov条件前后，source有效局部相对协方差漂移.09138→.04127（重投影高带后），grazing .04512→.0392跨门；但原PS高阶统计＋局部cov依旧不能恢复方向组织。directional即使源cov条件使checker恢复1.0，HF/方向又失门。再次证明：坡度矩、感知纹理统计、实际掠射反射、高频方向与空间位置是不同约束；不能用某项成功替代完整Judge。继续调PS scale/K/迭代、WOLA窗/seed或重启旧FIR无可靠机制差异，遵循连续独立假设停止规则，提交架构复审，不做实际PS低码率包装或GPU。

## 本轮新的关键技术判断与后续建议（不改生产架构）

有价值的进展并非获得一个万能生成器，而是发现**同一属性也需要不同表示机制**：
- 方向性Normal源39码对、强精确重复结构，实际局部无损仅.104553 bpp且独立随机访问/Halo精确，旧LERC e4失门。要先做实际复杂度/重复性/码流基线判别，成熟直接/精确共享成本若已经足够低，不必生成。这是实质性Normal子字段量级同品质实证；其它七场仍高成本，整体20.75821 bpp未突破数量级，且历史BC尾段失门。
- complex_0 源6923码对、精确Normal8.57 bpp；局部谱条件及真实高锚点可以使其Normal替代首次完整Pre过门（WOLA anchor），却用5.54 bpp字面锚点和免费源局部全谱。高阶PS及局部cov说明复杂材质的像素组织中仍有大量需专门表达的方向/相位/结构信息，不应强行均质统计生成。
- 因此建议下一项不同可证伪机制为**保方向和相位的局部稀疏实际系数/结构事件表示**，不是加大噪声合成模型：成熟 [pyrtools](https://github.com/LabForComputationalVision/pyrtools) / [rjw57/dtcwt](https://github.com/rjw57/dtcwt) / [pytorch_wavelets](https://github.com/fbcotter/pytorch_wavelets) 的定向复系数、多尺度定位及相位是有潜力的工具（需固定版本、实际滤波器许可与随机访问的数值边界审查；不是再次普通Haar）。优先在一个明确复杂难窗固定真实付费选择少量保源复系数/位置与幅度、源侧合法物理代理目标优化，严格计入索引、幅/相位、边界、真实残差、必要共享成本；成熟直接Zstd/LERC加上原冻结最强RD点作为对照。先问稀疏必要方向信息本身是否显著低于原码率，若超量或品质无改善迅速停止，不声称数值稀疏理论即实际码率，避免运行时全图FFT/无界支持。不保全幅值免费、不增加逐材质神经权重。得正信号后才隔离多材质、源颜色和粗糙度耦合、Mip、GPU。此为提案，须遵守下一独立研究授权与预注册。
- Zstd精确CPU独立区域并不等于生产GPU解码速度；实际全macro冷读取约209–344KB且其它属性重建很贵，未来需要目标GTX1650Ti实测、可移植熵码/CPU→GPU数据输送合同，不引入仅CUDA特定GPU桥冒称WebGPU。
- 阶段最终仍无场景0.25bpp或长期目标证明，不改用户核心约束。原阶段一BC独立问题依旧；保留A12/16/B关闭。所有同机制停止；无新增GPU、训练或阶段四。

本轮最终独立证据 local_spectrum_wola/ 与 local_spectrum_ps/、4个精确base包账本和10个实际Oracle、Judge矩阵、原PS授权源ZIP+编译+log+真实输入输出。独立汇总 lsp_final_decision.json SHA aba7731eb1ca6623527f19fd3a1b783480514eff7c7614efb77ccca2391e4f5e；独立保护 lsp_final_guardrails.json；复现归档 lsp_research_source.zip SHA 4fd387d25f94020a65d13b7218e9a65d7f5dda9fecc63cd4edf06f6cc5d9a6a0。完整保留作者原ZIP/DLL/许可证/实际源码和数据在独立本地目录；源码归档只含研究桥/原型与协议来源审计，不重新分发GPL FFTW二进制，依赖原工程已恢复库和官方已核验材料，非生产发布。独立核验原634作者文件、117原受保护代码、59旧账本、15归档、前次MIR全部证据；现有治理/P0/ABI等15/15回归通过（7.25s）。

# OSP：保方向与实际空间相位的局部稀疏定向系数（2026-12-25，用户最新授权）

上一轮复审已冻结决策 SHA aba7731eb1ca6623527f19fd3a1b783480514eff7c7614efb77ccca2391e4f5e（master 9f6b11c）。MIR短FIR、局部WOLA无锚、高阶作者PS等已知边界保留；复杂窗WOLA+高价真锚点仅Oracle过，directional实际Zstd局部Normal全精确.104553 bpp证明source-adaptive mode不可忽略。本轮独立明确新假设：**与无向低秩、Haar、全局phase、短随机FIR/PS不同，直接支付少量具有真实方向、位置和复相位的多尺度定向系数**，检验这些关键真实信息是否可省去密集高频值、是否需在源处真实保存多少位置/相位。固定 complex_0（高熵且WOLA高真值成本后Pre过）、metal_0（MIR法线hi8 Oracle可替代但紧凑FIR及direct e4尚有问题）2个真实开发窗，不按新评判选样。不再检测已证明廉价无损的directional0；它另作既有直接模式证据。source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988；raw冻结参考、prepared原金属≤5归零保持，其余7通道实际LERC e0完全精确，与MIR-L1 direct e4实体帧对拍。仅Normal子字段试验实质率失真；其余7、索引、头/CRC必须全部真实付费。不改生产BC/ABI/Judge、原A12/16 B关闭，不开分支/不GPU或训练或阶段四。只测试固定开发窗，完整Pre后有明显潜力才进入后续。

## 成熟变换与实际协议

采用 NYU Lab for Computational Vision [pyrtools](https://github.com/LabForComputationalVision/pyrtools) 官方1.0.11 Win wheel SHA c8fd3dbec6f28244bc3e921febd1c7390149e8d01db69d03ab326d3f56d59d9d，与官方PyPI metadata核验、实际MIT许可，固定原生 SteerablePyramidFreq height=3/order=3(4方向), twidth=1, complex=True，保留实际low、高通实残差和3层4方向complex。源码及必要DLL、实际版本、shape、逆变换合成测试在vendor单独记录；私有导入核心子模块避免无关matplotlib依赖，不修改原作者算法/venv。原Kingsbury DTCWT源码含research-only限制，不作为未经许可的生产复用；优先MIT源。pyrtools采用**局部canonical region内周期FFT**，非手写定向滤波器；Level1证明局部区域可独立实际逆变换，不宣称WGSL许可、≤8px空间滤波支撑或GTX1650Ti性能，也不在生产runtime全图FFT、禁止DCT。源slope为MIR物理域；逆单位法线到实际U8，验证无量化whole/local forward/inverse数值（全部32/224四形状及方向/平坦/相位结构），再进行独立dense量化对照。低low为H/8×W/8×2实数，高实residual为H×W×1×2，方向complex H×W×4×2 / H/2×W/2×4×2 / H/4×W/4×4×2，以原作者实际shape为准；全字段真实计费，不漏不免费。

固定五profile、每个窗均完整实包（仅10实际pkg，不做Rank/transform扫描）：
- normal_directional_dense：全部低字段和全部高真实系数，int16量化（每band源maxabs确定正float32 scale向上取安全值，实数低和residual用真实两个坡度码，complex方向每组Re/Im四i16，全部scale/shape/metadata真实计费）、Zstd9熵编码；全部位置天然canonical dense flag不需要索引，记录实际source vs full unquantized inverse数值、量化后physical/U8误差。不得把dense当必然原码相等。
- normal_directional_sparse_025 与 normal_directional_sparse_100：固定Normal子付费目标每材质512²分别8192B/32768B（0.25/1.0bpp；子部件目标不含其它7及外层公共索引，完整base另全计）。不删除低频，低频及所有scale/header必须付费。每region canonical layout band+空间比例，real residual2i16/complex方向4i16；high按源侧双坡度同空间位置和方向联合能量排序，固定shape/band由成熟inverse对unit Re/Im系数的真实重建响应norm²验证并作为跨尺度权重（cross项如可计算计入，实际记录方法，禁止Judge位置/最终分数用于决策），高带位置及真实Re/Im相位一同保留，未选系数严格0，不生成噪声。真实sorted delta-u32位置索引+actual组值各Zstd9压缩，所有band scale、shape、mode、count及长度/CRC全付费。先实际K0全部真实low+全部固定元数据得到B0；B0若>预算，则明确标记budget_unreachable并原样输出该最小真实low，仅诊断不可达，不删low、不虚报budget、不擅自改变变换。可行时固定全material25区source-only统一energy rank；K1=floor((target-B0)/12)，真实编码len B1，K2按实际增量比例回算；最多两次固定可行/不可行区间中点（最多4个非零K尝试；为满足真实byte预算的有限求解，不是quality参数扫描），选择实际len≤target的最大已尝试K，记录所有K、norm字节与low B0；若B0合法而其它都超，保K0；不以经验理论位数代替实际文件。报告每个profile各level/orientation位置保留比例、实际高频方向统计、float/U8误差。
- normal_j2k_025 / normal_j2k_100：强成熟直接编码对照，复用 [OpenJPEG官方JPEG2000参考软件](https://www.openjpeg.org/) BSD2，通过现有 Python Pillow13.0.0/OpenJPEG2.5.4实际 _imaging.pyd SHA 7140f56d38dd6cd51512f8122386bcb914c5df2a82eb5f719c973527d9213cee、Pillow license SHA 988ffe8ab3480b0f4e9a0ab2702bffd73d9fb6b47198043fb3ba101a62fac236（实际归档记录为准），Pillow原JPEG2000 raw codestream no_jp2=True，Normal原双U8作为LA双码**不做premultiply和RGB转换**，num_resolutions=4、irreversible=True、mct=0、LRCP，quality_mode='rates', quality_layers=[64] / [16]（名义16bpp/64或/16；实际codestream包括header，尤其32px区域可能超名义率，严格计实际byte）。合成实际LA lossless回读逐码精确、两lossy档实际shape/码流验证。不是DCT；不人工设计 JPEG2000。真实direct Zstd（上一轮）与原MIR_L1 direct e4/PH2 e0/e4/e8对照保留，无需复刻历史研究。

每profile两个窗口真实512²base pack，规范pad544² cuts=(0,32,256,288,512,544)，25 canonical region，独立macro新reader只查9实体区及实际索引；源7其它属性实际旧LERC帧必须相等；同一实际header/layout/CRC，计真实完整base、Normal子成本、全部公共meta、max冷读，并实际U8/float32独立decode/合成Halo零差。无新增作者Mip、无产品运行时认证；物理moments尺度诊断可从实际重建计算，不能冒充Mip存储或运行时达标。完整10个包/输出字段源侧冻结SHA后由独立 evaluator 读取actual core与原raw源/完整适用Pre Judge；若与旧实际源完全逐码匹配可按SHA复用源对照。目标Normal子bpp0.25/1不等于完整9通道目标；同品质真净收益至少须多窗实证，否则依照连续失败机制停止并重新审视源信息本身、强基线及不同mode，而非增加K、height或换seed。比较actual R-D（两个目标实际字节及dense控制/J2K），预估真实运算/读取风险但GPU实际未开始。所有code/source/pack/元数据/许可证/测试独立归档，无生产变更。

## PH3-OSP 实证结果：局部方向空间系数与成熟 JPEG2000 对照（2026-12-25）

本轮按已冻结协议在 master 45c8853 执行；只取 complex_0 / metal_0 两个预先指定真实开发窗口。复用 MIT pyrtools 1.0.11 作者 SteerablePyramidFreq 与 Pillow 13.0.0 / OpenJPEG 2.5.4 BSD-2 参考编解码，作者算法不改，记录 wheel、源码、许可证、合成和真实响应。四种 canonical shape、52 个 band/shape 的实际单位响应及平移验证通过，合成31个非法输入被拒绝。实测 pyrtools 作者 recon_pyr 中明确 real()，所有复杂方向带 Im 独立逆响应及交叉项为零。严格保留其实现与原协议每组选中 Re/Im 双斜率四个 i16 全部付费，不私删虚部或改变候选。此负面边界意味着不能称本轮已验证复虚相位独立重建贡献，也不能否决全部定向变换。

10 个真实512² base包、25 canonical region/包，真实解码四个宏块独立访问9区，40独立冷读+10重复；独立最终审计再做50次冷读，Halo 0差；other7 的 LERC 帧逐字节等于旧 MIR-L1 direct e4，而不是以免费源信息省略。总35,607,852 B=Normal 25,832,282 B+其它7通道 9,766,550 B+9020 B头/表/region元数据；30个实际解码 NPY 147,828,480 B；编码+验证20.188s，独立冻结完整适用 Pre Judge 30.969s，未测运行时GPU、未付费Mip、未做Post-BC。以下率按512²逻辑像素计，包括共享Halo重复与各region码流所有付费项。

| 固定模式 | complex_0 Normal / 9通道 base bpp / Pre | metal_0 Normal / 9通道 base bpp / Pre |
|---|---|---|
| dense量化16bit作者变换 | 389.625397 / 416.981537 / 通过 | 392.577087 / 424.886292 / 通过 |
| sparse 0.25（不可达，真实low-only） | 0.648102 / 28.004242 / 失败 | 0.641846 / 32.951050 / 失败 |
| sparse 1.0 | 0.971802 / 28.327942 / 失败 | 0.970764 / 33.279968 / 失败 |
| 官方 J2K 名义0.25 | 0.317810 / 27.673950 / 失败 | 0.318817 / 32.628021 / 失败 |
| 官方 J2K 名义1.0 | 1.134247 / 28.490387 / 通过 | 1.132812 / 33.442017 / 失败 |

### 源机制、真实代价和同品质对照

- dense 两窗定量后的实际 U8 Normal 两通道均逐码精确，其他7也精确，完整Pre 2/2；作者满浮点逆最大误差4.52e-6 / 8.13e-7，量化增量最大1.28e-5 / 1.55e-6。此为这两窗表示能力对照，不是数学无损编码保证，成本约390bpp，不能生产。
- sparse 0.25 Normal目标8192B/窗口；B0=21,237 / 21,032B，未保留任何细节已超2.59/2.57倍。按协议如实记录不可达并输出实际 low-only，未偷删必要低频。1.0固定预算32768B，实际31,844 / 31,810B，控制只允许各4次非零K的真实字节拟合。complex K1665全为非方向real residual，无任何complex方向组；metal K1829=1811 real residual+18方向组（5+5+8粗尺度）。两窗分母各1,849,600组，保留不足0.1%。仅证明冻结能量贪心+过完备表示的实际重要方向分配不足及固定底成本过大；不宣称充分测试了定向复相位机制。
- sparse 1.0的complex G2 HF 21.65dB（门2.80）、Aniso .5072（门.085）、LEAN协方差 .1938（门.160）、掠射 .0853（门.040）失败；metal HF20.05dB/Aniso .1694失败。0.25同样0/2。不继续扫K、height或依Judge调整权重。
- **独立有效正结果**：complex_0 的固定官方 J2K 名义1.0档实际 Normal 37,167B（1.134247bpp，超过名义32768B），九通道完整base 933,573B（28.490387bpp），完整适用Pre通过。旧同布局、同其它7通道实体的 MIR-L1 direct e4：258,051B Normal / 1,154,457B 全base / 7.875092和35.231232bpp / Pre通过。新候选在相同验收门状态下省220,884B，Normal省85.597%（6.943倍少字节），九通道base省19.133%。误差并非逐项持平：新HF .747dB、checker1.1556、Aniso .0680、LEAN协方差 .02526、grazing .01537均达门，但旧direct e4部分误差更低。这不是相同逐项误差、不是规模化场景结论，也不替代PH2 complex_0 20.143738bpp原更低的全通道且三路径通过强基线。
- metal_0 J2K名义1.0档实际37,120B（1.132812bpp），HF 2.5066、Aniso .0541、LEAN .00134、grazing .0009均通过，唯一checker 1.7581>1.45，完整Pre失败。不得把单项接近冒称通过；J2K名义0.25两个实际码流均超名义预算、两窗均失败。

### 架构判定与停止规则

L1中明确保留位置与结构的成熟直接变换支路，在难的complex法线已有真实门控净收益；前轮方向法线39对精确Zstd更优又证实模式异构是必要。这不是L0共享、L2生成、L3补偿完整统一成功。此次两窗全部非Normal原封保留，其最低固定成本约27.36/32.28bpp且未付费Mip，不能推断接近场景0.25bpp。最坏单宏实际冷读 dense 3,933,438B；J2K1.0 262,848/321,980B，有界九区依赖深度1但未完成WGSL、有限局部支撑、实际GPU性能/瞬态认证。局部FFT采用周期边界，不能冒称8px生产支撑或运行时滤波满足。

固定过完备pyrtools稀疏机制停止。本轮J2K仅作为真实、成熟、可比较的**直接保真基线**保留，不全场替换、不硬扫rate、不宣称解决0.25。下一步建议先架构审查：源自适应 mode 分流（极少码值精确压缩；复杂法线成熟方向/多尺度直接编码；显著生成适用部分使用有界统计；真实付费难点补偿），若再研究定向稀疏，必须先找真正具有可用定向相位响应、低带底成本可控、可局部GPU实现的成熟/可复用基；做仅源侧合成可证伪检查，未达标不碰真实窗口；另优先推进其它7通道联合实际码率，不能只优化Normal。任何扩展、GPU生产实现、阶段四须遵守用户授权和原门。本次维护不改 Judge、ABI、生产BC、原源/契约，不开分支、不训练；15项治理/P0/ABI回归全部通过（6.48s），117原保护代码、59原证据、15个归档记录及前序PH2/MIR/LSP证据SHA核验。原A=12/16、B关闭、GTX1650Ti未认证。

[冻结实际包](../../artifacts/gate_reports/adaptive_phase3_20261225/oriented_sparse/pack_frozen.json) SHA d2772d999b692b542a3af36740827f5a023b058630033bfea4880864f2c28436；[冻结独立Judge矩阵](../../artifacts/gate_reports/adaptive_phase3_20261225/oriented_sparse/judge_matrix.json) SHA 4c880bf348e5d6a3a9c3af144c7cbb7e15a5434c7212d9e992035af23c88c3c1；[独立审计决策](../../artifacts/gate_reports/adaptive_phase3_20261225/oriented_sparse/final_decision.json) SHA c882dae83c3167be24ecc90b3361ddfb36fe9d290da16022045759a6d95be8d0；[源码复现包](../../artifacts/gate_reports/adaptive_phase3_20261225/oriented_sparse/research_source.zip) SHA f02d9f034a2ff544c76fcfc0b44d9380551c9ceeb71bf00a65d86dd872009882。所有实验、实际包、独立解析、源/合成/真实测试均保留于本地隔离研究目录。

# PH3-AMF：整九通道自适应模式、成熟预测/变换编码与真实L3补偿连续研究（2026-12-25）

用户已再次明确授权连续探索，而非每小机制停等。承接原PH3（非阶段四），冻结基线 master cee8b6e，OSP final SHA c882dae83c3167be24ecc90b3361ddfb36fe9d290da16022045759a6d95be8d0。遵守原 AGENTS、ABI、RESEARCH_PROTOCOL；没有权利更改产品门、冻结Judge/参考、生产BC、C++/WGSL ABI、新分支、新大规模训练或第四阶段。原 A12/16 B关闭。源只允许固定12个历史开发窗，四类各3，不碰验收卷、不依据Judge坐标/掩码/结果选择候选。source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988，raw、prepared（仅M<=5归零）及原PH2、MIR/LSP/OSP有效SHA保护。固定全部12窗，绝不据结果挑窗/择码率。原协议只允许 source-only 选模，完整适用独立Pre-BC；后续按明确Level2条件真实Post/Mip，结果不足转独立机制而非同机制扫参。

## AMF-A：成熟算法的真实全属性菜单及固定配置

按属性物理语义固定分组：RGB 0..2、Normal XY 3..4、AO 5、Rough6、Metallic7、Aux8。M与Aux严格无损保持prepared（不保护污染原M<=5），不参与任何有损候选。每源canonical region、各属性组候选各实际编码一次，实际 parse/decode 得源侧逐码 L∞误差及实际字节。常量模式0仅源严格常量、直接存通道常量；模式1 Zstd 9 raw exact（付全部原U8/帧），模式2..5 Esri LERC官方4.1.1 e=0/2/4/8；模式6..9 官方 OpenJPEG 2.5.4/Pillow 13.0.0 raw J2K 固定比4/8/16/32，4 resolutions / irreversible=True / mct=0 / LRCP，模式 L/LA/RGB按原码，无premultiply/颜色转换。Metal/Aux仅常量/Zstd/LERC0/JLS0。另模式10..13官方CharLS JPEG-LS near=0/2/4/8；v2.4.2 官方BSD3源码/版本SHA/许可证/C ABI实际独立编译与shape/NEAR逐码合成验证；若版权/编译/接口无法验证，仅允许官方 imagecodecs 固定wheel备用，同样核验嵌套源码/授权和参数；两条路径都不可用则留该模式id禁用、显式记录并继续其它固定组，不另找替代扫软件。绝不手工重写成熟复杂编码器。所有依赖、source、合成及 malformed 测试先冻结，未验证禁止真实源编码。模式14/15为下述L3 e4/e8，底层可重用实际J2K32码流。

## AMF-B：真正有界的L3最小残差补偿

不同于历史literal anchor和免费Oracle：使用固定 J2K ratio32实际低码率底b，完全实际解码为q，源s为原U8，误差上限 e=4 或8，定义最小整数补偿 residue=sign(s-q)*max(abs(s-q)-e,0)，恢复 q+residue；所有非零、位置、元数据皆实付，L∞逐码误差严格<=e（不等于物理质量保证）。以128~512目标并非逐组承诺，实际底+修正费用独立分解。每个组只比较两种固定等价序列化：密集有符号int16残差Zstd9，或稀疏实际flattened位置单调delta-u32 Zstd9 + 有符号int16非零值Zstd9；若零修正仅头；选实际len最低，固定mode id tie、检查CRC/长度/shape/count/overflow/严格索引/无尾随。支付实际J2K原codestream及修正/头/对齐，不能用理论非零数代替。编码器只访问 source and decoder output，不读 Judge；已知M/A严格无损，不用L3有损。源实测可量化L3在六属性上的收益和失败。只固定 ratio32 + e4/e8，不搜索其他码率/阈值、不把自制demo当真实成熟变换。

## 预注册固定六profile，每窗同样完整菜单

- exact_best：逐组只从真实解码严格等于源的无损模式0,1,2,10选最低实际字节；disabled排除；相同字节以mode ID。
- direct_j2k8：RGB/N/AO/R固定J2K ratio8，M/A使用exact_best。名义不等实际；记录真实率，不称预算必达。
- adaptive_e4、adaptive_e8：RGB/N/AO/R在所有实际允许码流的源U8 L∞<=4/8候选中选实际已计费最小，包括两个L3候选（解码实际误差合格才入选），严格exact回退，无Judge；Metal/Aux仅exact_best。门槛是编码源误差而非产品门，实际物理完整Judge独立。
- l3_direct_e4、l3_direct_e8：RGB/N/AO/R固定对应L3补偿模式14/15，其他两组 exact_best。对照固定J2K8、adaptive、exact；以相同品质门、实际字节、源预误差分布检验L3净收益，不同误差不能冒充同质量。所有6配置×12窗=72实际base包。

容器沿用512逻辑 / edge-clamped padded544 / cuts 0,32,256,288,512,544 的25块共享规范区域，单独4宏288，单宏9 cell冷读，依赖深1；每包独立有界，实际头表offset/length/CRC、每region固定6 group项 mode u8+length u32及实码流付费。独立cold verify四宏非顺序+重复，Halo全重叠0差，原其它信息无免费传入。实际core/sheets SHA和32位浮点输出、所有候选源误差/字节、被选mode计数、区域/属性账本、头/索引/bound、读取最坏值、manifest、source-only计划及全包先冻结；仅之后完整适用Pre Judge 72判，未通过不改候选；旧PH2同一12窗direct_e0/e4/e8实际全路径全通道base/Mip账本作为强参考，旧仅Normal付费候选不得代替全通道。不过旧Pre和当前Pre可以同门公平比较，保留逐项物理误差差别；不能事后拼全场最佳。实际bpp统一按512²逻辑全九通道base、明确未支付Mip的限制。GPU性能仅实测目标卡才称达标；OpenJPEG/CharLS是成熟CPU reference但有界region并非承诺可WGSL/8px支持，CPU冷读和内存仅诊断。

## 逐步执行与连续决策

第一里程碑合成源码+全部源only实际菜单及完整72 base冻结；第二里程碑独立Pre 72和真实RD（每部分大小、平均、中位、困难样本，实际source模式语义、L3底/补偿分解）、完整对比PH2最强同门数据及历史确切源。若固定 adaptive_e4 或 adaptive_e8 全12中≥8个完整Pre通过，同时相对于同窗历史PH2 direct_e4或e8的同门Pre对照（至少6个共同通过）实际总base省≥30%，则在其中优先e4、否则e8（固定全窗profile）做独立Level2：沿用先前固定封存生产&混合H实际BC及物理Mip诊断格式的真实计费路径（不按窗/分数挑选，全部12窗、独立全Judge/Halo/HW-SW）。仅此代表进入后续诊断，不等产品验收。未达阈值不扫同类码率/阈值；仍连续完成额外独立源侧结构验证和全通道余量归因，提供下一层直接可证伪的方案，不因每个局部失败结束授权。正式阶段四、大训练、ABI/产品红线仍需用户审批。

### 预源核验依赖安全修正

在读取任何真实窗前，CharLS 上游安全核验发现2.4.2旧版受已在2.4.3修复漏洞影响；改为官方2.4.4 commit 9930a2a2fa75f516c4a08708180c9907fa501a97，ZIP SHA 66f0b9ac62fad52e4143ef65af5e837d03a0e6a2dd29548f3e92cc7e18615d56，BSD3 原源码。算法/NEAR档位不变；CharLS原 C API 2通道不能 sample interleave，所有1/2/3通道固定原生 ILV_NONE 单component planar scans，HWC↔CHW仅内存无损传输，一个实际JPEG-LS stream并从实际原header核验，不人为更改颜色或属性。这是预源安全与正确接口修正，不是按质量择参，保留原协议字节作前缀。

# PH3-AMF-C：实际付费跨属性物理条件预测（连续独立研究，2026-12-25）

AMF A/B 已冻结主协议 SHA 19095a860d35fb20ec6d1dc135e937cd381c4eab0bca6500fbda1f9b18cbdb8f，C独立并行但不变更前6配置或候选。不是历史PCA/H6低秩、原型H7或单一生成器：检验真实PBR各属性共享的非线性条件信息能否由实际付费的少量、可解释且有界的映射表示；若复杂属性不相关允许真实直接回退。不碰冻结Judge/验收卷，不改BC/原ABI/原源/产品门、只在master、隔离实验、不训练。使用固定同12窗 source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988，prepared仅Metal<=5归零；同原raw独立评估。

固定源机制：每个 canonical region 的候选driver为无、G(1)、AO(5)、Roughness(6)、Metallic(7)共5固定模式。driver实际以成熟独立标量exact码流付费；decoder先解同region driver。每个其他属性分量建立16个固定driver高4bit桶的源条件中位数u8 LUT（空桶0，偶数中位数按固定量化策略，16B全付；需记录实现，不读Judge），对源s和预测p，最小整数残差 r=sign(s-p)*max(abs(s-p)-e,0)，只保留q=p+r。exact e0；e4固定RGB/Normal/AO/R(0..6)逐码误差<=4，而Metal/Aux(7,8)永远e0。条件 residual 可用成熟Zstd9或CharLS0对(r mod256)U8无损编码，另固定signed-int16 + Zstd9等价模式；decoder q=(p+rmod) mod256 或p+r，检查形状、边界与实际源误差。每个目标可选付费 LUT+residual 或相同容器直接成熟编码场：constant严格常量、raw Zstd9、LERC0、CharLS0；e4另外实际LERC4/CharLS4，任何实际超误差不得选。仅依据真实序列化长度（候选含每channel模式帧和付费LUT等）最小，确定性固定mode ID tie；选择区域整体5 driver时需包含driver标记+实际driver和全部target记录。无driver直接回退，模式成本绝不是免费。不存在跨区域依赖；每区只保存一个实际driver、最多8个16B LUT，不云端查表/其它宏数据，不擅自递归。该条件机制不是训练复杂算法；底层成熟复用 AMF CharLS 2.4.4 actual C API / LERC4.1.1 / zstd9，来源许可沿A/B账本。先合成无损/误差、恶意长度/索引/CRC及退化常量验证，后才允许真实源。

四个固定profile scalar_exact、conditional_exact、scalar_e4、conditional_e4；真实48 base packages(12窗×4)，无其它threshold/driver扫描。全部采用同512逻辑、pad544、25 canonical region、四288宏每次冷读九区、独立非顺序+重复验证、CRC及实际数据付费、元数据开销真计。既保留完整实际9通道u8 core及float32、sheets SHA，也记录driver选择、每target直接/残差/表字节、总实际率、极端读取量及局部依赖深度。独立Pre完整Judge 48次与AMF相同；exact两个 profile 实际prepared相同可按逐码和SHA重用相同已实际执行的Judge，仅明确区分逻辑与物理独立次数。不得按Judge评分改变候选或拼场景结果。相同profile独立来源字节不变；若固定条件机制同门无真实净收益则停止，不能靠参数扫/扩大driver库冒充突破。任何GPU、Mip、产品认证需明确后续Gate条件；本Level1不冒称场景均值。源值L∞不是物理品质保证，真实BRDF、LEAN等按独立全适用Judge归因；与A/B整体和PH2更强固定同门对照，不把源数学统计当成功。

# PH3-AMF-D：相位/方向敏感的源物理差分约束，非逐码上限的自适应模式（2026-12-25）

AMF A/B源-only固定真实菜单SHA a220b6dfc6e299c433425ceb090ae794ee3bcc774cd7fb878c34ca726ad071d0，原冻结配置不变。A/B完整结果说明单独L∞限制并不等于保留空间结构、方向能量与物理表面。此次独立机制在真实源端引入无Judge的数学结构误差控制，不调原e、不按窗择参、非重复同机制扫档。原固定12 dev/source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988，prepared M<=5归零，全部真实字段与原raw independent Judge。仅master、隔离、原生产BC/ABI/门/参考/冻结历史不变。不进入第四阶段，不训练。

复用 AMF A/B 16 mode固定实际编码菜单及源码（包括原CharLS/OpenJPEG/LERC/Zstd/L3），每源25 canonical region各6属性组实际重新编码一次，逐候选码流、实际解码SHA/源逐码误差和A/B冻结菜单**完全匹配**才继续；任何不一致失败，不重新拟定候选。另在真实物理域计算每候选的有界源差分：RGB转线性sRGB（固定IEC转换）、Normal XY复用原MIR physical_slope 函数而非在RGB域比较、AO U8/255、Roughness clip[.03,1]^4（PH2 physical mip同域），Metal/Aux保持源逐码精确。float64计算、源和候选同变换。每个分量独立、固定4空间方向 (x,y,正对角,反对角) 各 lag=1,2,4,8 的16个非周期有效格点差分 D，约束 ||D(q)-D(s)||₂ ≤ ||D(s)||₂/8；若源梯度范数为0，浮点数值误差阈1e-12。源数据完整区域而非评判器掩码/坐标、无选择seed、无读取最终分数；固定1/8由三角不等式给出相对方向差分振幅偏差不超过12.5%（同时限制实际相位位置误差，非仅匹配PSD能量），不是引用/修改Judge阈，也不是保证真实BRDF品质或跨region连续性。对于重建后整图跨region差分另独立记录，不能把局部约束冒称全图频谱不变。严格零梯度保留，无物理相依分量假设。

两个固定 profile physical_e4 / physical_e8，分别要求原 source逐码L∞<=4/8 以及上述所有方向/尺度/属性物理差分约束。MA严格e0，候选选实际分组码流+固定mode帧净字节最小，tie原mode ID，无Judge，exact可行回退（相同源码真实付费）。不调整1/8、不添加新码率/新窗口，不根据Judge反选。24个真实base pack=12×2，采用独立magic/profile、AMF同512逻辑/pad544/25 canonical region/每macro9记录/四288独立读取及重读CRC、真实全头及记录字节，完整9通道 U8/float32/sheets 独立SHA，源约束、候选淘汰原因、每属性、失败源梯度、mode、全图差分、实际冷读、Halo全部真实账本源-only冻结，之后独立完整适用Pre24。比较A/B原同12窗e4/e8、exact实际基线及PH2同门强基线。若全12固定profile在≥8窗完整Pre、且与PH2 direct_e4/e8同门至少6个共同通过的实际总base省≥30%，才考虑后续同一全窗profile的原/H真实BC与付费Mip研究，不做产品放行；否则记录失败/成本结构，停止当前固定差分选择但不扫参数。区别：源结构保真是一项可证明/可证伪的选模条件，而非以感知测评本身作为编码损失或替代完整Judge。实际数据均计费，未做GPU/完整Mip一律明示。

# PH3-AMF-E：Metallic物理类别与精确过渡分解（2026-12-25）

连续研究新账本：AMF A/B/C/D全九通道group实测揭示现有严格exact Metallic单属性平均1.4079bpp，Aux 0.0376；已比完整阶段0.25bpp目标高。不是信息论下界，也不代表真实整景平均。此机制不放宽Metal/Aux精度，而直接检验物理二值类别与真实混合过渡是否适合不同实际无损编码。固定原同12 dev、source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988，prep M<=5归零，其余原值。引用固定AMF exact_best 12个已独立实际完整Pre通过的包及实体9通道字段 SHA（pack_frozen SHA a220b6dfc6e299c433425ceb090ae794ee3bcc774cd7fb878c34ca726ad071d0），保留其它8个通道的每组码流和canonical layout真实实体；只改变M字节表示，整个九通道重建必须逐码与同份prepared且原actual exact_best相等。禁止将source值作为免费先验。

每25 canonical region M源标量的预注册四种独立候选：既有已实际付费的exact_best直接M记录（mode0/1/2/10原实体）；新mode16 **category mask + exact transition**，二值金属纯255 mask 与非0/255 mixed mask严格互斥，两个mask分别实际选常量literal/packed bits+Zstd9/成熟 Pillow PNG1完整无损码流最小；mixed按源扫描顺序actual原U8值Zstd9付费（K=0真实零长度），严格重组并验证位置、数量、互斥/中间值范围；mode17每region sorted unique palette（1..256字节）+ceil(log2n)真实bitpacked index planes Zstd9；mode18原始U8的8 bitplanes实际packed+Zstd9。三种新增机制仅使用可逆简单bit-pack/映射，编码依赖成熟实际zstd/Pillow PNG，不新造复杂codec。所有mode、palette、header、形状、长度、CRC和padding实付、独立parser拒绝多余位/错误长度/越界/非canonical参数。每固定region一次实际编码，按实际总frame长度min选择，tie原mode ID；不看Judge或改变源值。

固定两全9 profile metal_factored（M强制16）、metal_adaptive（实际最小已有direct与16/17/18），其余8组直接旧exact_best原实际帧。24个真实全9 base包(12×2)，独立magic/profile、同25 canonical region每macro9记录、四288实际独立非顺序冷读+重复，CRC/偏移/全码流真计；actual core、float32、sheets及全部九通道 prepared/source/past exact SHA精确一致，证明Halo零差。对每窗 per-M actual最小/二值pure、mixed份额及新成本、其它组成本、全包差、平均/最坏读取；只有实际全部九通道字段与过去exact_best完全逐码一致且源/past SHA一致时复用原12个已实际独立完整Pre结果，区分24逻辑与0新增Judge、原12实际物理评判，不重复执行完全相同字段浪费时间、不得冒称产品或GPU/Mip达标。若无损结构净收益有限如实记录，不扩展其类别阈值，不按材质事后任选作为场景率。仍仅master隔离artifact，不改产品Judge、ABI、生产BC、原红线、无第四阶段/训练。

## PH3-AMF A/B/C/D/E 连续实证总收敛（2026-12-25；168个真实全九通道包）

用户要求连续探索，不再按小步停止。承接 OSP 遗留边界，真正完成四条不同机制共五子项：A整九通道成熟模式菜单，B付费L3残差，C非线性条件属性驱动，D物理方向/尺度差分选模，E精确Metal类别/过渡结构。本轮不按Judge选模/率、全程固定12真实开发窗（四类各3）、所有实际源码流和内容先冻结，再独立完整适用Pre；仅原raw/prepare, Metal<=5归零契约不变，原产品A=12/16 B关闭。使用唯一master，现有LERC/Zstd/OpenJPEG之外新增实际官方BSD3 CharLS 2.4.4（原196源文件哈希相等，MSVC 19.44 Release DLL、原C API ILV_NONE无颜色转换，144合成/384畸形拒绝，未改作者算法或venv）；L3合成96/672畸形；C独立驱动源/形状/CRC；D五分析差分边界合成；E 48准确/146畸形合成。原有生产BC/Judge/ABI与原物理源保持。

### 1. 完整真实率与品质矩阵

统一以512²逻辑像素全9通道base计，真实region帧、索引、CRC及所有参数/描述符付费，Halo规范区域计入，**尚不含生产Mip/标准BC运行时**。A/B源编码72包（40.39s），C48（59.11s），D24（87.78s），E24（4.00s）。总168实际全九通道包 / 89,804,273B / 504 NPY字段；129新增独立完整适用Pre Judge、168逻辑完整结果（C 33物理/48逻辑、15同窗相同core SHA复用；E 24逻辑用A/B exact同源同core同sheets实际12 Judge复用，无新判）。全部独立第二次冷读/重复840次，Halo零差、MA逐码精确；A/B20,383实际候选，D同20,383码流与解码SHA精确匹配，C独立复编码300region/3,000 distinct candidate区域选项。独立审计实际数据和全部源码包在原隔离研究目录。

| 实际全9固定profile | 12窗平均base bpp | 完整适用Pre | 备注 |
|---|---:|---:|---|
| A exact_best |20.44018|12/12|与原PH2 exact_e0同源逐码，真省42.21%|
| A direct_j2k8 |7.84881|7/12|成熟直接变换有实证但不全窗|
| A adaptive_e4 |9.74411|4/12|仅源逐码上限不足|
| A adaptive_e8 |7.50710|1/12|仅源逐码上限不足|
| B l3_direct_e4 |26.74568|2/12|J2K32+最小付费残差成本普遍过高|
| B l3_direct_e8 |20.55141|1/12|停止固定补偿机制|
| C scalar_exact |20.65336|12/12|独立标量实际对照|
| C conditional_exact |20.19470|12/12|同源逐码净省2.2208%|
| C scalar_e4 |9.86644|4/12|独立标量实际对照|
| C conditional_e4 |9.71890|4/12|共同同门4窗净省仅0.0290%|
| D physical_e4 |17.01624|**12/12**|严格物理差分约束、实源净省|
| D physical_e8 |**16.95733**|**12/12**|本轮全12窗完整Pre通过的最低固定全9率|
| E metal_factored |20.71108|12/12复用|精确类别分解本体成本反升|
| E metal_adaptive |20.42874|12/12复用|Metal净省0.812%，全9净省0.056%|

### 2. 独立机制结论（不对失败继续扫参数）

A 成熟直接预测/变换/精确模式差异的真实收益：exact_best=8,037,405B，源逐码同原PH2 direct_e0=13,907,201B，净省5,869,796B(42.2069%)。固定 J2K8 7/12中符合旧e4同门4窗实际省61.8739%、旧e8同门3窗省48.3217%，不是固定全窗通过。complex_0 J2K8 完整Pre通过且全9实际7.95380bpp，旧PH2 direct_e8全3路径通过20.14374bpp（新只Pre）；不得冒称同Post或产品。CharLS在源误差选择主导，但E4/8仅4/12和1/12。仅U8近无损绝不等同于物理品质，高频能量、方向、checker、硬边、macroLab会遭破坏，例directional_1 HF83.55dB；旧Q1/PCA/单一神经失败及OSP方向稀疏不重复。

B J2K32真基底+最小残差付费三种zero/dense/sparse，2400 L3候选中605 zero、1556 dense、239 sparse，A的e4/e8仅30/1800、42/1800选中L3，固定 L3整体成本更高且品质差（2/12、1/12），故停止这种固定点值补偿，不能将L∞保真误称BRDF保真。该负结果不否决所有L3来源结构补偿，只否当前固定低码率基底+逐码修正。

C 实际跨属性非线性16桶驱动 L0 细化：所有被选344驱动严格exact，真实LUT/残差全计，合成相关信号强但真实12窗条件exact相对scalar无损2.22%净节省（8,121,233→7,940,878 B）；e4共同同门4窗1,855,900→1,855,362B仅538B (0.029%)。directional_1 E4字节省21.2%但仍未过Judge；complex三窗E4零收益。不能据源相关性自动压缩，固定单驱动表止损。C 并行执行时独立评判收尾fingerprint因唯一研究文档追加D预注册被拒；独立核验其余139项保持、先前文档精确前缀与唯一D协议追加、actual pack/原全部实际窗口文件未变后，仅补齐汇总，不修改或重跑Judge；保留 bd47eb1e... 文档专门审计及全部原证据。

**D 核心正结果**：源物理域所有分量、4方向×4尺度的固定数学相对差分误差界1/8，不读取Judge或利用验收掩码/坐标，索引所有源组的实际解码字段；仍满足逐码e4/e8及MA exact。全部24/24完整适用Pre通过，且24个全局物理差分独立诊断满足规定（不仅区内）。同A旧e4/8从4/12、1/12上升到12/12。真实17.01624/16.95733bpp，成本相对全窗A exact减少16.75%/17.04%，相对原PH2全窗exact_e0实际净节省51.8878%/52.0544%。但是同e4共同过去同Pre门7窗实际17.8833%，e8与旧e8仅4个共同窗且成本增加0.17545%；e8与旧e4共同7窗17.9012%。按照冻结的Level2≥8窗完整Pre且≥6共同同门且实际base至少30%净节省联合条件，A/B和D均未达，未启动全12窗真实GPU/Post、实际付费Mip。Level2准备复用原封存&H成熟编码、9层真实合成Mip包/独立读取+4畸形拒绝/胶页重叠验证，但仅准备不冒称已完成真实GPU或场景Mip，未替换产品原尾段。D机制保留为后续源结构保真约束/编码候选源only筛选（不能代替冻结Judge），不是为了追求分数放宽门槛。

E M物理类别与精确过渡：12窗padded规范区域总3,551,232采样，纯0=2,351,850、纯255=353,615、混合845,767（23.82%，非二元）；强制类别+过渡实际M 660,114 B vs旧553,590B，多19.24%；选择直接/实际类别+过渡/位平面的自适应M 549,093B，仅省4497B(0.8123%)，全9省0.05595%。300 region选择175常量、78 Zstd、30 CharLS0、12类别、5位平面，palette零选。24新全9包逐码同历史exact refs完全一致，其他8组真实旧码流逐组实体相同，全部复用原12已实际独立Pre判，未为相同字段重复运行。E固定机制同品质收益极小，停止继续扫分区/阈值。

### 3. 码率挑战的真实量级与架构下一步

D physical_e8 全组实际贡献：RGB 5.9442、Normal 4.8013、AO 1.9728、R 2.7516、Metal 1.4079、Aux .0376、头表.0420 bpp；合16.95733。当前12窗 exact M+Aux 1.44545bpp 本身为全9阶段0.25bpp的5.7818倍，即使其他7免费也不满足该档；E最优Metal仍1.39642bpp（非信息论下界，不可把挑战窗当整景）。本轮最佳全窗完整Pre固定base约为0.25目标67.829倍，且未计完整Mip/生产BC，长期.025–.050更远。历史真实源普查已明确开发80全局材质中Metal 72/80、Aux79/80严格常量；六真实场景材料276个中Metal整材质常量75个，规范display-grid core宏块常量5,051/17,425、非恒定源的halo eligible中4,195/15,751常量。实际不同材质/场景构成差别大，只说明要做真实场景加权和自适应分配，不能用12个困难开发窗均值假装整景实际率。

本阶段已经证明：L0单驱动共享有时小增益但不能承担全部信息；L1真实定向/直接结构有必要，成熟直接和精确模式为有效选择；L2统计生成不得吞没确定性空间相关信息，既有证伪禁止重复；L3按逐码修正不够，必要时应先保真物理结构再付真实局部残差；运行时仍要独立随机访问、规范Halo、目标卡和Mip实际验证。下一步不再扫同类codec或简单点值误差，建议扩大到**真实作者结构/材质层级、可识别共享区域语义、源自适应模式及物理差分源约束的一体化机制**，先验证是否存在真正可共享或可生成的源信息，揭示需保真保留的体量，困难样本灵活付费；能获得作者材质程序/图时可作为物理因子先验但需核实实际资产是否提供；只有源侧可解释、真实预算、独立Judge同门显著提升再升级真实双BC/付费Mip。不得据难窗证据宣称场景目标达成；不得为码率放宽原品质门。用户未授权第四阶段或大型训练，不主动跨门。

### 4. 证据与工程状态

- [连续全研究决定](../../artifacts/gate_reports/adaptive_phase3_20261225/amf_campaign_final_decision.json) SHA 960367d77dc2719c0c38a740ae8daf79701ab5b890e27ef92fc61eeffbc18e55，实际168包89,804,273B。
- [A/B审计决策](../../artifacts/gate_reports/adaptive_phase3_20261225/amf/final_decision.json) SHA ad475bf1245849a9a95765b4670f485cf586e80a25c03a228f26e3337052b0e5；源码ZIP a71ef07918d30b5f643d4044e78cb86c8a206b743686d597c5f637346ff392e9。
- [C审计](../../artifacts/gate_reports/adaptive_phase3_20261225/amf_conditional/final_decision.json) SHA 075822e1bd40888eb220cdab39463790167a9beb4a4863d76718f2647c787367；源码ZIP a216cdfa290e09b1fe693b93a2af69b583e6fae91d8bd1bde7e061216bc9e5f1。
- [D审计](../../artifacts/gate_reports/adaptive_phase3_20261225/amf_physical/final_decision.json) SHA 724d4e44e76b02719dc328468d237f27d21b15e311d3230ecb61725a9d5d9ad2；源码ZIP 1a704efd52c832adbc9c3d4a1394f10521578ee1c0747480a07f3d4cc69f4349。
- [E审计](../../artifacts/gate_reports/adaptive_phase3_20261225/amf_metal/final_decision.json) SHA c9ed6af7f707571d0687bb9917883fd0203dbc5a5fab27f5ed68239c3acf2f8b；源码ZIP b53d603d9475785a684b43178d3e3324ba6638f3fd42a0de5eada542dc5c82e0。
- 117保护代码、59旧ledger、15历史归档、PH2/MIR/LSP/OSP完整前序证据逐SHA复核，旧单一研究报告字节为精确前缀；15/15治理/P0/ABI隔离回归真实通过(71.90s)。仅唯一master，无产品变更、无GPU训练，原A/B、目标卡GTX1650Ti和真实Mip状态明确不变。

# PH3-SGF-A：原作者材质绑定语义的数据流活性分析（2026-12-25）

连续研发授权，不重复PH2 H5。现有数据核查：5个MatSynth TAR共889材质、4,445组crop/26,670 PNG、4,445 JSON仅name/tag，六物理输入图，无height或原作者程序图；现存glTF/GLB 11文件为导出烘焙资产，无节点图。原H5 六场276材质/394源图已付费材质因子、纹理引用、UV、变换/采样器/全部RGBA页（control 2,041,987,131B→shared 1,899,236,107B，6.99%；原付费authored DDS mip附加506,142,472B）。新机制只利用原material→texture→image→component的明确可达逻辑，去掉完整原语义可证明不可达分量；不重复共享/常量，不按某个decoder猜测删数据。未知/不确定/未映射绑定、特殊工作流保守全RGBA。原文件、H5证据、材质/纹理/UV/采样器/因子元数据实体不变，新独立格式不称原源RGBA全字节无损。只master隔离研究，无生产ABI/BC/Judge变更。

依官方Khronos glTF 2.0物理规范每textureInfo依赖固定源语义，RGB base、MASK/BLEND时额外A且其它slot union，core MR G/B、AO R、normal RGB、emissive RGB、SG specGloss RGBA、clearcoat R / rough G / normal RGB、transmission R、sheen color RGB / rough A及实际出现完整语义。Bistro legacy DDNA若raw glTF普通normal RGB兼容且原adapter gloss A，并集严格RGBA；SG diffuse按alpha语义；未知extension/raw textureInfo或匹配问题保守全RGBA。所有639原texture refs实际闭包和394 selected images逐匹配，同一图所有slot live union；未知论证不许删。初始闭包仅metadata，预实源修订DDNA114 image从RG+A保守全RGBA，最终Bistro128 RGB/210 RGBA，非按Judge结果。

六固定场景（Khronos五/Bistro）：只从冻结H5 shared实际无损Zstd source frames做真实新独立pack，live分量逐真实页保持，目录实际mask、紧凑index/offset/length/模式/CRC全计费，原constant付费；live alias原literal若来自非live复制实际原frame一次直接引用（不依赖旧包读取）。相同去重存一次、索引重复付费，原raw metadata实体不变且实费；旧authored lower DDS BC7 mip sidecar原件全部真实计费。原macro288/Halo地址与采样保持；逐所有live frames独立new reader实际解码原H5对应帧逐字节核验，目录/引用无越界/无空洞，独立cold/Halo及旧H5物理九通道抽样原码相同（如完全同源完整core可明确复用原实际Judge，区分逻辑/实际；非全景品质认证）。真实base/加现有authorMip总费及净收益，源侧元数据/合成已核验再正式读源页。新增codec仅原图数据流活性+包重排，成熟Zstd原封不变，无训练/阶段四、产品A12/16 B关闭、目标GPU未认证。

# PH3-SGF-B：原程序化作者图接入与有界结构字段（2026-12-25）

本地26,670烘焙图没有原作者程序图，不将自己拟合模板冒称恢复作者图。独立研究：真实可执行原图能否直接存图+参数/资源而少存纹理；与任意baked资产回退兼容。官方ASWF MaterialX 1.39.6 Win cp312 wheel SHA 27f0002cae744b0809762c727f3cf5c261c2e5777289b7c808b58e258894abb2，tag tree 670d0928feb760bdc7c52f86690aa0837afe35cd；实wheel RECORD、Apache2及内部授权核验、独立vendor不改venv。原官方TestSuite tiledshape.mtlx，1848B，SHA 70de1d7a98a427e1a38c230a2e1dc8f09512441e17b947a9bfff3597abd915c9，纯原tiledcircles/cloverleafs/hexagons UV-only 原标准节点；marble solid使用object position3D不假装UV独立。用原MaterialX GenGlsl/TextureBaker/renderTextureSpace UV bounds，不手写复杂noise；OpenGL独立研究参考走工程gpu_lock，不冒称WGSL/8px/GTX产品达标。原图XML、依赖、输入资源、实际生成shader与运行必要公共库/hdr、参数/常量、头/索引/CRC全真实计费，公共执行器研究参考真实bytes单列，不假装只有微小XML就满足<=4MiB静态包。原图实际定义物理输入，缺属性仅明确已付费默认常量；不把有照明预览/tone mapping当源PBR，核验线性物理值/raw输出。

作者图固定正控制全512与实际独立25 canonical region或4个288宏+Halo绝对UV，冷读取实际图/参数资源、绝对域坐标、纹素步长、局部support、CRC/畸形/shape；明确正向图全部真实字段、数值差异、实际码率及公共库。若不满足绝对坐标/局部数值或物理输出，记录具体接口事实，不能造假。正控制成立才允许固定两个旧dev directional_0、complex_0 的同一可解释图模板有限源拟合；图拓扑/参数范围/成熟源side优化/源损失/评估数须在读真实窗前独立冻结，非Judge择图/参数，无大训练，真实图/资源/残差/同布局直接fallback全部收费及独立完整适用Pre。若无可行图接口则预先拒止，不强行手扫或手写复杂算法。DiffMat MIT+Adobe非商业、预选SBS/Adobe工具依赖、建议16GiB非本机；Hu等逆分层有人工笔触/MATLAB CUDA旧环境/授权待核验，不贸然移植；PPTBF仅作者公开结构分支，不冒称完整私有纹理编码。无生产ABI/BC/Judge变更、无阶段四。

# PH3-SGF-C：外部原作者高度源是否真实可用及共享物理因子（2026-12-25）

复核历史H11 source_frozen sha 7c79eebdf0d261ef8720dcd9c5dbbf705a65fecc1ed8380d1ab522f439bd5549，pack_frozen sha d0cb3e17a11ab04824990b622ab29ca5e22fae1848cada90716252475800bd4f：已真实法线积分推高度，整体base直接28.997、高度34.565、密补37.197、疏补36.643bpp，停同机制。**本轮不再从Normal反推伪作者height，不重复积分或扫H11量化参数。** MatSynth公开官方完整版（github.com/Code-SY95/MatSynth，huggingface.co/datasets/gvecchio/MatSynth）确有16bit displacement和其他元数据；本地tar无，官方HF filter实际501，不下载百GB/GB分片试错。仅固定历史dev metal_1=acg_metal_walkway_004、metal_2=acg_solar_panel_004，官方ambientCG asset ID MetalWalkway004/SolarPanel004，CC0许可 docs.ambientcg.com/license，v2 API实际均存在。获取各自一次当前官方1K-PNG.zip（限两件，真实ZIP/metadata/许可/SHA隔离保存），不替换原源/验收卷。版本和旧512预处理未知，仅用对应Color与NormalGL(或原DX loader精确翻绿)匹配原source整UV：固定AREA downsample到512来源证据；非平坦原BaseColor各channel Pearson>=0.95且平均U8 RMSE<=8，Normal两码各channel Pearson>=0.95且平均U8 RMSE<=8；方差<1码通道允许绝对RMSE<=2替代。无旋转/平移/调色/扫resize按Judge；这是同位版本来源可能可用的证明而非原raw逐字节相同。不达拒绝作原高度源，不搜大量版本或替换参考；无height拒绝。

若至少一窗合法对应且对齐通过，冻结真实作者height、512转换、源归属后才进一步机制：实际16bit作者height（非从法线求解），固定1px中心/边缘单侧差分、原MIR slope(-xy/nz)、row y-down↔GL y-up源符号合成；每窗固定一个最小二乘物理高度尺度/2斜率偏置实际float32，不能逐Judge优化，源统计AO/roughness可能共同解释仅诊断。实际每canonical region带1px高度支持、真实height q16整字段Zstd9和官方OpenJPEG ratio16不可调两固定对照，真正height/参数/halo/头索引CRC/MA及其他全部通道收费，完整9重建、独立随机访问/zero Halo。若实际高度预测失败明确归因；若有证据才允许一次已付费精确normal残差或旧AMF exact同布局fallback实际对照；不做H11逆积分/扫阈。全部真实包冻结再完整适用Pre原raw；来源不能确认不跳过对齐，不冒称恢复作者图。无产品/参考/训练/阶段四，原A12/16 B关闭。

## SGF-C预源对齐实现修正（保留原获取结果）
官方两件1K-PNG.zip已真实取得，实际NormalGL/DX均为16bit三通道而原首个检验包装器错误地仅允许8bit，因尚未执行源像素比较而拒绝。原source_availability.json SHA 3130bf0349a0772319f9c712aa6e4905325149a9336b944428ad9f2f804869cc 原样保留为实现阻塞证据，不能冒称已对齐失败。现只修正native位深接口：原NormalGL正常读取RGB16，若需原DX翻绿使用65535-G；固定cv2.INTER_AREA在native位深1024→512，然后每码按round(value/257)到U8；Color U8原固定AREA；其它源比较、阈值、两窗、原ZIP文件和metadata均不变，不再下载、不调对齐/rot/shift/曲线、不读Judge。只做一次严格对齐核验，保留原失败和修正证据；不把8/16位解码差错误认为物理假说证伪。官方Height仍原16bit独立真实记录。

## SGF-B固定共享结构场逆拟合子协议（真实开发源访问前）
实际MaterialX正向接口可生成原作者NG_tiledhexagons raw GLSL，512实际与独立绝对UV子区float完全相同的预验证；正式正控制合成须完成并冻结。固定唯一原tiledhexagons拓扑/staggered=false，原官方GLSL端点黑0白1获取真实标量结构mask m（不手工实现noise/hex）。只固定 directional_0 与 complex_0 两历史dev真实512²；参数范围事前固定5连续量：uvtiling x/y [1,64]、uvoffset x/y [0,1]按原节点UV坐标、size [.1,.95]；SciPy differential_evolution seed20261225,popsize5,maxiter6,polish=False,workers1， 128² absolute UV原GLSL实际前向，最多175目标函数评估/窗，不扫其它图或seed。源物理7soft分量使用RGB linear、Normal source slope、AO/255、rough^4，AREA在物理域到128²；同一真实mask m驱动每组两端点（每分量两个float32共14），对每个候选用NumPy least squares拟合 [1-m,m]，退化常量真正同源均值；源loss为4个group各自mean平方误差/源group方差floor1e-6后等权平均。最终5图参数f32，原GLSL真实512 absolute UV重生成后只拟一次14端点f32实际收费，物理域反转真实U8，Metal/Aux始终原AMF exact实体。不得以该图定义完整旧源/作者图；source-only拟合仅为一个真实可证伪共享结构因子模型，不做大型训练、不读Judge位置/掩码/结果。

固定候选 graph_only（七soft真实mask映射，其余MA实际直接exact），graph_exact（原实际mask+逐group真实U8 modulo residual无损Zstd9或CharLS0，选等价实际最小，全部真实graph参数/资源/残差）、graph_physical_e4（graph mode或最小e4实际残差或exact残差，只有原AMF-D source physical finite differences 1/8界及U8 e4均通过的实际候选可与原D physical_e4同源同布局真实直接group候选比较，固定tie，若整包graph+共享原shader资源全计后无收益则整材实际direct fallback，明确图未采用）。固定两窗三profile，共6实际base正对照；若实现可独立支持，实际graph资源公共一次/逐材收费皆列，且不免费引用旧graph包；所有payload/include/CRC/offset/mask origin/5+14f32及七属性参数真实成本、完整9重建、各macro独立随机访问/halo与候选实际源误差、对照实际帧统一布局均付。graph_only新真实完整Pre两窗；graph_exact逐码相同于A/B exact时仅赋明原实际Judge复用；graph_physical_e4逐码实际same D直接时复用原实际D窗口判，否则真实独立Pre。禁止用局部loss、合成图成功或源相关代替真实品质；shared library/运行时另报实际大小、OpenGL参考未WGSL认证。任何接口不能可靠执行则报告具体事实，不手写假graph或扩候选。若完整共享物理7输出不适配，允许仅RGB原图明确有限研究范围，所有其余六通道原直接付费（RGB3+Normal2+AO+R+M+Aux=9），不冒称跨通道。原门/ABI/参考保持，无阶段四/训练。

## SGF-C独立法线来源标签因果诊断（不改变已拒绝的高度源）
固定两author source通过native16bit读取后，metal_1原local GL NormalX对官方GL相关0.9940而Y=-0.99349，Color三色相关约0.997，metal_2同样Y负相关；原对齐门拒绝两者，仍保留拒绝，不据此翻转或重新纳入height预测、不替换任何源/Judge。因这强烈提示来源DX/GL命名/转换关系需要来源审计，只对原固定两窗做只读因果检查：官方原1K GL/DX两uint16 file、其原配对R/B相同/G互补程度，经同冻结native AREA→512公式；本地真实tar的normal_dx.png原RGB8与两官方Y的源相关/误差、本地冻结raw9是否严格R=tar R/G=255-tar G，meta名字/tag；同官方MatSynth原论文/README的OpenGL声明、现工程loader命名契约并列。所有对照和来源字节SHA记录、不选较优者替代源，不宣称全部本地数据错误（仅两材质且原资产版本/预处理链未经作者完整验证），若强证据支持可能的标签/转换问题，作为单独后续数据治理建议，须用户授权才可构造独立新参考，原V4/V4.1、冻结Judge、产品门保持不变。此为源数据来源因果诊断，不属提高品质而重新调整对齐或高度编码模式。

# PH3-SGF-D：真实高分辨率局部结构字典与可逆方向/偏置参数共享（2026-12-25）

区别历史 R5 完整9宏块重复、PH2 H5整288标量源页、H7低分辨率8x8归一原型与H10 hex训练exemplar、LN-R1单一神经VQ。高潜力独立假设：真实baked资产内/跨材质存在实际高分辨率局部重复结构，只是方向、空间位置或整数通道偏置不同；保留真实相位/位置（固定patch索引）和全部物理源码值，做严格可逆参数化而非训练码本、连续近似或无偿生成。使用固定历史12个同源dev（source_audit SHA 2b8f6725dee2de03ab6cd6add41891cfeaaf2305449e618e1999c776aecf5988、原prepared M<=5归零），不触验收/训练源、不读取Judge或评分选参。固定一个16×16全分辨率tile，原25 canonical region 32/224整除16，不扫尺寸/字典预算/方向。固定六属性 groups RGB/N/AO/Rough/Metal/Aux，各组所有U8真实保持准确，不修改原图物理属性。

预注册三个完整12材质真实collection pack，同局部随机访问合同：tile_direct每个非严格constant tile独立Zstd9实际frame，constant真实值inline；tile_shared_exact同属性组跨region/材质完整原raw tile逐字节精确去重，direct实体bank索引不递归、constant仍inline；tile_parametric_D4同组非constant源tile尝试正交D4 8种固定可逆空间变换(stable 0..7，rot90 k再左右flip)，NormalXY须按GL物理向量方向同时变换码值（k=1时255-G,R，k=2两码互补，k=3 G,255-R，左右flip互补R；逆还原），其他组仅空间变换。每个D4 transformed tile per-channel min U8记录为真实偏置，normalized byte=transformed-min，选lexicographically min规范byte串、tie变换ID，精确byte相等才共享bank，同组不混；decoder actual offset addition+逆D4，范围/碰撞/维度/shape严格验证。全部8 D4选择为固定数学规范化并非质量参数扫描，不跨源图用未知gamma/法线不保真变换，不假设复用量大；原码值必须逐码一致。无复杂算法手写：simple reversible normalization + mature Zstd9 actual blobs。

所有scene/development collection-specific bank数据实体收费而非静态或免费源码；真实header、material/region/index、offset/length/CRC、constant frame、每region真实Zstd9压缩row-major refs、param偏置/方向、byte dictionary目录/frame、独立SHA均实际计费。所有bank引用direct, no recursion，单宏读9 canonical descriptors及仅所需bank record，重复ID仅单次请求内读一次（实际独立读范围/唯一refs/工作集/最坏读取/依赖深度记录），不能默认全字典GPU cache，不承诺生产端8px/≤10ms/GTX。逐材质每profile4非顺序冷宏+重复、全9完整core U8/float32/sheets与源prepared及原AMF exact_core SHA相同/MA exact、Halo零差后可明确复用原12窗曾实际完整适用Pre Judge；逻辑36、实际0新相同场评判、不冒称Post/产品。所有语义真实选择固定，不据评判趁机拼不同模式。实际每collection跨材质模板共享/跨region/constant/方向/offset贡献、实际字典和refs/索引/总bytes，和tile_direct公平同布局、旧AMF强全9exact 8,037,405B实际对照。相同源品质净收益不足即止固定机制，不扩字典尺寸求胜。合成先验证D4对任意U8/Normal的物理逆变换、constant/重复patch、parser/CRC/非法数据、冷read/halo之后才实际源窗口。仅唯一master隔离artifact、原产品A12/16 B关闭、无GPU/训练/改生产ABI/Judge/标准/阶段四。

## PH3-SGF 原作者语义、程序图及高分辨率结构连续研究总收敛（2026-12-25）

承接 AMF 已证明的源物理结构保护，实际完成四个不同方向而非重复固定codec/旧物理低秩参数扫描。唯一master、所有原合同/源码/历史及实际候选冻结不变，无大型训练、阶段四或产品尾段改变。独立[总决策](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_campaign_final_decision.json) SHA 0e9efdcccace7a8dd63fb685aba5224f0a88b3fa0c1ee866e412c6165b0b590d；[复现总清单](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_campaign_reproducibility_manifest.json) SHA 338c89f7dfaaea795afe2abd031fc61f693c47801feae3310dae12ae6d2c6dfb。

### 1. 原作者结构是否真实可用

[实际metadata-only普查](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_source_inventory.json) SHA 3811df48e3679468d58eff141f6ccfa539c4a2ef4ccdbdfe96ff603cc965492f：5个本地MatSynth TAR=889材质、4,445组crop/26,670六种PNG，全部JSON只有name/tag，零author程序图、零原Height；11实际GLTF/GLB metadata为导出烘焙资产，不提供原作者可执行节点图。官方 [MatSynth](https://github.com/Code-SY95/MatSynth) 完整公开源有16bit displacement和创建方式元数据，但局部迁移tar已裁掉，公开HF filter实际501。不能把原本无图的PBR贴图当原程序图压缩，也不能把生成图缩小伪装恢复作者纹理。历史 H11 已积分推高度真实base直接28.997bpp、高度34.565、密补37.197、疏补36.643bpp，保留旧实证、**本轮未重复推未知作者height**。研究走两条口径：真实提供author graph时的源程序接入；只有baked source时保真/结构复用且需真实付费回退。

### 2. SGF-A：不改变原作者语义而裁剪无用原source分量

严格读原glTF作者绑定/因子/UV/采样器/扩展，Bistro DDNA保RGBA（通用normal RGB与旧gloss A并集）；完整639 author texture ref、394真实source images、6原场景、所有不确定语义保守原RGBA。独立重排已冻结H5实际Zstd源帧，新magic/目录mask/CRC/索引全付费，alias初次活跃复制真实payload，不依赖免费旧包，原材质metadata byte实体保持、Bistro 506,142,472B原 authored mip 整件实际复制/计费。结果如下：

| 真实计费 | 旧H5 shared | SGF-A | 净节省 |
|---|---:|---:|---:|
| 6景base |1,899,236,107B|1,882,756,302B|16,479,805B / .867707%|
| 含原 authored Mip |2,405,378,579B|2,388,898,774B|16,479,805B / .685123%|

Helmet一景省5.6162%，Bistro base省.896762%；大部分被省通道原本已常量、去重，因此不是数量级突破。实际76.05s编码；独立全部93,072活跃288标量页含Halo/实体逐字节一致、26,343宏实例、36原冷读；终审15.86s再独立1,143次冷读和4,008页。6/6实际旧物理抽样全九通道U8/float32逐码一致，36原Judge逻辑复用、原实际11/11/11（Pre/sealed/H；6/6 Pre、3/6 sealed/H）不变；无新增GPU或Judge。精确的是原材质所需分量，不冒称原完整RGBA的未用值也无损，也非完整场景产品品质认证。该机制是真实作者绑定数据流闭包，不重复H5整体纹理共享。[最终决策](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/final_decision.json) SHA 46f8c6b12582c53341fb5604dc4d233319fb58cffb60a21d69902c83376ffea2；[复现ZIP](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_closure/research_source.zip) dacc249b5b412ed8e0ce9a48b86f9d5a0e519a5a618a1871ff4f3db1777ae79d。

### 3. SGF-B：真实可执行的原程序化图与固定逆结构拟合

复用 [官方ASWF MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) 1.39.6原Win wheel，342 RECORD实际验证、tag及license核查、原作者tiledshape.mtlx和原NG_tiledhexagons/GenGlsl真实实现。没有用另写的简易算法替代。原GPU参考RTX5060 OpenGL4.6/GLSL4.60走gpu_lock；原多原生context先失败且保留证据，单最近context用真实付费XML/GLSL初始化、冷重编/实际uniform成功。原作者图只定义变化的base color、原standard surface默认rough=.2/metal=0，平面Normal与缺失AO/Aux明确付费常量；不能冒称九个复杂属性均由该原图定义。

**正控制真实低码率：**原XML 348B压缩、vertex661B、pixel2089B、六f32常量24B、descriptor framing28B、head/index/region732B，总3,882B/512² = **0.118469bpp**。全512与25独立绝对UV局部生成float32/U8零差、4次独立冷宏+重复、Halo零、4 malformed拒绝，最大实际冷读3434B。该证据支持真实原程序只保存图而非先烘焙图后压缩，在适用数据上极有潜力。MaterialX wheel 5,772,011B、解包16,815,345B、官方标准库299文件1,502,824B参考依赖另列，尚不能直接满足全局4MiB/生产WGSL/8px/GTX限制；此低码率仅原图本体与实际资源包，不冒称任意现有PBR可达到。正控[账本](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_graph/author_graph_positive_control.json) SHA829aa7d43e60b93a28e9388553f2bb6e7334f1c72c0c088ea8ef974ab3ff69e8。

固定两真实baked窗 directional_0、complex_0 原图共享结构mask驱动七物理分量，两端点14f32及5个实际图参数，Metal/Aux exact。SciPy DE实际各50/<=175前向，source-only四组归一loss .988688/.992299（几乎不解释源纹理；无Judge调参），独立程序重新读真实付费graph复现六包，directional全512 vs独立canonical恰一binary边界texel差异（float delta1），complex0差；实际包严格以canonical局部mask及实际残差为准，Halo及重复零差。原首次native上下文错误ledger 7bea04a3b4d5f644f629f2c63cf23e39f2cbb809773c8436848cd97923556736保留，新进程不重新拟合、不重生成6包-证据，实际重放5.866s；不冒称全图与局部在全部边界位级相同或产品执行器完成。

| 实际策略 | directional_0 | complex_0 | 完整适用Pre |
|---|---:|---:|---|
| graph_only |13,482B / .411438bpp|4,736B / .144531bpp|0/2真实新完整Pre|
| graph_exact, 真付费 |387,103B|937,944B|2/2同旧source field复用|
| 旧AMF exact |334,173B|889,650B|2/2原实际|
| graph_physical_e4实际 |231,663B|715,248B|2/2同D旧field复用、两者均实际纯direct fallback|

图only低名义率但明显失败：directional HF97.97dB / Aniso .5667 / MacroLab 21.481，complex HF115.61dB / 边界IoU0 / grazing .1379。完整graph_exact总1,325,047B比旧同源exact1,223,823B多8.27%，公共图资源跨2材质只收一次1,321,949B仍无收益；physical graph候选234,860/718,388 B大于实际同布局纯direct，固定整窗选direct；原D base 231,555/715,140B，此新包框架每窗108B增加。6真实实包、2次真实新增完整Pre、4件全9/sheets/float32同旧SHA复用原实际Judge不重新拟合，真正强制保真后本固定图无收益。不能以两个窗证明全程序化逆图不可能；证明不能把单一简单原结构模板当任意已有PBR逆向通用压缩器。[B最终独立决策](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_graph/final_decision.json) SHA9e86b87c8afdc58a45c91791e2aeb2361f9ef64ba458f3fc7dfb24ee51e64a39；[复现ZIP](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_graph/research_source.zip) bdbcf5e3fceb0468a5a8ece6665eddc6dee2832b74e41a7bc055d391cb7dfc0c。

### 4. SGF-C：真实作者高度源验证及潜在法线来源标签问题（需单独数据治理批准）

固定两已有开发对应物（metal_1 acg_metal_walkway_004、metal_2 acg_solar_panel_004）从[官方 ambientCG CC0](https://docs.ambientcg.com/license/)实际取两件1K-PNG ZIP 总17,383,765B，真实原metadata均称 height field photogrammetry，确实包含16bit displacement、原GL/DX normal等，没有可执行原图。首次固定包装器错拒原16bit Normal，保留失败证据且严格在同已取ZIP上修正native bitdepth（先AREA后round/257）一次，不调源对齐、无参数搜索、不重新取版本。冻结对齐gate，两资产均未过，不构建作者高度预测包、不重复H11、不替换参考。[来源验证审计](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_height/final_decision.json) SHA66d726045a658cdb9170bdd98f2503222146a41af6470818eb6fa1e297738d7d；[复现ZIP](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_height/research_source.zip) 7ad4dc9c497860cf88daa43ad22d0a2b8e145397b152fb0f254059f1dde1d0f1。

原对齐核验揭示重要源治理边界：metal_1对应官方Color三色相关.9965–.9971、NormalX .9940，但冻结raw Y vs官方GL为-0.99349。独立直接读两个原tar真实名normal_dx.png、metadata及官方同一资产成对GL/DX16bit源，验证官方R/B完全一致、G严格互补误差最大1个16bit码，现loader冻结raw精确R=tarR/G=255−tarG，绝非算法拟合。实际原tar G对官方：

| 来源对应开发窗 | tar G vs 官方 GL r / U8 RMSE | tar G vs 官方 DX r / U8 RMSE |
|---|---|---|
| metal_1 | +.993493 / 1.511 | -.993503 / 22.910 |
| metal_2 | +.879866 / .859 | -.878365 / 3.124 |

官方[MatSynth数据说明](https://github.com/Code-SY95/MatSynth)明确其normal为OpenGL；本工程local成员命名normal_dx且loader按DX翻绿。两真实对应作者源的实测提示**可能存在本地数据标签/预处理与转换契约不一致**，尤其metal_1高度明确；由于当时MatSynth版本、原机器预处理脚本尚不可知，绝不能仅两材质泛化为全889材质错误，也不能把当前冻结产品参考擅自翻转。所有以前同raw的实际实验数据仍保留，结论仅限实际输入；跨资产/物理方向的普遍推断需进一步来源审计。单独核验的来源诊断SHA191c0d6560d313727bdd090f498575f3782ec7ce68750f90f96a8bd5a894df76，尚未更改任何原始贴图、loader、训练cache、V4/V4.1/Judge或旧产品A/B。建议获得原MatSynth数据准备脚本/日志并独立审计更多源（先用户授权独立修正版，不能默默重写原参考）。

### 5. SGF-D：真实高分辨率16²局部结构方向/偏置共享

固定12同源开发窗，真实6属性组、16×16高分辨率tile、完整实际bank/refs/offset/D4/整数偏置/constant/CRC/索引收费，无训练无递归。Normal D4按GL向量swap/互补严格逆转；非恒定53,426 group tile，constant29,806。三集合真实包，全部36实际窗口全9、MA、Halo、core/F32/sheets逐码同原AMF exact，原12完整实际Pre可复用36逻辑，0新Judge或GPU；独立144冷宏+36重复及终审再180，真实样本9,813个原始非恒定tile独立检查全部D4/偏置规则。

| 集合策略 | 实际集合bytes | base bpp | 跨材质真实复用 |
|---|---:|---:|---:|
| 独立16² |14,116,453|35.9000|0|
| exact共享 |13,515,566|34.37186|109 refs|
| D4+偏置参数共享 |13,180,443|33.51960|244 refs|
| 旧成熟AMF exact |8,037,405|20.44018|强同源全9对照|

D4实际净减独立tile6.63%，但比强原全9无损基线多63.99%；真实跨材质重复极有限。D4 bank 11,996,901B+metadata948,564B+region refs234,978B，最大实际cold531,712B，最高1,615 bank refs/宏、661,504B工作集、依赖深2，不能冒称高效GPU随机寻址。该可复用结构机制成立但局部固定小块成本超过收益，停止16²而不是扫大小或重新包装VQ。真实15.11s源trial、独立终审7.84s。[D最终决策](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_patch_dictionary/final_decision.json) SHA c64a60e02f1276927a2d25f852d8d94dce4042e2a9e1a70f510d0d3b501075b4；[复现ZIP](../../artifacts/gate_reports/adaptive_phase3_20261225/sgf_patch_dictionary/research_source.zip) 752fcda1ebd1f604f2818d9f063bee494ce1627572f6eb88a54fd4d54e233b43。

### 6. 连续研究决策与下一授权边界

保留两个互补支路，不把一个条件生成器压所有源：**原图资产**尽量保持其可执行生成器和实际必要资源/参数/共享依赖，当前仅从真实官方author正控制验证0.118469bpp图包；**只有baked PBR**仍必须采用可解释结构提取+付费残差/直接保真回退，经AMF-D源物理差分和原完整Judge验证。固定六边形程序逆拟合、语义死通道裁剪、16²exact+D4字典均未显示场景0.25bpp级净收益，不能将正控制当原12窗/场景压缩突破。最高优先级转为源数据来源/物理方向独立审计及取得真正可用author程序化资产，不应再在可能不一致的物理源上做同类参数扫、或擅自训练新系统/改变工程目标。原作者图模板和Graph发行路径有实际潜力，但复杂已有baked图反解仍科学困难；真实作者图可覆盖率为本地零，不强承诺极低平均率。当前原产品A12/16、B关闭、没有生产GPU/真实Mip新认证、GTX1650Ti未测；任何新源真值/loader/训练数据修正和阶段四须用户审批。

117保护代码/59旧账本/15归档、前序PH2/AMF及四机制独立审计全部核验；原研究文档完整为前缀、原15/15治理/P0/ABI隔离回归通过（6.42s），所有成果仅master文档/隔离artifact，无新分支、无生产或冻结参考变更。
