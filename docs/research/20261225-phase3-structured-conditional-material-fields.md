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
