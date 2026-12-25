# 阶段二：场景级共享物理表示（PH2-20261225，用户正式授权）

原阶段一 PH1/PH1-FU 研究均完成、停止证伪机制；原产品 A=12/16，B关闭，独立标准BC H=15/16，H3=15/16，H4=13/16。批准**解耦独立材质表示研究与实时物理尾段**。遵循 L0–L3、native、≤4MiB全局静态包、零逐材质神经权重、禁止逐纹素密集索引/DCT、288²/8px局部支撑和规范Halo，封存源、原BC和Judge字节不改。固定生产BC与固定H分别作为独立物理对照，不改Gate；本阶段不启动三阶段、训练大网络或生产ABI实现。

## 1. 信息普查与历史区别（先实读后预注册）

冻结MatSynth 720/80分组、80个完整global 512与320个独立local视图，400源row SHA全部核验，104,857,600 texels；12历史fixed开发窗为global子集不重复计总体。当前开发普查[账本](../../artifacts/gate_reports/adaptive_phase2_20261225/dev_census/census_summary.json) SHA 5195fd197c9e48c0c2d32361e7f5b2b5d397808829b0e9d438e4e054e94fb557，[逐行证据](../../artifacts/gate_reports/adaptive_phase2_20261225/dev_census/rows.json) 2c240b07ff2baa50b6f642fa80122632791d284cc1997cec74ff63807c69e0fe，[普查计划](../../artifacts/gate_reports/adaptive_phase2_20261225/dev_census/plan.json) bbecbe9df4a0fee2d05236f7905d874fc4d830327e6a0fdf2803e8935d1a2760，[补充](../../artifacts/gate_reports/adaptive_phase2_20261225/dev_census/supplement.json) 7ca939c92fcca69d68e36662d69ac648c1a6a991fd25be86ad1b2d0de799a1eb，[物理转换截断](../../artifacts/gate_reports/adaptive_phase2_20261225/dev_census/source_clamp_census.json) c30097b478e5129dc3f7ce5fd0117938cfc5e821fcea69585ca6e5f6eb053a06。global80 material组常量 RGB/Normal/AO/Rough/Metal/Aux=4/0/0/3/72/79；320 macro常量=16/0/0/12/288/316；12固定窗=3/0/0/1/7/11。global80物理8px等面积粗投影中位保留方差 RGB/Normal/AO/Rough=54.76/15.25/23.25/47.11%；32px=20.23/2.22/2.36/14.86%；固定12中32px仅4.39/.50/.77/3.69%。粗场不能独自表达高频法线/AO。标准化九维PCA global80 top1/2/3中位.418/.599/.745，12固定.393/.568/.706，并非实际七通道低秩、物理质量或可实现率。Luma与Rough^4绝对Pearson中位.480(n75)，Metal .404(n8)，AO .286(n77)，Normal/AO 2px频带.365；并非普遍共享。全九通道8²精确重复率global中位0，Metal/Aux中位99.98%。真实粗糙度<.03在12窗2.156%原纹素，不可因物理变换反向或裁切伪称无损。

真实场景Khronos5与Bistro六景的native普查已完成（276实际使用材质、394个图像；native账本 SHA 7a57626e3b8ab7425b982577a1f3b96cbb43d015b2722ce8f8cef2a7c7c9166a），canonical显示字段五景22已完成/Bistro独立继续。严格分原生绑定属性与共域canonical显示字段；R5仅整9通道严格精确Bistro 8.76%，不得重复。已完整native普查支持本协议H5精确源字段实包，开发域H6/H7/H8独立实证可同时推进。H5需保持源纹理、绑定/UV/变换/采样器、native尺寸、DDNA/SpecGloss非线性转换的真实依赖、嵌入Mip及实际引用计费，不把显示共域升/降采样称为源精确。

## 2. 成熟来源与子算法选择

- 现有[NTC作者论文](https://research.nvidia.com/publication/2023-08_random-access-neural-compression-material-textures)证明多纹理/mip联合与局部访问的研究价值，但 per-material 小网络与现有禁止逐材质权重不兼容；旧LN-R1已实证拒绝单一stride16共享MLP/VQ，不再换称呼继续训练。
- [Hu 等逆程序化SVBRDF作者论文](https://research.adobe.com/publication/an-inverse-procedural-modeling-pipeline-for-svbrdf-maps/)及[作者源码](https://github.com/yiwei-hu/SVBRDF-Proceduralization)提出子材质mask/多尺度生成；其交互式分解、MATLAB/复杂生成和高昂拟合不直接进入此阶段。H6只测试可解释源物理因子是否具备同品质实际净字节收益；并非简化该论文后代替其真实效果。
- [SciPy SVD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html)、[kmeans2](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.vq.kmeans2.html)、矩阵最小二乘和[PyWavelets](https://pywavelets.readthedocs.io/en/stable/ref/nd-dwt-and-idwt.html)为成熟实际数值实现，固定本机版本、安装来源/许可证及代码哈希，避免手写优化/小波。使用已固定原作者LERC4.1.1、Zstandard0.26作为实际残差与熵编码。H7低频共享原型有别于原LN-R1逐点潜码/VQ；不使用逐纹素密集索引，只用每canonical区域至多一引用。H8成熟Haar显式子带，不是DCT、全图FFT或程序化高频生成。LEAN物理参考见[法线分布过滤论文](https://research.nvidia.com/sites/default/files/pubs/2016-06_Filtering-Distributions-of/NDFFiltering.pdf)，保留坡度统计与非线性rough^4，不把普通图像分带当物理保真。

## 3. PH2-DEV预注册：H6/H7/H8固定可证伪机制（2026-12-25）

**数据：**历史12 fixed MatSynth dev global U8窗，4类各3，非冻结16考卷。所有profile共用完全相同源，P1原规则Metal≤5→0，保留未处理raw作为独立参考，encode不读Judge/掩码/分数；H7原型训练只用其余68固定dev全局材质（严格hash分组、逐row SHA验），不读12候选作聚类，不读冻结16，非全局免费先验。12窗是已使用开发回归，非独立最终产品留出。0/4/8为预注册真实源U8逐软通道最大码差档，非自动产品预算/品质承诺。

统一25 canonical cell网格 544=edge pad(512,16)，切点0/32/256/288/512/544；每256核请求独立读取9个cell、目标材质descriptor及H7全局银行。规范内部Halo逐字节相同；四条外部edge按该解码核clamp重建ghost（不读取原源，真实计费重复信息）。实际物理低频量以线性光RGB、项目坡度XY、AO、rough^4表示，定点int16 1024量程/物理单位、粗场等面积箱均值与最近格展开；粗糙度/法线反向不强制单一高度。所有预测反变换至项目U8后使用真实signed int16残差的 LERC e=0/4/8（e0精确等于prepared源，e4/8每软通道逐纹素绝对误差≤e），Metal/Aux以共同精确常量标记+实值或LERC e0编码，禁止丢弃异常。没有未计费浮点张量，所有采用的系数、场、列、变换、字典真实序列化；法线不适合由物理因子关联时保留独立粗场及精确付费残差。

| 固定profile族 | 可区分假设及实际表示 |
|---|---|
| direct | 不预测：7软通道同档成熟LERC直接原码值，Metal/Aux精确；相同新容器/实际Mip对照，非新假设。|
| independent | 每region 8×8×7 独立物理粗场定点实际编码+付费U8残差；共同比较控制。|
| pca2 (H6) | 同材质25个等面积低层格点加区域面积权，用实际SciPy SVD固定rank2，真实共享mean/basis descriptor和rank2定点格网+同残差。|
| physical (H6) | 固定低层metal覆盖与线性亮度两个真实场；同材质以源物理最小二乘一次拟合共享非Normal物理系数/截距，Normal粗场独立+同残差。不得根据评估改变回归特征。|
| prototype (H7) | 从68不重叠材质的25区域8×8×7物理场，以各通道中心去均值/标准差、标准化截断±3和固定32原型kmeans++，固定seed 42迭代20的SciPy kmeans2量化为int8 32 codes/unit，bank真实Zstd压缩完整付费；每区根据源标准化场近邻选择、各通道拟合局部真实affine参数(float32)及1个共享原型引用，反变换再同残差；无动态相邻块依赖，无逐纹素索引、不按Judge选。|
| independent16 | 同independent但每region 16×16物理场，与H8等粗网格分辨率控制。|
| multiscale (H8) | 每region 16×16物理格网真实Haar level1，LL/2用同一材质PCA2粗因子（实际共享descriptor和定点latent）；3个detail实际定量化并LERC e0分带付费，逆小波重建后U8同残差；不删高频不冒充生成。与pca2(低层)及independent16(等格网)对照。|

每profile实际12窗，7族×3档共252逻辑包中窗结果；e0与相同字节输出可严格验证并去重实际评价，不允许跳过不同码流。记录实际共同/局部字节、原型本体与引用、头/索引/对齐及外边界、每材质摊销，独立原始基线和真实读量。实际场景式开发组合包为12个独立材料窗口（不是某真实3D整景）；分母12×512²，九通道总bpp，分别披露base和base+付费Mip。

**实际Mip与访问：**每个候选独立解析的512核生成九层(256→1)的固定物理诊断矩字段：线性RGB3、坡度均值2、未中心化二阶矩3、rough^4、AO、Metal覆盖、Aux，共12处物理量；按逐级2×2均值（float64累积→float32）生成、各原生mip实际Zstd压缩、独立可寻址，所有文件字节计费并单列。它是保守、可复核、非生产的付费诊断方案，不冒充真实生成式Mip ABI。独立重算源与候选均值、LEAN有效协方差、覆盖差异；固定Judge自带多尺度门仍独立。每次reader重开包，只定址header/目标材质索引/共享descriptor/9个本地record与实际CRC校验，或一独立mip记录；H7 bank完整冷读且有硬尺寸上限，不免费驻留。实际冷/热读字节与记录数、依赖深度≤2、最坏case和最大解码中间工作集估计分别披露。Python离线诊断，客户端C++/WGSL/目标卡未实现，禁止称性能达标。

**验收与停机：**冻结全部实际包、独立解析与实际 reconstructed 288 sheets、代码与源验证SHA，才评价完整Judge。先真实pre，对同一实际sheet封存WGSL输出真BC；固定H以同一decoded field的P0 DirectXTex CPU BC7 -nogpu -bc x、P1 rgbcx BC5 HQ、P2真实封存ORM，先冻结实际BC再硬件textureLoad与独立Judge、逐值软硬对拍与Halo；真实相同field/BC复制仅经SHA及字节对拍。原raw/prep controls独立评价；没有真实3D几何的开发窗O(2)不适用须明示，勿宣称全门或整景。每窗按实际pre/两种post品质分别比较最低真实通过bpp、同档/同品质净字节，报告类别、非通过档和例外。直接真实字节与原PH1 RD控比较但不混换base/总/Mip口径。每机制固定3档，若没有同品质净收益、覆盖不了原数据或缺真引用，按有限机制否决并停止，不二次按评价调参、不把代理损失或多一个通过单项当成功。阶段目标0.25、长目标0.025–.05均实证判断；原生产A/B不变。两独立机制证伪后停止同机理迭代、记录其他已冻结不同机制的实际结果，不新扫候选。

只在 artifacts/tmp_probes/adaptive_phase2_20261225 与 artifacts/gate_reports/adaptive_phase2_20261225 的独立子目录工作；唯一master，先冻结源与源码、协议及已知答案/错误输入等检测，实际全量后再追加结果。CPU成熟BC并行2组与缓存实际输入sha；GPU相互锁，预计开发真实码流及质量20–60min（随不同实包数），写盘预算≤10GiB；记录中断并保持旧证据。以下本文件H5也独立预注册。当前仅授权独立阶段二，禁止训练大模型、改生产、改Judge、打开B或进入阶段三。

## 4. H5真实六景原生属性精确共享预注册（native census已经完成）

实际[native census](../../artifacts/gate_reports/adaptive_phase2_20261225/scene_census/native_scene_census.json) SHA 7a57626e3b8ab7425b982577a1f3b96cbb43d015b2722ce8f8cef2a7c7c9166a，真实6景276在用材质，Khronos5 56源图，Bistro338均DDS（BC7 DX10 格式98/99，逐图148B头 + 6–13原生mip实际字节与文件总长相等，原编码2,023,960,152B，其中base BC7 1,517,925,376B、lower mip 505,984,752B，头50,024B）。Bistro783源属性绑定，79全恒定；704非恒定绑定整字段literal alias267（37.93%），44,930非恒定属性Halo宏块literal alias18922（42.11%）；但扣已有同源组复用后非恒定源组整字段增量6/443，非恒定Halo源组增量975/26,983=3.61%，额外跨通道literal 6,694/58,359=11.47%，这些是实际计数仍非实际率。Khronos非恒定源组块额外235/4600=5.11%。D4全场筛查98个distinct代表新增0，不引入D4。canonical display五景22已完成：RGB/Normal/Rough/Metal/AO/Aux材质常量3/1/2/2/6/22（含缺省值，不混同 authored native）。实际场景Normal坡度高频主导，AO与MatSynth存在差异，不能直接外推训练数据。

**假设H5**：在去除已有同图ID共享之后，跨单属性、单通道的精确常量与literal可逆共享仍能降低同质量实包字节。固定六景394全部源图、原始解码RGBA8含未绑定通道、每图实际唯一绑定wrap；原生256核+16 Halo，256边界partial核的实际native分母与wrap/clamp/镜像寻址完全保持。实际每source图各4scalar通道独立288页。控制与候选同一source image ID去重（本来已共享不冒充新收益）、同源原生尺寸/partial核/材料binding与sampler、同实际头与索引；控制每scalar实际Zstd level3独立帧且无新增常量/alias，候选若scalar页严格恒定则真实类型与源值，否则使用同Zstd帧，literal跨通道/跨材质共享以原生页原始字节SHA加逐字节同等证明，绑定语义仍分别存真实UV集/transform、材质参数、颜色/法线/源转换约定，禁止将显示格统一升降采样、DDNA/SpecGloss重解释成已源等价MR或切换UV。D4/近似共享不在H5。共享与索引、所有必要padding、头实际字节全部计费。

Bistro全部338 DDS真实lower mip按作者BC7原编码字节及真实148B头、原生尺寸和逐level offset/length保存，控制候选同样实际落盘、同样全部计费；独立验证每图每层真实字节长度及SHA并检查直接BC块row请求有界（不要求完整源预解压）。base定义decoded 原生RGBA8等价，不冒称原DDS重新编码容器精确。Khronos原文件未内嵌Mip的不得臆造生产物理Mip链；标明base精确、实际保存源mip和剩余生成物理Mip门，另真实物理诊断样本与同源过滤对照。每源macro可独立随机访问，read全真实offset/元数据/共享payload计冷读，partial和wrap保真；复杂跨UV、混合尺寸整材质请求依赖尚未验收，禁止推导生产冷读上限。

独立解析验证**全部六景原生图实际RGBA8核及Halo字节精确**与实际绑定元数据同等；若不能全量完成，实际完成进度、未覆盖内容、磁盘及阻塞明确披露。使用真实源及包解码重建的canonical nine字段，至少每scene预先固定按可用原生兼容材质索引顺序选首个满足512实际窗口的材质、原点按固定(0,0)，源/decoded实际字节对拍（无可用者明确记录）。候选与control对应每景真实同源质量；保存实际源/decoded256核及512窗、实际源定位和SHA供独立pre、原生产BC与固定H硬件抽样，非真实3D几何适用O2缺失明示，不能以小样本宣称完整场景品质/目标率。原生source唯一纹素分母、实际逻辑material display grid诊断分母及不适用范围分开报告，几何独立，真实base+原生lower mip账本，材料、scene和共享摊销；不能把source图像率直接当物理九通道生产bpp。全部固定同等源资格、共享数据真实计费，冷读最大与代价，负面结果照实按该机制界限停机。流式逐图，避免全景内存预解码，预计10–25min，额外≤15GiB。实际完成后更新独立审计、源码哈希、真实文件与包。

### 开发机制成熟参考及代码前置冻结

H6/H8已在合成域验证54配置/1350区域真实码流、270重复区域、270恶意流拒绝；固定源码 h6_h8_codec.py SHA 5518693f0a25e7eb611ada847001acc3cc5322c5a639f4307cb401816cbb095a，synthetic_verified.json SHA eb08d17191f199948538e586bb84108077ee9b9b935eb3f6c1c3d80104c5911a，dependency_provenance.json SHA 98b855f14d5c55f48715f486697fd02d0ff5bf3fb9a0eb0781aaa63159d0443d。实际 SciPy1.18.1、NumPy2.5.5 的安装记录1536/948文件全部核验。PyWavelets原环境runtime版本1.8与dist metadata1.10不一致，单独隔离使用作者官方PyWavelets1.8.0 cp312/Win64 wheel SHA 810a23a631da596fef7196ddec49b345b1aab13525bb58547eeebe1769edbbc1，63 RECORD验证、license SHA 842f4e59eb146002f4ad627eac025c33e5b9bf8bd251299907a9c3903f98eb2c，重跑合成字节SHA一致；没有修改原venv。H5、H7、统一packet与独立质量评价器的源码/单元及具体运行入口在读真实候选前分别冻结；不得事后修改固定假设和参数。


---

# 阶段二实际研究结果（独立表示研究，不是产品验收）

预注册在 master cfb33b3a3d31114770daa1e9777a18fe767f99ba；原完整[冻结协议副本](../../artifacts/gate_reports/adaptive_phase2_20261225/preregistered_protocol.md) SHA 1c2bd25dd05ad6b1dec568ade4c546d157bb7ad9183bf04d91923dc8053119bc。未更改阶段一原报告、BC、Judge、源参考、生产ABI。实际只用现有源、成熟算法和独立诊断包，不创造生产通过或阶段三实现。

## 5. 全六景真实信息普查（另有 §1 开发全域统计）

- 全部276在用材质，394张当前loader真实选用原生图像，1,726,067,712唯一原生源纹素，全部重新读取原encoded/decoded RGBA8 SHA校验。Bistro原glTF图像记录686项，此处338项为现行实际绑定选用DDS，其余348非当前实际绑定源不计，254在用材质及绑定完整。Khronos5为22材质、56源图；六景canonical display-grid合计1,140,117,504纹素，混尺寸显示扩展与真实native严格分账。
- native源组同图ID已有共享必须预扣。Bistro 704非恒定材质源属性请求整字段literal复用267/704=37.93%，非恒定属性Halo宏块18922/44930=42.11%；预扣现有同source-group后非恒定整字段仅6/443增量，非恒定原生Halo宏块975/26983=3.61%额外复用，非恒定component宏块6694/58359=11.47%跨通道literal增量；5684 halo源组宏块恒定。Khronos同源预扣后的非恒定宏块额外235/4600=5.11%。计数非压缩率、非重复R5整9通道机制。D4筛查98个distinct代表无增量，本次不启用。

| 全部canonical显示字段材质级常量 | BaseColor | Normal XY | Roughness | Metallic | AO | Aux |
|---|---:|---:|---:|---:|---:|---:|
| Khronos5 / 22 | 3 | 1 | 2 | 2 | 6 | 22 |
| Bistro / 254 | 55 | 50 | 95 | 73 | 254 | 231 |

完整native源常量与以上canonical含缺省值不混淆。Bistro每属性16176 display宏块的核常量依次2482/1326/6454/4996/16176/14982。固定每材质3×3真实局部patch（每patch最多64²）内16²方差份额中位：Bistro线性色.4283、坡度.8926、rough.9722（非零方差样本，相对而非绝对高频能量），metal.5085、AO全常量、Aux.1565；全display的metal 43.05%中间值，不应统一二值化。Khronos真实局部样本相应线性色.0756、坡度.7207、rough.3231、metal.06175、AO.06686。开发MatSynth低频Normal/AO难压缩与真实游戏场景的常量/高频分布不同，不外推任一个域的率。

[原生普查](../../artifacts/gate_reports/adaptive_phase2_20261225/scene_census/native_scene_census.json) SHA 7a57626e3b8ab7425b982577a1f3b96cbb43d015b2722ce8f8cef2a7c7c9166a；[独立源审计](../../artifacts/gate_reports/adaptive_phase2_20261225/scene_census/native_source_audit.json) SHA 5502a631126efc3806d98710f58a915fc2c9b64c6376559d8b221e41811f2c17；[完整canonical普查](../../artifacts/gate_reports/adaptive_phase2_20261225/scene_census/canonical_physical_census.json) SHA 51c950c922ae714c7c8fb998b4a41b5e426e618e1c86a08bc0f98d6412211c88（六景276全完成，0错误；显示字段并非异尺寸原生MR同域的证明）。

## 6. H5 实际场景精确共享

使用成熟Zstd level3，原生RGBA四scalar固定独立288块，控制已消除原有同图ID重复，候选严格恒定与literal别名，无D4。全部六景394图/276材质、每mode 105,372 scalar Halo页及有效native核心、全部实际绑定和原始描述完全相等；候选20,822常量、7,979直接alias、76,571新literal。对每个Bistro DDS338图原头及3570原生lower mip准确保存，实际原始字节506,034,776B，连实际目录/索引共506,142,472B（同一公共实付文件，两个对照均全额计费）。3570真实mip冷row读取136–376B（单row而非整个宏块）；非内嵌Mip阶段不冒充生产物理Mip生成。

| 真实实包范围 | 同源独立控制 B | H5共享包 B | 实减 B | 相对节省 |
|---|---:|---:|---:|---:|
| Khronos5 基础源层 | 253,447,063 | 234,157,937 | 19,289,126 | 7.61% |
| Bistro 基础源层 | 1,788,540,068 | 1,665,078,170 | 123,461,898 | 6.90% |
| 全六景基础层 | 2,041,987,131 | 1,899,236,107 | 142,751,024 | 6.99% |
| 全六景含author lower mip与索引 | 2,548,129,603 | 2,405,378,579 | 142,751,024 | 5.60% |

基础唯一native source texel率9.46423→8.80260 bpp，含已有author mip 11.81010→11.14848 bpp；同一全包display逻辑材质grid诊断候选含mip16.87811 bpp，不能作为生产九通道bpp。Bistro原始author DDS整体约2.024GB（无H5容器绑定；已采用BC7），H5重组后的完整源层含原mip约2.171GB，未宣称优于已有作者BC文件；真实收益是相对同一解码源、同元数据/随机寻址控制的精确新增共享。Bistro原生RGBA单源288冷读最坏276,693B，候选P50 65,948B/P95 185,750B，加最大单材质绑定记录保守上界278,065B；每请求读头、目录、元数据、4索引/去重帧，依赖≤1；混合UV/尺寸完整材质请求仍未证明。不把所有页预缓存算作冷读。

六景按预注册固定材质ID0、origin(0,0)、512窗，源/控制/共享的实际canonical 9-channel float32及U8严格相同，Bistro真实DDNA→canonical转换，五景normal等语义绑定逐个恢复证明；整源相等已证，固定样本真实GPU物理对照另记。此为严格源级H5成功：**实际新共享降6.99% base、5.60%保留原mip**，仍远非0.25bpp目标，不应将literal去重视为唯一突破。

[H5实际编码冻结](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_encoding_frozen.json) SHA c19f676e3fab99530ccf0a8c82bcc43394fd35e0dd8ccae03cfe63d6aa21794e；[全源独立审计](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_independent_audit.json) SHA 24ca27971d4266e7117101d06a564c03f032b77c405b91ef97aa82711e760331；[实际六景样本](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/h5_samples.json) SHA c1a1eca66b6b7ca80ece13111b8d384721d3a2d97aeb0bd44f717397c0c57464。实际原包与证据均独立保存，无生产代码更改。

### H5六景实际物理对照（源/独立控制/无损共享逐字节等同）

| 固定物理路径（完整适用2D Judge） | raw | P1 prepared | Any A-ready |
|---|---:|---:|---:|
| Pre | 2/6 | 6/6 | 6/6 |
| 原封存BC实际 hardware post | 1/6 | 3/6 | 3/6 |
| 固定成熟H实际 hardware post | 1/6 | 3/6 | 3/6 |

12逻辑raw/prep组合×3路径，源/控制/共享真实重建同值故108逻辑评价中严格实际相等才复用，11不同实际源×3=33次独立完整适用Judge，原封存44+H44=88实际GPU宏块，110/110 Halo，软件/硬件0；126实际已复核文件、566,691,299B。P1预处理后的三失败窗均为尾段而不是表示：ABeautifulGame G1 IoU .8237→H .8369（<.88）；ToyCar G2棋盘7.617→5.890（>1.45）；Bistro棋盘4.851、各向异性.1347（>1.45/.085）未改善；普通P1前六景全过。三A-ready Antiquecamera、DamagedHelmet、Lantern，H无新增、零回退。raw存在原源metal泄漏的四个Pre veto，既有P1为独立对照并未改原数据。六窗裁片不是完整场景几何，真实G5/O(2)无样点须N/A，不能把无损H5或6/6 Pre视为全场景产品Gate。用户批准的表示/尾段解耦因此更有实证必要：不只旧固定16窗还有真实场景常见材质的物理尾段独立失败，仍维持原Gate A/B冻结。

[全部H5独立物理决策](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/physical_validation/decision.json) SHA d9e2480856f586c7462acdd559cc97152d2a7c150467253397082865c16b1c00；[质量](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/physical_validation/quality.json) SHA eada99f998e01028bc01b873b7c52e12dfe75088becd5d745e042e70f78697b1；[独立审计](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/physical_validation/independent_audit.json) SHA f2c24e98373b25edbbc7b4e67268bc00064149423a8ce1ea9c0e07953faa0c6b；[实际BC冻结](../../artifacts/gate_reports/adaptive_phase2_20261225/h5_native_pack/physical_validation/encoded_frozen.json) SHA 6f3396cfa18205165bec902d8c2a4fdebee470c53e9905ec08fc9923603ff086。

## 7. H6/H7/H8 开发域实际 L0 包、共享成本与独立随机读

实际6族 H6/H8 ×3误差档 ×12开发窗=216候选，5,400原区域码流；H7 3档×12=36，实际开发聚类bank从68非测试材质×25=1700个物理低层区域构建，bank真实10,907B（SHA 84be30d86705dd50e165ea5ba54f6a99db2082ab12d63ab52f7e9d6ef1083040），每profile整个银行完整计费。共同打包器固定真实21个组合场景包（12×512²），252实际候选单独解析得到4×288×288×9真实U8，所有e0逐字节等同固定prepared源，e4/e8每前7源码值误差≤档，Metal/Aux精确；内Halo重复区域与外重建edge clamp实际字节相等。不同真实材质的源准备和评估按原raw参考，与旧阶段一相同P1源规则。原型标签仅每区域1次，局部affine14个f32=56B全部支付。

H6/H8 成熟作者前置合成54配置/1350区域，270重复与270恶意流拒绝；公共包另5真实组合/10材质、10坏头/CRC拒绝，实际Mip与重开冷读。原venv PyWavelets runtime/metadata不一致已隔离作者官方1.8.0版本，63文件RECORD核验、合成字节一致，不改.venv。H6/H8联合模型不自行实现复杂SVD/小波/重叠纹理算法，复用实际SciPy LAPACK、PyWavelets、LERC、Zstd。H7实际SciPy kmeans2，不训练神经网络。源码与输入/字节冻结后才创建独立GPU/评判计划。

| 家族 | 实际base bpp e0 / e4 / e8（含全部索引） | 实际含完整付费物理矩Mip bpp e0 / e4 / e8 |
|---|---|---|
| direct | 35.36784 / 22.69106 / 18.05767 | 89.50444 / 62.68077 / 52.02510 |
| independent | 36.05084 / 23.15452 / 18.47997 | 90.18743 / 63.95020 / 53.63098 |
| pca2 | 35.94120 / 23.01083 / 18.32669 | 90.07779 / 63.72967 / 53.34057 |
| physical | 35.95403 / 23.01897 / 18.33890 | 90.09063 / 63.77422 / 53.42350 |
| prototype | 36.20626 / 22.99605 / 18.25994 | 90.34285 / 63.76231 / 53.28981 |
| independent16 | 36.93559 / 23.93378 / 19.18455 | 91.07218 / 66.00091 / 56.13755 |
| multiscale | 37.34057 / 24.21372 / 19.46218 | 91.47717 / 66.41737 / 56.56706 |

这些是整个12固定dev材质组合各独立真实包，均计入全局/局部共享、头、目录、引用与实际残差。e0同一个prepared重建精确相同，直接对照35,194,576B（base13,907,201B）低于所有其它完整包：PCA2 +225,454B、physical +230,500B、independent +268,565B、prototype +329,678B、independent16 +616,464B、multiscale +775,710B。e4/e8同误差上限各组合家族也均大于direct，**不能据此直接判同品质**；同品质判断使用独立完整Judge。作为强历史对照，阶段一实际LERC U8直接有e0 13,473,670B（12窗原诊断base34.26531bpp）且物理等价，当前同源direct使用零预测的signed int16残差与不同容器，e0 base 还比该历史控制多433,531B；不同容器及数据类型/重复边区分开，不把减少区帧误判为实际净收益。阶段一更多误差档仍保留，不在本轮因评价结果改档。

独立付费物理矩Mip：每材质实际512解码核心离线求线性色、坡度一阶/二阶等12矩9级，单独Zstd f32真实文件记录、逐层独立开包读并与基底确定性平均逐值比较。e0一整12窗21,287,375B physical moment sidecar在所有7族完全相同，非9通道原生作者Mip或产品ABI，仅保守实际付费随机寻址诊断，不能把它隐去或把其高开销当信息理论下界。后续应设计更高效物理Mip表示，不从全景预解压取运行时免费字段。

[H6/H8源码冻结与真实stage](../../artifacts/gate_reports/adaptive_phase2_20261225/h6_h8/source_frozen.json) SHA 769a8a92af67e1a2065386bfbb74c1323cfc2ceb10b79a67dfe623d5efe26ad1；[18完整实际组合包与审计](../../artifacts/gate_reports/adaptive_phase2_20261225/h6_h8/l0_scene_frozen.json) SHA 706cc317deec85f8c44bf8e938865265f862d4d4cce91d1f034bbcceaa22c096（总493,127,284B；base184,600,329B、实际Mip308,526,955B；216实体NPY 645,000,192B全部哈希相等）。[H7源码真实stage](../../artifacts/gate_reports/adaptive_phase2_20261225/h7/source_frozen.json) SHA ce6d771b62db974e76bc4ba76fb1be9f695a05d478a8b49864092f1002759aee；[3完整H7包与审计](../../artifacts/gate_reports/adaptive_phase2_20261225/h7/l0_scene_frozen.json) SHA 84f1e9a5e006622f53ae930e3b8ef15250b61de0aa869a180cd17f36438028c6。共同packet/Reader源码 f9abe60e5927124cf0767bb49be3bb3338a9bbe6c326d25267d920819a0c34cb，H7源码 2d0579336e95e77eb5d55563b3eda147a21b9dfb4714acb25a38e0aea67398c5，公共合成证据 0fc82600a8722dccd3cb29196916c849c12b47635a67df9ce53cc8317c309a14。实际包和独立解析的每窗/每请求SHA、字段误差及冷读成本全部保留。

- 实际H6/H8每独立宏块冷读验证864次，Mip独立读1944次；最重macro 525,223B、mip 2,317,097B、显式数组+blob缓存2,017,799B；H7额外36窗、144独立macro请求、324独立mip请求，最重macro 523,068B（实际需全bank，非免费缓存）。各请求≤9 cell+材质descriptor/共享bank，不递归、不依赖邻宏块已解码；每mip独立一记录，source全量仅离线encoder。不是生产GPU显存峰值或冷读ABI认证，解熵CPU C库和物理逆变换仍待C++/WGSL同构，GTX1650Ti、整链≤10ms和瞬态≤24MiB未测，不因实际读量或低运算格网宣称目标达标。

## 8. H6–H8 冻结表示的完整质量、同品质率失真和停止结论

对 7 个候选族 × 3 个固定误差档 × 12 个开发窗口（252 个逻辑候选）以及 24 个 raw/prepared 源对照进行冻结；逐 SHA 合并后的 183 张不同九通道物理场每张均完成现有适用的完整 Judge 的 Pre-BC、原封存 BC Post-BC、固定 H Post-BC。原封存 BC 实际 GPU 压缩并解码；H 使用阶段一固定 DXTex BC7 色彩/Aux + rgbcx HQ BC5 法线 + 保持同源封存 ORM 的策略，不按候选或窗口切换。H 的 297 份独立 CPU 编码任务（137 BC7、160 BC5）及 87,892,992 B 去重后的实际码流经独立审计验证，实际重新拼装成页、GPU 解码并与软件解码逐元素比对。两个 Post 路径覆盖 1,464 个实际 GPU 宏块，1,830/1,830 Halo 对照通过，硬/软解码差 0；Pre 与两个 Post 的 Judge 为 549 次真实评测。结合 H5：582 次完整适用 Judge、1,552 个真实 GPU 宏块、1,940/1,940 Halo。开发裁片未附真实三维几何，因此不冒称通过具有三维几何的 O(2)/G5 生产认证；不替换原 16 窗或原源参考。

原源 raw/prepared 的 Pre 通过分别 9/12、12/12；两个实际 Post 路径 raw 7/12、prepared 10/12，A-ready 同为 10/12。directional_0 和 metal_2 的源侧 Post-BC 已失门，不把这些尾段失败扣除后计作产品通过。252 逻辑候选总 Pre 161/252、原 Post 128/252、H Post 142/252、三路径同时通过 124/252。误差档 0 所有族均精确还原 prepared，12/10/10/10；误差档 4、8 的固定全窗结果如下（单元格为 Pre / 原 Post / H Post / 三路径联合，通过窗口数／12）：

| 固定族 | e=4 | e=8 |
|---|---:|---:|
| 独立直接编码 | 7/5/6/5 | 4/3/5/3 |
| 独立8 | 7/5/7/5 | 3/3/4/2 |
| 数学 PCA2 | 7/5/7/5 | 3/3/4/2 |
| 显式物理因子 | 8/5/6/5 | 3/3/3/2 |
| 跨材质原型 | 7/5/5/5 | 5/4/5/4 |
| 独立16 | 8/7/7/7 | 4/2/4/2 |
| Haar 多尺度 | 7/6/5/5 | 4/2/4/2 |

实际全开发场景包等面积基础 bpp / 含独立付费 Mip 诊断 bpp 的详细率失真数据、物理属性、BRDF、LEAN、频谱、Halo 和每窗失败位置均在 dev_quality/dev_final_decision.json 及两个完整 Judge JSON 中。所有 e0 族同真实输入、同物理场、同质量；对照直接编码基础 35.36784 bpp，带 Mip 89.50444 bpp，其他机制整体比直接编码更大。网格预报、两个物理因子、共享原型或 Haar 低频本身并未消除高频残差，不能证明整景同品质净收益。部分固定局部模式却存在真实的同门槛收益，以下仅比较已经固定评估、完整三路径均过门的实际分摊字节（不是合成的新场景包，也不意味着逐指标完全一样）：

| 开发窗口 | 同质量门下的候选与直接 e0 | 基础 bpp（候选 vs 对照） | 含付费 Mip bpp（候选 vs 对照） |
|---|---|---:|---:|
| smooth_0 | PCA2 e4 | 8.73044 vs 19.31604 | 34.17297 vs 76.36804 |
| complex_1 | 跨材质原型 e8 | 27.88375 vs 54.86710 | 101.97579 vs 149.43585 |
| smooth_2 | 跨材质原型 e8 | 5.38271 vs 5.86707 | 15.53313 vs 15.44986 |

smooth_0 的付费 Mip 总成本少约 55.25%；但独立8 e4 也有近似收益，PCA 相较该控制只少 2,021 B base，不把全部收益归因跨通道。complex_1 原型的基础成本少约 49.2%、含诊断 Mip 少约 31.76%，而独立16 e4 在该窗也有收益。smooth_2 的 base 优势在付费 Mip 后消失。显式物理因子及 Haar 多尺度在联合门槛下没有证明相对独立直接编码的局部或全组净节省；独立16 控制也有特定窗收益。真实收益支持 **选择性模式**，而非统一替换、按最终评判结果挑选参数或将选择所得组合冒充全场景通过。由于预注册的固定整体模式都未获得全窗同品质全成本改善，遵循停止规则，不继续机械扫描秩、字典数量、误差和小波层数。

三路径联合通过的最低实际单窗基础码率为 smooth_1 direct_e0 的 3.9920349 bpp（带诊断 Mip 11.4992676 bpp），约为阶段 0.25 bpp 的 15.97 倍、长期 0.05 bpp 的 79.84 倍。不是数学下界；阶段一 H2 的 2.766174 bpp 是不同封包口径下的过门窗/仅固定 Post，不能直接混作本次同三路径、付费 Mip 的结果；没有完整 Phase II 场景率失真达标证明。并且 H5 的原生源图分母与产品九通道逻辑像素分母必须区分，不能用源图码率宣布产品达标。

## 9. 阶段二证据支持程度与冻结结论

- **H5 正结果**：属性级常量/精确去重作为无损底层能力有真实六景净收益（全部基础 6.99%，含真实作者 Mip 5.60%）；无需权重或全场景解码。它是可纳入后续研究的基础能力，仍非生产 ABI。严格共享远未能独立达到 0.25 bpp。
- **H6 有限正/总体负**：普通 PCA2 在特定平滑材质同三路径门槛有节省，但显式金属/亮度物理因子加独立法线和残差没有证明净收益；不是所有物理因子分解都无效，而是本轮固定机制被证伪为通用 L0 压缩机制。
- **H7 有限正/总体负**：采用未评估的 68 个开发材质预构建的原型、带参数和付费残差在个别复杂或平滑材质有效；共享 bank 全部计费后固定整组不优，不能按评判窗口挑结果。
- **H8 负结果**：官方 Haar 多尺度分解/低频 PCA 并未胜过固定独立多尺度控制及直接 LERC。说明不能把普通图像低频平滑直接等价于材质物理信息分离；尤其法线坡度、粗糙度分布及其过滤必须保持。
- **对 L0–L3 的影响**：证明 L0 中严格共享值得保留，弱支持局部选择性原型及数学因子；L0 自身不足，未建立 L1 确定性结构、L2 条件微结构、L3 稀少例外的生产实现。下一项建议优先针对高熵法线/AO、不可替代硬边、材质混合区及微结构的实际信息，区分精确保留的中频几何与可严格控制统计的高频物理场；先预注册可证伪的小规模研究，成熟源码优先，不立即训练新通用神经网。L3 记录真实残差而非免费补洞。固定 BC 仍是独立产品瓶颈，后续需专门解决且实测 GTX 1650 Ti。不得根据本轮局部结果切换冻结 Judge 或打开产品 B。
- **工程状态**：阶段二授权范围全部完成；同机制停止。未开启阶段三/大规模训练、未改变生产 ABI、原 Judge、生产 BC、V4/V4.1 原源参考和门槛，原产品 A 补测仍为 12/16、产品 B 关闭。实验性封包有界独立访问已证明，最大局部读取量及保守 Mip 诊断目前过大，不是运行时实现；WGSL/目标卡完整 P50 与瞬态均未认证。下一阶段及对生产尾段的任何改动均须重新获批。

### 最终可复核交付

根目录 artifacts/gate_reports/adaptive_phase2_20261225/；最终复核 phase2_final_decision.json（SHA-256 7dbaa7c1c5f428ba9986fd2db5d2d0e9b04c13fcc3edb6825dd1e5a29bf4ea5a），含 28 份冻结/实际账本 SHA。真实 12 个 H5 原生源包、作者 Mip 附录及全部 21 个开发 L0 场景包均保留在账本中的原始相对路径；未将任一场景特定信息放进免费静态包。开发 BC 732 个证据文件实例合计 3,818,393,088 B 逐个独立复核，原封存/H 的 ORM 码流逐字节一致。研究源码归档 phase2_research_source.zip（30 个研究源文件及协议/清单，121,173 B，SHA-256 63e33968f414dca7a74bc78bcb7319644856a20ad333e503baf5179ad982b544），依赖版本/原始源码哈希及执行顺序见 reproducibility_manifest.json（a58b57493e1cf626809bfeb8d7a090a85a366299a677b160363e9848a166ba82）。仓库原算法审查仍有 11 个待审核项目，不伪造通过；保护核验 phase2_final_guardrails.json 确认 117 份既有受保护代码、59 份旧 ledger、15 份历史文档未改动；Judge/BC seal 及生产隔离检查通过。所有源、评判日志、码流和证据均在原工程研究隔离目录；源码归档需结合原仓库及已恢复数据/第三方缓存复现，不将其包装为无依赖生产发布件。

### 额外成熟方案筛选（非执行候选）

[NMF成熟实现](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html)适合非负源混合字段，不能直接对有符号法线坡度强制非负；需要先定义正确物理变量及混合语义，不能把数学非负因子当材质降维证明。[TensorLy Tucker/CP/TT文档](https://tensorly.org/stable/user_guide/tensor_decomposition.html)提供成熟张量分解；更高秩/张量因子需要真实系数、索引和有界解码，当前固定低秩实包负面结果不证明这些算法都失败，但不允许在本次结果后机械加rank。成熟[Patch Quilting](https://graphics.cs.cmu.edu/people/efros/research/quilting.html)擅长统计合成相似纹理，其接缝/顺序依赖与精确确定性细节需另行处理，不能把视觉相似合成当原材质重建；H7只验证低频可控原型，不伪称quilting实现。[Basis Universal](https://github.com/BinomialLLC/basis_universal)成熟共享端点/索引和标准GPU转码可作工程对照，但部分技术/码率、物理域与禁止项不符合本阶段极低率合同，未引入。上述方案未经本阶段实际率失真，不写成所有同族失败；先消除已证实的真实字节浪费、明确下一层确定性与统计信息分工再提出新假设。
