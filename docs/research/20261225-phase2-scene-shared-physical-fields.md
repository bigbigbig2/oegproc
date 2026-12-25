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
