# K2-A 原生材质高容量感知率失真：固定成熟强参考预注册

## 一、研究问题和边界

2026-12-25/26用户明确批准K2高容量感知率失真研究，并要求“肉眼近乎无损而非逐像素无损”、来源够用不反复商业治理、成熟开源优先。正式R/V/D/P研究纪律提交6f099782b7f08d64c1eeb450e94df34198c1667d。目标：在不预设生产架构的前提下，借强成熟通用图像与真正多纹理联合压缩实现，回答复杂PBR在不同**真实付费**信息量下可见损失如何、离0.25 bpp有多远、哪些结构和光照最难。此实验是强参考和有限机制的诊断，不是数学下界、合格场景 bpp 或最终产品。允许独立高容量参考包含真实收费的局部/逐材质优化权重、全材质编码和非目标GPU数据处理；这些是明确的K2科学诊断，不改现有生产逐材质权重禁止、静态包限制、随机访问、Halo、原生分辨率、ABI、BC、冻结Judge和产品A/B。无大规模预训练、不用考卷选参、不启动K3/K4/PH4。不得用多次参数变化掩盖既有证伪，限制资源和固定候选，保证实际完整实现。以前弱共享神经decoder和程序化低预算失败不是本次原作者成熟全纹理集NTC真实付费机制；本次与旧AMF/CharLS/LERC等的严格Gate语义不同，也不冒称新机制普遍有效。

## 二、真实样本、口径和计费

固定NREF-1官方8材质：Tiles089、MetalPlates011、Plastic015A、Fabrics0039；WoodFloor014、MetalWalkway004、Rooftop0001、GreyPlaster（按此固定顺序处理，实际源清单顺序可用于纯读取）。原生各1024²，源共8,388,608逻辑纹素。读取 `artifacts/gate_reports/native_reference_20261226/source/manifest.json` SHA256 2e5c3c6d69159c7106fc5dac9eb6cef4d4a69adeaea5bf0b4ed22a07000bce6f，独立P高精度参考与实际C HWC9 U8（sRGB RGB、GL XY UNORM、AO/R/M/Opacity）。全部已知dev/regression，非新blind，禁止读冻结生产或protected test用于优化；仅固定当前 C 图作 codec 输入。P仅供独立感知评价。完整 native1024²真实码流，0.25/1/4 bpp参考预算即32768/131072/524288 B（base logical texels分母）；高容量诊断不受这三档约束。所有码流实际字节含头、索引、常量字面值、尺寸、metadata、独占权重、潜码、需要的引用/配置；没有场景特定免费先验。不计通用解码器代码/软件安装包到每资产存储率，单独披露依赖/运行成本。不把编码源PNG、调参过程临时码流、日志、decoded npy研究输出计为最终可传输码流；将其实际实物记录与率分账。任何独立外部辅助码流若解码必须则计费。本轮只有base-level静态贴图，未验证全Mip/边带/运行时/全场景共享，严禁当产品或平均场景达标；分析未来局部读取和解码复杂度，不声称通过。

## 三、固定成熟实现与公平基准

### A：传统高容量实际码流对照（开放、可调用）
1. 官方libjxl v0.13.0固定5a7da83、Windows release压缩包SHA e394519c05ea9e5b83947f89b40afbf1ea7c631a608406c5de945a4c5bdcdcb7；实测cjxl/djxl、RGB PPM sRGB和Linear PGM、synthetic full9无损对照；固定effort5、2threads、distance 0/1/2/4/8/16/25。原版JXL实际编码/解码、BSD3，记录实际运行分支/工具哈希。
2. 已安装并实测OpenJPEG 2.5.4 via Pillow13.0.0，固定raw J2K、RGB+六scalar与JXL同口径、mct=0、6 resolutions、LRCP、lossless及ratios 4/8/16/32/64/128/256/512。保留实际码流，不手写复杂小波/熵编码。
3. 两种皆分RGB加Normal X/Y、AO、R、M、Opacity六独立标量组；严格常量组可用付费inline literal。使用已经构造/对拍实际独立parser的self-contained pack（长度/offset/CRC/metadata/所有组实际码流/值全费），固定组共享基础不提供逐纹素辅助信息。每个实际固定档位编码/解码，源侧普通U8 MSE（不使用P/Judge/视觉裁判）在总真实bytes<=目标预算中选最高源保真；若均超限，最小包并明确miss，不补假／不伪造目标。保留全部实际档位编码尺寸/源误差、选中 standalone 实包及独立解码；高参考固定lossless仅阳性，不宣称需要无损。全8资产固定配置和顺序，最长约10min墙钟，超时保存完成固定前缀（不按得分筛）。此为真实成熟分组编码、有限统一档位分配，不代表最优跨通道码率分配或所有传统算法的极限。

### B：真正全纹理集高容量联合编码参考（独立、非公开生产采用）
NVIDIA RTXNTC 官方v0.9.2-beta Windows SDK（Tools commit 871e741、LibNTC 7ab602c，实际原版186,319,381 B发布ZIP SHA f73f87850fa2dc05b26556686bf672cb9e043967124cd0e8e86a803e134466f4）。使用官方CLI，不自己造简化MLP/latent；SDK专有许可，仅本地诊断，不冒称可开源生产移植。RTX5060 8GB实测CUDA compute12.0，用已有GPU锁，不动系统驱动、不干预用户GPU进程。三个固定纹理：Color RGB sRGB first0，NormalXY RG linear first3 输入PNG B固定0且官方swizzle RG，Scalar4 RGBA linear first5(AO/R/M/Aux)；禁止mask丢弃、AlphaMask语义自动忽略或其他真值侧信息，单mip，无BC。固定官方原版 `--trainingSteps=10000 --stepsPerIteration=1000 --randomSeed=1234`（作者测试设置）及无修改默认余项，依次每资产requested 4、1、8 bpp，独立加载真实文件CUDA decompress/save PNG，核对描述的9ch/1024²/1mip，真实解码C只来自码流，付所有weights、latent、format header；若需要额外语义文件则计入。官方CLI文档支持1–20 bpp，0.25未支持不伪造（只有确切原版可实际编码可说明；本协议固定1/4/8，不手改shape或降低算力demo）。请求名义bpp与实际文件bpp并列，注明成熟算法学习是每资产有限优化、不是对整库训练。固定资产顺序上文，先每资产4再1再8，限制NTC墙钟约12min、仅依时间资源固定顺序停止，保存已完成完整行、实际拟合日志趋势与未完成范围，不以有限求解否决全家族。严禁依据FLIP/Judge分数调fit参数或分配。

### C：成熟标准BC工业视觉锚点（不是生产尾段）
复用固定H1原版 `phase1_reference.exe` SHA ff857c7671420c31ebb6ae0f8442413f161325184e10af91efc7673f461d4088（bc7enc uber4/max partitions/linear weights，rgbcx BC5 HQ radius16/all modes），CPU三个真实BC平面：BC7 sRGB RGB+Aux原编码值、BC5 GL XY、BC7 AO/R/M+常数255；三平面全同preset，不按结果混合。标准 DDS DX10实际header真实计费、独立成熟DirectXTex texconv SHA a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad `-f R8G8B8A8_UNORM -nogpu -m 1 -dx10`读回，另Pillow对拍；输出C完整9通道。全8 native1024²固定；若资源不足明示覆盖停机，不冒称RTX/GTX实时或当前生产封存BC。预计24 bpp+header，作为熟悉的标准工业有损视觉锚，不是0.25目标、不是K3 Tail研究。

## 四、独立感知评价、对照与研究决策

精确复用NREF的真实冻结GGX十探针、实际P校准和官方FLIP1.7 LDR67ppd（NREF runner SHA e92aa2364960e7b80a5a380ab04899ba53b2a38b82c3295ee779a42facbec3a6；NREF视觉证据SHA 2014d4a094f4d9e2da8f0e8852fe126f38046af452feb5314cd2a47404007ea2；FLIP binary c08024cea439ebf92a62221d2c97de5321c83e2cf70e0fb791d2cd0bec6700cb）；相同display映射和固定neutral背景alpha-over。候选由独立真实L0 decoded C，P渲染reference。普通probe6/7/8主连续FLIP，0–5镜面、9掠射独立报告，误差/极端与重要结构分材质。实际透明来源保持真实alpha，非真实几何透射；当前平面core9/XYZ→XY及clamp限制同NREF。对照使用完全同source/metric哈希的NREF identity、实际C_U8投影、半尺寸降采样和方向负控，新增C实际BC锚。旧Judge的物理风险/绝对金属属性限制作为历史诊断并列（本轮不重复大规模旧hard-Gate验收；可报告未测，并不作为研究veto），不加新通用FLIP阈值、不凭某个低平均数声称肉眼全部不可见。实际率失真连续曲线尤其对比U8和BC工业锚及明显半尺度损失，提供真实对照图，区分可见风险、难材质、普通和挑战条件。局部/全景不同。

 broad固定8资产所有实际候选 top-left512×10 probes（若固定资源耗尽明示覆盖，非看评分选择）；联系方式无任何输出回流编码器。视觉图按实际率最近1bpp每方法×资产（重复去重、相同差距按candidate_id，不看评分），额外在四固定代表 Tiles089、MetalPlates011、Plastic015A、Fabrics0039 对比.25/4最近点。BC单工业锚。追加完整四窗验证：每方法×资产最接近实际1bpp候选（按实际bytes，不看评分），固定资产/方法顺序，额外最多180s，已完成相同覆盖cohort独立报告，不混淆 top-left vs4-window或未测。源/包/decoded哈希、实际分组计费和视觉汇总独立核对；光照等原NREF标明未覆盖的几何、完整Mip、运行时、O2/Halo、PostBC不作宣称。

## 五、验收、停止与报告

完成真实当前机制的固定实包与解码、固定真实输入及跨方法实际率—感知连续对照即可结案；不要求低率通过。以目标缩距与对照的实际接近程度而非“每项物理或像素必须完全相同”决定下一候选；若某技术只在高率上接近锚点，估算还需多少倍率，保留结果不继续盲扫；若某受限实现/实测时间/官方最低bpp不能覆盖目标，明确限定原因、不普遍否决神经/传统/新范式。仅当足够证据显示新的数量级感知收益才研究未来生产有界访问与完整物理验收，不自动推K3、K4或生产架构修改。运行脚本和输出在 `artifacts/tmp_probes/k2_perceptual_20261226` / `artifacts/gate_reports/k2_perceptual_20261226`，明确实际各方法时间、重现入口、工具来源/版本/源码、实包/独立解码与总体清单、失败尝试和不覆盖的目标。成果只更新现有主线文档和研究历史/master，无新分支、旧证据原样。
