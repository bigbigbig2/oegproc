# K2-SC 工程纪律独立复审：实际码流、源依赖、物理语义和研究有效性

2026-12-30；被审计版本 fa866f72d5f05bbcf19658f53338382590827061。本轮用户授权先审计原源码、真实付费物和原始收据，修明确缺陷，再开放挑战核心压缩机制。旧历史证据不删除、不重签；唯一目标仍为真实全场景九通道 0.025–0.050 bpp（优先0.025），原生、真实渲染肉眼近乎无损、有界随机访问及全部生产红线。DISTS只作为同尺度、同视况辅助，不恢复逐像素否决，不新增数值门。

## 一、核心结论与真实场景差距

实际752跟踪文件、103历史artifact；90研究ZIP、5,704文本成员逐项清点。对现役147闭合组实际场景包、源绑定/原DDS、独立真实光学、接收器、关键历史程序/训练/扩散/变换路径追到实际源码和付费物。目录清点不等于对每个历史文件每一行完成形式验证；以下明确已核验与未验收范围。

实际修复场景包9,074,724 B（SHA256 2473862b3a1625edc7db308a69e3c2ed1f671de940c5dbcc289910af5c3dd86e），147闭合、254材质、329输入槽、1,050,988,544逻辑texel、.0690757215 bpp。目标.05为6,568,678 B，尚缺2,506,046 B；.025为3,284,339 B，尚缺5,790,385 B，且真实普通/近景仍可辨差异。它是M0研究包，不含合格产品Mip/BC/Halo、GTX1650Ti冷时延/瞬态认证。现有168候选保守排除21个明确SHA视觉负证后有8个闭合组无候选（旧真实6,531,471 B），非所有算法不可能性证明。

瓶颈不是封装、选路数学或提高平均Loss，而是给真实复杂高费源的作者可见结构、局部物理变化和动态反射寻找低真实字节表达。场景工作流可组合不同机制；现有A只是固定候选接收器，不能宣称AI已自主发明/优化品质。局部成功或规范治理都不产生产品节省信用。

## 二、实际码流和隐式依赖整改

原包实际头30B、322条目录16,744B、metadata131,524B、唯一blob8,926,426B；逐blob真CRC/SHA、闭合真实通过。25个参考源码blob合计433,932B，绑定15,241B，A共享F16549,720B。未发现免费九场源fallback；旧导出205直接/分块、28A、21先前真实原生缓存，部分原路径依赖本地catalog/外部转换脚本，不能冒称当时整个新环境自包含冷回放。RGB修复只实重解6，248 route保持一致。

新增稳定研究入口 scripts/research/k2_scene_bundle_replay、k2_scene_a_replay、k2_scene_legacy_replay。明确实际原码/role pin、容器长度/目录闭合、CRC/SHA，拒绝未知codec或坏包；复用原函数而非重写算法，拒绝原图/历史缓存输入。Python读取审查不是OS沙箱，不证明原生不可信输入安全；必须由调用方提供独立信任的精确包SHA。

|实际路径|完整原生材料|真实结果及范围|
|---|---:|---|
|直接/分块源槽|205|迁移实际包流式4,966,797,312B原生九通道，205/205与历史hash完全同；Python -O 14/14结构回归；代表288页重复0、实际读取62,035B|
|共同A|28|4352原生宏页、私包699,196B+共享549,720B，CPU合计67.2267s，重复/周期0；旧GPU全图hash 0/28相同；mat196实际最大1量化码，余27仅hash，不声称全小于1码|
|adaptive/chart/crack/ironwork|19|12 adaptive+5 chart/crack U8整体hash精确；2 ironwork全部7原数组（九字段）f32 hash精确；真CRC负控；历史chart整atlas取最高117,385,254B scratch，不是产品局部|
|共享法线5/87|2|真实A+原C34 OpenJPEG，512页全部独立字段SHA精确，repeat/wrap/local 0；共享法线一次付费，私447,913B另全景共享549,720B；base页最大4772B，样本法线4tile 21,260B另目录|
|合计|254|226/254与旧真实结果hash精确（各自U8或f32字段口径）；28A真实CPU冷运行但非跨硬件位精确|

四实际材料集合无重叠覆盖0–253。通用研究依赖真实固定：LERC4.1.1三文件573,478B；历史chart原djxl executable4,199,936B；Pillow13.0.0 / OpenJPEG2.5.4、NumPy2.5.5、OpenCV5.1.0、Zstandard0.26.0、SciPy1.18.1，A Torch2.14.1+cu130及固定PULSE源码。不是场景私有数据因而不重复加到blob，但不能当产品免费≤4MiB先验或已移植GPU；冷全组件SHA读取单列。LERC Apache-2.0、OpenJPEG BSD-2、Pillow MIT-CMU、Zstandard BSD/GPL、SciPy BSD，按本机真实版本和原库许可审阅。OpenJPEG原生安全还需审查，[上游 issue 1652](https://github.com/uclouvain/openjpeg/issues/1652)；不允许未经信任的随意码流。冻结原包、ABI、Judge、BC原件未改。

## 三、真实物理来源及独立视觉范围

真Bistro glTF/bin/anim重新核SHA；551原mesh、2909实例、4,209,006三角、97灯、6006节点全部可达；静态场景，非8个animation（12 mesh-target通道）动态产品验收。254原绑定/槽/factor/workflow/alpha真实比对一致；234 SpecGloss（199 DDNA为normal alpha gloss）与20 MR、9 mixed resolution材质。329原DDS头都自带6–13级Mip：210 BC7_UNORM_SRGB、119 BC7_UNORM。冻结canonical SG2MR有metal低值/F0抑制、normal XY±.98、rough下限及U8 resize，不是作者原SpecGloss BRDF严格真值；两臂均从DDS M0重生成OIIO box Mips，非原DDS自带Mip与产品Mip。

旧整图真实同源/几何/灯光/视况，对真实可见差及RGB因果修复有价值；Principled IOR1.5、AO乘baseColor、mean normal归一、rough box、alpha独立滤波、96点光有限range未执行、TBN退化均为实际近似。源实际2421退化tangent顶点，实例加权4795退化三角/4526 mixed sign。共同10原DDS emission 24,206,376B（9份九场清单外22,808,100B，1份重复原槽1,398,276B）及18材质transmission常量两臂一致，并非免费给实际九场解码，只说明整个光学场景不是脱离原几何与共同光照资产的全自包含游戏包。

实际bug：旧MASK严格>而非glTF cutoff≥，旧Mip级数检查没有严格逐级双轴。新canonical v2真实修正 1-LESS_THAN(alpha,cutoff)，逐级实际subimage到1×1；三臂238/239/239唯一TX真实检查通过、真实non-square仅M0错误缓存拒绝；20 MASK材质每臂6,088,992 texel中，源8672、旧/修11550个临界.5值受旧错误影响。原版Blender真实节点构建及端点验证，无重渲整场/不重签旧图。新源码 scripts/research/k2_scene_optics_audit；需原作者绝对效果时独立校准成熟SpecGloss/DDNA/原DDS mips，不擅改冻结reference。

RGB修复依据已发现颜色问题，复用原普通视图，因此是开发反馈/因果修复、不称新盲泛化；未直接把独立采样坐标/分数送到编码器。原真实DISTS .024533→.021790仅辅助，藤叶色恢复而摩托铺石仍可见差。真实原/旧/新图在 artifacts/tmp_probes/k2_scene_full_independent_optics_20261230/actual_full_scene_render_incremental_2473862b3a16/ordinary_original_vs_old_vs_rgb_repaired_ABC.png。原作者DISTS实现/权重/明确实际原生观测接口核实，不恢复逐像素硬门或引入新阈值。

## 四、关键历史机制与科研有效性整改

- A：原Microsoft GenCodec/PULSE MIT cdb5a735（decoder/blocks/activation真SHA）、VectorQuantize MIT 6684c222；九场96/32、2DCB、固定粗细残差及top64，是场景适配的固定接收器，不是作者完整图像codec。45材质6400源宏页、8遍51200访问、12800步；原1,208,497B私包→真实4×4重启1,015,199B，另共享549,720B、2218/21183B头绑定合计1,588,320B。source loss平面GGX/L1/local stats及实际分母改变，非独立真mesh；6/7真实可见失败；原Mip raw预估356,285B非实包。原授权guard错误绑定现行可追加文档；新guard从原历史提交4dbf7246实际Git blob 10,170B取SHA，正/篡改负控通过。
- 程序：真实Qwen 52 train根/12独立新作者DAG12合法运行却12/12空间常量，0/12视觉接受，matched/mismatch source弱信号。已知族Bark反演强正，与未知拓扑C/E失败区分；945B真作者图存在不等于盲反演。DiffMat原作者40node固定 technical_fabric_scales，14暴露参数8 Adam、真实loss .005691→.0001863（约96.73%），非拓扑发现、非完整4K9场实包。官方88 demo仅1无需SAT可运行。Material Maker C42人为先指定#2087真实图17,505B，原生2×2K独立重放、细表面仍负。ShaderAgent ee84ce7b 原版两真实2K材质105/189首版+结构改写四实包（1192/1517B、871/1080B），铜掠射DISTS .4434→.1987仍失裂网，树皮变差。Material Apprentice原RAG/Generator真实T01 758B，盲方向/涂层失，重写非法socket/全黑ramp，无付费有效候选。已经运行过的公开DSL和RAG不是新机会。
- DAG实际可重复写同参数的解析缺陷。新增 safe_dag_native_decode_hardened_v2 拒绝重复write、保持合法多次集合insert。实际蓝砖/薄荷/常量原包解析、有效CRC冲突/相同重复写负控，5/5通过。固定源安全archive SHA及成员SHA，取消隐藏escrow/环境override；CLI明确原native worker和author adapter SHA参数，未实跑新bpy整图，不冒称全部原运行时自带。常量视觉负证不改判。
- MatFusion/DDCM/ILVR：真实V1 corrected+diffusers fork+原DDCM/ILVR步适配，非作者完整Euler。原293B轨迹与167B条件/392B组合实际码流；低频和付费rough/spec同时改变，不能单归因ILVR。原权重1,024,440,341B且真原mesh近景错误。新增历史回放锁283个依赖源码/配置/权重及历史实包，旧encoded cache比较改为可选后处理；未重跑GPU。Cherel原MIT、改[-1,1]归一化、batch4非原z-score/batch16，真实历史15k训练和推断；新增实际基础图+两臂12场输入严格SHA，完整诊断费用1,077,380B，不授权逐材质权重部署。WaveAtom原C99+FFTW原变换实际normal-only59,997/25,000B两个历史实包独立原作者逆变换复现原NPZ SHA；Q/索引是本地适配而非作者完整codec，真失败域normal-only。SWD原VGG代码及权重SHA核实、物理triplet改动非完整原optimizer，未发现明确源码许可，不重新分发。均保持历史记录和原失败边界。
- 实际162候选的 source_score 全空。旧HiGHS即使给定预算缺真实source score也退到费用最小，不是视觉质量或AI优化。实际新 select_catalog.py 强制显式 cost-diagnostic，实核347不同付费blob SHA，重算6,838,562B（含已知失败）；source-quality明确拒绝。保持原SciPy MILP/HiGHS，绝不消费独立真值。

## 五、工作树、源登记与真实证据纪律

原Git297未跟踪条：295实际文本、2嵌套参考repo；文本5,806,512B，原跟踪/ZIP归一hash相同145，不同150。已本地原字节备份295文本1,624,976B SHA572f9719fb08518164c9c7432e0d047c6711967ae081a0dd53e51a455e0e479e，逐原文件hash/CRC；原路径全保留，私有文件和两个repo不删不移不推。备份 artifacts/tmp_probes/k2_integrity_audit_20261230/local_untracked_text_source_snapshot.zip。实际调整.gitignore默认忽略临时/报告，已有103跟踪历史不变；AGENTS、执行手册明确正式源和安全收据择实进入scripts/research，禁止批量加原数据或独立参考。生产guard只静态42生产路径、冻结边界与源登记；pending不是算法审核批准，不能把形式检查当视觉/物理认证。

## 六、下一实际科学挑战，而非治理或重复实验

NHT ECCV2026真2D自适应三角+Clough–Tocher+harmonic/MLP，原作者RGB实码率.2539 bpp是完整9场.05的5.08倍；官方2ae7ab0a72ae1fb8afc295e113c7bb8895c62b28发布只含3D/AOV（无AO/Aux），fork image_fitting.py为普通Gaussian/2DGS，不含论文2D实现；逐图MLP也冲突，不自行重写简化。参考[论文](https://arxiv.org/html/2604.01204v1)和[官方源码](https://github.com/nv-tlabs/neural-harmonic-textures/tree/2ae7ab0a72ae1fb8afc295e113c7bb8895c62b28)。MultiMat ICLR2026真实逐节点执行反馈/树搜索/DiffMat但无公开可运行完整源码/权重/Adobe数据，7B/8×A100原任务，5图场，不冒称可用或近无损。[原论文](https://arxiv.org/html/2509.22151v2)。ShaderAgent与Material Apprentice已有真实历史负证，不重新换模板。

新可证伪研究为**已付费物理条件下的有界非局部残差变换**，区别随机高频交换、粗条件生成：真实支付编码原残差，不免费提供源、高频donor或图索引。256宏页内32²块、最多8块同组路径；仅已付A解码多物理字段决定整数近邻和确定性排序，原SciPy正交2D DCT+路径Laplacian 1D DCT，三臂同锚、量化和真实Zstd索引/页偏移：(1)identity单块 (2)固定空间路径 (3)物理条件近邻路径。以容量实费和条件图比同轴空间路径的净收益为科学必要条件（不是像素视觉门）。真实石材202/203双4096²，A私包44,568/44,527B，组.05目标209,715B、余120,620B；街灯215原4096×2048，A私21,115B、组目标52,428B、余31,313B；全场一次共享549,720B实际计，不能把私有cohort冒充全场通过。完整真实九场、独立解码；如条件图无法显著增加真实容量，不反复参数、不靠渲染耗时制造成果；出现可信强正才用实际原mesh近景/变光并扩大。以[原RTBWT](https://webee.technion.ac.il/Sites/People/IsraelCohen/Publications/SPL_Oct2014.pdf)近邻层级变换为启发，[SciPy原DCT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)实际复用，并非冒称原RTBWT完整codec。此科学预注册后的实际结果见下。其它全新可执行物理表达也可独立竞争。

各真实收据在具体本地路径；跟踪脚本 scripts/research/k2_scene_bundle_replay/actual_integrity_audit_summary.json仅保留真实聚合、hash、相对路径（无原像素、权重、实包或独立相机数据）。原场景见[证据记录](20261229-k2-scene-specialized-compiler.md)。本复审不是新的施工路线图或产品验收门。

## 七、实际新机制结果（审计之后继续，不是治理成果）

**非局部条件图。** 真实石202/203、金属215全原生共640宏页/每臂，原A锚三材质冷解且历史native SHA一致。实际三臂共1,920独立宏页，源读取负控拒绝、重复0、九场SSE与编码端实测逐值一致。私费identity259,496 B/.04949493、spatial path259,624 B/.04951935、condition path258,854 B/.04937248；全场共同549,720 B另计，条件cohort若承担完整模型为808,574 B/.15422325。实际条件比同轴空间路径仅省770 B、九场SSE多2.07%、法线SSE多3.14%；实际原生梯度相对A的误差，202/203/215空间.91102/.91169/.93730，条件.92071/.92087/.95298。相较已有A三材质真实多付148,644 B，不能称场景净省；闭合原费用1,830,145 B仅参照。此为实际同费表达容量因果负证，非DISTS/像素视觉门，未验证真实3D、Mip、Halo、BC、目标GPU；不认可任何候选视觉或产品。停止该固定条件图，不重复压残差；不声称所有非局部图理论无效。实际真收据SHA 90c137f2d4bddb561fdebca92fada8c5b089d93a31f83bed77c26abcfa53be84，源码 scripts/research/k2_scene_graph_conditioned_residual。

**MatLoom。** [原作者MIT](https://github.com/yflam1/matloom/tree/00d80e204497770dfbf545c5217c6971aa8db215)真原版两层golden slate 2,531 B，CPU原13地图512²完整生成3.483s（含首JIT），独立288窗0.330s，对实际中心256²全部13图（含float EXR）逐值0差。原环境OpenCV5.1无EXR writer，独立官方4.14.0.94成功。真实公共作者fixture仅证明DSL和窗口，不是Bistro扫描压缩或生产10ms。代码脚本 scripts/research/k2_matloom_qualification/actual_author_fixture_view.py；原始实际收据 e14304d6c1162da0f1a3c4ef9ae72a99fa5af031ef22afa477eaa46d8ad44b9e。原实现normal/AO从单max-height及固定滤波派生，不支持原作者非可积法线/AO独立控制。高费mat8真实原生Quéau最优可积投影仅71.85%坡度能量（非视觉门）；15/40真实中轴截面已强正仍缺焊接/微花纹，51真实chart分区已表达简易结构仍缺刷纹/磨损，既有真实物理反证使MatLoom单height+noise无新增合理高覆盖假设。不硬造图、不重复旧模板，保留成熟局部程序后端资格。

**跨作者真实程序库。** [Stitch作者MIT](https://github.com/mlb2251/stitch)350804b7b35807c78bd21c313785ae5152ae2985，官方0.1.29 Linux wheel；公开26真实作者根8 creators，固定20训练/6跨creator留出，原始封存盲评不参与。第一轮实际有12宏，官方默认rewrite cost panic，官方utility-by-rewrite修正cost后独立原typed图检查仍拒绝蓝砖两个共享TexCoord作用域偏移；train20/20、其余留出5/6原图精确。完整420B宏库计费训练11365→11142+420=11562B，留出混合3098+420 vs3036B，既有OEGIR6675/1700B；不能称语法正确/搜索成功。一次明确bug纠正：显式SSA端口引用而非lambda capture，同官方算法同20/6，真实26/26完整逐节点/边/参数精确，无panic，53份真包。实际全26原14496→14407+401B库=14808B（+312B），既有OEGIR8375B；真正TexCoord→空间节点宏在训练15次、独立留出0次，其余仅单Bump/AST样板，不减少留出空间组合搜索。此为库容量/跨作者结构共享负证、不是盲反演成功或真实扫描不可行定理；不因bug误判，也不扩训CrossBeam。官方CrossBeam Apache c43cb523仅文字/逻辑权重，[官方源码](https://github.com/google-research/crossbeam)，原ProgramSearch无明确许可/权重，均不可直接作为PBR反演现成模型。实际两轮安全源码/原panic/拒绝与SSA收据包 scripts/research/k2_program_questions/replay/q2_multifield/actual_stitch_two_rounds_source_safe.zip，22,173B SHA bc635c34608503cfc64906a559838793eac058573df755ea51b447f8b733ff62；无完整作者图、私有源、真实图像、权重或独立真值。停止此小语料语法归纳机制，不以token压缩冒充研究进展。

## 八、下一独立表示资格（预注册）

真实既往12/25仅有TensorLy TT候选文档链接，普通矩阵低秩负证不证明坐标二进制交错层级量化张量链（QTT）的表示能力。QTT采用4^d×C坐标高位/低位层级、物理字段数值因子有界收缩，显式核/量化/头部真实计费（非逐材质神经解码权重）。4K秩16–32二进制交错核有目标级字节数量级潜力，未证明实际品质。优先真实mat8原4K雕花旧1,007,389 B、真实独立闭合mat197原2K石旧587,281 B；九字段定物理域，严格常量与非恒定标量区分。原版[TensorLy tensor_train](https://tensorly.org/stable/modules/generated/tensorly.decomposition.tensor_train.html)真实递归SVD、与原作者[PuTT ICML2024](https://github.com/sebulo/PuTT)渐进MPO不同；先基于目标字节固定两预算、实际独立全原生及页读取验证，.025和.05不另设产品阶段。原PuTT仅在具有明确实费和空间容量正信号时考虑，不把TT-SVD单点负证冒成所有层级方法失败。真工业扫描原mesh视况和独立视觉控制必须真实执行再讨论品质；以上为实际预注册，已得到下述独立光学实际结果。持续开放其它机制，保持工程红线。


**实际最后整合检查。** 本轮新作者源码LF规范化18项，原执行前字节安全本地快照 SHA3953262814eeb1228b451f6d860664732be170d84db42617b4316c1632f11250；逐项AST/JSON等同，最终读取器SHA cd237cc4a50011b2f22ab6745e8b1c0aeb0c5df57292243c4713fc5473a0e412、八项A实际pin核验和原14/14 -O容器回归重新通过。原paid共享receiver精确字节以原文ZIP归档（原始源SHA3af864a0...不变），保留本地原文件；只机械读取ZIP中固定源并抽取同一原类函数，避免文本行尾规范破坏历史码身份。在实际真实费用验证后原生产verify_guardrails检查通过，source errors0、pending113（尚未认证）、42生产路径0违规/Python隔离通过；冻结Judge SHA2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3、BC尾SHA557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae不变。原实际收据SHA33f94e26af3b15ec28f15296261d646a74a064fa0304a5ca95b76bc4e83a97db。这些是治理与可重放硬事实，不是视觉或生产验收。

原共享参考ZIP最终入口真实两材质512页再冷放，全部原独立物理字段SHA一致、重复/周期/局部0（只因真实入口包装改变进行这一次针对性回归），实际收据SHA3d20afdff5642ded63ed9ec3aa19083a9c906417a6f800b956048cd2214a0e85。

## 九、QTT真实原生容量及独立光学结果（停止此具体机制）

原版TensorLy0.10.0递归TT-SVD（原_tt.py SHA c0c6e1ee7a785d199cbb8f435feca38ab7342cb6a2b05e68ae19fc959a380794），按实际预算定秩；SciPy1.18.1 gesdd、scikit-learn1.8.0 Halko randomized_svd（固定2次迭代、5过采样、seed42）。真实原生交错4维坐标层级+7动态字段（AO、Aux严格1仍计头），完整F16核、9源mean/domain scale、核形状和CRC真实付费；无神经网络、不训练逐材质NN。无额外M0共享模型。真实四档全部独立完整九场原生及3个288页含周期边界、重复与同全图自差0；冷读完整有限实包，最大9个256块，CPU参考单页37–83ms而非GPU认证。

|真实材质|目标档|实包|实际bpp|秩|真实独立DISTS仅辅助（ordinary / detail或focus / challenge）|
|---|---:|---:|---:|---:|---|
|197 石2048²|.025|12,258 B|.0233803|13|.130988/.349462/.389374|
|197|.050|24,522 B|.0467720|19|.125202/.328006/.365375|
|8雕花4096²|.025|48,864 B|.0233002|26|.137349/.205397/.126132|
|8|.050|101,288 B|.0482979|39|.136956/.188765/.125671|

四实际完整码流与原生由独立审查者进行真实原mesh454/20三视况，12实际新Cycles渲染（CPU2/24spp/768²）+12 DISTS，四档均可见明显作者结构失败：197自然石缝、细矿粒和真实高光变成矩形棋盘、白亮带；8细刻槽、花蕊、真实金属微结构缺损，显著大块色带。高档稍好不能充当肉眼近乎无损；不以DISTS/对齐误差数值判定。真实 source float→历史16-bit原source PNG（RGB/normal/ARM三图）两源全部20,971,520纹素×9编码成分逐码最大差0，Aux严格1且真源OPAQUE。确认不是原源、通道转换或原生维度错配，实际收据 SHA0ddd2ce94e3ed32ad5fa3e8aae6d46996ac209b7485c896e5958d33aa5c02f0e。真实图路径 artifacts/tmp_probes/k2_scene_qtt_independent_optics_20261230/mat197_focus_source_low_high.png、mat8_detail_source_low_high.png（左原、中.025、右.05，同原native源与实际768²三维视况）。全四档真实源诊断SHA bf4fc46b496fb9ab6a716e029f0e8c8502068dd9f02c9ed3609255e81f0c06a0，高档197法线相邻x能量仅原0.2334%/0.2256%、8为7.1585%/4.1744%，固定TT-SVD的高频容量不足（不是视觉门或所有QTT理论下界）。原PuTT作者确用真实渐进MPO，不是当前SVD；论文未证明本场该预算量级细结构恢复、原HWC7浮点CLI不能直接使用、部分TTNF CC-BY-NC，无充分正证启动渐进训练；不否定全部QTT格式但停止当前机制。安全原源码/4档真实收据/独立光学/真值核验源包 scripts/research/k2_scene_qtt_capacity/actual_qtt_capacity_and_visual_SOURCE_SAFE.zip 34,741B SHA0733c0fd2544ba9cd34d374b9e0e32d27333f165d4ebc8cbf4fa15845928cffb；不含实际码流、图、原像素、权重或私有相机。无全场费用认证收益，不改生产。研究继续从真正不同的有证据机会出发，例如使用成熟原版Cartesian Genetic Programming开放空间DAG拓扑搜索，而不是旧标量PySR/固定模板；必须先核真实空间算子与合法有界语义，不能自制简化空间图元、不能把旧高费chart包小修当最终突破。现无该新机制实际结果。

## 十、开放空间 DAG 真实付费微结构的局部正因果（非完整视觉通过）

不同于历史 PySR 标量表达式、固定作者程序模板和合法但常量的 Qwen 图，本次在真实 4K 非平铺门 mat51（旧闭合槽 356,512 B）实际复用 [HAL-CGP 原版](https://github.com/Happy-Algorithms-League/hal-cgp/tree/9c3db009a0dbb0ceae44f3eb1b4e8b254c1d9462) 原基因组、活跃图、多输出和 MuPlusLambda 变异/进化，原 [DiffMat](https://github.com/mit-gfx/diffmat/tree/22f7976ce698cb3db2337f84fad7a37bdb9f1ef3) NCHW 真实空间算子与 [MatLoom](https://github.com/yflam1/matloom/tree/00d80e204497770dfbf545c5217c6971aa8db215) 绝对坐标 fBm；不重写遗传算法或噪声。固定原图表编码一次实际 37,771 B，202 charts/1,951 contour/903 refs；真实九场 AO/Rough 语义校正，源码/收据均保留。实际独立原生参考与历史16-bit color/normal/ARM 全部逐码 max0、Aux=1。固定最多46次、6真源窗口训练/2源侧留出与原 PhysicalTraining/方向能量软损失；不访问独立 DISTS 和评价参数。首次 numpy.int64 JSON 序列化实际失败，保留第一版/trace，仅将地址机械转换 Python int，原设定重启一次。原HAL实际41次、7代、CPU2搜索31.97s，源训练 .03969286→.02777207、源留出 .04825010→.03964753（−30.0%/−17.8%）。实际冠军仅2活跃节点（原 sharpen 常数与原 masked blend）和3个源独立绝对坐标生成场，5独立RGB/NxNy增益，不能冒称复杂拓扑反演。

真实私包 37,771 B + 286 B 完整图/增益/头CRC = **38,057 B / 0.01814699 bpp（M0 私包）**，SHA `96ae5cade0dc5a8bd721f5efbc151732a4119650054597ee2292e9e06293e0f0`。另源自由进程 816 实活跃128 core、CPU2约36.79s实际完整4096²九场；native SHA `304e4176e6e2e979c844d6cfad390b2e51e18f9c8cda1543e6315d4716858a32`，3个实际128中心重算0差；AO/Rough/Metal/Aux全逐码0差。当前原chart参考全图一次解码后分块，不声称独立规范288请求。研究Python运行时 DiffMat、MatLoom、Torch等依赖未完成生产编译/计费（HAL是纯离线encoder），额外产品共享代码、目录、Mip、Halo、BC、目标GPU未认证；实际私包率绝不是完整场景率。

独立真mesh157（实际原6,534顶点/5,772三角、原TBN）固定768²/24spp原Cycles4.5.3同源真实3视况，参考源同历史精确一致，两臂共6新增渲染与6官方DISTS全部真实完成。base→CGP ordinary .00335848→.00446701、challenge .00233364→.00263256（远、暗、大背景不能证明近景）；关键focus .08032954→.05815148（辅助改善27.61%）。两次真实目检确认原中列光滑材质右列恢复一些刷漆细纹，**仅多286 B 产生可见正向因果**；但右列规则格纹、缺少左原特有不规则刷漆、底部/边缘掉漆和局部磨损，仍不是肉眼近乎无损，不能以DISTS决定通过。实际三列图 `artifacts/tmp_probes/k2_scene_cgp_independent_optics_20261230/{ordinary,challenge,focus}_source_base_cgp.png`（左原，中37,771 B，右38,057 B）。独立decision SHA `aabbc4a6ca4f025d2dd08a33daf1c47ad482721d4e016b3fa2c8b8af33c050fa`；原源码/真实收据压档 `scripts/research/k2_scene_cgp_spatial/actual_cgp_source_safe_repro.zip`31,090 B SHA `dfb06fbc4e0b205da7d87cb1b58c5a8328cd2deb2b1e233ee82db8edec011b11` 和独立审阅源安全档 `actual_cgp_independent_source_safe.zip`8,712 B SHA `c1aff85f04b9cf2fa1b8251d6a6bea461365b933b0c9b3f2a1bc42312b4ffed9`；无原始/重建纹理、实际码流、权重或独立坐标入Git。源码LF机械规范，原执行字节在ZIP内保留。结果汇总 `scripts/research/k2_scene_cgp_spatial/actual_cgp_research_summary.json`。

该表现仅支持**已付真实结构上极少字节可增加近景质感**，不支持通用生成或整景突破。即使无新共享代码且本例品质最终成立，相对当前100,302 B私包最多只省62,245 B（Bistro 约0.000474 bpp），目前实际可计收益0。固定全局生成器不再扫参数；新的竞争假设先验证已付几何局部位置/切向是否能解释真实源跨属性磨损，而非重新命名全局噪声或免费高频条件；必须独立高费类别、实付组合和真实三维证据，不能回避现有主要费用。

## 十一、跨真实高费源的几何条件充分性反证

与已失败的逐轴轮廓/固定方向生成不同，实际对 mat51、真实独立高费 mat75/78（旧共享闭组626,423 B，原已付 50,389 B profile及90,366 B候选近景失败）只解封付费chart几何，原 `chart_micro.region_metadata` 与原profile unpack、真实原mesh邻接区分>=30°折角、平滑UV切缝、开放/非流形不确定边，REPEAT按原坐标折叠；真实UV contour多为物理折角，但不可默认所有chart边是物理边。复用 SciPy EDT/Gaussian 和OpenCV实际栅格化，源减付费基座的方向/能量，固定4px样本、每区连续中央半幅源侧留出，比较各chart全局方向/振幅与几何切向/距离条件。未访问原冻结独立评判。旧75/78分离profile的真实6,634B轴profile虽原normal解释73.42%/低频90.08%、中心留出仅49.63%，近景并未恢复特有矿物/磨损，本试验不能以低频拟合冒充视觉通过。

| 真实源 | 实际有效源面积 | 真折角近2px的chart轮廓比例 | 法线方向误差变化（越大越差） | normal振幅软诊断改善 | normal/luma方向+振幅双正面积 |
|---|---:|---:|---:|---:|---:|
|51|8,164,936|83.02%|+49.99%|9.70%|2.64%|
|75|2,685,265|70.09%|+6.67%|16.98%|1.89%|
|78|5,194,735|66.87%|+7.09%|16.62%|1.69%|

真实留出89,160/44,290/94,918样本，实有效113/31/63 charts；跨三类luma方向+5.53/+1.13/+2.24%同样变差。真实光学细节不是几何边切向可免费生成，边距仅弱振幅；几何已付是真优势但不是作者磨损位置/形态/物理微纹的充分条件。没有新的付费候选/视觉验收，停止本条件假设而非继续扫参数或将统计指标当视觉否决。实原局部全收据仅本机 `artifacts/tmp_probes/k2_geometry_conditioned_micro_20261230/actual_geometry_conditioned_micro_receipt.json` SHA `4f887ae06c03fbd7763ec12fad46420ce1a172ee203379830875b89e802570f2`，源码精确保留和安全聚合 `scripts/research/k2_scene_geometry_micro_condition/actual_geometry_condition_source_safe.zip` 8567 B SHA `c3d8593c5c226fb56e8514562d1d9cad9d1d843c880d414fc4bd4ffffd098973`。

新增两项隔离研究的最小针对性治理回归：2条pending登记、实际源码AST、3份安全ZIP读CRC/成员白名单、冻结Judge与BC原SHA、42生产路径扫描0违规及原资产/内核DLL所属工程路径全部实际通过。一次全量清单检查因长时间目录遍历主动结束，不冒充此次全量guard结果；刚才58a3115实际全量guard证据保持，新增工作无生产源码变更。


## 十二、场景协同真实编译与可见支持源端质量选择

从真实9,074,724 B付费场景按唯一slot数据/实际binding普查234个源槽blob，97个第4分量907,459 B：82实际Gloss 36,352 B、13 MASK 668,466 B、2 BLEND 202,641 B，无未消费bit3可删。依据真实场景语义分别复用原4-bit MASK标准palette、原OpenJPEG连续灰度alpha，真实新组12/43私费341,549→214,895 B、175,660→122,896 B，另真实slot583/615/335共四消费者alpha207,330→88,137 B，共实际五闭组私费候选节省298,611 B。旧S2A只有实际索引，无源payload免费复用。其他八属性全逐码0变更，实际MASK原生分类0差，BLEND连续源物理语义保持，普通area Mip诊断不冒生产Mip。真实源码/收据安全归档 `scripts/research/k2_scene_alpha_semantic/actual_scene_alpha_source_safe_repro_v2.zip` 45,288 B SHA `46aaac8e1be97742a16836967894800964f77b05c6916b5b14d2f91442c0a017`（原来源字段更正记录保留；无实包/纹理数据）。

真实复杂铁艺15/40：保已付真实精确MASK、alpha profile、rough，真实付费mask由原OpenCV6px支持/512页生成固定16×16原生块紧凑atlas，用原OpenJPEG MCT0编码真实NxNy；原source两alias full4096²×9 float逐码0差且原付费binding实际同光学参数；历史编码器U8参考与当前float存在量化口径差，独立评价必须以当前真实float源为主。实际遗漏alpha>0的13,167个原U8 texels全为1，binary cutoff无遗漏，完整Mip与产品性能不声称已验。低/高实际私119,595/239,944 B；真实所有组件181,306/301,655 B，含原共同代码55,112 B及新受限冷adapter6,599 B真实计费；实际partial包198,899/319,249 B，原生九场从真实OEGHSC仅付费白名单代码+付费数据冷解码全native hash等同、独立跨页0差；源端uniform.228962/.213026 vs当前.207081。实际源码及完整科学安全收据 `scripts/research/k2_scene_mask_sparse_atlas/actual_sparse_atlas_source_safe.zip` 35,830 B SHA`fc12a81ed892624574977b19f82cb65a454a4c0acc45926db7642b5b36e87976`；精确配套付费源码字节须保持，不归一化引起SHA漂移。独立近/变光评价封存，不回流给编码器。

完整真实目录修正旧6个同ID/不同RGB修复descriptor，加入5个真实alpha闭组与2个铁艺真候选。实际169/359唯一blob验证，原HiGHS真实最低6,838,562→6,458,857 B/.04916405254（冷adapter全部计）。已经写真实完整费用诊断OEGHSC01，147闭组/254材质/329源槽/319唯一blob全SHA/CRC核回，SHA`4b69583af0664b345c30ca3a3037e53a2d81544c6c9f26fd0a1598892c5f409a`；早6,452,077 B未计新增冷适配器的包仅保留历史费用对比，不作最终值。目标0.025目录还差3,174,518 B；低费目录直接slot/tiled私费本身3,996,000 B，大于.025完整场景上限，真正核心是广覆盖高品质信息表示而非仅削alpha或逐素材小修。

**真实全场景品质偏好联合选择已实际执行**：全部169候选、305消费者实际同源9场source-only分数，无缺。统一均匀冻结SHA`08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad`，全表SHA`adb0d7c669d570ac62828b7837092fd45145314e4ec6d27b3d5404fb84538122`。发现实际稀疏源均匀128窗mat218全16空、15/40单源10/16空、199 12/16空，明确不可冒真实可见证据；保持原冻结指标和全部实际收据，另在固定source-only strata内同源真实alpha/opacity最高位置冻结13竞争透明源31候选支持评分（全部齐全、无独立最终评价访问），实际支持protocol SHA`dd46a816047e239c85e99b364ab98393b214a774615ca02718789d5d1d4fc711`；shard SHA`0cc6de46f539dfcd73930c4c70c78c60ea2f94ac913e5af13a53b6c4f08337fa`。使用原SciPy HiGHS真实unique-resource付费，先最小化困难闭组源端遗憾、后全景texel加权源端软偏好、再实际费用。既无独立最终评价输入、无DISTS硬门，全部实际SHA身份闭合。实际新成包 **6,519,620 B / .0496265733 bpp，321真实unique blob全CRC/SHA读回，147/254/329全闭合**，目标.050余49,058 B；SHA`0ae37ba45f26f4d322076cdf799925a8e185143b768c8a4c2d3420e2c8553bab`，本机 `artifacts/tmp_probes/k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc`。实际14闭组/36消费者更换路线（包含退回真实低率A的Buxus、井盖、藤、砖等），原现行uniform .078467→.085407、新支持轴.085276，并非视觉完全达成。实际新全景独立source-free route/native/Mip及真实原mesh场景图正在执行。费用目标首次真实满足、科学产品突破尚未；不可用次级源分数或低质量包给新验收。

**独立揭盲（整景选择冻结之后）。** 铁艺15/40两真实原mesh各当前float真源detail/challenge新增4帧、低/高候选真实8帧、官方DISTS12次；旧历史encoder U8原图四PNG逐码0且当前float按正确物理语义直接U8量化与旧源9字段max0/nonzero0，新float原图重新真实渲染。DISTS仅辅助（prior/low/high）：15 detail .11395472/.26735127/.20464838、challenge .06296545/.25481606/.16997051；40 detail .15541953/.30912864/.24827659、challenge .08936185/.24938744/.18343604。实际人眼两新档保持轮廓却均有假粗糙高光/纹理及原花瓣、连接细节缺失，低更差，高仍非近无损；原248,061B也未通过产品。已选真实整景低档明确视觉失败，原冻结目标包不得事后改写。实际图 `artifacts/tmp_probes/k2_scene_mask_sparse_atlas_independent_private_20261230/mat{15,40}_{detail,challenge}_current_float_prior_low_high.png` 左当前float真原、旧/低/高，独立安全结果 `scripts/research/k2_scene_mask_sparse_atlas/actual_postfreeze_ironwork_independent_visual_summary.json` 原密封SHA`c819e21ddc6d4630f6216f07d36bd278b929fe7aa487e72f484bf324b4dc796d`。具体评价未回流编码器。本机制是真实支付压缩但物理保真失败，不以稀疏支持或代理loss充当核心品质进展。全景已实际254源自由native路线闭合、218不变/36变化中12精确历史native复用，仅24变更材质新OIIO Mip（23唯一），独立全景待真实完成。

源端竞选原执行代码安全ZIP `scripts/research/k2_scene_source_selector/actual_scene_selector_execution_source_safe.zip` SHA`68d790c9bc7f1bc3647a21a2ca316c40423d91af357f6241abe002ac134fe662`，4非付费源码结尾空行机械规范、AST精确同一，原执行字节与映射保留。3新pending登记、隔离研究源码AST/安全收据CRC、冻结Judge/BC原SHA、42生产路径0违规已实际验证，不能冒算法审批。

真实选包事后严格同role+费用+SHA核对历史独立视觉负证（原安全汇总ee5d8a8e2eb88ccfd8b7ba55f6b8563ca8f3a0787866098f3b756023ddbb12d2）及新铁艺当前float真源揭盲：实际选择10闭组5/8/15/25/51/199/202/207/215/231已明确可见失败，旧唯一原费11,783,853 B；原limited near的真实Buxus/vine候选均未选。排除实际同SHA明确负证、仍允许所有unknown，当前169目录8组5/8/15/25/51/202/215/231无真实可靠候选，旧6,531,471 B；与此前科学覆盖缺口未实质缩小。真实安全聚合 `scripts/research/k2_scene_source_selector/actual_postfreeze_quality_scene_coverage_summary.json`，只是事后归因，冻结选包不可回改，不把未知当失败或通过。

下一根本问题：真实原Bistro[程序材质创作者](https://imanoldelgado.artstation.com/projects/bnJrE)明确制作砖/屋顶/木/鹅卵石/混凝土等程序变体；[Lead真实访谈](https://80.lv/articles/elite3d-breaks-down-the-lumberyard-bistro)确认共用底材与各自blend/dirt/可调色层。[公开ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro)实际FBX/纹理发布不包含原程序图（既有真实档案审计）。这为从原raw SpecGloss/DDNA及真实作者变体关系发现共享程序/底材和源特有磨损层提供真实因果线索；必须验证不同真实源槽间的空间结构共享，不能重复已付精确slot dedup、任意同统计donor或把历史负证换名。源端成熟[Hu等原层次SVBRDF分解](https://github.com/yiwei-hu/SVBRDF-Proceduralization)可作为独立成熟组件候选，但半自动Matlab/Qt和局部随机噪声并不自动解决真实跨材质变体；不准以简化实现代替作者原机制。

### 完整场景实际码率达到上边界、但视觉目标未通过

此前冻结的真实源端候选组合 **6,519,620 B / 0.0496265733 bpp** 已实际完成全 147 闭组 / 254 材质 / 329 槽的原生冷解码线路和真实评估 Mip；确定 218 路线不变、36 路线变化、12 个变化材质精确历史缓存复用，24 材质对应 23 唯一新原生纹理。254 个实际原生 Float32 第零级均无误差地进入原 OIIO 评估 Mip，234 唯一 TX、完整 Mip 链 11–13 层；TX scratch 26,383,664,081 B 仅是评估缓存，绝非压缩码流或产品实时 Mip。实际 native pair SHA `dbda1253f7311c47168d91b82afa35840b1678ea8f60ba49f993033f0e2cb98c`，Mip SHA `480d127a83adbc1c212587ea87b394a6404c34ba4b53a43c029a56fb17fbe121`。没有原源补候选缺失，不以历史样本替代新路线。

源端可见支撑表在实际选择后加强了严格协议/父表/目录 SHA 绑定，同冻结输入的实际 HiGHS 复算选择、字节、后悔值一致。冻结组合不变。另做**仅后验**的成本诊断：若强制保留两个已有有限近景正证的 Buxus/藤真实码流，同时允许其他全部视觉失败，当前目录的最小真实组合已经是 7,279,561 B / .05541115，超过 .050 上边界 710,883 B、.025 目标 3,995,222 B。这是现有目录不足，不是理论码率下界。

真实原始 Bistro 同固定 ordinary 1280×720、24spp、Blender 4.5.3 CPU Cycles/OSL，551 唯一 mesh、2909 实例、4,209,006 三角、254 材质、同源灯光。实际新候选渲染 242.938 s；原源与旧 9,074,724 B 图均按 SHA 复用，三臂真实图 `artifacts/tmp_probes/k2_scene_full_independent_optics_20261230/actual_full_scene_render_incremental_0ae37ba45f26/ordinary_source_prior_quality_ABC.png`（左原始浮点源、中旧 .06908、右新 .04963）SHA `3a6a6eb2697ce3cff7d89401de489ef1e03e6371ae5eb1daa8cf12edc4412366`。实际减少 2,555,104 B（28.16%）；DISTS .0217901468 → .0236847997 仅全图相对辅助。独立审图者与汇总者共同查看实际三图：构图、门窗、红篷、主植被轮廓和绿色、光影整体接近；蓝摩托源彩漆仍变灰蓝，精细反光和边缘磨损丢失；铺石砖缝/矿物颗粒及墙体/雕饰细节简化。远处铁艺和街灯不够大，普通图不能覆盖既有10组同SHA真实近景负证，不得用全画幅低DISTS推翻视觉反证。**场景M0真实码率首次进入最终区间，视觉近乎无损未通过；Mip/BC/目标GPU产品仍未验收。** 根本困难已不再是整景选择/容器，而是高费用复杂作者结构的真实低字节表达。

实际收据及安全源码（无像素、码流、权重、独立相机采样坐标）归档 `scripts/research/k2_scene_source_selector/actual_full_scene_render_source_safe.zip` 17,453 B SHA `e4d5fd64cd2ed20017594750b889f11ba818b276d2e0e97dc2a7aaef009bade9`；汇总 `actual_full_scene_visual_research_summary.json` SHA `2df7cad32f908b0955c64b7ce058d03d00321fa4006f6984c4d9636fd232d621`。保留原件，后续不得重跑同一冻结整景来替代突破研究。

### 原作者多观察结构的实际新证据及科学止损

本轮真实 paid MASK 内在曲线坐标：铁艺和藤分别 97.51% / 71.97% 源支撑有确定的非分叉路径，原 scikit-image 像素图/medial-axis 和 SciPy Dijkstra/EDT，保持源物理XY可逆旋转，实际整数 Zstd 字节反增 22.38% / 11.45%；原 OpenJPEG 同数值比率20分别 215,435→216,173、104,578→104,806 B，源信号误差仅作诊断，铁艺下降36.20%、藤仅.93%，且额外铁艺真实骨架58,684 B。不是完整九场候选、无整景净收益及视觉信用，停止跨类同内在坐标机制。实际源安全归档 `scripts/research/k2_scene_intrinsic_curve_capacity/actual_intrinsic_curve_source_safe.zip` SHA `073537c0e6c94194aefcc86cec518986b1f168b26d128f4da9f3501ce26fd42f`；实际完整收据 SHA`856e92524bcc75d2e3cd473f5c746087289c7d4164fcc219dcafd2bcbdd95dfa`。

真实作者命名族审计：110原始DDS / 84活跃源槽 / 26未绑定真实作者源变体、241对实际测量，活跃独立源旧费11,052,916 B，覆盖30闭组（完整旧闭组11,193,616 B）。与旧 C35 的源槽直接相关性不同，这次实际包含未使用作者干净/污渍变体，在原 raw DDNA/SpecGloss 域审计，核对 canonical 九场和先前真实已付主包。跨活跃闭组211对中147非恒定；确切raw重复4/29、12/85不同实际付费SHA，廉价端理论最多2,104 B（仍需正确共享绑定）。同组79金属 real 原raw同相高相似，原 OpenJPEG 实际直接65,325→联合59,111 B，但仍超过实际已付两个normal slot54,404 B，不能计作整景节省。真实unused→active铺石01/02的same-phase normal主要相等，完整真Zstd anchor+残差/直接active比1.000/1.005；diff联合anchor+残差约1.998/1.979；砖 high-frequency有变化，实际费用负证。停直接稠密底图+差分，不能把未绑定底图免费提供给decode。

真实科学新发现：两种铺石 a/b normal 连续低/高频相关1.0/.9996、颜色affine残差>5占62.3/60.7%；砖的低频.909–.953、高频.284–.499，源色/法线变化有部分共同幅度关系。作者共同母材质的外部原证和同源多观察表明共享几何与差异脏污/磨损层可辨识，但尚未证明紧凑可执行共同结构。冻结真实6族 paired source-only 清单 SHA `bd02f4fb95eaddab67f8e133a9713d04bcbc75b0acbd756fcd1e86badbe57f35`；真实作者原源审计、native实际付费诊断、canonical scope及清单收据安全归档 `scripts/research/k2_scene_author_family_audit/actual_author_family_source_safe.zip` 93,597 B SHA `34b111114775c17d245ec541d7cd4a4e7d85f45182ad2010eae4f2b37b7b9692`。真实源均由授权本地资产读取，不推原图或密集派生流。

新的共同作者多观察逆向程序研究：参考原 [Template Programs](https://proceedings.mlr.press/v235/jones24a.html) [作者源码](https://github.com/rkjones4/TemplatePrograms) 的多例共享部分结构、每例 derivation/参数和实际执行搜索；其 Brown research code 的布局/字符/形状权重不适用于PBR；原 [DiffMat](https://github.com/mit-gfx/diffmat) 可导执行器只验证真实固定图，86/88原图受 SAT 缺失约束，不冒称可直接开放检索；允许直接复用原算子与原 MatLoom 函数、成熟原搜索。先在真实作者 a/b 源多观察中联合发现同源几何/独立色与真实磨损支路；共同结构真实计入、任何未绑定源只供离线监督、每例参数/残差全计、原生完整九场。以同计算预算单观察独立图、真实付费稠密anchor/残差负证为对照，冻结后留出一组真实其他砖/铺石高费闭组。砖/石10实际闭组原费6,689,618 B（原全景20.52%），共113,246,208逻辑texels均摊.025–.050约353,894–707,789 B。若多例仅找综合色调/简化规律、无法真实高品质或跨活跃组成本覆盖，不启动大型训练、停止该共同机制。不要重复C36固定图、C37/C40周期/单元模板、C45 TIN；不预设最终架构。

## 冷启动全费用纠正和 171 异构候选的真实实验（2026-12-30）

**纠正上文旧全景费用口径。** 原 6,519,620 B 包的全景 ordinary 对照确实渲染，但原读取器实际依赖本机原版转换代码；严格 OEGHSC 独立付费冷启动验证拒绝该包：旧选择移除共享 glTF 75,212 B 和 DDNA 6,218 B 代码。两者连同既有 binding/maps 共 214,512 B 必须按真实 SHA 计费，不承认旧包为独立冷启动。固定目录0的实际锚点要求四个原版资源且错误代码/单独依赖缺失明确拒绝，源分仅按真实相同内容重绑定，历史证据原件保留。同一旧选择实际 6,601,401 B（+81,781 B）。新169目录真实独立付费最小/主包 6,540,638 B/.04978656，321 blob CRC/SHA，147组/254材质/329槽，实际从包冷解码 0/229/71 与原生源评分数组 SHA 全同，非全254冷重放。证据 `scripts/research/k2_scene_fixed_dependency_audit/actual_fixed_169_source_safe_repro.zip` SHA `d524cafb8cef3d98202323a8649ae43d7447eaf8178b824ffed393ac2c17597f`。

**场景专用结构/外观选择。** 同真实 source normal/spec 下三范围红灰篷布 RGB 联合 rank3：实际因子+矩阵107,377 B，私费257,217→189,682 B，另计两个冷适配源（2,338+3,045 B）及目录；原生4K三材质、9页一致。真实餐厅标牌源alpha：字形G4支持、内部真实低维不透明度及边界、付费Mip补偿共60,399 B（旧 alpha 105,143 B、RGB19,929 B），另计适配器和原版代码，非用纯alpha轮廓冒充物理场。`actual_color_glyph_source_increment_source_safe.zip` 为两个真实机制及评分合并源码、收据。171目录/321源端真实评分/32支持评分，旧记录保留，新源端评估不读独立图。完全同其他候选的实际最小复合费用 6,540,638→6,440,828 B/.04902682，净省 **99,810 B**。在合法源端品质目标下真实重新分配到较高铁艺候选，完整主包 6,561,178 B/.04994290785；326 blob 解析/CRC/SHA；距.05上限7,500 B、距.025仍超3,276,839 B。实际冷重放 0/2/18/71/60/12（新三色层、两个字形别名）六个材质原生数组 SHA 全同；无完整254冷重放、生产Mip/BC/目标GPU验收。单独旧字形费用收据相较遗漏全局依赖的旧包错误多计共同开销，保留原件且不得用于同场净费判断。真实近景/变光18帧，篷布主色/接缝保住，18细污迹更软，71实际网格仅窄折边，2未独立审阅；真实字形新旧可读性/破损边基本相当。DISTS仅辅助，**整体原有难材质视觉失败尚未消除，本轮未复渲染完整新主包，不声称全景近无损**。安全汇总 `scripts/research/k2_scene_source_selector/actual_fixed_171_compilation_summary.json` SHA `140f0b436738b47c77a1ac2dc504975ba6e9189033415d1f1dba74cd5e50484f`；安全可复现ZIP `actual_fixed_171_source_safe_repro.zip` SHA `20aa088798bb42d5c7ffa1ed1e77d8b2aa060b9ed9c9b45d6b613fdd77054aa5`。完整原始/重建图本机 `artifacts/tmp_probes/k2_color_glyph_independent_optics_20261230/mat{18,71,60}/`。

**高费用主体反证与正确的容量边界。** 原作者砖/石共同结构实际61/62四个完整2K别名程序包49,107/49,219/49,343/49,475 B，原HAL-CGP+DiffMat 原算子、真实SG2MR物理字段，20幅真实网格近景/变光，无法保住源银灰接缝/磨蚀微光，双作者图的错误更大，停止此低维联合图。石体可变轮廓200/202实际矢量17,249/9,066 B，但前者只覆盖67.55%，后者错合并85.316%，停止固定变形实例。制造条纹21实际同预算104,647→104,796 B，斜率误差仅−.714%、高频−.453%，无净费/独立视觉信用。Buxus原压缩模板的99.999%是源 watershed 标签覆盖率，不是重建支持；实际重建IoU .815042；真实合格姿态1,461/1,578、共享内域46.875%，叶轴中脊信号不统一，真实交替柱法线解释仅1.7365%，停止本固定植物模板。十一主要组实际付费字段组合供给审计覆盖旧费用12.4MB，不能仅通过混合既有码流恢复高费缺失的可见源结构，组5/8/Buxus等付费差远超净余量，不再重复同供给。

真实大砖5/87与铺石202/203（原合计3,552,214 B）接缝轨迹真费9,848/24,987 B，带面积16.44%/26.18%捕获原高频坡度能量60.84%/86.71%。这证明源结构支持位置低成本且高频集中，不证明全响应低容量。实际原生4K变量轮廓函数+残差同预算139,932/139,370 B，对比全原版数字法线139,690/139,849 B，高频错误+4.52%/+12.16%；四实包独立冷解码同SHA。进一步实际从两包读17×2变量截面，不重跑原图，严格整条路径留出固定rank4，真实43416→7271 B/51947→10214 B，能量误差13.43%/25.60%，全拟合无量化容量仍12.85%/25.03%，停止线性低维截面压缩；不把诊断误差当视觉否决，也不将此当所有非线性结构的理论下界。安全证据 `scripts/research/k2_scene_author_seam_network/author_seam_network_source_safe.zip` SHA `894008ea6125fd29784e45288a334e52957646d366df4084e3c932bbcbc370d3`，`actual_profile_manifold_source_safe.zip` SHA `a81be70eca4f5df57f150d90de171f3b76995722d8f194fc6fa711c9ab918f98`。其他实际停止记录及源代码分别 `k2_scene_multi_author_inverse/`、`k2_scene_deformable_instances/`、`k2_scene_manufactured_profile/`、`k2_scene_botanical_physics/`、`k2_scene_field_composition/`。

## 实际付费字段、动态物理可观测性与真正可替代信息（2026-12-30）

在真实171主包中逐解析326个唯一blob和原绑定：6,414,017 B实际payload+16,952目录+130,179元数据+30头=6,561,178 B；普通whole/tiled单组独占3,523,888 B，真实NormalXY1,797,441 B、Diffuse/BaseColor RGB927,394 B、原SpecRGB276,218 B（SG2MR非线性，不能冒称纯metal）、Aux/alpha467,353 B、Gloss/Rough40,634 B及结构；额外9,328 B同族跨组参考代码。十个既知真实近景负证组排他载荷735,724 B，即使完全免费仍5,825,454 B，超过.025预算2,541,115 B；即使将全部28个PULSE路线（含共同模型）和其他既知负证组的排他2,006,699 B全部免费仍4,554,479 B，超.025 1,270,140 B。全免费只是反事实，不证明视觉合格/理论下界；结论是必须解决广覆盖直接RGB/XY大额真实信息，而非仅修一个困难材质或粗糙度/字形。实包逐字段、逐SHA和组别安全账本 `scripts/research/k2_scene_budget_frontier/actual_scene_paid_field_frontier_receipt.json` SHA `069da5acc128c1d241b22bacaa894db15439219affe12835d1b365c365f2ff56`。

**物理参数互补假设的反证。** 用现有原source-training GGX算子（非Judge），12种真实独立源材质23,503个合法原生抽样点，固定线性RGB、局部单位法线切平面角度与物理标量尺度、普通单角和12多方向/掠射的真实解析自动微分/Jacobian/SVD，真实σ4源高频扰动和局部pseudoinverse有限物理范围clamp。旧六大费组10,720,407B，现直接六代表主要槽组件654,726B（含gloss/header，非纯XY）。普通单角旧六源弱子空间占78.4–97.8%，多角后大砖5=.00333%、铺石202=.41839%、楼花8=9.66087%、街灯215=18.52824%、树皮105=10.69386%、植被207=64.63755%；即便植被有限替代+其它字段补偿，仍余51.367%真实角响应差能量；mat5普通角拟合带到多角差为1.597倍，202为1.861倍。现G4/21/61/62/134/2多角弱源能量.87622/.01954/.05077/.01622/13.54288/7.70592%，有限无AO补偿余221.42/67.38/56.396/39.148/49.364/53.189%。AO被旧代理乘直接漫反射导致的代数null不等于真实渲染器光学等效；有限一次局部解不冒全局最优。这否定当前局部物理null作为大额法线压缩机制，不否定空间相位的视觉等效、不把辐射数值当人眼门、不把源能量当已节省码率。原理论 [反射角域卷积](https://www.graphics.stanford.edu/papers/invrend/)；[参数补偿原实证](https://openaccess.thecvf.com/content/CVPR2024W/NRI/papers/Kouros_Unveiling_the_Ambiguity_in_Neural_Inverse_Rendering_A_Parameter_Compensation_CVPRW_2024_paper.pdf)；[人眼跨纹理遮蔽原实证](https://perso.liris.cnrs.fr/guillaume.lavoue/revue/TVCG2018.pdf) 的128²非PBR ASTC每图.89–3.56bpp不可直接用来推断.025–.050。实际安全源码/标量 `scripts/research/k2_scene_physical_observability/actual_physical_observability_source_safe_repro.zip` SHA `a657d75a6bf23b4533fcda26519b34871403685ada7cf585e3024dfefcbd6393`、scope SHA `c952fe305eda36101aa9cb9fa91723115c4fcea5f00d18bd5bec237de80dd218`。

**真正空间统计可替代性边界。** 当前法线最高10组、13唯一原DDNA槽实付903,704 B，256原生块、32halo遍历完整源，固定坡度频率、全块留出规范谱/局部幅值和集中度：G4两较小均质槽31,842 B和G72磨砂玻璃78,318 B具备局部统计替代资格（合110,160 B，不是视觉通过）；最大G4槽23 224,542 B局部规范谱稳定但每块最强10%像素占中位90%残差能量，历史作者抹刀痕有实证失真；G21/61/62沟、砖源相位强约束；布篷/网格/衣料明显非平稳；G12/G79方向结构强，不能按随机等效处理。G79两实际作者源canonical XY 91.10%元素严格同一，差能量仅.9652%，可保留确定性共享差分机会，费用只有54,326 B，不能作为数量级主攻。甚至全部903,704 B不现实免费仍超.025 2,373,135 B。现真实源资格安全包 `scripts/research/k2_scene_normal_stochastic_eligibility/normal_stochastic_eligibility_source_safe.zip` SHA `61c15e85d8a47a7af18a444e8de297eda55792fa41d46b4fc1c774afe8d2e57a`。外部原[TexF](https://arxiv.org/abs/2609.23606)及[作者库](https://github.com/yydlmzyz1/TexF)仍未发布完整源码；复核已有真实表面审计（大砖5541、铺石26887等纹素/原网格面，树皮48.3例外），论文主优势属密集扫描RGB，不能直接套本场景共享平铺纹理产品ABI。原[局部相位噪声](https://publis.icube.unistra.fr/docs/7690/GSVDG14.pdf)允许固定部分相位但不是源任意结构复原，典型复杂谱成本数百特殊函数/texel；2026[局部统计交换](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.70355)实测1024²付费原型、PBR法线/LEAN和高维协方差仍受限，不冒充目标级低率解。C31/C28原失败不重跑。

**真共享字段组合的实际增量，不是重拟合C13。** 古老真实 Texton C13 mat4 7,542 B包同源法线（5个真实消费者4/23/236/239/252原生全XY一致），原全9低费包的柱面真实画面具有视觉信号但抹痕、高光损失，故只复用原XY生成函数，保留当前其它付费7场，原slot23实际230,492 B中仅移除XY和对应entry224,734 B，原16重启Gloss5,056 B全部原字节重封5,758 B。完整12材质冷闭组413,797 B（共同代码/绑定也在内），五别名完整原生XY与旧C13同值、其它七场与当前direct全同，另七别名全九相同、9个真实288页含UV周期零差；实际全场共享资源去重后的单替换目录精确核费净省177,114 B，不是已视觉接受。真实全172目录333合法源评、旧321/32完全保留，五变化源代理变差不作一票否决；实际整景最小6,263,714 B/.04767865，源品质优先真实主包6,508,747 B/.04954380930 （333唯一blob、147组254材质329槽），用节省还把83/158改为实际直接表示，整景净减52,431 B且源代理.08395690→.08338177。六个代表真实整包冷解码成功（4/239/252/11/83/158）与冻结源评数组SHA全部一致；新完整全景未重渲染，新G4三代表真实独立近景/变光审阅进行中。距.025仍超3,224,408 B，产品视觉/BC/Mip/目标GPU未验收。原始glyph源码1字节CRLF机械规范曾使严格172守卫拒绝，已从原付费包恢复精确3,059 B SHA `1a0c3253ade9d0afa8bd981564db59947b8a24b8978b8feccc435547f31e1f13`，AST相同且全目录文件SHA复验；原守卫不放宽。实际复现 `scripts/research/k2_scene_source_selector/actual_fixed_172_source_safe_repro.zip` SHA `8a2174f1b6dfcee08e3ff2da76abb0c766b819eb884b918c63a0277f06260988`，源码安全G4 `scripts/research/k2_scene_texton_shared_normal/actual_shared_texton_g4_source_safe.zip` SHA `ec68fc088060a52668c3a2bdb1634d7c244f757b84d73cb8db187c61692c49d8`。


### 两项共享法线真实光学终判、稀疏补偿费用反证与173全景联合成本

**不是再造逐像素门。** G4实际独立3个真实mesh（4/239/252）、18原始/现行/新真实帧，普通近似但细部显然不同，尤其252原真实连续抹灰痕、交叉擦纹和光照下凹坑被变成均匀砂面，4原方向性划痕和连续高光减弱。辅助DISTS近景/变光（旧→新）：4 .03745→.04790/.04141→.04238，239 .040286→.053942/.014882→.012948，252 .016976→.045762/.026941→.087721。仅同源canonical XY替换，其他场精确不变；真组费用净省177,114B不计视觉合格。真实图：`artifacts/tmp_probes/k2_shared_texton_independent_optics_20261230/mat{4,239,252}/{detail,challenge}_actual_original_old_new_ABC.png`，安全独立收据 SHA 38f5cf89c7e017181381e67a0fbb2ea9c7634b1f5f14f5e791222497e5ede0ad。

对真正具有最高统计资格的另一类G72做一次独立原版Texton反证，避免仅由结构抹灰推断所有随机外观。两实际源72/243均原glTF OPAQUE（没有透射扩展），原生2K完全相同canonical XY。原C13固定50投影、固定原训练算法/seed/一次真实源crop原生拟合；5,645B真实私包/.010767 bpp，原生独立解码及2个288页对拍0差。G72原真实槽78,661B以345B保留305B原gloss及必要语义，另付原算法和5,407B全槽解码适配源码。实际部分闭合327,851B，SHA e01f09acff89d4d769fb4f870fbbabbbc00e8208f9303908b7a4256c9c0ac19f；冷解两全原生、其余7场逐值与旧direct一致，XY与原拟合完全一致；新接收器明确仅whole-slot CPU接口，拒绝冒充有界产品page。以171为父完整唯一成本净省34,012B，以已付G4共享依赖的172父净省65,858B。真实12独立光学帧（CPU2，190.815s）发现：两材质新近景均新增过密亮点簇，变光后原真实清晰闪点簇大量熄灭；视觉非近乎无损。一致其他场排除颜色变换或透明介质假设。辅助DISTS近景/变光旧→新：72 .061595→.092506/.037694→.108627，243 .110679→.137286/.015773→.053385。真实图 `artifacts/tmp_probes/k2_shared_texton_g72_independent_optics_20261230/mat{72,243}/{detail,challenge}_actual_original_old_new_ABC.png`。实测同源光学不合格，**停止当前固定Texton法线生成（包括统计资格最有希望的这类），不继续扫参数、不计任何视觉信用。** G72原始拟合与安全复现/收据在 `scripts/research/k2_scene_texton_shared_normal/`。

173实际全目录335源合法评分（333原项和32个支持项不变），独立完整付费实包最低6,197,856B/.04717734392，源质量优先实包6,531,725B/.049718715107，335唯一blob、完整147组/254材质/329槽，完整SHA e3998e6dae6720d9afc9ef6036c277a597718d5912316454aaed123d88eaf80d，冷重放72/243/4/11的4个完整原生与固定源分数SHA一致。较172实际+22,978B，最坏源遗憾.3119628→.19595015，加权源均值.08338177→.08548529；该目标只是源端合法选择，不能推断视觉。实际G4/G72均已被上文独立视觉反证，故这一整景包只能作费用闭合科学证据。余.05预算36,953B；距.025仍3,247,386B；未新跑整景真实渲染、未全254冷重放、Mip/Halo/标准BC/目标GTX1650Ti实时产品验收不通过或未验证。源/真实费用收据安全ZIP `scripts/research/k2_scene_source_selector/actual_fixed_173_source_safe_repro.zip`（不含源像素/码流/权重）。

**真正作者高频的稀疏不能混同为廉价信号。** 用5真实原生法线槽（23/97/191/195/209，覆盖G4/G21/G61/G62/G72）固定源σ8高频斜率能量top10%（科学诊断，不是视觉阈值），成熟Group4/Zstd和真实tile restart/index/CRC精确支付支持、Q8 XY值及头；独立新进程冷解析所有支持及量化值SHA一致（源float非无损，实际记录量化误差）。G4约419k像素/4.19M、能量90.667%，却散成66,666个8连通组件；支持220,592B、Q8值763,796B及头/目录1,336B，合985,724B vs旧整XY224,542B，且超当前C13组合实际节省808,610B。各槽支持+值真实费用依序985,724/720,877/659,433/703,242/715,512B，五槽合3,784,788B vs整XY579,885B（6.53倍），并不包含其他必要材质场或生成背景。故明确停止此种**精确显式支持+确切Q8值覆盖**机制，不扫掩码比例；既非所有有损结构表示的下界、也不是视觉判断。实际安全源码/收据 `scripts/research/k2_scene_normal_sparse_override/normal_sparse_override_source_safe.zip` SHA 8369a8cad8402c11d34664701c3a679f4052969013b30b0eba057bea132328ed；独立停止收据 SHA c83a06880a63fa43fe4dc4ede810a1eb76f97da186d5b2c0ccdef71e8602cfb2。

**科研决策。** 仍需找到真正能以极少信息而广泛保留作者特有结构和多角动态光学的方式，不能通过统计纹理、局部物理参数补偿、显式稀疏相位补偿、固定程序及过去低容量神经模型的同机制重复获得。现有约束下完整场景.05已能实现真实字节规模，不等于真正视觉闭合；.025的数MB缺口还需要更广泛的独立机制。不给尚无真实依据的新模型/训练宣称突破，不放松合同；任何后续高投入应基于新的、覆盖大额实际费用的可证伪信息机制，而非又拼小额节省。

### 真实工具形成过程资格（独立源分析预注册，2026-12-30）

新外部公开程序库真实2032脚本/13,077,926B，CC0，固定HF revision 9be2c8a31c2634c2747f77a70b2bb2584977d6b2、官方MD5 4f1bf002cd5613cbbeee9933495dd906、真实SHA856e25ed2a8e58b08506514545421612ee4b6f83742c5c48558cfbcba381c534。所有脚本LLM生成、未执行，不作为成熟原作者算法。新科学问题不是固定随机合成，而是真实物理工具/形成动作是否可逆地留下低维共享空间形状及物理多场。固定9实源4/21/12/79/51/61/202/72/215，当前与旧组完整费用固定；原生256块、16子块，原物理有符号坡度σ2高频包络/张量，真实粗糙度、AO和线性亮度的源端相关及整块留出线性解释；固定上下四分位真实包络形态以成熟OpenCV曲线/椭圆分析及独立交错边界留出，真实成本覆盖。不是图像拟合/产品验收/绝对理论下界。协议SHA 0366071502da276ae2be7179eb159c226e34f47ffb94c61c842a4f1f32284e29。仅当跨有价值真实费用类别的低维工具过程信号支持，才进一步考虑原版DiffVG物理动作反演；不执行随机外部仿真，不盲量扫参。

### 真实全景已熵编码字节的联合压缩资格（预注册）

固定真实171场景6,561,178B（SHA783f16d124036c0bacc262a37a129681bb9400dd0e323a580e824c0299354378），只复用原版Zstandard 1.6.0 level19：整文件允许全历史的乐观诊断、固定64KiB独立块、同一场景训练64KiB真付共享字典再做独立块。每块只当实际更小才压缩，其余raw；头、SHA、偏移、长度、CRC、mode、字典全额付费，独立冷解析还原原始实包。协议SHA 7ea93e1c8d9b0790cd412ee2462bf4178fa581dce463bc9b7eb2e91e92757df4。不是新材质表示、不是有界page运行时或视觉通过，不把此具体编码器当理论下界，也不推断其他预熵信息联合表示。

**真实全场景运输增益后唯一源端重新分配预注册：** 当前实际独立块+共同字典全付减568,517B。固定171源候选及冻结合法源分数/支持轴；一次原格式中间预算6,568,678+568,517=7,137,195B，仅以原HiGHS最小最坏源遗憾、后加权源均值、后原始实费选择；不读取或按独立视觉结果选择。实际全场景落包后用同固定64KiB多块真付共同字典运输，再计算不变最终.05/.025目标与独立冷解析。未证明原始码率变化等于目标放宽；此中间预算无任何产品意义，不做扫参。协议SHA 0387787d2ce1cba63d2adf777d2aab7541d965c465a1f96b6b8e528adf06f6bd。


**真实动作源资格终判。** 固定9个真实材质跨类（原始旧闭组合计3,611,636B，当前真实171独占1,051,682B）。真实物理粗糙度在4/72为常量、AO几乎全为常量；其余真实粗糙度与局部高频坡度Spearman .0034–.2155，整256块留出物理回归解释增益0.49%–8.88%（4/72无可变目标），源亮度最大仅202的12.19%，G4为2.89%。不能据此推定共享压平/粗糙度/颜色场能大幅压缩。真实G4上下四分位16块能量包络前32长椭圆只覆42.04%/61.48%粗边界点，交错真边界留出归一径向中位误差.200/.219；无该工艺的磨砂72反而48.05%/51.26%、.191/.185。铜源高区留出中位2.768，铺石覆盖36.52/33.94%，砖的某些椭圆拟合较好但不是全九场低容量证据。9源数据真实；不采用数值视觉硬门。不因固定椭圆失败推导所有工具曲线不可能；只因本轮低维跨场物理源资格缺强信号，不预建DiffVG新体系或盲训。第一次实际OpenCV拟合全零，真实源G4一条轮廓复现原断言：交错切片为noncontiguous；原无效收据/源码保留（实际SHA92fc3bc0b98d2380abce60b61fbfcfc52cc1df57740bbd998122077905d5f621），仅修正`np.ascontiguousarray`、统计接口错误后同9源同协议复跑，所有非轮廓源数值严格不变、拟合接口错误全部0。终收据SHA22de08d10f4b876ac4fb7158473fe8566eabc145826bcba0aa2cde6ae76c79e7。该范围纵使全部当前独占费用白送也仅1,051,682B，不能填补.025缺口。

外源真实程序库资格：抹灰代码实际随机840–3725次全图扫掠并每轮全域quantile压平（不知真实轨迹）；相场、侵蚀、电化学有真实科学过程形式但均未知来源的初始缺陷/载荷/随机输入，不能推断作者特有空间形态。[PhaseFieldX](https://github.com/CastillonMiguel/phasefieldx)、[FiPy](https://github.com/usnistgov/fipy)、[ContactMechanics](https://github.com/ContactEngineering/ContactMechanics) 为成熟原版但并无本问题的源历史反演。原[DiffVG](https://github.com/BachiLi/diffvg) Apache2.0有真实曲线/宽/不透明度反演能力，原工具链Python3.12/Windows需兼容移植且无NVCC，未实际构建；不以自行简化代码代替或虚称成熟方案失败。新增公开源库全部从未执行，也未获取非公开作者材料。只发现Bistro原材质作者同年代两份本人公开免费个人材质产品（真实HTTP200/$0），不是原Bistro源且公开产品页无原SBS下载；未提交邮箱或结账。未来若可合法获得真正作者程序或足够强同作者程序先验，才值得直接挑战真实高费用程序根的精确多场反演，而非再次训练固定泛型生成器。

**全场景已熵编码运输实际正证。** 原版Zstd1.6.0 level19对真实完整171包6,561,178B：整文件真5,937,264B（减623,914B，仅允许全局历史诊断）；固定64KiB真独立101块、真实60B头/2121B索引/CRC，0字典6,023,880B（减537,298B）；全额真实65,536B场景字典及全部头索引5,992,661B（减568,517B，8.665%），.045615bpp。后两臂分别真实101块独立整包冷parse所有CRC/SHA及3个独立乱序块、准确恢复原全包，最长读取块65,536B另需字典。原生材质重建与父包严格相同故不改视觉；不是新物理表示、未证明目标GPU延迟/规范宏块直接解码或增加运行时通用代码成本。此实际增益具有可再分配价值但并非数量级。原始实际包、原字典码流留本地，不提交；原版HOST Zstd及参考研究Python不冒充产品GPU部署。

一次冻结合法源端实际重新分配：原171候选、真实321源分数、32支持，原HiGHS最坏源遗憾再均值再实际字节，无独立视觉输入。固定已实付运输增益所允许原格式中间预算7,137,195B。实际选择/原格式全包7,122,725B（327blob、147闭组/254材质/329槽，SHA a88949a3c1e29d507b594a911c406d92b5d4b06f937364625f375115195d8fc4）；真实最终含整65,536B字典、60B头、2,289B索引、6,450,301B载荷 **6,518,186B / .04961565784679 bpp**，SHA a9590e53df4e29f977d399e53c441931ae217db45e3991ff30e62eea8616658c，109实际块冷解析完整原包SHA一致（包括3乱序块）；.05剩50,492B，.025仍超3,233,847B。最坏源遗憾.3119628→.1838898，加权源均值.0839569→.0811479，均不是人眼指标。全部367实际候选文件核验，选包326→327实际已付唯一blob。自治源优化完全自然换入`adaptive_alpha_group110`（110/210，246,444B）和`adaptive_alpha_group199`（199，312,430B）。首次原旧固定场景守卫正确拒绝未登记的新SHA，原守卫不改，新增严格固定a88949…/7,122,725B/全327blob及原固定共享依赖的新孤立资格入口，仅继承原成熟LegacyAdaptive算法；真正从完整实际wrapper独立恢复场景，原历史解码器中真正三原生材料同已冻结实际native数组SHA全部一致、原始源/cache读取0、288页重取及内核对拍均0。

选包后同SHA独立光学归因（不参与优化）：新group110全原包SHA bd2142a96fe16dc286afbc39843c3a41d1367b303c680497dca0978141aedd68，实际native SHA d00030152621f0a91f9eb08683a3c362ce9db9f2f99fe8b6fca62d19db5c4365，与此前真实独立mesh478、mat210的近景/变光完全一致，原/候三视况辅助DISTS .02235985/.03793275/.02977061；之前已独立主观确认该consumer强近似（110别名仍未单独审阅）。group199同包SHA9941c47235c08803fb45fdbdb07d0dad2ca8a3161d716975c51e87e6a4667954，native SHA2d6154724f2ee686d1df2e6afdfd6f1d8f70645b28083c8168607f1c0854b6，先前图实际恢复井盖格线与锈，辅助 .01658452/.11569661/.12695485，但源近景锈纹仍平滑、亮线有波纹，不认可近乎无损。原有此前付费比较路径不必然等于本轮被替换的A组，故不冒称新旧A直接光学比较。原图与候全实路径 `artifacts/tmp_probes/k2_scene_shared_independent_private_20261229/adaptive_alpha_transfer/group{110,199}/{ordinary,detail,challenge}_original_vs_adaptive_AB.png`，逐原图与候图实际SHA已核；不是新整景图，不新签产品。

真实新证的重要性：这是全景运输与合法源端资源分配的实证增益，使此前低质预算选择的两个困难组换成明显更强候选，其中一真实藤消费者有近乎一致的既有真实证据。仍不能将算法工程节省说成作者结构表示核心突破；.025尚差数MB，其余十源视觉难题、全原生/Mip/规范Halo/标准BC目标GPU链未整体验收。若没有新的源信息证据，不因连续授权机械重复局部模型；保留证据、优先真正同源程序先验的可获得性或全新高覆盖作者结构/光学等价表示。
