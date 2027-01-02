# K2 场景共同表示的容量与空间编码重审

## 授权和问题

依据 2026-12-30 用户本轮核心架构重审授权，在 master 连续研究。先建立复杂材质高品质表达能力，再挑战最终全景 0.025–0.050 bpp。允许宽预算研究参考，所有原生九通道、物理品质、独立访问、零逐材质神经权重和现行生产约束保持。此记录为本轮唯一协议和结果入口。

历史固定小型 PULSE/VQ、C30 小局部 CSC、局部残差和物理参数替换不能保住复杂作者结构。过去多个低码率试验同时改变容量、求解与表示，不能据此否定共同神经表达。AFNTC 原版有真实共同训练组件，但冠军训练默认随后允许逐材质 decoder 微调，不可直接作为合规证据。原单材质 zlib 容器也没有有界冷读。

## 冻结的初始研究设计

先复用 AFNTC 原连续特征采样与逐点 MLP，建立一个真正场景共同的高容量参考。该参考为后续空间信息编码创新提供同品质对照。增加网格密度本身没有目标级压缩收益，不计突破。

- 来源为本地 AFNTC `b59e5f8e57533a9364c2802467d243210a0dd8ee`，MIT。忠实复用原 `sample_periodic_bilinear`、STE 量化、`AFNTCDecoderMLP`，先实际运行原分支并与独立 NumPy 局部实现对拍。透明适配矩形尺寸、九输出和规范通道顺序，不执行读取 `gt_eval` 的原训练主入口。
- 源集合从已冻结 16 闭组 `5,202,8,215,105,207,4,21,61,62,134,2,12,79,72,51` 出发，再加入 `15,43,10` 的真实源组以覆盖额外 MASK、连续 BLEND 与 transmission。完整成员、绑定、尺寸、源 SHA 在运行前保存源侧清单。编码端仅可读声明源与语义，不读取评估 mesh 选择、镜头、采样或结果。
- 原生 HWC9 为 sRGB RGB、signed GL Nx/Ny、AO、roughness、metallic、Aux。入网仅将 XY 映射 UNORM，输出恢复 signed XY 并显式径向投影到单位圆内。源外 emissive/transmission/alpha 语义由既有绑定保留并单列公共费用。精确常量可作付费元数据，不能从源侧隐式回填。
- 全部源共同优化一份 `15→64→64→64→9` 网络，原 ReLU，无 material ID、私有支路、adapter、LoRA 或权重银行。十二特征为间距 2 px 的八通道与间距 8 px 的四通道连续网格，原三维条件在 M0 固定。每点两次四邻域采样。原 MLP 改动限九输出。
- 初始原生 M0 数组名义 16.5 bpp，F32 为 66 bpp，另计模型、目录、独立熵重启和源码等全部费用。该宽预算只作表达与求解诊断，远超最终目标。真实包可采用固定 latent 页的独立 Zstd 熵重启，逐对象目录与哈希。读请求只需共同模型及目标两层有限局部页，不得整材质预解熵。
- 随机初始化沿用原版。可用成熟 SVD/PCA 的九通道统一源初始化帮助求解，但必须保存其依赖与变换，并对照真实原版语义。源侧均衡轮转各组，独立记录面积权重诊断和逐组损失，不能以大面积常量淹没困难内容。
- 先非量化拟合，随后同一模型 Q8 STE 训练，分别冻结 F32 和 Q8 实包，独立解码使用付费包，不加载训练 checkpoint、原始源或未付费本地权重。保存实际参数、执行步数、输入/配置/源码身份和断点。重复运行须严格匹配身份。

## 区分表达、搜索、量化和空间信息成本

非量化拟合未收敛时先判断优化和实现，不把当前步数视为科学极限。F32 能力成立而 Q8 不足时定位量化。高容量实际输出仍丢作者结构时，审查空间带宽、decoder、物理损失和求解，而不立即扫低率。

高容量能力证据成立后，固定共同 decoder，在其连续空间信息上研究共享长结构、可逆坐标映射、生成程序或其他有实质信息优势的新机制。具体机制须在此记录追加看结果之前的假设、与历史差异、源侧信号、全费量级、最小反证和资源上限，然后才执行。不得把扩字典、增网格、旧失败变体扫参当作新空间编码原理。

保留真实强对照。原生规范源是质量参照，原包/旧固定接收器是有限能力历史对照。可调用成熟 libjxl 无损数值通道建立同源高容量编码控制，不能将多物理量有损打包 RGB 后的串扰误归因给表示。全部参考自身真计费，不把免费源或高容量对照计为压缩成果。

## 独立评价与真实工程边界

独立进程解析真实码流，完整原生重建九字段并保存文件 SHA。逐源和矩形边界、周期坐标、退化尺寸、常量、量化取整、相邻 288 域交集需与原算子对拍，差异说明容差与数值源。未完成 C++/WGSL、BC、Mip、Halo 与目标卡验证始终列为未验收。

评价端另持合法完整 mesh/TBN、光学语义和私有连续轨迹。实际源与同一份 paid candidate 在同相机、同光照、过滤及曝光下比较。初始每组八帧连续运动，768²、24 spp、Cycles CPU2，涵盖正常、近景和挑战高光。先少量帧点测入口，再完成全组序列。不得向编码端泄漏轨迹或按最终 DISTS/观察调参。

使用官方 DISTS-pytorch==0.1 与固定 VGG16 ImageNet1K_V1，在完整同尺寸渲染上连续报告。实际观察才有视觉结论，尚未观察记 NOT_REVIEWED。此处没有新代理品质门槛。原生源/重建属性误差只作归因，不代替动态光学。

完整物理 Mip 须由同一 M0 重建按已有规则建立，AFNTC latent box Mip 不代表项目物理 Mip。初始 M0 包显式标注未含完整产品 Mip，不冒充最终码率。共享模型、代码、索引、例外、绑定、Mip、边界与对齐最终全费。场景平均按既定 1,050,988,544 逻辑纹素，19 组费用单列，不能外推未测源的品质或节省。

## 资源与止损

执行前先静态检查及原版点测，再启动训练。GPU 使用现有 gpu_lock，RTX 5060 8 GiB 仅为开发卡。单次训练 GPU 活跃工作集预算不超过 5 GiB，空闲不足则等待或分组驻留，保留共同权重真实单实例。源采用 memmap，避免复制 38 GB 原生数组。CPU 默认两线程。

初始训练分有超时的可恢复片段，总研究配置先给每源约 2,048 步，训练时间根据实际点测上报，步数不作为收敛或科学极限证据。每轮保存实际执行和独立源侧验证，非有限梯度、OOM、身份不符或低磁盘立即安全停止并保存日志。允许有明确优化证据后续训，不机械改变小配置扫率。

运行前已核实19闭组实际含60材质、411,045,888原生逻辑纹素，源清单 SHA `e6a4ce0b60a9922faf9860c6bf78ff411c93ebce14821d0df97050d05312e233`。编码覆盖全部成员，仅源 SHA 和形状完全相同才可共享 latent。10组实际为64²常量玻璃，其低费用如实披露。每源步数配置适用于全部真实成员。

按完整成员推算，F32 latent 847,782,144个标量约3.39GB，含Adam两状态的恢复点约10.17GB，两个约20.35GB，完整native F32约14.80GB。本轮初始输出预算据此在任何训练前明确为48 GiB，其中两个有效恢复点合计最多24 GiB，磁盘保留至少40 GiB。只保留所需 F32/Q8 实包及原生重建，避免逐步留大量重复权重。动态PNG与评价日志另限2 GiB。渲染每组显式超时，整队列可恢复。保留有效原始证据，不自动删除历史原件。

同源强控制使用原libjxl0.13.0的无损Modular分通道Q16路径，禁止像素DCT和多物理量RGB有损串扰。先64²常量10与矩形215点测真实完整往返，再根据实际耗时推进全部60源，逐条保存实际包及独立0LSB对拍。其Q16舍入误差及宽预算费用单列，视觉仍须实际评价。

## 结果

### 训练前物理目标与资源点测修订

两个一步 GPU 资源点测已完成，完整合法60源 SHA 已实际核验，58个精确唯一源，旧源码与运行记录留在原 training 目录。该点测未进行品质研究。峰值 GPU 759,663,104 B、最高进程 RSS 2,331,656,192 B，每次415,239,757 B原始Adam分片的visit总时长36.75–43.86秒。另一个纯计算原生尺寸随机参数点测，热步0.015–0.016秒，峰值890,548,736 B。设备包含机械盘，读写与计算必须分别计时，不能将IO时间解释为模型极限。

同源Q16全量范围检查发现原始XY各轴均合法，但20,613,790纹素的XY长度平方超过1，最大1.92080007。既有canonical物理转换实际为 nz=sqrt(max(1e-8,1-nx²-ny²))，随后归一化完整XYZ。当前受单位圆约束的重建输出无法拟合原始圆外XY参数，而其物理方向可以表示。因此在实际容量训练开始前锁定源侧目标为同一canonical物理归一化后的XY，其余七字段直接沿用声明源，原始源与历史参考照原字节定位。源侧损失的参数变化不构成视觉合格，实际渲染仍独立比较完整原始源。

新正式训练在独立 physical_training 目录开始，绑定本次修订的Git协议blob，旧两步点测与其源码归档保留。增加load/计算/序列化/写盘/哈希分段时长。默认每visit128步、每源2048步，累计Adam原始写量约163GB，实际保留量仍受24GiB约束。训练保持唯一共同网络与完整源覆盖。若共享网络轮转出现遗忘，先以同一checkpoint上的完整源侧诊断定位，再登记有据的共同优化改进，不把优化不足误判为容量不足。

F32边界的全局manifest和它引用的完整分片须持续受保护，QAT不能清除这份容量对照的有效状态。F32边界加当前/上一有效全局代的总分片预计约20.35GB，仍受24GiB checkpoint限制。为同时保留F32/Q8两份完整native、实包和必要TX证据，整体初始输出预算据实际完整60成员修订为64GiB，磁盘底线仍40GiB，按实际写入逐项计量。

### 同源强容量对照实测

原libjxl无损Modular全60材质540字段已真实完成，均以原生尺寸独立djxl解码，Q16逐码0LSB。实际付费905,042,122B / 411,045,888逻辑纹素 = 17.614425025bpp，其中JXL904,832,953B、60材质头179,724B、cohort目录14,237B、完整源码15,208B。全量运行903.812秒，codec累计604.112秒；临时双PNG峰52,100,513B，1080个已验证可再生PNG已按本轮规则删除并保留哈希日志。所有540保留JXL SHA再次核验。

付费目录SHA为c6baf289362a120688a25dbb985711a4c40e53b89acd9ce335988af1f4c97eb3，证据在 artifacts/tmp_probes/k2_scene_capacity_20261230/baseline/{cohort.json,ledger.json,verification_summary.json,quantization_source_audit.json}。全部3,699,412,992源标量均在声明范围且有限，Q16最大数学XY误差1.52590219e-5，其余变动字段约7.63e-6以内。精确重复15/40和236/252仍保守计真实副本，不将潜在复用当已实现收益。此为M0整字段高容量控制，视觉、动态光学、完整工程和目标率均未据此签发。

正式共同容量训练与动态结果仍待以下实际记录，不能以该高容量控制或数值资格作为核心突破。

### 首个正式共同优化片段

代码683ccc8，绑定ef154d3协议，物理目标正式训练完成4096步、32次visit、29个唯一源实际更新，训练片段235.416秒，峰值GPU890,548,736B、进程RSS2,949,361,664B，累计新分片写入7,370,659,168B。输出仍为未收敛优化状态。原生2K–4K源按完整清单加载，未访问的成员仍显式无latent，不允许生成缺成员包。

记录出现共同优化风险，同215的metal源侧MSE由128步时约.0157变为256步时约.2517，207的alpha也明显恶化。不能据此否决表达能力或签发品质。已暂停该优化片段的机械续跑，优先用同一个冻结checkpoint同时复测合法源，定位共同权重遗忘、初始化和优化问题，再登记后续求解改进。

独立评价真实点测在任何候选图前完成。旧Standard显示的右侧clipping由实际source观察发现，新增AgX v2输入仅改变显示变换并保留旧证据，匹配既有canonical显示。新私有输入SHA fe3aef48b4e8a02e642a5215596ab0c96681e20f1b07275a616b688f8c89da8e。真实源5与215的768²/24spp/CPU2帧分别20.468/14.172秒，观察确认坑/砖缝与灯柱细高光有效；215完整窄灯柱视图尚不足以证明近景微纹。后续候选采用新冻结输入，并按完整原生物理输出与真实连续轨迹评价。

### 共同求解失效的决定性归因与下一求解协议

六个合法源在同一4096-step checkpoint上复测完成，报告SHA cc177e131ac44261928bc033da0a6700ba2fe5120c156af060a52b8c98443b82。全部九输出在全部源的样本标准差精确0，第三隐藏ReLU层全部非正，全部参数梯度范数等于仅输出bias的梯度范数。最后源36对原GPU验证重演最大差1.397e-9，排除独立CPU口径漂移。故此轨迹是隐藏层坍缩和共同求解失败，不构成容量或品质反证。原实包/源码Git683ccc8、checkpoint与诊断保留。

下一次求解保持相同12特征、原生尺寸、单一15→64×3→9共同MLP和真实全费包，改用原AFNTC smart_init_pyramid的成熟SVD初始化与共同预训练后冻结路径。原版每minibatch切源、cosine调度，当前128步单源且固定.008共同学习率改变了这些条件。下面在运行前锁定适配，不能宣称完全复现作者训练配方。

- 全60成员/58唯一源使用一个场景共同九维PCA基、共同mean与分位缩放。源是同一canonical物理目标，法线权重沿用原PCA的1.6，其余1。共同基和缩放避免逐材质坐标语义冲突，不添加私有decoder、adapter或任何逐材质神经权重。
- 使用成熟torch.linalg.svd和原0.5%/99.5%分位、.03/.97初始化clamp/area pooling/logit公式。fine八通道初始为前八共同分量，coarse四通道为第九与前三共同分量；尺寸仍为2/8px。初始化是求解辅助，所有最终latent与共同网络照实际分发计费，PCA信息如运行时需要必须进包。
- 每owner建立40,960个原生中心的合法source feature/target训练池，另2048点源侧诊断。池仅离线使用，运行时不访问。全部owner的共同池约200MB，采用按组/owner均衡的混合minibatch，训练唯一共同decoder。初始5000步、batch8192，原Adam/clip2与cosine从.008降至2e-4，按分段超时实际记录，步数不是收敛证明。
- 这是固定初始化feature池的共同decoder预训练，区别于原版同时更新全部pyramid的共同循环。先记录全部源的同时拟合、feature变化和活跃梯度，隐藏层全死等算子失效立即保存并诊断，不能用源MSE签发视觉结论。
- 共同预训练完成后，冻结唯一decoder，单独优化各owner完整native latent；每owner先1331个F32步，全体完成后冻结F32 manifest并暂停供独立包/解码，再进行717个Q8步。两阶段逐owner计数，保证F32边界全体成员实际参与。冻结decoder后允许每visit完成一个owner当前阶段，减少机械盘换入与分片写放大，不再改变其它源decoder行为。
- 新求解输出隔离在 scene_bootstrap 与 bootstrapped_training，身份绑定本段协议commit、初始化/训练源码、原上游、源清单及实际pool/shard。初始化全部源即有完整可解析的latent，未优化状态如实标注。保留旧失败轨迹。本轮总驻盘继续按实际清单控制64GiB，目标GPU、完整动态、BC/Mip/Halo与最终.025–.050合同仍待真正证据。

宽预算表达尚未成立，当前没有同品质整景压缩突破结论。独立空间生成机制的候选仅做原版和可实现性调查，须在固定共同decoder的真实高品质证据后再预注册和执行。

### 新空间机制的原算子资格

CVPR2020 Henzler/Mitra/Ritschel原Neural Texture Space，MIT作者仓henzler/neuraltexture@95f2573f20d46b0bb5f67ae17c5c1cc3dc13343c，实际具有多octave绝对坐标noise、共同逐点MLP和style输入拼接。64维style是输入数据，空间变换作用于坐标，不生成材质专属神经权重。它提供与固定texton/频谱不同的非线性多尺度随机场候选。当前没有九字段品质、场景成本或目标性能证据。

先对作者2D device核心作忠实Jiterator host适配，保留hash数学、常量、类型和坐标修改/恢复顺序，显式修正无意义scalar restrict和pow重载以适应NVRTC。原编译失败和收据序列化失败均保留。F32/F64各1142坐标点实际运行；完整288及负原点/非二次幂wrapped-lattice重算窗口均0差，forward双线性恒等式最大误差F32约4.77e-8/F64为0。峰GPU allocated7,372,800B，驻盘约2.8MB。这仅资格选定的device forward分支。

原backward存在决定性数学反证。F64坐标(0,.4999999)、seed .125，由同GPU四角hash得到正确梯度(.121757227,.023567062)，原body返回(.395932646,-.250608357)，偏差各.274175419，forward差约5e-17。反例保存在 noise_qualification/original_gradient_counterexample.json。保留原版失败，下一步仅允许添加显式corrected-gradient分支，严格用双线性解析导数/独立有限差分/边界单侧导数对拍，forward/hash必须保持原样。原版结果不得改签；更换hash、训练PBR场或空间编码收益另行预注册。该修正属于实际原算法bug校正，不是新压缩成果。

corrected分支已实际通过F32/F64各1142点、有限差分、边界单侧及affine链式梯度对拍，forward与post-state逐位保持原样。修正报告SHA952af9434048081dc68c6172e8cfa5968476509f2e73a6d0e0c0aa7ff640cd09，单行diff SHA f43a47838d5b8620a13f05382e2658c9ec9b94b67b52b312f01b924143000826。GPU峰allocated74,488,320B、8.766秒、含缓存证据约8.1MB，仍未训练PBR或资格客户端。

### 直接九字段路径和稳定周期算子预注册

取消把共同NTC D的成功作为所有G研究的前置。该依赖仅属于G替换D fine8这一特定接口。已有native九字段Q16强控制可直接固定物理消费语义，允许共同G直接生成native9，NTC参考继续独立验证。这样可区分D的自由度/求解限制与G的新表达能力，落实用户不预设架构的授权。下一生成器的实际训练配置仍在执行前登记，宽预算与最终验收分开。

原double tan/sqrt随机hash不具备WGSL直接同构实现，下一步资格一个明确的新组合，保持全局锚定、有限逐点访问并支持CPU/C++20/WGSL对拍。整数hash必须忠实用作者Mark Jarzynski/Marc Olano的MIT PCG3D，commit 1fb719e274fcb81a4bcbb10ba01d4f0021d1aaef。pcg3d.hlsl SHA2f6583827ded7084a875fc3d72e140b50f3ace09371ac72cf1fb487ca4e4e375，LICENSE SHA c685c1bd2e1394b6749ebf42bc8c1551453cdd4c8164691a864331b5a31b08a9。保留依次in-place的乘加顺序及模2^32语义。它作为图形随机场使用，不作安全或密码性质研究。

冻结初始算子域为2K/4K各轴、native整数坐标先wrap、octave0..7。坐标矩阵A=B/16，B用i16存，量化后各行L1≤128、det B非0。像素中心p2=(2x+1-W,2y+1-H)，令N=(B p2)2^o，坐标为N/4096，周期整数矩阵P=B diag(W/2048,H/2048)2^o。每个integer corner k采用q=floor(P^-1k)、r=k-Pq，以PCG3D(r.x,r.y,seed)取值。quotient用整数adjugate/determinant和真正floor，不用浮点逆矩阵。负det先统一分母符号。此组合的周期性质由r(k+Pm)=r(k)给出。

为把双线性输入也做到bit-exact，采用PCG高16位为U16格点值。nearest按floor(N/4096)；bilinear按floor((N-2048)/4096)及Q12余数，先横轴后纵轴分别正数round-nearest，再移12位。所有乘加上界在u32内，结果U16转F32乘2^-16精确。提供标准四角解析偏导的Q16有符号舍入值，供差分随机特征使用；与各B列相乘后乘2^-24得到归一化方向特征，整数分子绝对值<2^24。浮点MLP不据此自动获得bit-exact资格。

坐标/整数边界已由独立CPU分析给出并须在正式实现重测。M=Bp2绝对≤524160，N绝对≤67092480，P行L1≤32768，det绝对≤2^30，adj(P)k两项差≤1073545216。域外坐标须先wrap，额外octave8不在此域。det P为±1时该octave只有一个余类，记录为容量退化，不能误签数值失败。64²仅当实际全九字段恒定才走显式付费constant route，其它小尺寸非恒定输入尚未资格。

真实前向包含Q4、Q12与U16离散舍入。对shadow矩阵或坐标使用连续双线性STE只能标明为优化代理，不声称离散前向的精确导数。必须分别验证固定前向跨CPU/C++/WGSL逐位、原/修正解析式、连续relaxed分支有限差分和STE所选代理路径。构造后不原地改写调用者坐标，保留原算子独立结果。

初始资源仅随机/边界坐标资格，不使用source fitting。CPU2、GPU经gpu_lock调度，单次显存<1GiB、缓存和证据<32MiB、显式180秒可恢复片段。实现及实际数值资格通过前不把新算子称为生产可用，也不据此宣布PBR表达或压缩收益。所有新源码、许可证和必要运行时参数进后续真实账本。

### 直接生成路径的固定条件与数据准备

在新G训练前锁定同一60材质/58源、同一canonical九字段源侧目标。首先建立真实付费coarse9控制和可再生离线native训练tile cache。初始条件固定stride4、每字段Q16，source物理目标先在源端按4×4 area平均，再floor(v*65535+.5)。不做RGB有损混合，不使用像素DCT。按实际唯一源推导裸条件438,833,664B / 8.54082 bpp，实际独立Zstd码流、目录、metadata、代码与所有边界另计。此为宽预算能力控制，远超最终目标，不因费用结果改格距。

coarse条件采用固定64×64采样格熵重启、显式有界目录；decoder读取付费Q16和自身schema，不能读取raw源、训练cache或预训练checkpoint。每pixel可取得3×3 coarse格点及格内phase，原生格点距离不超过8px，实际读取/cold index逐项计。直接bilinear coarse9重建作为同条件强控制。实际全九字段严格恒定者可写CONST9完整付费F32常量与语义，不能凭64尺寸或material身份特判。所有非恒定源都按同一规则编码。

离线cache按原生128×128固定tile遍历完整源，不缩放图像、不遗漏闭组成员，边界/小图用明确周期padding并记录valid extent。目标以canonical物理归一化后的9 UNORM F32无损Zstd保存，一个owner一个索引容器，避免数十万个小文件与HDD逐行随机寻道。cache仅编码训练输入，不是运行时或压缩成果，记录源SHA、转换/配置/源码身份及各块SHA、实际文件字节。必要时可由冻结源和同源码逐字再生，结束后分类处理，当前不删除有效历史证据。

此步只执行数据/控制资格和完整准备，不训练G，不由coarse误差否决G。先实际64常量10、矩形215对照原生源转换、分块area和独立Q16解析，再扩展全60。CPU2/RSS3GiB、单prepare片段900秒，磁盘保留40GiB；新数据及cache实际合计预算16GiB，原始F32上界约14.1GB、coarse裸约.439GB，压缩率不先承诺。新cache不计入场景账本，任何客户端必需字段则必须进入真实包。后续G训练配置与资源另在本记录登记。

### 直接九字段共同随机场的能力协议

本段在G实现及源拟合前冻结。科学问题是同一场景共同非线性随机场能否在真实付费宏观九字段条件下补充相位可替代的微结构，并保持多物理字段联动和实际动态反射。它区别于固定texton、逐字段频谱和旧条件预测残差，直接产生共同九字段，采用源RGB/物理渲染的多层统计与定位约束共同训练。失败须区分算子、优化、表达与必要空间信息，不能以低率直接否决。当前没有G品质或压缩证据。

初始固定Henzler原逐点MLP结构，首层和四个隐藏block各128 ReLU，无dropout/norm，末层九输出。输入为64维付费style、八octave各三seed的nearest/bilinear随机特征48维、相应两方向特征48维、付费coarse九字段3×3邻域81维及二维cell phase，共243维。单一网络98441参数，F32裸393764B。末层小非零初始化std .001，使起始输出接近coarse base同时给所有隐藏层梯度。输出为base9加MLP后clamp至[0,1]，XY映射signed后径向投影单位圆再返回UNORM。不是逐材质残差网络或私有神经权重。

每唯一owner仅64维F32 style、八个2×2有符号Q4坐标矩阵与24个u32 seed，共416B，连同别名目录和全部语义真实计费。初始B=16I，矩阵和seed在本能力阶段固定，不以STE反向声称精确离散搜索。style为输入向量，模型不由style产生权重。所有60成员均进入同一共同网络，常量仅按数据包已验证的CONST9旁路。全模型、style、噪声算子、代码、coarse包及必要头均付费，离线训练cache和VGG损失网络不进入客户端。

style初始化采用作者uniform[-1,1]，全部随机参数由固定公开训练seed20261230生成并进恢复点。输入243维的确切顺序为style64、octave-major再seed-major的nearest/bilinear48、同序dNativeXY48、coarse context81原UNORM值、cell phase2原值，不隐式中心化条件。

复用Henzler原Gram FF^T/(HW)和circular padding2 VGG卷积语义，透明改用已有官方VGG16 ImageNet1K_V1的五block末ReLU3/8/15/22/29。复用KhronosGroup/glTF-IBL-Sampler@bd32f8a9ae502df5797ad18c705312eda247dbfd一般视角GGX LUT分支的PDF消去贡献、相关Smith和Schlick。AO先乘linearRGB再形成metalF0，显式适配本工程canonical语义。8条GGX加8条cosine样本，使用成熟torch Sobol固定样本和源侧解析RGB环境，不访问私有评估视图或DISTS拟合。roughness=0按有限mirror分支，任意正NoV保留，不人为设置roughness或NoV下限。稳定采样代数变换和独立F64真值须资格。

初始128²原生tile，microbatch1，按闭组再owner均衡采样。公共源侧条件视角NoV为1、.5、.125轮换，环境为固定seed产生的四RGB球瓣加.05常量项。五项损失等权相加，每项按source能量归一化且分母max(energy,1e-8)，该epsilon仅防零除。五项分别为4×4平均九字段MSE、RGB VGG Gram、渲染VGG Gram、同位九字段物理XYZ展开后的Gram、alpha定位MSE。MASK/BLEND渲染遵循付费语义，MASK硬前向，alpha定位项提供梯度，OPAQUE仍保留九字段输出。Gram按层分别归一化再平均，不把其匹配视为完整分布或品质证明。

优化沿用原Adam lr1e-4、weight_decay1e-4。初始8192步分900秒可恢复片段，同一共同权重和输入style联合优化，固定RNG记录已抽样owner/tile/条件，步数不是收敛或极限证据。先合成物理/梯度和小真实全宽资源点测，再实际源拟合，失败保存并定位。GPU5GiB、CPU3GiB、两线程、磁盘底线40GiB，新增G恢复/包/日志2GiB，native导出另按完整既有预算核算。先静态检查，短资格预计180秒/32MiB，第一训练片段最多900秒/256MiB日志及恢复点。

独立NumPy解码只读真实paid包，原生全九字段、负坐标/周期/288相邻交集和共同MLP对拍。对照为同coarse包bilinear9与原生Q16强控制，比较实际完整费用。候选冻结后交独立v3三维连续轨迹，先5/215然后扩至19组，完整同尺寸DISTS仅排序，实际观察再给结论。广泛表达成立后才研究减少coarse条件的必要信息，不能把约8.54裸bpp条件或局部生成成功冒充最终目标。所有BC/Mip/Halo/目标GTX和产品验收仍需真实完成。

源侧环境细节在实现前锁定为seed20261230的四单位随机方向，RGB幅度.2375*U[0,1]、kappa为4/16/64/256，加.05常量项，方向环境上界≤1。8×4维scrambled Sobol同seed，前两维GGX、后两维cosine。joint字段为sRGB3、canonical signed XYZ3、AO/roughness/metallic/Aux，共10维。线性渲染以标准linear-to-sRGB输入VGG，不增加clipping或tone-map。源侧反射训练代理的transmission限制单独记录，完整付费物理语义由独立三维验证承担。

原生导出先5/215点测，其余成员继续独立解码。评价prepare可显式指定这两个冻结组，严格验证实际已解码成员/付费完整包语义，收据标为PARTIAL_NATIVE_POINT_TEST并列全量未覆盖，不要求其余数百MB原生输出先完成才开始点测。默认完整评价仍要求全部60，分批不能冒充整景表达。

### 已完成的直接生成条件准备

同冻结a8b5e257源码的完整prepare已READY，60材质/58唯一源，57个GRID与仅10号实际CONST9。manifest SHA650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689。paid coarse9包180222873B，SHA fc8b9e33ff09ce5112e2bbdd6efe6138369ae6bed0b3b9201db962b09ff4b7e9，对411045888逻辑纹素为3.50759617bpp，含目录1205215B、GRID Zstd179008555B、CONST36B和paid reader9067B。这仍只是宽预算M0条件对照。

离线native cache为23809块，实际容器1562863039B，全部raw块SHA/压缩长度/valid extent与绑定索引在本地all_cache_block_receipts.json，新增完整数据1927443197B。全60 paid-only独立进程六点查询/别名一致，禁止源/cache/Torch访问实际0尝试。最坏有限3×3 tile集合实际bbox于owner207(x224,y480)查询，9 entries、局部压缩500711B、解码663552B，含完整目录及reader冷读1714993B。此目录冷读与客户端效率仍需后续工程设计，不能借有界声明已满足目标性能。

首次17个owner后progress.json原子替换发生Windows拒绝访问，原异常日志保留。同一冻结代码从已提交1280行恢复，未提交尾部重算，已发布owner保持原样，后续448.484秒片段完成全部58。OS PeakWorkingSet1284046848B，CPU2，未OOM或触及配额。未因这次IO失败改算法或重跑全套源验证。真实收据位于g_data_full_v1/full_prepare_accounting.json。

### F32能力边界及新生成器算子证据

共同NTC已实际完成全58源各1331步，共77198步，F32边界SHA753df2055d3213becbbc3cbf11eb24f4b20d5512de3ac0475f97466d53ee6ca3，保护58分片9654552946B。独立付费F32实包2849675058B，SHA21ff2803b2586a5630cd3220d0b997f107b5e834f91016aadbcc76742ecbf4ab，411045888纹素为55.4619353448bpp，含目录4589724B和完整付费decoder。它是宽能力参照，未由训练MSE获得品质证书，不直接进入低率扫描。真实原生/光学及全部60独立对拍在后续收据记录。

新整数随机场真实CPU/C++/WGSL共207040点/70配置的八word全逐位相同，含F32位模式，RTX5060/Vulkan/wgpu0.33.0，逻辑GPU buffers9940176B、1.25秒。14项shader域/资源非法控制全部拒绝。qualified shader SHA c7d56f68e918aea2d800c8cad5f16edf06411f798c7dd774083a62b9e3feb764。CPU原报告未改，失败cast、第一次mismatch及最小动态signed remainder反例全部保留。实际后端对动态(-4097)%4096给4095而division为-1，故shader显式以n-(n/d)*d获得截断余数再floor，数学定义及CPU/C++真值不变。这是后端实现修复，未增加PBR表达或压缩证据。

G原MLP CPU/GPU六层真实调用及九头梯度资格通过，98441共享参数，GPU point/tile误差9.6043e-8、峰allocated3179008B。源侧physics/loss实际F64核心对拍最大6.39e-15，rough0与NoV1e-8镜向端点有效，原生128九头梯度全部finite/nonzero，VGG冻结且source无梯度。CPU最终报告SHA0cd77f0bb11f4fa260b29d89b9bcf041975516fb1d5b8a55b595730823a12f2e。必须保留低采样积分限制，rough .8/NoV .125实际8ray估计.6231434，而独立直接积分.8082661，差约.18512；65536ray估计差约4e-6。该训练代理不构成高精度物理参考，固定少射线误差不能隐藏，也不能签发视觉合格。实际三维全语义评价仍独立执行。

### 真实码流闭环与首次视觉反证

F32实包全部60成员对原训练算子独立对拍已PASS，681.782秒，最大绝对差7.152557373e-7，4976640个288交集浮点值全部相同。全部60原生HWC9实际独立解码完成，输出14797659648B，完整可续展收据位于bootstrapped_f32_native_pilot/native_receipt.json，记录source_access=false、torch_imported=false。最初5/215的冻结pilot副本保持原字节，完整扩展没有修改独立队列引用的副本。

首轮两组光学入口因内存余量拒绝和Blender脚本异常仍返回0而未实际完成，旧GROUP_COMPLETE不采信、没有score或品质结论，failure_receipt及旧源码/日志保留。入口现要求真实Python异常非0及完整唯一帧集合/jobSHA收据。纹理改为64行ImageBuf写入以取消全图中间复制，64²及65×97共138130个全Mip/10字段值逐值0差；实际4K转换峰RSS1723736064B，35.61秒，level0原生逐值验证通过。私有v3轨迹、原生输入、光学物理与Mip规则未改，新队列为bootstrapped_f32_optics_pilot_strip。

root已实际观察该队列group5 frame1原始768² source/candidate，砖缝布局保持，但斑驳磨损与局部明暗结构明显弱化，候选更均匀。记为OBSERVED_VISIBLE_DIFFERENCE，当前F32参照不能认定近乎无损，完整变光/近景继续保留作归因，不进行该候选Q8或低率扫描。该结果不构成表示理论极限，尚未充分收敛的共同求解与属性目标限制须如实区分。新G没有使用这些私有视图/结果拟合。

G按源侧预注册8192个draw运行，CONST9旁路的draw不冒称optimizer update。前2595draw实际2474次update、121次CONST，57非恒定owner和19组均已覆盖；全部逐层诊断无全hidden梯度零，恢复点/优化器/RNG及源码身份冻结。局部alpha探针在owner15的已抽样tile证明clamp后梯度可为零，但该例16个非零source alpha都只有1/255且无点达到MASK cutoff .5，不能从归一化alpha MSE=1判可见失败，当前forward/backward及损失保持原机制。训练事务恢复修复保留各已运行源码/状态，数值轨迹没有重置。

早期1265冻结状态仅打通真实G码流，不签品质。完整G bundle180780564B/3.518450261bpp，manifest SHA b414ad8da8ba6479c545022dd17dea985c6c2ab2e0f0928ab6a04e53a927a0c6；完整同coarse控制180269812B/3.508509726bpp，manifest SHA f658e405e882f03552c02abc864dbbc32834f91ac02f97281fbcc2e1046a0176。二者全60付费元数据一致，G额外模型/输入/代码/头全费510752B。全60每8点与实际checkpoint原MLP对拍，head最大6.519258e-9、最终UNORM9最大5.960464e-8，控制代数0差；负周期/别名与5/215完整288交集均0差。两者各自-B/-I付费目录独立解码、Torch未加载、外部读取尝试为空。仅常量10导出native receipt点测，明确complete_bundle_native=false，其余G原生/品质仍待既定训练完成后验证。

### 联合子单元表示的几何能力预注册

本段在新算子实现及任何源拟合前冻结，当前只授权CPU数学资格。新科学问题是共同生成器一次产生16个相关子单元，并由父状态约束其联合物理自由度，能否同时保留宏观聚合、丰富微结构和有限的层级访问。守恒的DC/detail代数本身不减少信息，新增机制必须来自共同模型生成相关detail及可描述结构。当前pointwise G的品质不是该几何算子资格的前提，二者真实输出独立保留。

首先只证明任意合法16法线簇的表示能力，不能以两个固定方向作最终微结构模型。内部状态为未归一化法线平均b，严格正Z几何域取z_min=1e-4、|b|≤1、b_z≥z_min。单位长度仅施于最终leaf。三层二分把16叶分为8/4/2的7个内部节点，各节点用任意3D proposal v产生子均值b±lambda*v。令V=v·v、B=|b·v|、C=1-b·b。球约束最大lambda采用稳定等价式C/(sqrt(B²+V*C)+B)，再与1及(b_z-z_min)/|v_z|取min；零proposal、单位父均值和零分母分别显式处理。该径向可行化是新构造的一部分，不冒称任意proposal的欧氏最优投影。对每个真实可行内部delta，选v=delta可恢复它。

最后8个二叶节点以n±=b±sqrt(1-|b|²)*d产生单位leaf。d必须垂直b，且其Z幅度满足两叶正Z约束。e1取水平且垂直b的单位向量，垂直父向量采用固定水平轴，e2为其正交补。d的e2系数受(b_z-z_min)/(sqrt(1-|b|²)*|e2_z|)限制，e1系数取两个允许符号与相应平方根。编码允许保留二叶顺序。7个自由delta和8个叶对方向应覆盖给定父均值的29个连续法线自由度，须用任意独立合法leaf簇的逆编码/重建证明，不能只测本生成器自己生成的样本。

七个bounded scalar独立以相同二分结构表示子值p±t*min(p,1-p)，t∈[-1,1]，须证明任意[0,1]叶值在固定真实均值下可重建，含0/1端点。这里包含linear RGB3、AO、roughness、metallic、Aux。该标量构造是基本平均/detail组织，不把它宣称为新压缩算法。Q16独立量化可能把父法线推出可行域，已知(1,1,1)/sqrt3舍入反例必须真实拒绝或明确报告量化偏差，本阶段不以最后normalize掩盖。

资格实现放在centroid_tree.py与centroid_tree_qualification.py，复用成熟NumPy线性代数/归约作独立F64真值。先合成随机单位上半球簇、强各向异性、常量/近单位均值、正Z边界、相同均值不同协方差与roughness二峰。保存全部源叶与聚合的逆编码/重建误差、合法性、29维局部数值秩或退化说明，域外值明确拒绝。另单列native9 F32回转与canonical nz恢复后的实际聚合偏差，不能将几何F64守恒冒称客户端闭合。CPU2、RSS≤1GiB，单资格片段180秒、产物≤32MiB，磁盘底线40GiB，不占GPU、不读私有评价、不源拟合、不扫率。

没有完整生产Mip结论。root64物理10 Q16仅是.0390625裸bpp的量级参照，不含共同模型、目录、例外、Mip和量化可行信息，也不是实费下界。只付root真值时中间16/4状态是生成状态，绝非免费源真值。OIIO十场box、Mapsynth斜率/roughness四次矩、S3原始二阶矩是不同消费路径，实际同M0的完整生产Mip/LEAN及更高层访问均须另有真实闭合和全费证据。当前不更改任何生产ABI、Mip或Judge。几何资格成功后仍须另锁定共同G训练、真实包与独立视觉，不能由约束正确签发表达或压缩突破。

### 8192冻结与联合几何资格实测

原G已按既定协议完成8192draws，实际7789次optimizer更新、403次CONST旁路，57非恒定owner最少29次更新，19组/60绑定均已抽样。五片段训练计时合计4239.157秒，初始化另计，峰GPU allocated690436608B/reserved880803840B、采样RSS1894592512B，6568条逐层诊断无全hidden梯度零。最终frozen_step_8192.pt为1363887B，SHA45ff9877b9574f1bd724c1a9a51a2fe4a309d782f4abceb35858887705d64a32。

最终g_paid_step8192_v1付费包仍为180780564B，manifest SHA27a9bef9ec177ce7fc41a8713e55d46a968b1f70ac39b858343aba404a8c7503。全60实际模型/独立NumPy/paid-only隔离数值链已完成45.125秒，报告在g_actual_step8192_qualification_v1/qualification.json，未由此签品质。当前只做5/215原生pilot后进入私有三维，未提前生成全60巨大G原生证据。

NTC和同coarse控制的两组各8对真实768² A/B已完成，所有16张source图路径/SHA相同。官方整图DISTS均值分别为group5 .192209/.156457，group215 .085149/.059199，仅作同视况诊断排序。root实际观察控制group5帧1/7、group215帧5，宏观布局保留但孔洞、刮抹起伏和细金属纹明显平滑，同样非近乎无损；其余帧未冒称审阅。NTC金属group215帧1全物体主要高光相近，帧5近景却出现更密更强颗粒高光，不能用概览签近乎无损。独立图/结果没有回流G拟合。

新centroid几何资格最终271个簇，包含256个独立半球样本及解析边界/微倾斜族，0.406秒、OS peak42172416B，报告SHA63c4c7cf475a09b50ae3b4e7e57e65e84fd7fa5a3923707b5b14fdabf08d6cab。一般域逆重建最大2.320366e-14、48×29差分Jacobian实rank29、二叉聚合误差6.661338e-16、scalar逆误差9.992007e-16。巨大有限proposal与非法球外root等分支均真实覆盖。该几何构造保留了可行16法线簇的29个连续自由度，没有把整个微结构固定为一对方向。

必须保留精度限定。1e-8微倾斜受F64消减重建1.490116e-8，最大差4.901161e-9；限定对称族中F32父XYZ从1e-4倾斜起把长度舍入1而锁死微方差，单独Q16 Z和独立Q16 radius也分别出现已记录的精度丢失。native9 F32回转后root normal最坏漂移1.08105468e-4、scalar最大4.2092865e-8，未获得客户端或生产Mip闭合。源码/原始叶/逆参数/Jacobian与精度反例均按SHA保留。本结果仅是新联合表示的数学表达资格，尚无训练后的PBR能力和压缩结论。

8192冻结后的源侧求解诊断先固定全部57非恒定owner各一张原生128 tile。tile索引为SHA256(source_sha字符串+固定字符串g-source-diagnostic-v1)前16 hex转整数，对该owner合法tile总数取mod，先存选择清单及SHA，再计算。仅比较同paid coarse控制与冻结8192在三个既有公共NoV上的五项原训练目标，同时记录raw head与相对coarse的九场/物理XYZ残差标准差、源可见MASK支持及该tile是否曾被训练抽样。不读取私有镜头/图/DISTS，不拟合或改变模型，不把这些诊断当品质门或泛化成绩。CPU2/GPU经gpu_lock，GPU≤2GiB、RSS≤3GiB、单片180秒可按owner恢复、输出≤32MiB。该同步诊断用于区分优化/目标/表达问题，实际三维仍独立裁决。

### 当前pointwise G终判及下一状态机制

8192实包已完成5/215独立native9，905969920B，CPU参考解码2694.985秒。两组各八对实际768²连续光学完成，源路径/SHA与同coarse控制完全相同。root实际观察5的1/5/7帧、215的5/7帧，前者出现粗条带高光及孔洞/刮抹平滑，后者细金属纹和卷纹轮廓仍模糊，两组均ROOT_OBSERVED_NOT_NEAR_LOSSLESS。G官方整图DISTS均值.155428/.062111，对照.156457/.059199，没有足够新增品质证据。reviewed summary SHA81bf324d626fbbe8c26403d2c779a02db27d0210b19b50f96272f7bf0aea51b0，包/原图/源码/旧未审收据原样保留。停止此实例扩全60、低率与重复训练，不从该实例推导理论容量。这里3.518450bpp始终是19闭组/60材质/411045888纹素的研究cohort，完整Bistro为254材质/1050988544纹素，未宣称完成其新G编码。

源侧独立诊断57/57完成66.860秒，summary SHA35e1b1324941b831f352efe3640a3ed90a02de7e9c93b2a2c8c2ac8259ad20c4。公共NoV1/.5/.125原目标均下降，但macro9由.000199876升至.002183940，joint Gram由.000716554升至.004657532。G相对coarse的XYZ残差std均值[.00323348,.01088305,.00565520]，source对应[.06580541,.07399299,.04006639]，同时rough/metal出现额外变化。该源证据说明目标权衡与微结构不足，不是全hidden坍缩，也不证明收敛或容量极限。已有全源baseline审计确认owner5的roughness全图恒为.0399999991、metallic=0、AO=1、Aux=1；这些可由付费符号常量忠实保留，无须让生成器改变它们。

下一机制预注册先只做数值状态资格，不立即源拟合。以显式方向u和离散度sigma替代依赖1-|mean|²恢复微方差，编码为u3+sigma共4个F32，16B，额外信息实际计费，不视为免费统计。源sigma以独立单位leaf的中心化方差稳定求得，C=sigma²、r=sqrt(1-C)、b=r*normalize(u)。C在构造过程中单独保留，绝不从舍入后的b长度重新估计。该改变旨在防止FP32把接近单位父均值舍入为1后错误消除细节。

内部proposal在u的正交框架内表示为三个分量。球约束B直接用r*|a_parallel|，避免近切向dot消减；子预算按C_left/right=C-|delta|²∓2*r*delta_parallel更新，再得到子sigma和方向。最终法线对半幅直接用sigma，不再sqrt(1-|b|²)。有限巨大proposal先尺度归一以免平方溢出，常量sigma0是合法零自由度。该F32状态只要求明确保留分散信息，须单列实际球/正Z误差、父聚合误差及native9回转误差，不能把它自动称精确生产Mip。

仅新增centroid_dispersion.py与centroid_dispersion_qualification.py，成熟NumPy/Torch基本归约和原已资格centroid几何作独立参照。复测同271簇、一般域29自由度及1e-2..1e-8微倾斜，分别比较F64真值、原F32 mean-only与新4F32状态，保存所有实际结果，不隐藏倾斜背景下native9本身的精度限制。CPU2、RSS≤1GiB、180秒、输出≤32MiB，不读私有评价，不训练、不GPU、不扫描码率。后续真实联合场还需把确实恒定的原生标量作为付费常量路由，并重新锁定源数据/模型/码流协议，不能以调整原G损失权重的重复试验代替新表示。

### 显式预算状态的反证与原子联合球面坐标机制

6c526f9登记的4F32方案在执行前的独立审阅即发现高离散端点反证。上半球环z=1e-4的sigma舍入为F32的1，反推r变0。即使增加独立r为5F32，内部预算相减仍有信息碰撞。前8法线取(+.3,±epsilon,c)，后8取(-.3,±epsilon,c)，c=sqrt(.91-epsilon²)。epsilon=0、1e-4、1e-6、1e-8时，root u3+r+sigma与第一delta的F32字节相同，子C计算均0，而真实子方差不同。保留原方案为数值状态反证，不实现以增加一个根字段冒称修复的训练或低率扫描。下面资格将把这些解析反例实际保存。

新原子机制改在法线球面的有界立体投影坐标组织完整16子单元。对单位正Z法线定义p=n.xy/(1+n.z)，反函数n=(2p.x,2p.y,1-|p|²)/(1+|p|²)。每个全局锚定4×4原子组显式付费root m=mean(p)两字段和sigma=sqrt(mean(|p-m|²))一字段，F32共12B。sigma用独立中心化归约取得，不从根长度或上层预算相减。源sigma>0时有q=(p-m)/sigma的完整逆。给定m和sigma的一般域有29个连续自由度，三项冗余仅为32维q的平移和统一缩放。此处固定的是p均值和RMS，XYZ均值及生产物理矩另行真实验证。

共同生成器将联合产生16×2原始q。先max-abs尺度保护、减16叶均值和RMS标准化，再令d=sigma*q。用唯一lambda∈[0,1]同时收缩所有d使m+lambda*d在单位盘内。每叶a=d·d、b=m·d、c=1-|m|²；正根在b≥0时用c/(sqrt(b²+a*c)+b)，b<0时用(sqrt(b²+a*c)-b)/a，a=0不限制。取所有有效正根与1的最小值。记录实际lambda和实际RMS=lambda*sigma，不把缩减前预算冒充输出离散度。sigma=0是合法常量；sigma>0而q常量必须显式拒绝，不能静默清零。盘外m、非有限值及溢出必须明示。

源逆本身在实数中可行且lambda=1。F32闭盘边界仍存在反证，p=(cos epsilon,±sin epsilon)在epsilon=1e-4时m.x舍入1导致lambda0，必须保存。实际canonical源由原signed XY及sqrt(max(1e-8,1-|XY|²))后完整归一化产生，因XY在[-1,1]而在该盘边界有正余量。资格将分别报告实际可达域、一般半球与闭盘边界，不能借边界反例否定真实源，也不能以真实域通过宣称整个闭盘精确。native9输出的F32 XY及后续nz恢复误差与直接source→native9-F32对照同时记录。

本次仅实现stereographic_joint.py及stereographic_joint_qualification.py。先复用独立271簇，再加入倾斜背景上1e-2至1e-8微起伏、近水平高离散、全常量、极大有限q、盘外m和非有限分支。保存源叶、root、逆q、lambda、F32/F64误差、有限差分29秩及direct-native/new-native差异，明确生成状态不等于真实源Mip。CPU2、RSS≤1GiB、180秒、证据≤32MiB，无GPU、无拟合、无私有评价。原centroid F64代码与结果保留，实际细节不再依赖层间C相减。

全源字段常量路线仅复用既有baseline全源min/max审计SHA365e4dd320c66e8cc2e5e42f45a25647e007e299bc83acbfc74f50a3f8a4f977，不重扫14GB源。已核验60行源SHA/shape与source、G及coarse四方相同，58owner/390074368唯一纹素，60绑定/411045888逻辑纹素。AO全部为1，metal整图常量覆盖297799680逻辑纹素，Aux恒1覆盖352325632，RGB整图常量覆盖54530048；两轴normal同时恒定仅10/43，全部9恒定仅10。新增joint_constants.py把这些状态写成显式真实付费的owner目录、8bit字段mask与原native F32常量，独立解析及核对audit元数据。190个F32值760B，58mask58B，owner/offset/绑定/语义/代码另计，不把818B裸字段算压缩成果。无任何逐材质权重，常量不会由新G改变。

数值资格成立后立即进入真实联合九字段机制的源样本及共同模型能力，不继续追求FP32精确XYZ聚合定理。下一实际源拟合仍须在本记录锁定具体模型、全部源覆盖、独立付费包及资源，并在看新候选之前冻结另版私有研究轨迹。完整Bistro与cohort费用分别命名。旧G汇总的范围补充在scope_erratum_cohort_20261230.json，SHAf9e529a9a197b2459f7d67530cfd47631608dcf8c7edcde98f8a7143500c03af，原证据数值保留。

### 联合九字段的真实源条件与能力点测预注册

新几何仅在实际资格支持canonical可达域后接入原生源。首先在全部58owner各一张128原生cache tile上做source→root/shape→独立逆的能力点测，60绑定与全部19组必须列全。选择固定沿既有g-source-diagnostic-v1的source SHA哈希规则，源10号实际CONST9由其已付费常量独立核对。使用manifest SHA650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689的只读无损cache，逐个实际块SHA由原NativeCacheReader复核。该cache的normal UNORM F32是先前声明的canonical源侧目标，不冒称原raw XY字节或原作者真值；动态评价依旧对照完整原始源。源tile不重采样，4×4原子组固定全局锚定、16叶row-major，边界使用已有周期语义。

joint_source.py明确产生每原子组root10。先从cache的UNORM XY恢复signed XY及现canonical XYZ，再用新立体投影取得m2、sigma1。其余七字段按linear RGB3、AO、roughness、metallic、Aux组织，F64 area归约后F32存储。标量shape以原centroid_tree的15×7 bounded分裂作为能力真值，normal shape为32个centered/RMS标准化坐标。检查实际原生F32重建与直接cache→native9之间的误差、常量逐值一致、source sigma/实际lambda/RMS、所有16叶与端点/退化。保存最坏项及逐owner统计、选样与源码SHA，不把源shape真值当免费生成结果或付费共享模型。

此能力点测只读取约34MiB实际原生tile，不扫14GB源。CPU2、RSS≤1GiB、180秒、证据≤32MiB，无GPU/拟合/私有视图。若失败先定位原语/语义，不立即训练。通过后按同一源转换准备全部cohort的真实root10条件，复用原Container/Payload的成熟Zstd与显式重启索引。每128原生tile对应一个32×32×10 F32独立entry，按owner单容器、60绑定统一目录，常量全付费；raw条件为975185920B，按411045888逻辑纹素为18.979638bpp量级，实际压缩、头、索引、reader、语义及常量代码另计。此为宽容量条件，并非最终目标或收益。

完整准备可恢复，逐owner原子发布，复用既有source/cache索引不重复制作原生cache；每entry原始SHA与压缩长度进目录，读取与写入分账。预期2–8分钟，CPU2/RSS≤2GiB、单片600秒、总新增≤2GiB、磁盘保留40GiB，遇资源不足保存后安全退出。运行前静态检查与两owner实际点测，完整准备属本连续研究授权。后续共同模型训练仍单独冻结具体配置与实际时间/写盘预算。

### 联合球面坐标与实际源能力结果

45504d9几何资格592簇实际完成0.625秒，峰工作集46383104B、输出2433808B。原271、canonical303及两类倾斜14簇的F32 lambda均1，canonical逆XYZ最大F64为4.89517e-16、F32为2.11024e-7，48×32差分Jacobian实rank29。闭盘切向和倾斜背景1e-8坐标加法丢失仍保留，不推论完美浮点域。完整报告SHA1fde8bce35e34f8f0e549a61faa2d1b24891e4ee2ceccc0e3ea0481ed65a9382，原4/5F32预算碰撞真实叶和字节证据SHA986a5842633167735d26980487ba9493206086ba039f3462785db44291c67e34。

22c3243实际源能力先10/215点测0.25秒，再全58owner、60绑定、19组完成5.656秒，报告SHA b9796d4602f9a1082bb42c7c53a105db4c366345d04504dc5a935895ed7cefc8。全59392个4×4原子组的非零sigma均未清零、lambda均1，normal几何XYZ误差最大2.51457e-7，native9其他七字段最大4.17233e-7。所有实际选中cache块按原始SHA复核，batched scalar与已资格原单簇源码逐值相同。样本为每owner一张128tile，64²常量10按cache周期重复，采样计数含padding，不冒称遍历全部源像素。

native9路径仍须保留实际数值限制。new-native恢复XYZ相对同源最大2.81789e-4，direct-native最大2.02656e-4，属于输出XY与nz恢复的数值条件，不能称生产Mip闭合。此为source shape全部显式给定的逆能力，并非共同G已学会、视觉近乎无损或任何净压缩收益。下一步继续真实付费条件与共同模型，停止重复几何数值变体。原始raw条件975185920B的精确cohort率为18.9796020049bpp，更正上段18.979638的算术近似。

另版私有研究视图v4在新joint候选前已冻结，inputs SHA7e8c66118396e835fb54370a53937ffe562d016778c085cbf9e318870d04e0ab，freeze receipt SHAf9ad05189568c126ad0824c370c7d32548d10d4e3ab889161b273583889ad25e。首批5/215、19闭组代表计划8帧，源60绑定身份范围相同，暂未渲染/审阅。私有视图、seed与结果仅由独立评价端和root保管。

### 首个真实联合共同模型能力协议

本段在joint模型实现与源拟合前冻结。科学假设为付费root10约束法线立体投影离散度与七标量均值，再由一个真正共享的生成器联合产生完整16子单元，能够保留此前pointwise G缺失的多物理微结构，同时消除更改整图真实常量的目标漏洞。源逆资格仅证明自由度，实际共同模型是否学会及三维品质仍待独立判定。初始条件是实际stride4 root10宽容量控制，未付中间统计或源shape不得供解码使用；未来扩大原子覆盖或减少root费用另锁证据，不从当前条件外推终局率。

模型复用已有MIT Henzler原MLP类及相同compatibility适配，唯一场景共同250→256×4→137，296841参数/F32裸1187364B。输入顺序为付费style64、既资格周期noise96、3×3 root10上下文90。noise的原生整数锚点固定为每组左上native坐标4*(cell_x,cell_y)，八octave/三seed与Q4矩阵语义完全沿用原stable_noise，不新造随机算法。没有单pixel phase输入，137头共同产生normal raw q32与七标量binary splits105，16叶row-major。normal按已资格center/RMS/单lambda构造，scalar用tanh后执行原15节点bounded split，完整linear RGB映射sRGB后再以paid原native F32常量精确覆盖。恒定AO等未激活头的零梯度属明确旁路，不签成全部头已训练。

所有57非全恒定owner共享同一全部网络；每owner仅64F32 style、8×2×2 i16矩阵、24u32 seed共416B，值作为输入而非网络/adapter/权重。初始矩阵16I、seed固定，style沿作者uniform[-1,1]。本轮矩阵和seed不优化，只有共同MLP与style输入按源目标拟合。全部60绑定与唯一58源语义保留，owner10只走已核实CONST9并明确不计optimizer update，别名仅按SHA/shape精确共享。

训练目标严格复用原GSourceLoss的五项、归一化、权重和三个公共NoV，避免一面改表示一面换目标掩盖归因。公共8GGX/8cosine采样代理的既知误差继续成立，无emissive/refraction拟合主张，独立动态评价保留完整语义。新decoder的显式sigma与scalar DC改变可行解空间，不能据下降的proxy自动签品质。额外逐draw记录真实lambda分布、实际输出p RMS/预算、跨4×4相邻边的源/候选连续统计、normal32/scalar105和共享trunk/style梯度，source字段常量覆盖必须逐值一致。该记录只诊断源求解，不新增视觉门。

先做无源随机/边界及实际两owner一tile的Torch/NumPy forward、独立原几何/scalar对拍、有限梯度与资源点测，禁止用点测checkpoint当训练成果。NumPy解码的dense采用明确禁止BLAS路径选择的einsum optimize=False，检查同一全局组在不同chunk/邻页中的自Halo逐值相同；若不一致先修数值实现，不能引用先前失败G的解码器签新资格。任何实际运行都记录执行源码SHA，运行后的代码修订不覆盖旧证据。

首实际训练固定8192次optimizer update、原生128tile；每轮57owner随机排列且各一次，保证每owner至少143次更新，每draw从其完整原生tile索引随机选取，不按私有视图、DISTS或最终评价采样。seed20261230，原torch.optim.Adam(lr=1e-4,weight_decay=1e-4)，全部样本身份、view、loss和RNG进恢复证据，不把字数或步数当收敛极限。checkpoint每64updates及片段边界原子保存共同模型/owner数据/optimizer/NumPy/Torch RNG/采样位置，恢复检查源码和输入身份及已提交日志，保留未提交尾日志。每片最多300秒，可自动在同一冻结配置上续至预算完成；至少保留initial、latest、previous及最终不可变状态，预计保留<32MiB，累计恢复写入<2GiB。

运行前按实际一点预估时长，CPU2、gpu_lock独占、开发RTX5060预算5GiB/RSS3GiB、磁盘保留40GiB；条件准备与拟合总新增不超过4GiB，原生pilot及真实三维另行计量。代码在joint_model.py、joint_model_qualification.py及joint_train.py，沿用现有第三方、无需新依赖。资源失败安全保存后诊断，可恢复问题不终止整个授权任务。8192边界冻结全部付费model/owner inputs/root10/constants/metadata/reader/必要代码与许可，独立NumPy付费目录解码，不允许调用训练cache、Torch、源或离线model checkpoint。

首份完整cohort付费包就绪后全部60成员做独立数值及288重叠对拍，先5/215原生导出并以v4私有输入开展真实动态A/B。仅实际观察支持的能力信号才扩展19组，不以代理分数或source逆参考替代。真实明显失败则以源侧诊断区别表达/求解/目标，不机械重复同机制；当前没有任何新联合模型品质或压缩通过结论。完整BC/Mip/Halo、C++/WGSL、目标1650Ti及最终Bistro全费仍待实际后续验证。

### 联合共同模型实现与数值点测

296841参数的原类250→256×4→137已实现，使用原Henzler默认初始化；纯NumPy运行时算术独立放在joint_numpy.py以避免Torch依赖。CPU资格4.921秒、报告SHA56fb2b63b3d967f8d80c9c2c52b8f28f0a657d7f78bcb5642b1bbd74f2dbcb0b；GPU资格1.75秒、SHAac793b9cf07f0c4dff9fe5bd7c8ed8f365fe2b3094064cc368f0d69fea08245a。原MLP与NumPy最大差7.45058e-8，独立geometry单簇对拍0差、scalar最大3.17852e-7，完整5/215两张原生tile Torch/NumPy最多2.38419e-7。正常及sigma0路径全部梯度有限，normal32与scalar105实际非零。这里只对输出算术求随机target梯度，无源优化器更新。

NumPy原2051行、13分块及非连续抽行的head逐位相同，完整native与288/paid-only资格仍待后续实际码流。5/215最终native常量逐值一致；未拟合初始shape的lambda均值分别.987526/.999895，最小.55305/.89266，预算收缩如实保留。小模型CUDA峰allocated18552832B、RSS1627156480B，不包含VGG训练工作集，也不是目标卡生产峰值。后续训练仍需真实五项loss资源点测。

常量binary实际1472B，包含header16、58×12目录696、190F32值760，SHA45f36296db61488c82cd0f9512282d0fb833955be2cd546e9b9f112d7ee334e0。完整独立常量bundle77304B含60绑定和全部必要reader源码，收据SHAcc022db0807b3970f79a2cbfb72d0dbf732c1c9abdb933b93e1a4bc4b8d05e27。零NumPy/Torch的-B/-I独立解析已验证源审计对应值，未读取或重哈希源数组。此为新表示的精确状态路由，不宣称同品质整景压缩收益。

### 全cohort付费条件与实际训练资源

root10全58owner/60绑定准备完成，manifest SHA433cb86faf46812419f3ab027fbb0de49c397ecbe12c8b3971b4882d37933fb4，439399188B/411045888逻辑纹素为8.5518274398bpp。压缩payload433299471B、owner目录6029885B、完整paid runtime22333B及manifest47499B精确相加。57GRID+1CONST10，23809entries，全部输入cache raw块SHA实际检查，新码流逐条独立Zstd解压0差；raw rootentry975175720B，较原全网格预估少10200B来自64²恒定10以单10F32代替256个重复root。完整prepare121.828秒加pilot3.516秒，采样峰RSS43208704B，新增约440MB，未复制原生cache或产生万级小文件。

source root/context对原算法逐值相同，全60元数据、aliases、负周期及完整288相邻交集0差。paid-only资格0.843秒、RSS102305792B，报告SHA27b78e9fdfe95a77034100951bbd5ab5484aefa8544117260cf31a99c72f7ef7，Torch未加载且unpaid_attempts为空。目录枚举并真实重放的最坏288在owner207(127,639)，16entries、压缩444749B/raw655360B，含owner目录259006B、manifest47499B及code22333B的冷读773587B。参考Reader直接重复返回每native pixel的context90会占29.86MB CPU数组；新joint decoder需先去重全局4×4组并按≤1024组分批，生产GPU24MiB仍须真实测量。

joint_train源4a292a7aefd8083cc96138e8ebfb96141195c05df3493af2cbe39c63f0959629已完成5/43真实五项loss/backward资源点测，报告SHA4b147f343d1293fff442114e61efc8acf728d3367b96446d52063999c4d8aa28。整个进程6.27秒、段1.297秒，5冷首步1.171秒、43热步.110秒，峰GPUallocated629796864/reserved799014912B、RSS约1.919GB，所有实际梯度有限、常量逐值相同、模型和owner fingerprint未变且optimizer step0。43全部sigma0，normal头梯度0为精确旁路，scalar梯度有限；5有效normal/scalar头均非零，实际lambda/RMS缩减已存，不用预算sigma冒称全部输出达到同值。

随后按原9b89547配置启动8192真实更新，每片300秒、外层timeout420秒，先按点测估计15–30分钟并以日志修正。CPU2与gpu_lock、不强杀外部进程、累计checkpoint写入上限2GiB，保留initial/latest/previous/frozen，全部RNG和57owner permutation/cursor入状态。增加只观察post-ReLU的57×4×256 Bool activation support表，实测同一隐藏unit跨owner使用情况，观察不改变forward。模型源49ee793及loss身份保持冻结。训练完成不等于三维品质通过。

真实包schema锁定OEG_JOINT16_BUNDLE_V1。conditions/manifest.json及其全部必要文件、constants.bin、单model.npz、付费joint_decode/joint_numpy/joint_constants/stable_noise源码和上游许可、全部60语义统一计入files和实际总长。模型仅十个共同tensor与57组输入数据，不允许多余材质神经tensor。cohort_bpp与full_Bistro_encoded=false显式并存。可在initial状态先做完整source-free管线数值资格以提前捕捉接口错误，初始包不进私有光学、也不当能力或压缩结果，实际品质只评价冻结后的8192候选。

### 初始真实码流独立闭环

initial.pt实际1341263B，step0完整paid bundle440792242B/8.578939819cohort bpp，manifest SHA7c330e0b3fbbc066e494ddbbe541827aed2930bc468b6141463186d4b010d019。包含完整60条件、58owner目录、十个共同tensor、57组输入、常量、全部必要源码和许可。其pipeline数值资格26.860秒、CPU2、总证据234513B，报告SHA797a38873f281f682e309613cdf742b5a12207bbc61d55582ae93498225147d2。全60实际feature250逐值相同，head最大6.70552e-8、native9最大4.76837e-7，常量F32 bits相同，aliases/请求换序/两组288交集均零差。四次实际page各16entries，cold_total最大2075283B。

首跑在NumPy unique的延迟模块导入处被严格外部open审计拒绝，原stdout/stderr与资格源码已保留。只在资格child审计前预载通用NumPy依赖并增加stderr保留，paid decoder/包/model/math/conditions没有变化。修后60行isolated child均Torch未加载、unpaid_attempts为空，64²全恒定native收据完成。该预载未提供任何场景数据或源读取权限。最终资格源码SHA9fc915fe4c607b7c218286fed715f2e091679df667b1c06e3a52f117465213a0，paid decoder SHA41d809219d7b2d9e157dee94b19561221c3ae94e10025021d74b023ec4a4f1c3。最终8192包仍须重新实际对拍，不能用step0资格代签。

研究评价入口仅增加新paid schema的费用与语义读取分支。真实initial joint包及旧coarse控制各全60行对冻结source metadata比较均0差，分别核真实文件440792242/180269812B；未运行光学或改变私有v4。optics.py实际SHA仍e405897d775c7bb72effecb748e296dacc5a3d60ed0fe9fa07f052a19cf6ac95，新schema不改变物理转换/Mip/渲染规则。

### 联合模型冻结后的源侧同点诊断预注册

在8192训练终点及任何新v4候选观察之前，冻结initial与最终共同模型的源侧对照，用于辨别目标/求解与结构信息问题。只读旧g-source-diagnostic-v1规则锁定的57个原生128tile选择，其源身份/索引不因新模型结果改变。实际source shape、root10、元数据和常量沿既有正式包，全部样本为合法编译输入，可能被本轮训练抽样，不声称blind或跨场泛化。只对照step0与frozen8192，不做参数拟合或按诊断挑选输出。

joint_source_diagnostic.py忠实复用当前共同model、root/context/noise输入、原GSourceLoss及三个公共NoV，逐owner记录五项实际损失、normal q的RMS尺度、生成前sigma/实际lambda与实际p RMS、打包native9消费后的XYZ均值/离散度与相同直接源回转、七标量的4×4均值偏差、原生常量F32相等及跨4×4边界统计。完整源与同源reference不变，所有数值只供解释，不能用proxy签发或否决视觉。单位及付费状态与训练完全相同，未付source shape不得成为模型输入。

CPU2、gpu_lock、GPU≤2GiB/RSS≤3GiB，单段180秒可按owner恢复、产物≤32MiB，不读私有镜头/图/DISTS/Judge。该诊断与独立原生导出/三维队列可分别在资源许可下推进，不能阻塞实际光学等待研究报告，也不以固定8192步冒充收敛极限。若source信号支持进一步求解，须记录有据的续训配置；普通负证继续本质不同方向，原失败如实保留。

### 联合共同场8192完成与光学终判

9b89547预算完整执行8192次optimizer update，57owner精确41×144+16×143，59个非恒定binding实际参与，60个源绑定含CONST10完整声明。冻结state3803325B，SHAca1ec14c046a3b643a15b1aec2449bc66b9fb701d4241089de1428b5267647bb；四段1056.298秒，单步中位.125秒，GPU峰allocated632230912/reserved801112064B，RSS2180722688B。133次checkpoint写入503378115B，另final副本3803325B，保留目录35960999B；没有失败或跳owner。14源码SHA、日志8192条与owner计数最终CPU核对一致。共同隐藏四层在至少两个owner激活的unit为[256,256,256,253]，没有全hidden坍缩。

最终paid bundle440792254B/411045888cohort纹素为8.57894005255bpp，manifest SHAff27dc276f06ca0dcd0be5b14505fee6b640faa77d17633d767cd75453dc36ce。最终实际全60/58数值资格22.625秒，报告SHAdfdca4ddda126fb465f27f4ca12e21dec2aaef1a73725ec2d266f55b3c62c7c6；feature250逐值相同，head最大5.96046e-8/native9最大2.38419e-7、两组288重叠0差、隔离Torch未载及unpaid_attempts为空。原生5/215完整独立导出905969920B/226.234秒，非完整Bistro或全60原生导出。

v4两组各8对完整768²动态光学已完成，5/215渲染428.750/211.640秒，DISTS评分42.344/38.125秒、均值.097077/.051380，只在本v4视况内记录。root已实际观察5的1/5/7与215的5/7完整原图，其中原生近景显示明确可见差异，两组均ROOT_OBSERVED_NOT_NEAR_LOSSLESS。详细私有图/观察由独立评价端保管，reviewed summary SHAd7ffcaa822e74809dd15e02cf955bb781ba6cbcd0ca5b61433da26611ebf6148。当前实例停止扩19、低率及机械续训，未推导理论容量或收敛极限。派生pilot1867721483B，加paid包共2308513737B、约2.15GiB，sourceTX新增0；本轮自有进程均已结束。

### 已冻结的源侧归因结果

73335ad源对照57/57完成29.687秒，selection SHA0c184130217cabf2d9a8dcf7316e929c1e7fefe9aee599810e183dc0ffffc50c，summary SHA9adfbd7b18199f90c96926eaaf059212b0c776bc53038072c84b8614a542ee92。GPUallocated445955072/reserved748683264B，RSS1591361536B，754420B输出；模型/owner指纹前后相同，无优化或私有图读取。24选中tile曾被joint8192抽样，只是合法源编译诊断。

等owner原目标NoV1/.5/.125从4.424013/4.560797/11.576298降至.597215/.697092/.834928，RGBGram3.247049→.343042，但macro9从8.21999e-6升至9.28932e-6，jointGram9.41318e-6→1.32220e-5。54450正sigma组的实际/预算RMS比等owner均值.9974246，480组lambda<1、最小.201906；常量native F32 mismatch0，七标量4×4 DC在native前/后误差最多1.19209e-7/1.13435e-7。总体方差不足已获机制级改善，但方向和空间联合关系仍未得到充分约束。

实际native XYZ组内std的source等owner均值[.052751,.059884,.018708]，final[.048179,.066822,.016833]。源跨4×4边界RMS[.078825,.086850,.036484]，final[.127142,.142891,.058603]，对应内域源[.074741,.082706,.034285]/final[.089097,.119961,.037209]。这些源证据表明仅守住总RMS与scalar DC不足以保证方向与空间组织，不能以原五项目标下降证明真实品质。此诊断在新私有观察之前冻结，不由最终图像反向挑样。

### 完整联合patch分布的成熟原版资格预注册

本次预注册先执行信息目标及原版算子资格，结果用于自主锁定下一实际拟合的机制与配置，常规研究继续依据用户连续授权推进。原五项VGG/低阶Gram目标在两种表达中均未建立真实品质。考察有序完整physical joint10 patch的经验分布能否保留被原目标弱约束的方向、跨通道对应与跨4×4空间关系。生成器容量、长程结构与最终架构仍由后续真实源证据决定。

使用GeomLoss v0.2.6原tensorized balanced debiased Sinkhorn，维护者commit5804ca57f84bd95226efd1d44929022deb9cd23a、MIT。POT0.9.7.post1 commit9932112dbb0c985f3e57e38977ecc44c02f5ffc0、MIT，作为独立log-domain耦合参照。先在本仓venv安装精确版本、记录实际发行包与维护者源码/许可/差异，不安装PyKeOps或替换成熟分支。runtime不需要这些离线loss库；任何后续生成器/模型/条件照实际全费。新增原入口及资格在joint_patch_loss_qualification.py，依赖和来源登记后运行。

先用两个等权原子的闭式耦合做独立F64真值。cost为原p2的半平方欧氏距离，epsilon=.04和.49，t=.5*sigmoid(-(C00+C11-C01-C10)/(2epsilon))。完整primal采用同一KL参考a⊗b并扣自项，不能把POT sinkhorn2的线性cost当GeomLoss去偏含熵目标。核对原POT log分支coupling/marginals、原GeomLoss值与一阶envelope梯度、F64有限差分、F32偏差、自比较、点集排列、重复点与相同原子退化。原版停止梯度/最终更新行为及有限迭代误差必须照报，不把近似梯度冒称任意输入精确。资格固定scaling=.99、reach=None、backend=tensorized；p2 blur=sqrt(epsilon)。

信息资格使用独立合成physical9/10字段，normal单位正Z、线性RGB及AO/rough/metal/Aux合法。比较同分布独立随机相位与同field另一patch集的有限采样基线，再考察保留边缘分布/normal RMS协方差的空间重排、normal与rough/RGB的对应打乱、每4×4统计相同但跨组连接不同的period4构造。完整patch按固定空间顺序展平，不做Gram/低维投影。包含1/2/4/8/16原生patch尺寸和所有16起点相位，N=256、phase均衡16/phase；除每字段固定可逆单位缩放与除sqrt(patch面积×10)外不缩图。先分别报告各尺寸和相位的值/梯度及有限采样偏差，不以某合成分数为真实视觉门，不因高维原始patch OT失配而继续盲扫超参。资格blur=.1是标准化字段RMS单位的十分之一，固定不按结果改；scaling=.99与二原子一致。

需要特别核验高维经验OT对合法随机相位的有限样本偏差，不能因为保留完整向量就默认等于适合本任务的感知目标。若合法同分布变换与已知空间错误不能形成可解释区别，先限定当前目标适用范围并改变信息或求解假设，不以代理实验冒称材质能力。只读公开源侧条件，不读新旧私有图、Judge或DISTS，未使用真实源拟合。CPU2、GPU经gpu_lock≤2GiB/RSS3GiB，单段180秒、总输出含精确依赖cache≤256MiB、磁盘≥40GiB；先静态/CPU独立真值，再GPU实际256×2560资源点测。无云CU，无大型下载或外部进程终止。

执行前明确单位缩放。每个合成case先只从其source A完整字段计算每轴F64标准差，严格常量轴以逐值相同判定并用scale1，其余轴用source标准差的倒数。该十轴对角矩阵在任何alternative值计算前保存到选择收据，同一case全部A/B与控制使用相同矩阵，source/candidate不用各自标准化。源合成非恒定轴的幅度显式为正常有限范围，不在资格中另扫方差floor。展平后统一除sqrt(10×面积)，使blur=.1表示该source标准差单位的十分之一。此可逆source条件单位只定义当前算子/信息资格，实际材质拟合的归一化与预算仍需另锁。

原版CPU点测先保留两项实际限定。全零重复原子的auto diameter=None在原epsilon_schedule遇log(0)并抛ValueError；POT纯fixed-epsilon .04在100000次log迭代后仍有约5.38e-7边际残差，未达已设1e-13收敛精度，不能宣称该参照已收敛。对应GeomLoss两原子F64值/gradient与独立closed/finite difference仍吻合，原失败源码与日志继续保留。

接续资格只通过原SamplesLoss已公开的diameter参数覆盖全零原子分支，不修改原库或填写假零。追加固定diameter=2的两原子完整重放，覆盖原auto分支与新explicit-positive分支各自真实状态；2是本两原子坐标集预定已知直径上界。完整信息cases保持原已冻结参数，实际动态直径和epsilon_schedule记录，若出现新退化照实留证。POT .04有限迭代偏差保留，不盲增迭代预算来签收敛。

### 原版完整patch算子资格与适用边界

精确GeomLoss0.2.6/POT0.9.7.post1已在venv安装，GeomLoss五主源码及MIT与5804ca57逐byte相同；POT主sinkhorn/backend/license与9932112仅Windows CRLF不同，精确换行为LF后相同。dependency receipt SHA2081444bf9b0a8a30578152dbc59a9c892909d526358da8a58621d89ae2fac83，源码分支verification SHAa45a78b8d049059b0412e08726d8a15e09eb826429fc2abf6c562af3505b8605。实际下载829962B，含ensurepip引导和缓存的新增保留18924792B，无KeOps及其它依赖变动。

公开diameter2的10个双原子case真实完成17.781秒，F64值误差最多3.33e-16、envelope gradient1.67e-16、有限差分9.26e-12，重合case实际0值/0梯度。原auto分支退化与POT .04未收敛继续保留。数值收据SHAf019254cc8ed6dc4a4d6ed0d58a4d87563292568462803336cc923069d0344cd。两family×5size×7comparison共70个信息job完成28.922秒，完整256×2560 GPU forward/backward峰allocated88098816/reserved94371840B，RSS1481302016B，GPU/CPU F64值差1.17624e-7、梯度有限。信息summary SHA2f819dd05c99e101f8b67fe289a3844b07af8e74e8b1c6eb179b2c99a89d4083，含依赖全部产物173338381B。

信息结论有明确范围。global256在size2/4/8对组织和跨字段对应均有信号，size1不应识别纯空间重排。full16高维有限样本基线很大，directional独立seed .624302而period4错误.662774，只差.038472；connected_waves为.075037/.184176。单phase只有N16时还出现合法seed/phase高于已知错误的倒置，不能用这种局部口径否决，也不能把均值差解释成通用感知有效。后续源目标优先考察global256的1/2/4/8原生多尺度完整joint分布，full16及N16 phase作为诊断保留；这不是低维投影或对真实视觉的数值裁决。所有source/alternative多重集/normal二阶矩及字段边缘分布控制已逐字核实。

### 共享leaf field与熵约束标量的架构重审预注册

另一条源侧架构问题是固定137个输出槽的共同G仍给每个4×4位置独立的末层参数。下一候选考虑共享trunk每组生成activation，再由所有leaf共用同一个小head，以native全局坐标的既资格noise求值normal2和scalar7。trunk输出activation而非权重，不构造材质adapter/私有子网。normal继续按完整16leaf的p中心/RMS校准；scalar采用对leaf排列对称的固定均值约束。取消槽专用参数不保证跨组连续，分组条件及校准仍可能产生边界；这些必须由真实原生/Halo/光学判定。

当前只预注册成熟子算子审查及CPU原版行为点测，未锁定后续模型宽度/训练或压缩档。数学标量问题为p_i=sigmoid(z_i+b)，sum(p)=16mu。有限z、0<mu<1有唯一根，bracket为[logit(mu)-max(z),logit(mu)-min(z)]；mu0/1精确常量旁路。隐式J=diag(s)-ss^T/sum(s)，s=p(1-p)。稳定BCEWithLogits须消费z+b，一般对z梯度为(p-y)-s*sum(p-y)/sum(s)，只有精确mass一致时才化简为p-y，raw head还要乘softcap导数。连续隐式导数与固定步/F32 forward偏差分别报告。

成熟路径同时核SciPy1.18.1 BSD3 bisect.c revisione4e854eaa8f18d807cd3496028e257e36caa93cc、SHA0d2539874a05ac8c4ff7cdaf258969b1c418e854309aefd95fe53e40e6187c6d，及Google Research soft_topk/soft_ot.py commit5b09c22d73a9d35eb6c5d2a99b95677a45053466、Apache2、SHAe707f94d39425882f79154d4f574d9f00e0b97cfb8a287c7f4ae4fc43a078d64。先审并实际调用Google选定双列entropy OT primitive，绕开会改变cost/设备/dtype的wrapper，a_i=1/16、nu=[mu,1-mu]、C_i=[-z_i,0]、epsilon1。原F64/F32 forward、原implicit backward和非整数budget对POT及SciPy标量根核验，保留全部实际失败/必要兼容差异。存在适用的原实现即直接复用或忠实移植，具体不适用需真值证据后才选择有据的特殊化。无许可的同形gist只作数学线索，不复制源码。

源逆与数值点测包含全相同logits、共同偏移、leaf排列、mu0/1及极小正mu、cap/饱和与非法域。候选softcap L=log(2^24-1)约16.6355由F32端点精度给出；source inverse可先以2^-23夹端点使logits严格位于L内，实际DC/原生误差照报，owner级已核实常量最终仍逐位覆盖。latent64方案在固定root/noise时最多64维shape流形，不能冒称任意134维组可逆；fine noise随leaf变化是另一信息输入，也不能用几何逆证明共同G已拟合。当前CPU2/RSS≤2GiB、180秒、原版点测与源码/许可≤8MiB、无GPU/源拟合/私有输入。后续完整算子/source-native及GPU资格依选定成熟分支另锁。

### 原双列OT与独立标量参考实测

Google原selected primitive实际10case×F64/F32已完成，200iter、CPU数学段2.745秒、180163B证据，summary SHAc6f0b9de42bae04879b9d669b6dc809306596deeadef00f40a9adf6dd7fbe0e0。原helper按global CUDA availability决定设备，CPU harness仅覆盖该谓词为False，原数学body与源码不改，host兼容条件明确保留。正常fractional F64 forward/VJP误差1.40e-13/3.25e-14，F32约6.14e-8/4.56e-8。

决定性F32反例为8个+L/8个-L且mu=.5。原forward误差5.96e-8，但原Schur K得到0，稳定独立K为5.96046349e-8，原矩阵求逆报奇异；high_mu的原VJP误差.25而独立梯度约1.38e-8。源callback只返回Gamma，有限迭代row residual存在时sigmoid(z+b)=Gamma0/(Gamma0+Gamma1)，不等于原16Gamma0，cap_one F64/200iter已有6.63e-7差异。原generic inverse因此不适用于当前F32饱和域，停止在该分支加迭代修补。

独立field_scalar_reference.py直接调用SciPy原bisect/POT log，28case+9组合成逆4.046秒、RSS616181760B。mean最大误差3.33e-16、普通VJP/正确质量BCE/softcap FD误差2.44e-10/5.72e-10/4.54e-10，source onehot逆最大误差4.61696e-7。原直接sum(expit)残差在high_mu且不匹配BCE下FD误差9.434e-4，虽绝对mass残差很小，b的条件数仍有数值限制；原记录保留而非签全域通过。summary SHA3a6bd39b2651a34dcaca84a6a25567e7615e5dc19fa59f3c4ff72b6e02e3afba，源码SHAa2e14135c9526c8569dc5b8c18b3e81a54d352ed4ec8a2255bd535192be9d9f4。

### 稳定Bernoulli field算子实施与真实源资格

依据以上已核原分支及独立真值，选择忠实移植SciPy bisect.c的括区/端点/符号/二分控制，并将原双列implicit公式精确代数化为sum(a*s)的稳定专用形式。不是重写通用OT solver，不复制无许可gist。原SciPy C及BSD3、Google选定源码/Apache2归档保留来源；成熟SciPy/POT仍直接调用作独立参考。formal源码field_scalar.py为NumPy运行时、field_scalar_torch.py为离线autograd、field_scalar_qualification.py为资格。

每字段16leaf，raw经z=L*tanh(raw/L)，L=log(2^24-1)。forward同时返回p及有限校准logits t=z+b，端点mu0/1为显式constant branch，其logits占位不供BCE消费。固定32二分，每row独立冻结已完成状态，归约固定16叶顺序；常量logit下p=mu且连续implicit Jacobian保留，不能因前向flat而切掉可学习梯度。bracket仍为logit(mu)-max/min(z)，F32向外数值余量按8eps*(1+abs(logit(mu))+L)给出，异常括区/underflow明确报，不冒称任意FP32输入精确。

为消除饱和概率的相减误差，令w=exp(-abs(t))/(1+exp(-abs(t)))，p在t≥0时为1-w，其余为w。根残差用(n_positive-16mu)+sum(negative-side w)-sum(positive-side w)，而非先把近1概率求和再相减；stable s=w*(1-w)。这是同一方程的精确代数，数值域与原直接残差分别记录。backward对p用diag(s)-ss^T/S，对logits用I-1*s^T/S，S=sum(s)；组合VJP及mu导数均独立核验，softcap链保留，BCE不把raw head梯度默认简写成p-y。

资格先重放原28case与极小mu/饱和/flat/shift/permutation，调用SciPy独立根；原high_mu不匹配BCE另用已安装mpmath80位直接方程核验，避免只在两个F64实现间互相作证。核F64/F32值、logits、mass、Jac/一般VJP/BCEWithLogits与softcap完整链，端点/退化/失败状态全部记录。CPU已核参考原结果不覆盖。再做CUDA实际原算子同域/资源与不同batch重算，不读取私有评价。

真实源部分复用既有58owner各一128tile、正式root10/常量与hash选择，source线性scalar7的显式inverse以2^-23夹端点并反softcap，再由付费mu校准；比较全部60绑定的native9、4×4DC与原native常量逐位精确，normal沿已资格原p构造。所有source logit真值只作operator能力，不成为共同G免费输入，不从它签共同模型/视觉/压缩。CPU2、GPU经gpu_lock≤2GiB/RSS3GiB、每片180秒、证据≤32MiB、盘保留40GiB，无源拟合/私有输入。该资格成立即进入共享leaf共同场与已选择完整patch目标的实际能力实现，普通研究依连续授权推进。

### 共享原生纹素场与完整有序patch目标的能力协议

本段在新模型实现、完整源尺度统计和任何源拟合前冻结。前一joint16已保住法线离散度而源侧相邻关系错误，公开源诊断及独立有序patch资格支持同时移除固定叶槽头与Gram信息损失。新候选是一个跨全部57非恒定owner共用的原Henzler MLP body 250→256×4→64，再对每个真实原生纹素使用同一个160→32→9 head。160输入为body64与该纹素的既资格noise96，noise顺序同group features的nearest/bilinear48及dNativeXY48。body和head均用作者lrelu原分支，negative_slope=.2，283529共同参数，裸F32共1134116B。body输出是64维激活，绝非权重或adapter。style64及矩阵/seed维持既有付费输入语义，全部57owner共享相同body/head，无逐材质神经权重。

raw9前两维为normal q，后七维为linear RGB/AO/rough/metal/Aux。16真实纹素组成全局4×4完整组，normal沿已资格立体投影mean/RMS/统一lambda构造，scalar按8c12183稳定Bernoulli softcap与付费root均值校准。flat的隐式shape梯度保持有效，mu端点精确旁路。原native常量在最终sRGB/native映射后精确覆盖。分组校准和body条件仍可能造成边界，不能预称全局连续或任意134维可逆。纯NumPy运行时分256完整组，密集层einsum optimize=False，禁止运行时物化整288²×noise96。父组补齐最多3px加root邻域4px为7px支撑，生产其余约束仍待实际验证。

新源目标使用physical10为linear RGB3、canonical signed XYZ3、AO、rough、metal、Aux。原g_physics.joint10是sRGB，不可混用。复用原srgb_to_linear和canonical_normal，均按F32转换，与loss精确同定义。先流式遍历冻结无损cache所有58唯一owner的完整原生有效范围，F64 count/mean/M2及min/max，排除padding、不重复aliases。每owner固定中心和尺度，source与candidate共用(value−mean)/max(std,1e-4)，严格常量轴scale=1。1e-4来自既有ENERGY_EPSILON=1e-8平方根，仅数值单位下限，不是质量门。中心化避免常量附近normalZ的大量级距离相减。尺度为源侧训练辅助，解码不需要，不算免费场景运行时先验。完整统计CPU2/RSS≤2GiB、每片300秒、输出≤16MiB、磁盘保留40GiB，可按owner恢复，逐源块SHA核验。

主目标为真实完整有序physical10 patches的原GeomLoss0.2.6 balanced debiased tensorized Sinkhorn，p2、blur=.1、scaling=.99、reach=None。尺寸1/2/4/8各256样本，每个4×4起点相位16样本，各尺寸除sqrt(10×area)后等权均值。每次draw从真实128tile合法起点0≤x,y≤128−size均匀抽取，source/candidate共用起点，不以%128制造两侧假邻接。有限样本偏差和独立seed基线继续作为既知限制，full16和每相位N16不进训练。调用维护者max_diameter取得实际bbox直径，传公共diameter=max(actual,.1)，保留实际终点epsilon=.01并处理全常量重合域，调用前先对该分支作已知答案/有限梯度资格。成熟OT原数学不修改，不用投影/Gram替代完整patch向量。

仅在语义MASK/BLEND且Aux非全源常量时，额外加权1的BCEWithLogits均值保持实际形状。使用scalar_logits的Aux叶槽，target为原cache Aux，排除mu=0/1端点组。合法空集取相连零值。隐式校准backward包含目标质量差修正，不能一律替成p−target。记录OT四项、alpha项、scalar mass/residual、normal lambda、源/候选跨4×4边界、body/rawhead/style梯度及共同unit跨owner使用，不用单项代理签品质。

模型API为values,diag=model(group_features[N,250],root10[N,10],leaf_noise[N,16,96],constant_mask9,constant_native9)，values[N,16,9]为UNORM。diag包含body64、rawleaf9、scalar_logits[N,16,7]、scalar_interior[N,7]、scalar mass/residual及normal现有诊断。loss API为FieldSourceLoss(scale_manifest)，调用(candidate,target,semantics,owner,rng,diagnostics,constant_mask9)返回loss/terms。source_scale记录owners按owner索引的mean10/scale10及完整输入身份。

正式入口field_model.py、field_numpy.py、field_loss.py、field_source_scale.py、field_train.py及相应资格源码。先静态检查、无源数学/两owner真实tile及全部60实际分支CPU对拍，再真实GPU两owner完整forward/backward资源点，无optimizer update且指纹不变。Torch/NumPy共同算术容差2e-6，chunk和相邻窗口同组要求逐位相同。原几何与稳定标量独立资格继续引用，不重复扫描变体。

首训练固定8192实际Adam更新、lr=1e-4、weight_decay=1e-4、seed20261230、均衡57owner随机排列周期，CONST10零更新，原生128tile遍历完整合法索引。模型原作者初始化，style/noise输入初始化沿joint原函数。每draw的patch抽样消耗同一已恢复NumPy RNG，记录完整抽样/损失身份。每64步及300秒片段保存完整model/style/Adam/RNG/owner计数/activation支持与已提交日志，保留initial/latest/previous/frozen。所有恢复以源码与完整输入SHA一致为前提。CPU2、CUDA gpu_lock独占、开发卡峰≤5GiB/RSS3GiB、累计checkpoint写≤2GiB、训练证据≤2GiB、磁盘保留40GiB。先点测估时，再自动连续恢复执行，不因普通片段结束请求授权。

结束后新schema OEG_SHARED_LEAF_FIELD_BUNDLE_V1完整付费共同权重/57输入/root10/constants/全部60绑定/全部必要代码与许可。独立source-free NumPy全60数值、288重叠及真实原生解码后交独立v5首四组动态光学。已有v5在拟合前冻结。8192是首个固定计算预算，不能冒称理论容量极限或充分收敛。此实验的高费root10仍为能力诊断，19闭组/60绑定不冒称完整Bistro，最终0.025–0.050bpp与BC/Mip/Halo/目标卡验收不变。

### 稳定标量field算子的实际资格结果

8c12183的正式NumPy/Torch算子已完成CPU4.000秒、GPU7.031秒及58owner/60绑定源逆8.782秒。最终冻结输入SHA为d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9。CPU收据[895cad6bd76a1c26568744fd907ecdbdda9285befb115d5c04829c31c2c875ab](../../artifacts/tmp_probes/k2_scene_capacity_20261230/field_scalar_qualification_v4/cpu_summary.json)，GPU收据[155ad1b7c6c0ccd89dd84a8c8cac50afcd94353e48da6fd502f9be13202ebddc](../../artifacts/tmp_probes/k2_scene_capacity_20261230/field_scalar_qualification_v4/gpu_summary.json)，真实源收据[2f810a20763b30ebe6143cb015cca4095743e631d5ebb1a88f05164a7b8f7bde](../../artifacts/tmp_probes/k2_scene_capacity_20261230/field_scalar_qualification_v4/source_summary.json)。固定32步F64/F32相对独立SciPy根的概率最大误差8.41e-10/1.35e-7、logits7.69e-9/1.07e-5，连续一般VJP/BCE的FD误差8.83e-8/8.85e-9，mu导数FD相对误差1.26e-7。两个mpmath80位直接原方程真值保留，高mu和饱和cap的gz误差分别9.58e-16/2.23e-16。常量logits仍有shape梯度，mu端点精确旁路，F32零tail输入显式报underflow。

源资格只读58个既有哈希块共34209792B，59392原子组含padding，paid root10与独立归约逐位相同，全部native常量源/输出bit exact。scalar4×4 DC对付费均值最大5.96e-8，native后linear DC最大1.40e-7，非恒定metal/Aux源逆最大叶误差2.15e-6/1.79e-6。另一次相同源块的CPU Torch/NumPy对拍5.469秒，概率/logits最大差1.20e-7/1.91e-6，所有分支相同且梯度有限，补充收据SHA为[f0cca4cb4793a3a971922da8991c3afd4f4bb490234b04d2130e406026c5dafd](../../artifacts/tmp_probes/k2_scene_capacity_20261230/field_scalar_qualification_v4/source_torch_port.json)。GPU实际1024×7×16前后向峰allocated5132288B、reserved6291456B，不同batch13重算逐位相同。v1序列化失败、v2补充诊断、v3端点相对误差记录及最终v4全部保留共4274106B，算子数学未随胶水修正改变。全部source logits为显式oracle，这些结果只资格算子，不证明共同模型已拟合、视觉、生产性能或压缩收益。

### 共享场源单位与完整patch目标实现结果

0008a89的完整源尺度准备实际遍历58唯一owner、23809缓存块及390074368有效原生纹素，逐块raw SHA校验、排除padding、别名只计一次，CPU2的主段73.328秒。首v1原始count/mean/M2/min/max/std有效，但scale10错误存为inverse std，与协议和loss除法不符，训练前检查即拦截，原manifest SHA27fe74044527b2b9ef24c0c6a1ff42109eb0f4023274ab6efd967ca6dc55e6e2和对应原源码保留。修正producer后以既有真实原始矩生成独立v2，scale10=max(std,1e-4)、strict constant为1，未更改任何源。新manifest SHAe8b757a9035a6c5ca4435ce42c726f1018cb9d0e233721b6ca21d412c389124a、171725B，显式绑定v1原始统计和转换源码。修正producer对10/215全原生重算2.594秒，count/mean/M2/std/scale/min/max/constants与v2逐值相同，不能以错误v1开始拟合。

field_loss.py保留原GeomLoss的完整vector Sinkhorn，不改solver。field_loss_qualification_v2/summary.json实际六行F64/F32已知答案通过，F64值误差8.33e-17、gradient4.22e-12，F32值5.67e-9、gradient1.50e-8。diameter=0原重合分支经公共正diameter=.1真实得到0损失/0梯度，小于blur及普通分离分支均对二原子独立真值。所有四尺寸256完整有序patch的每相位16采样、合法起点和native y/x/channel顺序实际核验，linear RGB与canonical XYZ转换已对已知值，未读取私有图或拟合模型。源单位loader强制完整58owner/count，provider身份使用importlib.import_module准确绑定四个原模块及utils距离算法。数值与运算正确性不代表学会材质或视觉品质。

共享FieldG资格实际完成，模型283529参数。field_model_qualification_v2冻结SHA d42d39c2bcaa3e2f66fda9973fd695fb6d4650985fad35e86ec9dc4cc68231f0，实际58owner/60绑定一tile前后向25.781秒、RSS636600320B，native输出/raw/body/logits最大Torch-NumPy差为1.3113e-6/2.0862e-7/1.1176e-7/1.9074e-6。所有付费root与独立source归约相同，常量bit exact，梯度有限，模型指纹未变。source收据SHA44d395e9b7fce85cb7bde3ba8fba3aeafcd21a7c7f7326a2401a430690c3eabb。native64²的全恒定10实际不支持noise，v1资格夹具先因此拒绝，v2只对该route用零noise fixture测试最终常量旁路，不更改noise域或冒称64²噪声成立，失败原件保留。

无源NumPy chunk256/13和非连续抽行的values/raw/body逐位相同，独立normal构造0差。v1同SHA模型的真实GPU5/43两完整128tile前后向1.453秒，native最大差8.94e-7、梯度有限，peak allocated12665344B/reserved31457280B，GPU source收据SHAa40eb2b48e5e6aff24c5365f2186a6ee14b84af28f5bba37817c9bba7c36afd4。v2两288窗口在10/215的272×152×9交集逐位相同，2.860秒，单片noise≤4096点，未物化整288noise；windows收据SHA391bb0182d1c27f4bce1486d7e9fd2956fe3c936e4c0c9222b040f58b4bb52cc。以上无optimizer更新，不签表达/视觉/压缩/目标卡性能。正式loss资源点使用5与207，以同时覆盖OPAQUE及MASK的非恒定Aux BCE，sigma0分支沿用已实测43资格。

### 原GeomLoss四尺度batch执行资格预注册

本段在新性能候选实现与执行前冻结，仅考察相同完整有序patch目标的执行调度，不读取私有图、评分或在跑训练state，不执行optimizer，不修改现行field_loss.py与field_train.py。原GeomLoss0.2.6的tensorized分支已静态确认接受B×N×D并返回各batch独立距离，四尺度不会交叉运输。唯一新入口为field_loss_batch_qualification.py。

候选将1/2/4/8四尺度已按sqrt(10×area)归一的完整patch向量右侧零padding至640维，形成B4×256×640。统一diameter=max(四个原bbox实际diameter,.1)，保持原SamplesLoss的p2、blur=.1、scaling=.99、reach=None、balanced与debias，终点epsilon=.01。零padding在实数中等距，统一退火起点和浮点batched内核可能改变有限迭代值/梯度，必须实报，不能直接称完全等价。

三个固定控制分别为A现逐尺度native维度/各自diameter，B逐尺度padded640/同统一diameter，C原batched padded640/同统一diameter。B/C核对值与原始未padding输入梯度，A/C记录真实finite annealing变化和执行成本。先CPU2做两原子batch独立closed-form值/一阶梯度，F64/F32及self、reorder、repeated、translation，保留实际原源码/provider SHA。相同统一diameter逐component作为原版强控制，不另造OT。

随后仅使用既有resource5的tile(26,28)和207的tile(1,13)，fresh固定seed共同模型、原付费条件/常量与source-scale-v2，source/candidate共享相同合法patch起点。先最小真实p8分布batch对拍，再全四尺度一次CPU forward/backward benchmark，记录组装、OT与完整时间、值/梯度、actual diameter及epsilon_schedule。原生noise和模型输入保持原语义，无optimizer或在跑权重读取。CPU源点统一子进程外timeout30秒累计，超时保留stdout/已完成证据，未测范围明确，不将CPU超时视为算法反证。

CPU2/RSS≤3GiB、单进程≤180秒、总产物≤32MiB、磁盘≥40GiB。若源CPU负载影响正式训练feeding立即结束本候选CPU点测。GPU须等root显式分配时间窗口并使用gpu_lock，当前协议不授权抢占。未经真实一致性与显著加速证据，不替换在跑训练或付费decoder，不改变精度、目标或率档。
### 共享场真实付费管线和首段实际拟合

field_train.py完整目标资源点5/207实际2.578秒，峰RSS1891012608B、GPUallocated114501632B/reserved138412032B。207有266个Aux interior组，BCE实际.44402099，normal/rawscalar/body/style梯度有限，所有native常量逐位一致，optimizer update0且状态指纹不变。随后同冻结配置实际执行272次Adam更新，完整57owner均已采样，首片300.204秒自然保存并释放GPU锁，峰RSS2133221376B、allocated116831232B/reserved142606336B，输出9575623B。8192预算未完成，有限损失和训练步数不能签品质。

初始step0付费管线另实际构建完成，field_paid_initial_v1 manifest SHA f989f3a62b30a3bce57905f74626203ea3d370a7f306b0cb2855dc0e96152193，真实440755080B、411045888cohort逻辑纹素下8.57821655182bpp。field_initial_packet_qualification_v1/qualification.json SHA c56f78a8e145c260889c1bf645a21a29d23361f002fe5082f8162cdd4496ca3e，CPU2、35.812秒，完整60绑定、58owner、共同283529参数的features/leaf noise0差，body/raw/native最大9.3133e-8/1.4902e-7/1.1921e-6。四288请求各16entry，两重叠0差，独立隔离60行均Torch未加载、unpaid_attempts为空，64²全常量逐位相同。构建只读initial.pt，不读live latest或私有输入，未运行新模型光学。metadata新schema对旧joint全60为0差，物理consumer保持原SHA。最终训练包须独立重做资格，当前包非目标率、非品质或产品成果。
### 原版批执行用于新完整拟合的执行锁定

16c16fc的执行资格实际支持原GeomLoss batched tensorized分支，四独立分布完整向量各零pad640，不在batch间运输。CPU与GPU两真实5/207块及独立二原子参考已比较A各尺度原native维/各diameter、B各尺度pad640/统一diameter、C原batched pad640/统一diameter。GPU四尺度A→C真实.604654→.165370秒与.606098→.162513秒，热三次CUDA同步中位3.656×/3.730×，峰allocated98341376B/reserved117440512B。B/C值最大1.79e-7、输入物理字段梯度2.76e-10；A/C值最大8.65e-7、梯度绝对1.60e-7、相对L2最大.00057621。统一退火路径有实际非零差异，不签bit exact替换，完整目标、epsilon=.01、scaling=.99及原成熟solver不变。

在实现采用前锁定新field_training_v2，完全相同模型、初始化、57owner/source/RNG规则、8192实际Adam更新及资源/保存纪律，loss的四尺寸完整分布以C执行，BCE仍原定义。field_loss.source_identity显式绑定本执行补充协议commit与common-diameter/zero-pad/batch规则，trainer代码身份随新版本冻结。先重跑完整两owner资源点，使用field_training_resource_v2，不复用原loss资源收据。从fresh相同seed初始化执行，不改写、不迁移、不清除旧272真实更新及原付费step0证据，不把数值小差异隐藏为精确相同轨迹。最终候选仍须真实付费包、全60独立对拍与v5实际动态光学，能力或压缩主张依实际证据。本执行提速本身不算表达或压缩突破。


### 原GeomLoss四尺度batch执行资格结果

16c16fc原版资格完成，summary SHA84d35cf08ae2b4932b535c0bcf80c2c7185ad4373fc0270b7891f5b3d25b6c1c，341480B。CPU两原子6组覆盖F64/F32和epsilon .01/.04/.49，B/C值与一阶梯度逐值0差，F64对独立closed值/gradient误差最多4.86e-17/8.46e-14，F32为1.77e-8/1.19e-8。CPU实际5/207全部三控制5.208秒完成，RSS608387072B，外30秒预算未超时。

真实开发GPU独占资格15.797秒完成并释放锁，alloc98341376/reserved117440512B、RSS1733509120B。每控制冷1次加热3次同步计时。四尺度owner5的A/B/C中位.604654/.615443/.165370秒，A/C为3.656倍；207为.606098/.598178/.162513秒，A/C为3.730倍。计时覆盖patch组装、原OT及对标准化physical10输入场的VJP，模型/noise/IO准备及额外alphaBCE不在该倍数内。完整训练loop加速仍待新执行实际测量。

GPU统一diameter控制B/C的owner5值max1.78814e-7、输入场gradient绝对2.11003e-10/相对L2 1.12041e-6；207为5.96046e-8、2.75122e-10/7.58314e-7。原路径A/C仍有finite annealing变化，owner5值8.64267e-7、gradient绝对1.59942e-7/相对L2 .000576209，207为4.17233e-7、1.46028e-7/.000346154。C不是旧A的逐位等同执行，不迁移旧已提交272步。

实际所有起点均合法，每尺度16起点相位各16样本，完整原生patch无wrap。保存各component真实diameter、epsilon_schedule长度/终点及完整梯度数组，值与VJP全部有限。selected SamplesLoss返回损失，没有导出coupling或边际残差，因此未签耦合收敛证书。数学源目标与四独立分布不混合，继续采用方案由另锁执行协议决定。资格产物约8.70MiB，无optimizer、live checkpoint、私有图或评分输入，现行训练loss/source没有被本资格热改。
### 新共同场的预定源侧能力归因

在任何新field候选私有图或评分出现前锁定field_source_diagnostic.py，仅于v2实际8192冻结后只读initial/final权重及先前57owner源哈希选块。选样沿既有g_source_diagnostic_v1/selection.json SHA5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a，不另选失败图；source、paid root、constants、scale与训练相同，样本源块SHA全部核验。每owner的完整4尺度同patch起点按sha256(source_sha+'field-source-diagnostic-v1')前8字节little endian初始化NumPy RNG，initial/final各重置相同seed。仅比较已冻结原目标OT四项及实际alpha BCE、lambda/actual RMS、native常量、scalar DC、XYZ统计和源/候选跨4×4边界，不做optimizer/update、不更改模型或源，不读取任何私有图/评价/评分。初始/最终模型指纹及完整输入源码身份绑定，所有统计为连续归因，不作新视觉门，不以损失下降签品质。CPU2、gpu_lock独占、GPU≤2GiB/RSS3GiB、300秒外限、输出≤8MiB、磁盘保留40GiB。此预定对照用于区别实际求解变化与目标/表达缺项，不影响已有v5独立评价和运行预算。
源归因入口的路径更正，eb290ed所锁SHA5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a实际对应g_source_diagnostic_v2/selection.json，段落中的v1目录名是笔误。执行严格按该不变SHA和原57owner清单，不改选样、不覆盖v1；旧joint归因已使用同SHA的v2清单。
### 拟合期间的只读空间表达实现核查

独立只读源码核查定位PSGAN作者指向的官方PyTorch实现zalandoresearch/famos@e6872853f8f3e599fdca82420a8446b4e72ead68，MIT，network.py SHA663ec942e7edcd8a267181406f5164233492634b3de596b171a4a2b5bf56c811。所查分支为PSGAN.py→network.NetG的普通global/local latent输入与zPeriodic=0，共同nearest-upsample/5×5 Conv/冻结BN/ReLU生成器，排除FAMOS的copy/template支路。作者原验证为RGB，nc构造器可9并不构成原生多物理资格。该依赖图包含邻域latent共同计算，与当前条件点函数有实质区别，但当前v2尚未私有观察，不预判其能力，也未决定切换或实施新候选。

原默认nDep4/ngf80/nz30/nc9的1859689共同参数约7.44MB，完整288输出约15.075G MAC。独立288请求反向求界每轴22latent格，30ch F32的实际条件工作量58080B，完整352输出裁取288约22.520G MAC、额外算量1.494倍。仅本地288输入卷积R30会越8px余量，但ABI关于显式有界额外上下文的现有条款并未自动禁止全局锚定noise/latent上下文，不能把RF30本身当新否决门。全部私有条件、共享权重、BN、style、seed、代码和冷读必须真实计费；噪声坐标、相位、边界及独立Halo仍待实际资格。原末层显式upsample约39.65MB超工作集，保原算术的stripe/gather只有推导，约22.31MB相邻feature/权重仍未合并条件、输出、BC和所有临时生命期。原直接执行的22.52G MAC与目标卡10ms明显有差距，不能假定编译就可消除。该数据是当前算术路径的推导，不是所有算法的数学下界或实际硬件验收。

另查google-research/self-organising-systems@3d5547ca48b60ecac459834e2c05c9ff5df87991的Texture NCA（Apache-2.0，ca.py SHA f079804ce7e1e2733e38f585efed29b243bf9d0170f044f8e2627206a22e4483），原per-texture模型/RGB输出/持续状态与32–96步迭代均需更大适配，当前不优先。若未来研究空间机制，须先原版忠实资格及容量/计算匹配的点函数控制，用真流和动态光学证明有用的空间/多物理表达，不能把更宽网络或实验数量当突破。此核查无GPU、拟合、新数据或私有视图读取，不改在跑v2及唯一目标。来源为https://github.com/zalandoresearch/psgan/blob/dadaf6796b4deedec9c813a9e648419ce11dc656/README.md、https://github.com/zalandoresearch/famos/blob/e6872853f8f3e599fdca82420a8446b4e72ead68/network.py及https://github.com/google-research/self-organising-systems/tree/3d5547ca48b60ecac459834e2c05c9ff5df87991/self_organising_systems/texture_ca。
### 原生组内位置输入的只读数学检查

在新候选私有观察前，仅按代码检查FieldG shared head的输入。body64在组内相同，leaf只通过noise96区别，没有显式相对xy。实数语义中shared head、scalar共同bias与normal中心/RMS/共同lambda校准均对leaf排列等变，不会自行创造位置标签。partial-mask BCE按固定native叶位对齐，而mu只给组面积，同mu可有不同边位置。因此输入可能把位置辨识放在anchor/leaf noise关系中，属于可学性假设，不能据此认定phase信息不存在或当前模型已失败。局部近似仿射的两独立噪声及其anchor差可反推二维位移，反驳“无显式phase就无phase信息”；实际量化/跨格点/body压缩下的学习效果未由此证明。相对xy作共享普通输入与16套leaf权重不同，空间卷积也不会凭平稳noise自动得到全局phase，任何组padding线索须符合独立Halo。

同次检查补充历史feature名dNative的精确口径。stable_noise实际输出round(dgrid)ᵀB·2^-24，没有另乘octave频率。忽略离散round与格点跨越，连续centered bilinear的每native pixel导数约为此特征乘2^(octave−2)。B=16I时格距128/2^octave，octave7在格点，nearest/bilinear相同。该通道是已明确定义且多端对拍的定标局部坡度特征，并非所有octave都可直接当作物理每像素导数。当前FieldG将其作为普通网络输入，物理法线由独立的付费root/球面算子产生；没有变更在跑特征、源、码流或参考，也不把该只读检查当作当前失败证据。未来引用该feature的量纲须按上述公式，不以名称代替数值定义。
### shared-leaf v2实际冻结及源、光学反证

v2实际8192次Adam更新已全部完成，13片共3797.126秒，57owner中41个144次、16个143次，CONST10零更新。最终frozen_step_8192.pt为3653653B、SHAdd366dc94a194339910bfa2c82478f48d23812a66cd90e3759e178e3c04fbe69，峰GPUallocated131645440B/reserved155189248B、RSS约2.13GB，全部恢复片段按相同代码及输入身份，未跳owner。跨至少两个owner出现正激活的body各层256/254/248/233、head32，只作真实共享的保守下界，Leaky负支路不视为死亡。

预定source57 initial/final对照73.172秒完成、状态指纹不变，summary SHA3979994a2dd67e2a6dfd4aa981964ae4ed73f37b4865fa13b50fbcd28292d17f。目标均值153.3225145→.157245897，但源组内XYZ std均值[.052751,.059884,.018708]与final[.004202,.084688,.016336]明显不同。source interior RGB RMS[.013574,.012920,.012171]，final[.0002189,.0001694,.0002271]，rough源.000518883、final9.211e-6。alpha BCE均值.0150015→.0149987，常量位精确、scalar DC≤1.3e-7、actual p RMS近乎不变。26个非恒定rough全源std<1e-4，初始rough多余变化在该单位下约百倍；六大初始loss的lambda全1，不能归因盘收缩。无该rough杠杆的5目标.123859→.131616、207 .536193→.536448，源目标下降不证明微结构成立，未记录完整coupling不能作百分比通道分解。

固定root/noise时head始终经A32×64依赖body64，条件Jac rank≤32，ker A至少32维；normal共同平移及正统一scale被校准消掉，跨leaf异号unit才提供该分支内的调形方向。scalar raw还有softcap，不能错误声称共同raw偏移完全被消掉，它仅在cap导数跨leaf相同或近似相同时消失/很弱。上述为公开代码推导，不是整个模型容量不可能的证明，也不是任何CNN必胜的依据。

最终实包440755293B/8.57822069734 cohort bpp，manifest SHA2aa492402677b405a4f7f93b898c62cd2d4f3cbf547fb3e4b5d9fadcc58faa15。资格原report SHA cb0f4bab0b64ba1cfcf9443084d144daf80e715dbc1277537009a8ec0998b5f1沿用了native3e-5默认，与0008a89所锁2e-6不一致。实际native9 max3.0398369e-6，5/86/87/203/204/215六材质超过2e-6，body max1.1921e-6、head max4.4704e-7、feature/noise0差，独立paid-only原证据与页面交集0差保留。原报告不重写，独立scope erratum SHA0cc58c12d27f3d9b1284c0a7965db896f20b9eaf6ff50b844f23a797f56cceea明确注册数值未满足，不能凭宽默认签工程通过。资格默认及恢复检查已在原进程结束后回归注册2e-6，未改权重/decoder/源或放宽标准。

实际完成5/215两组原生source-free输出905969920B和各8帧768²真实三维A/B。root已完整观察5的1/5/7帧，近景细密凹凸与刮痕变平，规则噪点及纵向组织明显，砖缝大布局保留但细边缘/表面物理观感不同；5记ROOT_OBSERVED_NOT_NEAR_LOSSLESS，review SHA8336cbaec7f62d7291065b467e0d0668ab9f32aad19a8953ee6fa03c47e188a8。215的7帧也实际观察，卷曲饰纹缺失、金属高光变成明显规则亮点，review SHA549e552bcf81aaeec9ee073e801d6ae78f54f8d7038bcbc55960437f82033d13，同为未达近乎无损。光学描述指向实际付费NumPy重建，并附数值偏差限定，不冒称Torch严格复现。原编排仅本任务自有PID42852被停止，已启动的CPU215渲染自然完成、receipt COMPLETE，外部进程未动，207/15及19组扩展未启动，所有原证据/权重/包保留。

该实例表达能力未成立，终止其低率扫描和机械续训。joint16固定叶头与shared-leaf条件点头两条独立假设的反证支持停止当前条件点函数+4组校准的主攻变体，转向有真正邻域latent/条件共同计算的表示；不宣称已证明所有点函数或场景共同学习不可能。source-oracle和稳定数值原语继续作为工具，数值修订不代替核心表达突破。

### 空间共同表示的成熟原分支及可逆物理域前置资格

本段在新空间生成器源码引入、算子运行或任何新拟合前锁定。先忠实核zalandoresearch/famos@e6872853f8f3e599fdca82420a8446b4e72ead68的PSGAN.py→network.NetG完整selected分支，MIT原源码/许可/必要依赖归档并登记；nDep4/ngf80/zGL20+zLoc10/nBlocks0/zPeriodic0，原nc3及构造器实际支持nc9均执行，保留原Conv/nearest-upsample/BN/ReLU/Tanh数学，eval使用共同冻结BN，不采用copy/template分支。只读源码若发现实际接口不同，先记证据，不以简化toy失败否定作者实现。原训练D/初始化/损失分支另作源码核查，尚未授权在未锁定完整训练配置前直接拟合。

原算子资格使用seed20261230的新建随机权重，零optimizer、零私有视图，CPU2/RSS3GiB、GPU经gpu_lock≤2GiB、每片180秒、输出≤32MiB、磁盘保留40GiB。作者原初始化和实际入口需记录。明确此为离线原始算术资格，PyTorch原full buffer不代表client24MiB或目标性能通过。全局噪声复用已资格PCG3D，在每native16格的全局latent坐标形成10个独立16位中心化uniform通道，周期为W/16,H/16，W/H取已声明2K/4K；style20为普通广播输入，不生成网络权重。所有seed、style、权重、BN和必要程序是后续真实付费数据，不用原图或免费权重。负原点、矩形、周期、request顺序、global upsample相位与288交集均需测，BN不得用当前窗口统计。原版full-canvas与独立有界query对照先报告实际浮点偏差，不能默认为精确Halo成立。

支撑按逐层lo=floor((lo−2)/2)、hi=floor((hi+2)/2)核所有16原生起点相位，不沿用phase0每轴22格为全域上限。允许显式有界extra latent/noise context但须计工作量、真实读取、重复和生命期；global noise不等于免费原图。保原算术的nearest-gather/stripe方案可提出，原full Upsample buffer与direct MAC差距照报，不以推导签24MiB/10ms、C++/WGSL或产品。原实现不足的分支先保留反证，禁止以浅层替代版失败否定完整版本。

同时资格一个可逆物理单位接口，使用已核source_scale_v2的全58owner完整min/max，仅取linear RGB3、AO、rough、metal、Aux七标量，a/b共14F32/owner为物理域数据，全额入后续场景包，非神经层、adapter或逐材质权重。Delta=b−a>0时u=(v−a)/Delta，Delta=0显式常量旁路；normalized group mean必须先在源u上F64归约再F32编码，不能由已舍入的物理mean再相减/相除冒称同精度。解码校准u均值后v=a+Delta*u，再linear→sRGB及原native常量精确覆盖，normal仍沿既有p mean/RMS构造。该接口不丢信息、不按肉眼指标把近常量强制判常量，也不改变物理域[0,1]或源版本。

作者Tanh输出y的normal2可按同正比例缩小的source逆取值，scalar7输入既有Bernoulli raw=2L*y，L=log(2^24−1)。对于原source inverse的概率clamp epsilon=2^-23，logit边界小于L*tanh2，故2L有推导且覆盖该逆所需raw范围，端点仍按mu显式旁路。先对独立数学/退化/constant与全58已冻结源块做range→normalized root/source逆→native9、DC、实际常量位与Torch/NumPy资格，不把显式source inverse作生成结果。来源以source_manifest、scale-v2、原58 hash选块及code SHA绑定，CPU2/RSS2GiB、GPU如需≤2GiB/180秒、输出≤32MiB，无拟合/私有数据。完整新root包、共同多尺度条件架构、原GAN目标或其他源目标、混合owner BN训练及其预算在原分支/物理接口证据后再锁，stageA不预定最终架构，不冒称能力或压缩通过。
### 原NetG跨形状CUDA差异的单一后端控制

原完整NetG的CPU最坏case与full canvas为0差，CUDA跨canvas形状却有约8.47e-4的nc9偏差，显式IEEE重放未消除，不能将其当作精确有界GPU字段。下一仅作一次预定控制，复用已存同一nc9随机权重、BN、style、PCG及最坏query[35,-21,144,288]，以原CPU完整canvas为独立参考，对原PyTorch cuDNN启用与禁用的同一NetG输入做CUDA前向比较，禁用路径使用PyTorch既有ATen/CUBLAS而非自造卷积。保持F32及显式IEEE、无optimizer/源像素/私有数据，不扫其它kernel/精度档，不改原源码或网络规模。GPU≤2GiB、CPU2/RSS3GiB、单片60秒、增量证据≤2MiB；若原大canvas的fallback workspace会越界，仅算相同有界query对既存CPU真值，不放宽预算。该控制用于分离后端路径与索引/支撑问题，未定位的差异照记，不签客户端数值或性能。结果后才决定后续统一算术实现。

### 空间原语与物理范围接口的实际资格结果

stageA已完成，未执行新空间模型拟合。原FAMOS归档manifest SHA92bd884965b1358a48ad54f8300fd84fbf0afbc5e9fa1a58147550fe89b72d3b，五个源码/许可文件与固定上游逐字节相同。NetG完整nc3/nc9分支在CPU有界query与完整canvas为0差。GPU各278请求均有限，周期、重放及一次同形288交集为0差，但跨canvas形状nc3最大9.49204e-4、nc9最大8.46945e-4。独立CPU重放同一最坏case为0差，显式IEEE未消除GPU差异。summary SHA471c187561597136d20859c07fdf9cd77e08c5ea9e6aefe35971036b704a27a0，原执行源码SHA4cfe68f706868cf3c23b0a206c531fa3b79efdc798170189c15869af84db1066。之后仅将support_table两处assert改为显式异常，保持原算术及原收据身份，未来优化模式不会跳过界限核验。

全相位实际支撑每轴最大23latent格，不能沿用早期22格估计。23²生成368²画布，原nc9共同参数1859689、F32权重约7.44MB，最坏完整路径24.613G MAC，显式末层upsample80占43.34MB。ROI算术估计15.898–16.205G MAC。均未满足目标工作集/时延，尚无stripe或客户端实现。实际GPU峰allocated1324567040B/reserved1333788672B，CPU资格.985秒、GPU3.516秒、IEEE复放3.219秒，产物16249984B。这些是原算子执行证据，未证明九场学习或高品质表达。

339076d单一后端控制实际完成，control SHAda6d43fcfa374068cb61315bba2a4e42c760aaa57c366e9dd9ed51d96b010c2d。固定nc9、同一23×14输入及既有CPU真值，cuDNN开启最大8.468665e-4，关闭后原ATen/CUBLAS最大1.773238e-6，仍有366774/373248元素位不同。尚未定位具体cuDNN算法原因，也未证明任意GPU窗口一致性。全程1.343秒、峰allocated744589312B/reserved1214251008B、增量1505116B。两臂单次冷前向约.172/.171秒不能用作吞吐或目标卡结论。

物理范围接口完成全58owner/60绑定源侧CPU与5/215 GPU资格，范围payload3248B、常量1472B，含代码/许可/manifest的独立小包86177B，manifest SHA5cb9b5d4be2c91c3fadfc1708adbd5e083bd8b15ab12d79f5ee5174d1e7fda91。paid-only隔离无Torch/未付费读取，常量10逐位相等。CPU全58为6.844秒/RSS722481152B，GPU.593秒/allocated11955200B/reserved14680064B。Torch/NumPy最大1.788e-7，normalized DC7.451e-8、physical DC5.961e-8，梯度有限、实际lambda最小1。显式source inverse的physical metal/Aux最大误差2.146e-6/1.413e-6，未称精确；nativeXY最大2.384e-7，回转XYZ最坏4.276e-4，对照direct-native2.027e-4，保留法线边界条件数限定。

owner143真实metal范围[.9999998807907104,1]，旧物理mean先舍入再归一使mu偏差.25，证明新root必须从source-u F64面积均值直接编码。该接口资格与source逆只证明单位和算术可行，完整normalized-root包尚未生成，新空间架构、训练、真正source-free空间decoder与v6动态光学尚待实施。原v6独立评价已按8c36b9b冻结，freeze SHA684b752afabde4d859d849b5ea32fb35278d3e58f38b844d604807d0337e2808，未读取其中视图来拟合。阶段费用远高于最终整景预算，尚无新增同品质压缩收益。

### stageB 完整局部条件空间共同模型预注册

在新实现、normalized-root全包或拟合前锁定本段。科学假设为共享空间卷积能由邻域物理布局共同形成组内结构，避免当前条件点头的固定32维条件瓶颈；可逆scalar范围消除任意越域的近常量扰动。该假设以完整付费native9和v6独立动态光学证伪，不以训练loss下降、较大网络或高研究码率签能力。对照仍保留旧共同点头的真实包/失败及声明源的精确直接参考，本阶段不恢复该主攻家族。

付费root新schema保留原joint_conditions_v1每entry normal3原字节，scalar7由同一声明native源按physical10_cpu及已核全源min/max先算source-u F64、4×4面积平均后存F32。常量范围mu明确0，不从旧physical mean反推。容器、Zstd及独立寻址复用既有实现，新schema/代码身份显式区分旧包，decoder完全独立于旧包和原源。所有58owner/60绑定、别名、头/索引/代码/范围/常量均计费。source cache和旧normal原包只供编码输入，归档身份锁定，不成为新解码依赖。完整构建CPU2/RSS2GiB、600秒事务片、总产物2GiB、磁盘保留40GiB，可恢复且先10/215点测。

模型忠实保留NetG四级nearest-upsample、Conv5×5、共同BN/ReLU及最终Tanh9，nDep4/ngf80/nBlocks0。每级upsample之前concat普通root10条件C16/C8/C4/C2，输入宽度40/330/170/90，输出320/160/80/9，共同参数2001939、F32参数8007756B加BN buffers4504B。C16/C8为全局原生16/8网格对应4×4/2×2个R4向量的面积均值，逐分量均值仅是条件feature，m/sigma不冒称聚合物理矩；C4取R4原值，C2全局nearest重复。初始30维仍style20普通广播+global native16 PCG10，style作为编码输入向量共同优化，seed固定无神经权重生成。普通style20和seed10全付费，不设owner专属网络或adapter。normal2及scalar7沿已核spatial_ranges接口解码，native常量最后精确覆盖。

为定义确定的独立字段，首参考按全局canonical native128微块求值，每块latent固定12×12，原生画布192×192，原点为微块原点−32。R4对应48×48显式上下文，四级条件均全局锚定，裁取中心128；288请求拆为至多16个独立canonical微块，重复工作/冷读按实际计，禁止统计缓存掩盖最坏费用。请求重复和Halo使用同一块的确定算术，不随请求形状改变卷积provider。周期、负原点、矩形及owner10常量单独覆盖。此参考昂贵，原宽模型F32字节已超Bistro最终.050总上限，完整画布与重复计算也未满足10ms/24MiB。只用于获授权的宽容量诊断，最终目标和客户端约束保持。

独立无Torch CPU参考使用NumPy排列/nearest/patch视图及SciPy既有BLAS sgemm计算原Conv交叉相关，BN只读共同冻结running stats；源码、权重、BN、style、seed、条件及必要运行时信息全部进包。先以root额外通道置零/复制原作者权重的逐层对照确认适配数学，再在声明源58固定块上核Torch/独立参考、constants、group/DC、全局周期/重复/随机查询及288交集。每层差异和最大native9均报告，native2e-6沿注册，独立交集要求位相同，不放宽容差代替实现资格。CPU2/RSS3GiB、GPU经锁5GiB、180秒片、64MiB资格产物上限；若完整58超过单片则按owner事务续接。没有新拟合/私有评价输入。

源目标保留FieldSourceLoss的完整ordered physical10 1/2/4/8四尺度原GeomLoss0.2.6 balanced debiased batched tensorized目标及MASK/BLEND alpha BCE。另加同位native128的physical10标准化平方误差均值，单位沿source-scale-v2 denominator，权重1，解释为同一标准化字段的平均平方误差与分布目标之和。所有loss/mean/std只读合法编译源，禁止私有view/score拟合。两项并存用于限制只匹配分布而改变实际局部结构，不把MSE设为品质门。范围接口限制生成scalar始终处于真实全源物理范围，不能把非恒定场强制常量化。

训练完整固定8192次Adam更新、lr1e-4、weight_decay1e-4、seed20261230，batch8不同owner由57owner无放回洗牌周期连续取样，跨周期重复若出现则继续按既定流记录；每owner均匀native128tile、consumer按声明绑定均匀选择。原weights_init及默认BN共同统计，训练用mixed-owner batch，推理冻结共同running stats，绝不使用query窗口统计。所有8样本完整目标求平均、单次backward/update，无按owner子网。训练F32、显式IEEE、cuDNN禁用，与已核成熟ATen/CUBLAS路径一致。先batch8完整前后向零optimizer资源点，记录各场梯度、常量、有限性及实际BN变动；资源点的模型是独立新建，不复用进入正式拟合的state。资源点符合5GiB/RSS3GiB/180秒后才开始fresh8192，事务断点64步及每300秒自然释放锁、恢复身份含协议/源码/数据/模型/优化器/RNG/BN/实际samples。输出2GiB、磁盘40GiB、每次启动至少5GiB真实空闲GPU，不抢外部任务。若batch8完整路径越资源界限，记录实现/资源失败并先调整执行协议，不偷缩模型或少算loss。

冻结终点后才建立全费包、paid-only独立原生60绑定及v6的5/215/207/15首四闭组动态光学。新评价仍同一consumer/源/几何与冻结轨迹，所有图由相同付费重建产生。明确可见失败即可停止该实例的19组扩展与低率扫描，保留证据并分析是空间表达、源目标、求解还是信息容量；局部正信号才扩大19闭组/完整场景覆盖。只有真实高品质成立才压缩root/权重并挑战整景同品质净收益。尚未完成C++/WGSL、目标GPU、BC/Mip/Halo和完整验收，不能称生产突破。

stageB接口单位澄清，在实现/训练前补充。alpha BCE目标仍为native实际物理Aux，而range接口diag的scalar_logits是normalized-u单位。当Aux范围恰[0,1]时直接复用原稳定logit，否则从映射后physical Aux以epsilon=2^-23夹取计算log(p)−log1p(−p)，传入原BCE分支；其interior仍指可调normalized组。不能把unit logit误当physical alpha logit。此为同一原生物理BCE目标在新接口中的单位换算，不改变样本/品质门或按结果选择loss。新条件reader在继承原query后必须合并所有新增付费代码、range metadata和constant冷读账，不以原主文件cold_total作为完整新费用。

### stageB实际条件完成与独立浮点参考修订

完整normalized-root已实际构建，manifest SHA6d6c4b1a8bb582e41df8948f604cfa13ff77ffab6644ff6b265950e25f690bf9。23809entries/58owner/60绑定，全部旧normal3位差0，后续完整段103.641秒/RSS554033152B。实际447425946B/8.7080485963 cohort bpp，比旧条件增加8026758B，未获得压缩收益。独立全60/paid-only与58固定块u均值/normal3、alias、周期/乱序及两288交集已核，report SHAb4abaf68b73a1607243a05171d56a94a3845470e858b42bf5078383ac477ee1d。实际rootpayload438821520B、owner目录8420142B、range86177B、两reader共47128B、manifest50979B。16entry冷读保守上界1004484B、解压655360B，扫描费用分列。10/215 pilot原manifest/ledger独立封存，未以完整manifest覆盖其历史身份。

原作者复制权重/新增条件置零的四层/full192/crop128对照为0差，新增共享参数及BN尺寸吻合。原F32独立SGEMM与Torch的215固定块却native最大6.25849e-6，超过注册2e-6。交叉诊断report SHA5743c794a9c8ed530ac0d5154e4b7280aabbfc19c4148feff7331eb0db0bf00a，相同Torch Tanh经两decoder最大4.76837e-7，相同NumPy Tanh最大5.06639e-7，单独换head仍6.37770e-6/6.25849e-6。RGB/normal/metal均受影响，不能只归因normal。说明原F32跨BLAS差异经2L scalar校准及normal算子放大，不是新单位接口错误。原v1/v2/v3执行源码/state/report保留，尚无拟合、GPU资格或品质成果。

在任何新拟合前修订独立容量参考的算术。模型结构、F32存储权重/BN/style/条件、训练F32 IEEE及其固定目标完全沿24c4406，独立推理将这些实际F32输入/权重精确提升F64，用原完整Torch模型.double()为对照，NumPy/SciPy原dgemm作同一Conv交叉相关、F64 BN/ReLU/Tanh，最后Tanh统一舍入F32后调用既有物理接口。八行固定stripe、canonical128、全部读取与范围保持。原始F32参考代码/收据封存，不放宽native2e-6或交集位相同要求。必须并列报告F32训练eval到F64容量参考的真实差异，不能称训练F32 eval已满足该容差；交付图/独立视觉只依据同一付费F64参考重建。

此为已授权宽容量科学参考的成熟高精度累加路径，F64临时、实际峰值和执行时间全额记录，存储仍真实F32权重，不能冒称F32客户端或GTX时延/24MiB通过。先原版复制权重零条件F64对照，再同一215输入与完整58源块、周期/随机访问及两288，source-only，不做kernel/位宽扫参或读取私有视图。CPU2/RSS3GiB、每片180秒、GPU如需经锁≤5GiB/180秒、资格增量64MiB，保留原F32失败。独立参考未成立则不启动正式8192拟合，继续定位实现；科学或产品结论仍只能由实际付费原生/动态光学与完整计费得出。

### stageB完整算术资格及真实混合资源点

43d7e36修订后的全58源资格实际完成，cuda_report SHAee467515b827f58139d236c89c46e55a7874f3c3ef418fb786a2a1858280f6ac。原作者零条件复制权重对照0差，F64逐层误差约1e-14，最终Tanh显式F32。58固定源块与两别名覆盖60绑定，native最大1.28149986e-6@87，常量逐位同、梯度有限。独立两288各实际16canonical blocks，共82944个32px交集值0位差；负原点周期矩形13824值0差，完整网络共36个固定块重算最坏7.45e-7。16phase小probe仅测试坐标装配，不能冒称全网络逐相位测量。F32eval至F64ref实际native最坏6.49691e-6@207，保留F32非等价限定。总151.656秒、RSS1680584704B、GPUallocated861902336B/reserved1807745024B、资格目录8345271B。当前paid-only隔离只涵盖条件包，新模型完整权重包尚未构建/隔离，不能将其提前签过。

spatial_train.py完整batch8实际前后向零Adam资源点通过，resource_report SHA278f1de3223337a5d3212658b952884615bec379141e7069f63b9bd2bf620492。源5/215/207/15/39/43/143/205均使用完整四尺度OT、物理alpha BCE及aligned目标；2.344秒、RSS1797996544B、GPUallocated813092864B/reserved1128267776B、输出16220B。model/style参数指纹未变，原共同BN running stats真实更新一次且各buffer差异记录。八style梯度范数.0908–.3186均非零，四层320/160/80/9个unit均已在至少两owner正激活，训练checkpoint继续累计独立owner支持。此结果只确定实际执行成本、有限梯度与共同使用，不证明可拟合的高品质表达。

独立代码审查发现旧joint_train.checkpoint的2GiB累计写限制不适用于本阶段大模型，128次每64更新保存的Adam状态本身已约3.07GB。新spatial_train保留原成熟原子写/rotate/SHA，仅执行本协议resident输出2GiB和磁盘40GiB底线，累计写量照记，旧helper不变。最后未完整journal append将先按原字节归档再恢复已解析前缀，内部损坏拒绝；真实小fixture核对两种分支通过，产物仅本地。正式8192按当前完整batch2.328秒估计约5.3小时加事务开销，预计checkpoint累计写约4.5–6GB、resident代码/日志/initial/latest/previous/final约0.1–0.4GB，以实际收据为准。继续每300秒自然保存并释放gpu_lock，不占用外部作业。正式拟合fresh初始模型，不复用资源点已更新BN的state。

正式拟合期间可并行实现独立spatial_packet.py/spatial_decode.py及其资格。只读不可变initial.pt构建初始管线包，不读取live latest/optimizer中间结果或私有评价；新包全部共同weights/BN/style20/seeds10、normalized conditions/ranges/constants、运行时程序/许可及头/索引实费，推理精度按43d7e36。初始隔离用于验证新完整模型包的paid-only入口，不能签最终8192数值、表达或压缩成绩。CPU2/RSS3GiB、每片180秒、独立初始包≤1GiB，磁盘保留40GiB，训练GPU优先；初始包完成后最终frozen8192需重新冻结实际权重、完整数值/隔离及v6光学，旧初始证据不替代终点。

### stageB 8192终点冻结、量纲核实与源归因/v6光学执行协议

spatial_training_v1已按24c4406/4dd211a/43d7e36完成全部8192次混合owner batch8更新，共51个事务片段、累计15117.128秒、0异常中断。57个非恒定owner抽样1149或1150次（合计65536样本），四层320/160/80/9个共享通道在全部57个owner上均有正激活。峰GPU allocated829334016B/reserved1138753536B、最高RSS2078437376B。不可变终点frozen_step_8192.pt为24199415B，SHA a8f61a4ddb88047f0528ca95a550e9a79a2ad504e4b16941eb109b8ef84cadb7。训练期间构建的initial.pt实包位于spatial_packet_initial_v1/bundle，实际付费455620673B/8.867538857364753 cohort bpp，manifest SHA 26db75bed09a0c200bd9defbd8caf2cef119a56630d30b0a27fd7d2ed7dff2a8（两次早期辅助写入异常原样保留）。

未入库草稿spatial_packet_qualification.py对spatial_packet_initial_v1首次运行在owner62触发2.0265579223632812e-6>2e-6显式异常，原目录spatial_initial_packet_qualification_v1及快照完整保留不覆盖。沿调用链核查确认：CPU Torch SpatialG.double()与独立SciPy dgemm的F32舍入Tanh输出在initial.pt和frozen_step_8192.pt全58源上均为0差（max_abs=0，0位差）；spatial_model_qualification.py注册的2e-6容差度量的是spatial_ranges.decode输出的UNORM[0,1]九通道（initial全58源最大1.13248825e-6、owner62为1.01327896e-6；frozen8192全58源最大1.93715096e-6，均≤2e-6且0个超限），而spatial_decode.py将法线通道3:5由2u−1线性映射至有符号[-1,1]，精确引入2倍单位雅可比（initial有符号最大2.26497650e-6，frozen8192有符号最大3.87430191e-6）。因此不放宽原UNORM 2e-6标准，正式包资格在独立新目录同时强校验三项算术不变量：F32 Tanh裁剪误差≤1e-7（并报实际位差数）、UNORM[0,1]九通道误差≤2e-6、有符号native9中[0,1]七通道≤2e-6且有符号法线XY两通道≤4e-6（并单列有符号>2e-6的owner清单），同时校验原生常量F32位精确、同源别名位精确、288跨块32px交集与负原点周期位精确、全58源/60绑定-B/-I审计钩子子进程零Torch/零外部读取及Python -O负控显式异常拒绝。initial与frozen8192分别在独立输出目录完成完整资格。

在任何v6私有图渲染或观察前，锁定spatial_source_diagnostic.py只读比较不可变initial.pt（SHA 998baf446a38f48ed3ea6dbd422093eafc6252bb07506b702b5c9216652e1daa）与frozen_step_8192.pt（SHA a8f61a4ddb88047f0528ca95a550e9a79a2ad504e4b16941eb109b8ef84cadb7）。固定复用g_source_diagnostic_v2/selection.json（SHA 5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a）的57个源侧哈希选块，每owner按sha256(source_sha+'spatial-source-diagnostic-v1')前8字节little-endian重置相同patch RNG，并列记录训练F32 eval与独立F64提升参考两路径上的注册SpatialSourceLoss（四尺度OT、物理alpha BCE、标准化physical10对齐MSE）、4×4组内及整块XYZ离散度、组内与跨4×4边界physical10 RMS、unit/physical标量4×4均值偏差及原生常量位差。无optimizer、不改模型/BN状态并核验前后指纹一致、不读私有视图或评分。先CPU两owner（≤60秒、零CUDA）点测，再经gpu_lock跑全57owner（GPU≤2GiB、RSS≤3GiB、每片≤300秒可恢复、产物≤16MiB、磁盘底线40GiB）。

终点实包spatial_paid_step8192_v1/bundle由spatial_packet.py绑定frozen_step_8192.pt构建，288窗口资格覆盖首四闭组代表材质5/215/207/15。evaluation.py仅在paid_bundle_header新增OEG_SPATIAL_COMMON_BUNDLE_V1顶层及嵌套conditions/ranges全文件字节与SHA核验，不改动optics.py或已冻结的evaluation_v6_private/evaluation_inputs_agx_native_v6.json（SHA c268d9aa51a51e9d22a97c36e9b054cb5aa6a7bac7e8b39e75e1ab41cbc7f6b8）。由实包内code/spatial_decode.py以180秒可恢复行事务导出5/215/207/15无源原生M0并逐批冻结收据，送入v6独立Cycles CPU2 OSL渲染与官方整图DISTS评分（派生输出预算≤8GiB、磁盘保留≥40GiB）。随后对实际768²原图/重建帧进行独立目检，区分空间卷积是否改善此前点函数的砖面磨损平滑与金属细纹/规则噪点，再决定扩19组或机制止损。

### stageB 8192实包资格、57源归因与group215 v6视觉实证及五臂根因剥离协议

initial.pt（v2）与frozen_step_8192.pt两套完整实包均已通过3ec2c9f资格验证：
1. spatial_initial_packet_qualification_v2（report SHA在目录qualification.json）：58/58源（60绑定）数值与-B/-I隔离、2/2组288窗口0位差、5/5项Python -O负控通过；Tanh F32最大差0.0（0位差），UNORM9最大1.13248825e-6≤2e-6，有符号native9标量最大6.556511e-7、法线最大2.26497650e-6≤4e-6，常量位精确。
2. spatial_paid_step8192_v1/bundle：实际付费455620686B / 8.8675391104 cohort bpp，manifest SHA f22d7bf84ae01dde8c123b653bae5c64229feee4b61d1de19dfb6783b3134f07。spatial_step8192_packet_qualification_v1完成58/58源（60绑定）数值与-B/-I隔离、5/215/207/15四组288跨块32px交集及负原点周期窗口0位差、5/5项Python -O负控通过；Tanh F32最大差0.0（0位差），UNORM9最大1.93715096e-6≤2e-6，有符号标量最大5.960464e-7、法线最大3.87430191e-6≤4e-6，常量位精确。

全57源只读归因spatial_source_diagnostic_v1（CPU双源点测SHA c9eb1f8b4d0f3c4a8921c47465c274f82754957eec3455737026a09d7e30ba15，GPU全57源summary SHA 01e3fadf1ef4931a15e011ed8d0a4d6b7eb5ae2e7887dc15ab8f332519f65523，耗时68.703秒、峰GPU 792342016B）：
- 总目标由initial 2.013383降至0.428073（F32 eval与F64参考差<3e-8），四尺度Sinkhorn OT均值0.546392→0.102699（较shared-leaf v2的0.157246进一步下降34.7%），alpha BCE 0.021748→0.010306（消除点函数alpha停滞）。
- 4×4组内法线XYZ标准差为[0.045683, 0.063707, 0.016708]，恢复至真实源[0.052751, 0.059884, 0.018708]的86.6%–106.4%，彻底消除了shared-leaf v2的Nx→Ny单轴坍缩（[0.004202, 0.084688, 0.016336]）。
- 暴露两项定量瓶颈：aligned_physical_mse为0.315068，占剩余总损失73.6%，压制了root10未锁定相位的组内标量细节——组内RGB内部RMS仅[0.003784, 0.003523, 0.003504]（源[0.013574, 0.012920, 0.012171]的27%–29%），粗糙度内部RMS仅2.78e-5（源5.19e-4的5.4%）。

group215（LMBR_0000188_metal铸铁街灯，2048×4096）已由实包内code/spatial_decode.py无源导出原生M0并完成v6连续8帧768² Cycles OSL渲染与官方整图DISTS评分（prepared SHA 37b55c35e4c26b72434b0935b7148369152b9b95224448aa5b3a2113066d571d）：帧0..7整图DISTS依次为0.004265、0.005419、0.021489、0.042881、0.033968、0.049874、0.061637、0.105936（8帧均值0.040684，显著优于旧pointwise G的0.062111及coarse9双线性的0.059199）。root实际目检768²原图/候选帧0、5、7（归档于visual_review_group215.json）：
- 帧0全灯柱远景近乎不可分辨；帧5与帧7近景中，跨≥4–8px的螺旋波浪饰带、叶片浮雕、圆形凸饰及锈迹轮廓均清晰保持立体高光（证实邻域空间卷积相对点函数的结构恢复能力）。
- 但在帧7约1:1原生近景下，平坦铸铁面板原本各向同性的随机砂铸麻点与细小褐锈斑点变成了规则的4px高纵向齿状/灯芯绒压花（4×4周期网格伪影），且局部褐锈微色差被抹平，裁定为VISIBLE_DEGRADATION（group 5砖墙v6渲染同步推进中）。

为严格落实“区分表达能力不足、原始信息丢失、求解/覆盖不足与评价目标失配，不凭固定步数否定表示原理”的科研要求，在启动下一代架构前预先锁定五臂单块受控因果剥离实验spatial_causal_ablation.py（只读复用g_source_diagnostic_v2/selection.json中owner215与owner5的固定128²源块，零私有v6视图输入，GPU经gpu_lock≤2GiB、RSS≤3GiB、总时长≤300秒、产物≤32MiB）：
- Arm 0（frozen_step_8192）：现57源混训8192步（平均1.12遍/4K源）冻结基线（root10=10240 floats/tile）。
- Arm 1（single_tile_converged_same_loss）：冻结BN统计量，在目标单块上以相同frozen root10与相同SpatialSourceLoss专训SpatialG+style 1000步（消除57源容量稀释与1.12遍覆盖不足）。
- Arm 2（single_tile_no_aligned_mse）：同Arm 1固定SpatialG与frozen root10（保留decode_head的4×4均值/RMS硬锚定），置aligned_weight=0并改用块内局部标准差归一化的锐化四尺度Sinkhorn OT（blur=0.025），单独剥离aligned_physical_mse条件期望平滑与blur=0.1微方差淹没。
- Arm 3（root10_fine_pcg_no_hard_rms）：仍严格只输入frozen root10（10240 floats，零新增源信息），但移除decode_head的4×4硬RMS除法放大与2×2最近邻上采样锁相，注入1–16px多倍频程PCG3D原生噪声并以4×4低通L1+六向GGX光学L1+局部Sinkhorn OT训练1000步，单独剥离decode_head硬RMS放大导致的4×4灯芯绒伪影与root10不可逆丢弃的1–3px结构相位信息。
- Arm 4（e2e_coupled_multiscale_latents）：将非优化盒式均值root10（10240 floats）替换为严格更少浮点数（Z16 8×8×8=512 + Z4 6×32×32=6144 + 稀疏50%高梯度区Z2耦合微高度δh与双色差3×64×64×0.5=2048，合计8704 floats < 10240 floats）的端到端梯度优化多尺度潜码，配无BN、支撑≤6px（满足288域8px余量及0-Halo）的轻量共享解码核（约2.5万参数，较SpatialG小80倍）+门控1px PCG3D微起伏，验证端到端耦合多尺度潜码能否在更少自由度下同时消除4×4伪影并恢复1–2px锁相裂纹/砂铸麻点与多角GGX高光。每臂统一输出六向（含80°掠射）GGX物理渲染对比图、4px晶格FFT谐波伪影比、内部RGB/法线RMS恢复率及局部OT距离。

### stageB group5 v6动态光学实证、五臂因果剥离结论与Stage B正式止损结题

1. **group5（LMBR_000000a_Concrete风化混凝土砌墙，4096×4096）无源独立导出与v6三维动态光学审阅**：
   - 由实包内`code/spatial_decode.py`独立无源导出原生M0（`spatial_step8192_native_group005/native_receipt.json` COMPLETE）并完成`v6`连续8帧`768×768` Cycles OSL渲染与官方整图DISTS评分（`prepared.json` SHA `de646088560f5736b251175aa9754557f01c7b24fabba92a3d278cbaa3193f60`）：帧0..7整图DISTS依次为`0.002793, 0.002609, 0.005550, 0.042644, 0.059894, 0.107439, 0.140239, 0.129559`（8帧均值`0.061341`，显著优于旧pointwise G的`0.115`）。
   - root对`768×768`原图/候选帧`0, 6, 7`进行实际A/B目检（归档于`visual_review_group005.json`）：远景（帧0..2）宏观砌缝与墙面反射不可分辨；近景斜射（帧6）与近景掠射背光（帧7）中，宏观通缝、弧形剥落轮廓及凹坑簇方向均准确恢复（彻底消除`shared-leaf v2`的`Nx→Ny`单轴坍缩），但原图`1–2px`锋利剥落薄片边缘与灰缝微裂纹被量化为规则的`4×4`鹅卵石颗粒网格，帧7掠射背光下原图不规则微薄片的`1px`新月形锐利高光边缘退化为均匀圆润的`4×4`水珠状高光点阵（"bubble-wrap"镜面颗粒伪影），且`4×4`格内微弱色斑被抹平，裁定为`VISIBLE_DEGRADATION`。

2. **五臂单块受控因果剥离实证（`spatial_causal_ablation_v1/summary.json`，SHA `e94f24be0b8365c751f275ab4d668e7cd1e7aa1b11be95d49908c43ae10eaa95`；2×最近邻无平滑六列四行对比图`contact_owner_215.png` SHA `d00bf7060514b744b62e28c79fcf5a3b0cc52a561daf51ca751f11b9fc40abd5`、`contact_owner_005.png` SHA `c5ec10cfc4b20860f63554808d0e0bb05c6bfe3485ca70dcc92f47dcb416e2e0`）**：
   - **求解稀释 vs 固有架构伪影分离（Arm 0 → Arm 1/2）**：在单块上对`SpatialG`追加350步专属收敛（较8192混训平均1.12遍提升逾300倍梯度更新，损失完全进入平台），内部RGB RMS恢复率在`owner 215/5`上分别由`36.4%/34.2%`升至`85.0%/87.3%`，80°掠射GGX MAE分别由`0.01977/0.09284`降至`0.00977/0.03589`——证明209万参数确可在单块过拟合记忆亚格边缘，但这种“把空间细节存入共享网络权重”无法扩展至全场景57套4K材质（且即便完全收敛乃至移除对齐MSE的Arm 2，`owner 215`法线仍残留`fft_4px_peak_to_bg = 33.40 / 40.56`的`4×4`竖向灯芯绒伪影）。
   - **`decode_head`硬`4×4` RMS除算放大 vs `root10`非优化盒式均值信息丢失分离（Arm 3）**：保持严格相同`root10`输入（零新增源信息），移除`Upsample(nearest)`与硬`4×4` RMS归一化后，`owner 215`的`4×4`晶格谐波骤降**`40×`（`33.40 → 0.84`）**，灯芯绒伪影彻底消失；但缺乏端到端亚格相位潜码时，纯`4×4`盒均值`root10`已不可逆丢弃`1–3px`锈斑边界与裂纹相位，导致掠射高光退化为`4px`柔化斜坡（`ggx_80deg_grazing_mae = 0.01864 / 0.08355`）。
   - **微高度势耦合正信号与双线性上采样低通瓶颈（Arm 4）**：仅`10,853`参数（`21.7 KB` FP16，较`SpatialG`小`193×`）、零BN、支撑`≤6px`的耦合微高度势原型（`8,704 < 10,240`浮点当量，含`16.4%`稀疏`Z2`微高度$\delta h \to \nabla \delta h$与门控`PCG3D`）在`owner 5`上将`4×4`晶格谐波比从`14.86×`压回`2.07×`，并在80°掠射下恢复了`1–2px`锐利竖槽缺口唇边与自然微麻点；同时暴露在非激活区对`Z4`使用秩-1双线性上采样（`bilinear`）构成低通平滑核，无法在`4×4`格内表达`1px`反照率剥落阶跃（内部RGB RMS恢复率停留在`40.1%/43.1%`）。

3. **Stage B正式止损与下一代架构科学依据**：
   - 依预注册止损规则（首批代表组`215`与`5`均出现明确可解释近景视觉退化，且`root10`固定`8.71 bpp`与`SpatialG` `8.01 MB`/`24.6 GMACs`无向`0.025–0.050 bpp`及`GTX 1650 Ti ≤10ms`收敛路径），正式停止`SpatialG + root10`实例的19组扩展与低率扫描，全部冻结实包、独立解码收据、v6渲染图与因果剥离证据原样封存。
   - 五臂实证给出下一代场景专用耦合变率物理场（SC-VRP）的三条确定性设计公理：① 废除前向固定盒均值`root10`与`decode_head`硬`4×4` RMS除法，改为端到端梯度优化的`/16 + /4`耦合潜码；② 废除`/4 → /1`秩-1双线性低通插值，引入`GenCodec/PULSE`（MIT）无BN有界局部`DCB` + `AdaLNRenderer`（`PixelShuffle(4)`全相位`4×4`子像素基 + `HardGELU`，总支撑半径`≤6–8px`数学保证`288×288` `0-Byte Halo`），由同一`/4`潜码联合投射`1px`反照率变化与无旋微高度梯度$\nabla \delta h$；③ 精确旁路常量通道与无效UV/镂空死区（`M_safe`/`M_alpha`置零），配门控`PCG3D`零比特微起伏与`oegproc_kernel` `RANS_ARM` `8×8`零块跳过熵编码，按“先近景动态高光近乎无损 → 再变率稀疏效率收敛 → 最后整景`0.025–0.050 bpp`异质编译”三阶段推进。
