# 研究历史与结论边界

**历史时点声明（2026-12-25 治理复审）：** 既有条目中的“下一步”和阶段建议仅为当时研究历史，不是当前执行授权。现行问题、权限和决策仅由 [唯一研究路线图](MASTER_EXECUTION_PLAN.md) 管理。原结果与历史条目原样保留，本次治理决策追加于末尾。

## 早期历史外部记录（未复跑）

历史来源为用户提供的 oegproc_evolution_codex_postmortem_and_v4_master_direction.md 和工程对话。旧数据未经本仓复跑。下表用于防止重犯错误，不授予任何阶段通过资格。

| 方案 | 已有观测 | 后续决定 |
|---|---|---|
| v1.8 OP6N | Khronos 五景约 10.73 MiB | 保留质量参照，未证明通用熵下界 |
| v2.2 | 24 页约 0.644 ms | 保留轻量调度经验，页数和流水线需同口径比较 |
| v2.3/2.4 | 五景约 8.92 MiB，像素残差主导 | 停用像素 DCT 兜底，保留闭环思路 |
| v3.1 | 5/9 通过，四项质量失败，真卡约 8.53 ms | 只否决当时组合。重开共享学习解码与结构条件。禁止强制旧 CNN 参数量 |
| P0-2 | 四张合成开发卡上的重复形状与载波收益 | 保留为可选工具，计入复用匹配和例外后再择优 |
| P1-2 | 多模式 BC7/BC5、颜色端点重拟合 | 保留为真实物理页对照，独立复核输入预处理和压块损失 |
| JVQ1 | 钻床、电台两窗已扫最低通过约 12.72、14.43 bpp，双索引约占 99% | 淘汰密集双索引。常量 AO/Aux、粗采样和全局聚类未检验稀疏联合覆盖。SWD 通过仍需检查拓扑 |
| SCM1 | B 组 0/16 后仍扫 C 组 0/112。周期小块、硬边漏检、金属例外支出很高 | 缺失完整先验、方向、联合拟合和曲面传输。恢复非周期联合生成、共享边界与矩约束的研究资格 |
| B2 | 三个窗口约 60.2 bpp，控制密度过高，随机静态库 3,556,224 B | 只能诊断高自由度拟合，保留局部复相位作候选。随机变换不能证明学习到真实材料耦合 |

## 已撤回的推断

- 两窗的最低已扫通过点不能外推通用资产的最低 bpp、Bistro 体积或其余区域可否廉价生成。
- 小块周期重复的失败不能否决未执行的非周期生成器。单个算子关闭后质量下降，也不能证明同预算替代方案更差。
- 稀疏、共享、熵编码的收益须同质量实包差分。不得把不同分母上的估计折扣连乘承诺终局体积。
- 斜率均值与二阶原始矩须在统一切架合并。直接混合 Cholesky 因子或对数插值不能保证方差守恒。粗糙度的等方补量无法恢复一般各向异性差值。

每条新结论写明运行版本、证明范围和证据位置。未验证的研究建议进入路线图。

## 本轮 v4 已结束研究（2026-12-25，真实本机复核）

下表按问题归档，不再作为活跃工作分支；原报告、协议和哈希在 [V4 档案](archive/v4-20261225/README.md)，原实验结果位于本机 artifacts（不随 Git 克隆分发）。

| 研究 / 检查点 | 真实结果与约束 | 结论与证据 |
|---|---|---|
| P0–P2 / `6a5e012` | 迁移原环境与资产，修复色域/斜率物理单位、ULP 硬采样；三个历史 B 候选各 0/4，2044 B 是连续名义配额，不是真序列化；原 C++/Torch 与 GPU 对拍、Halo 等数值证据有效 | [报告](archive/v4-20261225/GATE2_RESEARCH_CHECKPOINT_P0_P2_20261225.md) · [实际对照账本](../artifacts/gate_reports/gate2_p0_p1_p2_comparison_v5_20261225.json)。P3/P4 未执行，固定 S0–S3 字节不是新方向必选。 |
| LN-R1 / `7ddbd98`（独立归档） | MatSynth 720/80 训练/开发材质，成熟 VQ 与 Q4 对照，各 8000 步；真实 192 包，0.228/0.448/0.889 bpp，48 组 BC 前/后完整品质均 0/48，C++/Torch max 3.576e−7、Halo 0 差 | [协议](archive/v4-20261225/LEARNED_MATERIAL_RESEARCH_PROTOCOL.md) · [报告](archive/v4-20261225/LEARNED_MATERIAL_RESEARCH_CHECKPOINT_20261225.md) · [实测](../artifacts/gate_reports/learned_material_v1_r1_20261225/evaluation.json)。不再主攻该 stride16 单网格点式模型：增通道/码本及更多步不是新机制；不外推所有神经压缩。 |
| R1–R3 Adaptive Shared Primitives / `ae4af41` | A+ 8 个稠密源候选 4/8 通过, WFS 阻塞；原作者 Image-GS CUDA 真实运行 16 组 BC 前后均 0/16；自适应位置对比有源误差收益，原有效投影范围 1090/1122 >8 px | [协议](archive/v4-20261225/ADAPTIVE_SHARED_PRIMITIVES_RESEARCH_PROTOCOL.md) · [报告](archive/v4-20261225/ADAPTIVE_SHARED_PRIMITIVES_RESEARCH_CHECKPOINT_20261225.md) · [判定](../artifacts/gate_reports/adaptive_shared_r1_20261225/r3_gate_decision.json)。未建立适用整块产品表示，禁止把连续浮点图元名义预算当真实码流。 |
| R5 场景复用 / `ae4af41` | Bistro 严格完整宏块重复 1262/14412（8.76%），Khronos5 6/1232；D4 未增重复；逐级 UV 安全界外只能做保守统计，未获删除许可 | [复用账本](../artifacts/gate_reports/adaptive_shared_r1_20261225/r5_exact_reuse.json) · [Mip界](../artifacts/gate_reports/adaptive_shared_r1_20261225/r5_per_mip_uv_bound.json)。精确共享不足以独立达成长目标；近似原型及引用净收益是待研究问题。R4/R6/R7/R8 未打开。 |
| F0–F1 物理源追溯 / `ad74eed` | WFS 与 can_rusted 的 packed ARM JPEG 引入非物理金属伪值有直接同源官方文件证据；WFS 原窗 37,355 个有效像素金属非零，官方无损对应严格 0；64 个受限连续校正点均因源守卫拒绝，WFS 原失败未解 | [协议](archive/v4-20261225/SOURCE_PHYSICAL_FEASIBILITY_PROTOCOL.md) · [报告](archive/v4-20261225/SOURCE_PHYSICAL_FEASIBILITY_CHECKPOINT_20261225.md) · [F1实测](../artifacts/gate_reports/source_physical_feasibility_20261225/f1_split_source_feasibility.json)。必须独立源版本修正，不改原考卷；不再围绕相同连续代理场扫优化步数。 |
| V4.1 物理参考 / `355f7bd` | 官方 12 资产 88 文件恢复同源，原 16 窗和新 lossless/U8 规则明确；136 A 评估与 68 次真实 BC，旧 A0/A1/A2/A3=6/15/5/12，新=13/16/9/12，A-ready 仍 12/16；WFS 仅替换真实 Metal 恢复边界 IoU .70135→1 | [协议](archive/v4-20261225/V41_PHYSICAL_SOURCE_REFERENCE_PROTOCOL.md) · [报告](archive/v4-20261225/V41_PHYSICAL_SOURCE_REFERENCE_CHECKPOINT_20261225.md) · [完整A](../artifacts/gate_reports/v41_physical_source_20261225/v41_paired_full_a_controls.json) · [参考封印](../benchmarks/v41_physical_source_v1/seal.json)。新旧参考均冻结；物理源纠错不是压缩通过。 |
| V4.1 BC5 受限离散校正 / `355f7bd` | 16 次实际 BC 输出，16/16 源综合矩改善，13/16 全源守卫接受，平均候选误差下降 9.84%；Mud LEAN .21754→.20546 仍>.160；WFS .18025，vintage0 G1 .87218<.880，vintage0_reflection O2 超限；0 个新增完整达标，最终 A-ready 12/16 | [独立协议](archive/v4-20261225/V41_BC5_DISCRETE_SOURCE_FEASIBILITY_PROTOCOL.md) · [最终决策](../artifacts/gate_reports/v41_physical_source_20261225/v41_final_A_feasibility_decision.json) · [独立审计](../artifacts/gate_reports/v41_physical_source_20261225/v41_bc5_discrete_independent_audit.json)。独立校正改善非率收益；禁止继续产品 B，不把标准 BC 格式断言数学不可达。 |

**关键根因不是一项：** 旧表示在无 BC 时也广泛失败；正确物理源自身经过当前封存 BC 仍有独立 G1/G3/O(2) 瓶颈。解决源数据或 BC 不等于解决超低码率表示。旧 A 及 B 失败仍保留。现有所有原始证据、数据和硬件结果不等于新架构产品验收。

## 下一代研究决策及避免重犯

- 已确认：场景级共享、多模式材质表示和自适应率分配。2048 B 从每块固定硬上限调整为阶段平均量参考，真实场景私有信息必须计费；长目标 0.025–0.050 bpp 尚无实测证明。具体合同见 [现行 ABI](ARCHITECTURE_AND_ABI_CONTRACT.md)。
- 不将单一神经网格、单一 Gaussian 图元、旧固定 S0–S3 或场景精确重复作为万能主方案。可保留经证明有效的成熟子算子；若新研究复用旧机制必须明确不同的可证伪预测、真实成本与独立比较。
- 产品 A 仍被四个真实窗口阻塞，现有封存 BC5/BC7 的错误原因与标准格式的理论容量不能混为一谈。下一步先对新架构的品质/率失真基线作独立方案评审，而非自动续跑当前失败试验。
- 研究目录的原协议与报告按字节归档；原提交与标签可恢复所有旧源码，历史引用的原路径不可用新合同静默替换。研究脚本/实包/模型/证据继续在原路径保存，不清理真实失败材料。

## Git 历史定位与维护

| 关键版本 | 原 SHA | 归属 |
|---|---|---|
| 之前原主线 | `5661a03` | `archive/v4-original-main-20261225` |
| P0–P2 完整基线 | `6a5e012` | master 的历史祖先 |
| 自适应图元和精确复用 | `ae4af41` | master 的历史祖先 |
| 旧源物理研究 | `ad74eed` | master 的历史祖先 |
| 物理源新版本及离散诊断 | `355f7bd` | `archive/v4-research-complete-20261225` |
| 独立学习型材质（未合入代码） | `7ddbd98` | `archive/v4-learned-material-20261225` |

本轮整理亦建立 [产物目录与保护分类](../artifacts/gate_reports/workspace_consolidation_20261225/artifact_catalog.json)，目录保留原位置；未获证据确认的临时缓存不删除。

本次文档重构前 [完整 refs 与证据基线](../artifacts/gate_reports/workspace_consolidation_20261225/pre_consolidation.json) 包含原分支、跟踪文件 SHA 与全部既存账本 JSON 检查，以及可恢复 Git bundle。15 份归档文档（含 5 份旧核心合同）逐字节可核对 [归档清单](archive/v4-20261225/manifest.json)。原 `GATE0_OPERATOR_AND_RATE_CONTRACT.md` 在旧路径原样保留，以兼容算法登记和代码注释。

今后每项独立研究在本索引用一行链接记录**问题、相对旧研究差异、固定条件、实测范围、结论及证据**；活跃工作按 master 的统一路线图和现行合同执行。完整协议及原始证据不在此重复粘贴。

## PH1（2026-12-25）阶段一实际研究

统一协议在 master 8232091 冻结。[原协议与实际结果](research/20261225-phase1-physical-rate-baselines.md) / [最终决策](../artifacts/gate_reports/adaptive_phase1_20261225/phase1_final_decision.json)。真实独立标准BC固定混合15/16，对旧12/16新增3且零退化，剩1镜像O(2)窗；原封存BC未替换，B未打开。独立开发域12×8成熟LERC/Zstd实际包96个，83,260,366B，固定测试点完整适用品质 post 44/96，A-ready开发最低通过的已测率2.766174 bpp，全部包未达到0.25 bpp；此为有限实际基线而非数学下界。场景级结构/常量/描述信息共享须实包计费验证，阶段二未运行。


## PH1-FU（2026-12-25）阶段一补充与融合决策

master d16c441 冻结融合分层物理材质场研究方向与两独立问题；[同一阶段一报告追加结果](research/20261225-phase1-physical-rate-baselines.md) / [补充最终决策](../artifacts/gate_reports/adaptive_phase1_followup_20261225/followup_final_decision.json)。H3 几何源联合有限BC候选32逻辑/22真实GPU，12次HiGHS最优，15/16零退化，但最后镜像色差2.2341、坡度.14401仍失败，仅协方差.05776通过；H4 原始Intel ISPC WGSL成熟移植64逻辑/44实际GPU，两固定preset均13/16（相对H回退Mud/WFS），RTX5060两平面P50中位3.991/0.347ms（不是目标GPU或全尾段）。两研究合计330/330 Halo，全部实际软硬0差，170文件实例/919,972,236B独立审计，均未改原产品BC/源码/参考/Judge。固定H仍15/16、原封存A仍12/16，产品B不开放；依协议停止这两机制，不追加扫档、按考卷混搭或调整阈值。阶段二未运行，用户已确认融合方向而非完成新表示，优先评审跨材质/跨通道/跨频率物理分解的真实同品质计费；另行决策目标卡尾段。

## PH2（2026-12-25）：场景级共享物理材质表示

master cfb33b3 冻结原协议。[协议及真实结果](research/20261225-phase2-scene-shared-physical-fields.md) / [最终决策](../artifacts/gate_reports/adaptive_phase2_20261225/phase2_final_decision.json)。真实六景276材质、394个活跃源图；H5源级常量和无损去重实包2,041,987,131→1,899,236,107 B（6.99%），含作者Mip后5.60%，严格像素、引用、Halo一致。H6/PCA、显式因子、H7跨材质原型、H8 Haar及独立控制21个真实包574,678,304 B（含付费Mip诊断），252逻辑开发候选、183不同场、三路径实际Judge 549次；含H5共582次，1,940/1,940 Halo，硬软0差。原封存BC及H均10/12源对照A-ready；H5六景窗口两Post均3/6；原产品12/16不变。部分固定窗口的PCA2/原型有局部同门槛收益，固定整组无同品质净收益；显式物理因子与多尺度机制未证实收益，停止同机制扫描。最低三路径联合过门单窗3.992 bpp基础，非数学下界；0.25 bpp未达。117原受保护代码、59旧账本、15历史档案及冻结Judge/BC核验通过；产品B关闭，未开启阶段三，目标卡未认证。

## PH3-MIR（2026-12-25）：核心信息可替代性与有界联合坡度谱

原H9/H10/H11协议master451b367保存，H9/H11源成本负证据/H10合成保留但未完成联合Judge；用户改变方式为机制确证优先。master bafaf4c冻结MIR-L0，abeaea8冻结MIR-L1。[唯一报告](research/20261225-phase3-structured-conditional-material-fields.md) / [独立最终账本](../artifacts/gate_reports/adaptive_phase3_20261225/mir_final_decision.json)。四类真实开发窗44次Pre Oracle：N高频相位2/4（metal_0替换两坡度AC能量84%/82%），源全谱/低相位真实值免费，不是码率；共相位1/4、独立0/4，局部无保护置换0/4、源硬边/MA保护2/4但真实literal锚点13.53–19.13bpp。16真实base包12,582,199B、64独立宏冷读取+16重复、80对Halo0差、other7精确，低码率Normal子字段.0428/.07134/.08184bpp vs direct4.226；固定每种0/4完整Pre，direct2/4；全9 base22.94–22.975bpp、余七实付22.87bpp。方向谱/BRDF失败说明真实二阶cov匹配不足；固定短FIR与anchor未产生同品质收益，停止同机制。直接真实descriptor求多尺度期望坡度矩但非实际作者Mip/GPU认证。60完整适用Pre Judge，15项既有回归通过，保护原代码117/ledger59/档案15及PH2全部证据；原A=12/16、B关闭、未启阶段四、无生产变更。按研究停止规则进入架构复审，建议有本质区别的局部方向谱/确定性结构条件化机制，须用户批准后执行。

## PH3-LSP/PS/LS-ZB（2026-12-25）：局部方向谱原作者高阶Oracle与精确直接模式修正

master 5a38373/c01ec85/5c164b3 三协议冻结；[单一路线研究记录](research/20261225-phase3-structured-conditional-material-fields.md) / [最终独立决策](../artifacts/gate_reports/adaptive_phase3_20261225/lsp_final_decision.json)。两难窗4实际WOLA Pre Oracle无锚0/2、源Normal硬端点保护1/2(复杂窗，实际锚点5.54bpp、免费源局部幅谱)，方向窗checker4.947→1.528仍失门，局部分析预精确而重叠后漂移，不能否定全部局部谱。IPOL原作者PS真实v1.00源码634文件核验、原50轮512²两真实样本耗时361.606s，三种固定高带/源局部cov条件6次完整Pre 0/6；复杂窗条件化grazing成功但方向PSD/checker仍失败，停止此机制。实际精确Zstd源Normal全图方向窗0.011505bpp/复杂8.35745；4真实有界canonical无损基包方向Normal局部.104553bpp、全9 joint20.75821bpp，比原同包有损24.06409bpp减少13.74%且完整9 prepared原Pre通过；complex exact Normal8.57245bpp，非统一优势。16独立冷宏+4重复、Halo0、全9精确与旧实际prepared SHA相同；原两BC对照方向窗失败，不能产品通过。已独立保护117 code/59 ledger/15档案及15项测试通过，研究暂停同机制、进入 architecture review；未改原ABI/BC/Judge、不启阶段四。

## PH3-OSP（2026-12-25）：局部方向稀疏真实码流与成熟直接变换

master 45c8853 预注册，[唯一阶段三记录](research/20261225-phase3-structured-conditional-material-fields.md) / [独立审计决策](../artifacts/gate_reports/adaptive_phase3_20261225/oriented_sparse/final_decision.json)。MIT pyrtools 1.0.11 原作者实际逆只用实部，52个形状/band的单位权重验证Im独立响应为零；仍完整付费复系数。两窗10个真实base包35,607,852B；完整Pre dense 2/2且两窗Normal U8逐码精确但389.625/392.577bpp，固定sparse 0/4、0.25低频底21,237/21,032B>8192，1.0只选中0/18定向组，不能否决整个相位类；停止此固定机制。成熟BSD2 OpenJPEG 1.0名义档实际complex Normal 37,167B=1.134247bpp vs 旧258,051B=7.875092，同适用Pre门通过，真实全base净节省220,884B=19.13%；metal仅checker1.758>1.45失败。仍非场景/产品和全部Mip/GPU证据。独立核验50次冷读、Halo0差、other7逐实体帧相同。保护117/59/15及15回归通过，原A12/16、B关闭，无生产ABI/BC/Judge变化。保留成熟模式差异正信号，停固定方向稀疏机制，重新审查模式分工及全通道真实字节。

## PH3-AMF连续A/B/C/D/E（2026-12-25）：成熟全9模式与源物理结构保护

master 5a5a43b/8244eba/cdea631/6f9afb6/b0f540f 源前预注册，[唯一研究记录](research/20261225-phase3-structured-conditional-material-fields.md) / [全研究决定](../artifacts/gate_reports/adaptive_phase3_20261225/amf_campaign_final_decision.json)。固定12真实dev、168实际base包89,804,273B、129新增实际独立Pre/168逻辑；CharLS2.4.4官方BSD3成熟算法、A exact全12同源旧无损真省42.21%，J2K8 7/12、adaptive e4/e8 4/12、1/12；B真实付费最小值补偿2/12、1/12且成本高，停。C条件预测实际exact省2.22%、E4共同完整Pre4窗仅538B净省，停。D固定源物理差分界1/8，24实际完整Pre全部通过，16.95733bpp较完整12窗旧无损省52.05%，同e4共同7窗省17.88%/e8共同4窗成本增0.18%，未达Level2≥8Pre与≥6共同且≥30%净省。E Metal无损类别/过渡全9逐码等同已评判源，实际自适应Metal仅省4497B=0.81%/全9 .056%，停。仍未达场景0.25、无完整Mip/GPU/产品；12挑战窗严格MA直接成本1.44545bpp，非下界或场景代表。所有840独立冷读+重读、Halo0差；117/59/15前序保护、15回归全部核验，原A12/16、B关闭，未改原ABI/BC/Judge、未入阶段四。

## PH3-SGF连续A/B/C/D（2026-12-25）：原作者语义/程序图/来源与真实结构

master 1ed6680/4c5ddd0/7f954bb/3719e4a预注册，[唯一研究记录](research/20261225-phase3-structured-conditional-material-fields.md) / [总决策](../artifacts/gate_reports/adaptive_phase3_20261225/sgf_campaign_final_decision.json)。本地4,445 crop/889材质/26,670PNG/11场景文件无原作者graph/height，原H11逆积分机制不重复。A原材料真实639纹理绑定/394源图/6场closure，base省16,479,805B、含原authoredMip .685%，活源93,072页全精确，6旧样本同字段36逻辑复用。B原author MaterialX图真实3882B=.118469bpp正控制，原shader/参数/依赖实费且独立区域零差，参考库16.8MB未静态/目标卡认证；两真实baked窗图only0/2，graph exact成本增8.27%，D门源候选两个均actual direct fallback，实际4同字段复用（保留native context异常和一纹素全图vscanonical边界差异）。C合法两官方原height资源17,383,765B，对齐门未过；strong metal_1原tar G与作者GL相关+.99349、与DX−.99350，loader实际精确255−G，需独立来源审查并授权修正，未改变原料/参考/Judge。D三真实全12场集合/36实际字段全exact，16²D4+offset实际33.51960bpp>旧AMF exact20.44018，跨材质244实际refs，停固定机制。SGF四机制全部独立审计、117/59/15历史保护、15回归通过，原A12/16/B关闭，无产品GPU/Mip新认证，无阶段四。

## 全局战略复审与治理重置（2026-12-25）

审查基线master d539444fc8f9e147be48288eee372394eb993ee4；用户批准从预设架构/阶段实施切换为目标与证据驱动。L0–L3和历史阶段作为候选、非最终架构；旧“下一步”不自动执行。生产几何/UV、原物理参考、冻结Judge、BC、ABI、所有原始包/失败证据及PH1–PH3报告全部保留。原A=12/16、B关闭、PH4未启、目标卡新完整链未认证。已有GTX1650Ti尾段单核历史实测不冒充冷路径。

核心不确定性是严格品质下必须付费的作者信息及真实场景覆盖，而非预先判断分层/某类算法正确或错误。AMF真实品质进展16.95733 bpp/12/12适用Pre保留；三实际矩阵 [AMF](../artifacts/gate_reports/adaptive_phase3_20261225/amf/judge_matrix.json)、[AMF物理](../artifacts/gate_reports/adaptive_phase3_20261225/amf_physical/judge_matrix.json)、[AMF条件](../artifacts/gate_reports/adaptive_phase3_20261225/amf_conditional/judge_matrix.json) 的144行免费后验选择固定12窗4,644,744 B/11.81219 bpp，仅为菜单诊断，非合法source-only编码、整景率、Post或数学下界。SGF原图0.118469 bpp正控与baked逆拟合负结果分开；两GL/DX方向/来源疑点独立审查，不擅改参考亦不推论全库。

后续 [唯一研究路线图](MASTER_EXECUTION_PLAN.md) 按K0–K4问题评审，首先源真值及条件信息容量/真实分布；强参考、标准BC独立归因，物理响应等高风险方向需证据和授权。成熟开源/作者实现为强制准入，禁止简化Demo失败否定完整机制。本轮仅治理重构，未启动新研究、训练、生产实现或重签证书。


## K0/K1（2026-12-25）源真值、信息替代与实际场景覆盖

协议提交24c3e1e，[唯一报告](research/20261225-k0-k1-source-information-capacity.md)、[总决策](../artifacts/gate_reports/k0_k1_20261225/final_decision.json)、[全复现清单](../artifacts/gate_reports/k0_k1_20261225/campaign_reproducibility_manifest.json)。新四train TAR固定首位官方配对4/4、旧对照2/2均证实原normal_dx像素GL方向，现loader反转矛盾；下载62.85MB，独立重算6/6，438历史实际文件2.13GB核SHA匹配。约90.407%真实六景共同显示面积SpecGloss/DDNA→MR，作者F0/透明/扩展/Mip/几何覆盖分离；不得据六源推全库，建议另审批版本治理，冻结数据/参考不变。

真实6场景276材质共同显示N=1,140,117,504，Bistro92.826%，3,907对齐512候选，联合全9常量core只有3.8042%面积；18 H5/SGF-A实际包及Bistro作者Mip核验，SGF源transport含已有Mip2,388,898,774 B非全9合格产品。原生真实12目标8独立donor冻结；96oracle 0/96（Aux合取也0）；Raw自比9/12，P1 12/12，三个原自比为G3低码金属泄漏；48实包Pre，direct e8 3/12、donor e8 0/12、donor e0/AMF exact 12/12同一P1。base10.37313bpp exact vs donor e0局部27.32628、含活跃bank31.99768、全bank32.89949；按活跃bank同品质3.085倍而非收益，12窗无一局部e0比exact小。105实付文件82,688,346B（432诊断矩Mip级），独立SHA/索引CRC及抽读一致，168独立适用Pre评估。样本仅0.27591%总共同显示面积，未测不能免费，诊断Mip非原作者/生产Mip，无新Post/GPU。按预注册停止固定donor机制，不外推全部共享范式或信息论下界，无合格新整景率，A=12/16、B关闭，K2/K3/K4/PH4未开。


## SG-V1（2026-12-25）：独立源数据来源治理与可信物理参考候选设计

master 6693829先冻结 [协议](research/20261225-source-governance-trusted-reference-design.md)（SHA f295b489...），[实际报告](../artifacts/gate_reports/source_governance_20261225/final_report.md) / [最终独立审](../artifacts/gate_reports/source_governance_20261225/final_decision.json) / [全实物清单](../artifacts/gate_reports/source_governance_20261225/campaign_reproducibility_manifest.json)。五TAR真实4,227,491,840 B，889资产、4445裁片、26670张PNG全512² U8，无色彩/透明度声明、meta仅name/tag；历史720/80/89分割保留，protected test仅字节/元数据不解码；完整有序六PNG字节跨分割重复0，24单字段SHA重合不能证明或排除语义泄漏，105原始offset独立验证。官方MatSynth固定5d5c84b声明GL/normal.png，本地v22原始转换链、逐资产官方row映射仍缺。固定12 slot中7实际（3严格GL/4不确定、另外5不可测），累计K0六+SG1三跨3提供者严格局部对应，旧loader在对应源比较显著改变方向，非全库结论。官方Khronos固定6927e3f，5/5 GLB原发布精确字节身份，许可证独立；Bistro 343 PNG fallback缺失；six scenes 17声明core9/13关联组/0新P资格，234经语义投影占90.4074%面积。原V4/V4.1实际32个旧参考及其来源和冻结承诺不改。R0/A/P/C/J候选版本分层，成熟JSON Schema、93实际证据SHA、322登记、12负控拒绝；V1前缀原样保留，最终V2追加封印，无新物理参考数组/发布/训练/产品资格。原A=12/16、B关闭，不推K2/K3/K4/PH4、不改任何生产或旧参考。下一轮需明确审批可信原生新参考构建/独立核验及发布，不能自动翻转全库或拿旧观察样本当新blind。


## NREF-1（2026-12-25/26）：实际原生物理参考与感知品质校准

用户明确工程目标是实际渲染肉眼近乎无损、非逐像素无损；来源治理够用即可，不追加商业供应链审核或全库溯源门。master 59709ac先冻结[协议](research/20261226-native-physical-reference-perceptual-calibration.md)，[实际报告](../artifacts/gate_reports/native_reference_20261226/final_report.md) / [总审](../artifacts/gate_reports/native_reference_20261226/final_decision.json) / [实物清单](../artifacts/gate_reports/native_reference_20261226/campaign_reproducibility_manifest.json)。8固定原生1024²材质，32个native512开发/回归窗，实际新增下载2张源1,490,976B，10.61s构建。原图91,521,853B / P物理335,545,344B / C九U8投影75,498,496B，非压缩码流。75/75封存文件与288点独立源映射，P误差≤1.5994e−7、C≤0.49814码。原冻结Judge16基础+7补充适用阈；V4 A0原图自比10/16、V4.1 3/16及K1 3/12失败均仅绝对Metal属性先验与GT区间冲突，不是压缩相对失真。成熟已有GGX十探针及FLIP1.7 1280最终有效调用166.5s；all320 identity同源0，普通96均值 C .00464186 / Y flip .10355713 / half .04628471，镜面和掠射另记，独立材料/窗口/控制/参考及8接触图SHA一致，固定探针重算完全吻合。不以数值臆定新JND/生产合格，不添新gate；NREF-1可直接用于后续获批感知容量研究，旧V4/V4.1/BC/Judge/ABI原样，A12/16/B关闭。无新编码、K2/K3/K4、训练、实际压缩率或新blind承诺。


## K2-A（2026-12-25/26）：成熟高容量真实付费感知率失真首轮

用户批准正式R/V/D/P研究纪律 master6f09978，冻结[协议](research/20261226-k2-perceptual-rate-distortion.md) master67895c4，[实际报告](../artifacts/gate_reports/k2_perceptual_20261226/final_report.md) / [独立总决策](../artifacts/gate_reports/k2_perceptual_20261226/final_decision.json) / [全实物清单](../artifacts/gate_reports/k2_perceptual_20261226/campaign_reproducibility_manifest.json)。八NREF native1024²源：JXL0.13.0/OpenJPEG2.5.4 128实档64选中真包；官方RTXNTC0.9.2b原版24份1万步全weight/latent实际付费、24真实TGA独立九通道第四标量验证；H1成熟固定24 DDS/8实际C解码，合计96完整真实候选91,221,488B，各自136s/111s/18s；包头/计费/CRC/独立解码再审。96固定top-left+96额外固定窗1920实际FLIP，32完整四窗cohort、50真图；JXL .264285/.707519/2.424996bpp普通 .088976/.066611/.035699；J2K .194312/.843113/3.560077→.103049/.067368/.038458；NTC1.258411/3.908157/6.797054→.060499/.044103/.036488，BC24.003387→.018104，C锚.004674、half .046591。J2K低率8/8实际费率预算非可见保真；瓦片.238真实图裂纹消失，非旧Judge过严。官方单一.25探针预注册37749c8，CLI真实Cannot select a latent shape for 0.250 bpp，无码流即停，不是数学界。简单塑料.464普通≈其BC，异质性信号；SciPy HiGHS事后乐观真实菜单oracle .237219/.985295/3.961476bpp普通.089998/.057227/.030543（非合法选择器或全场景）。历史物理检查仍诊断、不造新感知门。K2-A固定机制实际完成、停止盲扫，不承诺.25/长期高品质；新源结构/可替代细节机制另提案，原生产A12/16/B关闭、Judge/ABI/BC/冻结参考不改、未启动K3/K4/PH4或新blind。

## K2-B → K2-B2（2026-12-26/27）：作者确定性结构条件化微结构与零封装税有界 `288×288` 推进

`K2-B` 冻结提交 `9830d17`+`67c6288`，`K2-B2` 预注册锁定 `68341fa`；[唯一研究记录](research/20261226-k2b-author-structure-conditioned-microtexture.md) / [`K2-B` 报告](../artifacts/gate_reports/structure_perceptual_20261226/final_report.md) / [`K2-B` 决策](../artifacts/gate_reports/structure_perceptual_20261226/final_decision.json) / [`K2-B2` 报告](../artifacts/gate_reports/structure_perceptual_k2b2_20261226/final_report.md) / [`K2-B2` 决策](../artifacts/gate_reports/structure_perceptual_k2b2_20261226/final_decision.json)。在 5 个 `NREF-1` `512²` 窗口上，`K2-B`（官方 `libjxl v0.13.0` + `EmbarkStudios/texture-synthesis v0.8.2`）证实结构位置因果性（错位 `ora_wrong` 在 `Tiles089`/`MetalPlates011` 锁相 `FLIP` 恶化 `2.09×`/`2.43×`，去微结构 `rSWD` 恶化 `1.35×–3.77×`），但五分项账单揭露 `7×JXL` 残差流（`24,697 B`）+ 原始 `i16` Zstd exemplar/guide（`24,343 B`）占 `60,389 B`（`1.843 bpp`）的 `81.2%`。`K2-B2` 采用纯源无量纲离群门控（`Z>=3.2`，零调参将 `GreyPlaster`/`Plastic015A` 结构面积压至 `0.08%`/`0.02%`）、紧凑 `.oegk2b2` 容器及 `4×288×288` 局部并行微结构（原生 C++20 `MicroPriorV2` `79 B` 与整数锚定保方差 `Hex-Tiling`，`50/50` Halo `0.0` 差，`17/17` 含合法 CRC 内层损坏/错维篡改拒收），五材质均率降至 `0.4595 / 0.4971 bpp`（削减 `3.71×–4.01×`，总耗时 `1335s→216–263s`）；`GreyPlaster` `b2_hextile` 在 **`0.1760 bpp`** 达成肉眼近乎无损（`rSWD 0.00942` vs 同字节 `direct_jxl` `0.02485`，高频滚降 `1.57` vs `33.35 dB`），`b2_microprior_v2` 达 `0.1208 bpp`（低于 `direct_jxl d=25.0` 底线），`Tiles089`（`0.6407 bpp`）与 `Plastic015A`（`0.0343 bpp`）`rSWD` 均优于同字节 `direct_jxl`；渲染图同时锁定 `Fabrics0039`/`MetalPlates011`/`Tiles089(mp_v2)` 剩余伪影均来自盲坐标 `(768,768)` exemplar 混入镂空洞/灰缝/单点凹坑。

## K1-SG（2026-12-26/27）：Bistro 唯一有效源槽压缩与客户端着色器在线 `SG/DDNA → MR` 整景账本

master `79ddb34` 预注册，[研究记录](research/20261226-k1-bistro-source-slot-online-sg2mr.md) / [实际报告](../artifacts/gate_reports/bistro_slot_sg2mr_20261226/final_report.md) / [总决策](../artifacts/gate_reports/bistro_slot_sg2mr_20261226/final_decision.json) / [实物清单](../artifacts/gate_reports/bistro_slot_sg2mr_20261226/campaign_reproducibility_manifest.json)。实测 `Bistro` 全部 `254` 在用材质（`199 ddna` + `35 specular_glossiness` + `20 metallic_roughness`）、`338` 源 DDS（`329` SVBRDF + `9` `em`）：离线 `specgloss_to_metalrough` 在 `175/254` 材质合成非恒定金属度（其中 `80` 材质无 `_spec` 图），按工作流语义裁剪后的唯一活源槽将通道纹素从 `9.459G` 缩至 `4.438G`（`2.131×`）。整景 `256²` 瓦片无损 `Zstd-3` 由 `M9-Expanded` `2,078,855,211 B`（`15.824 bpp`）及 `M9-Dedup` `1,625,509,183 B`（`12.373 bpp`）降至 **`1,276,882,252 B`（`9.719 bpp`，含 `15,241 B` 全材质多工作流绑定包，无损省 `1.628×` / `-38.58%`）**；GPU `BC7/BC5/BC4` 显存由 `3.153 GB` 降至 **`1.725 GB`（省 `1.828×` / `-45.31%`）**；全 `329` 源槽 `libjxl d=1.0` 整景 **`189,118,656 B`（`1.440 bpp`）**。14 窗（8 分层 + 6 跨工作流边界）真实落盘 `.zstslot` 零源无损在线 vs 离线浮点差 `≤ 1.4e-6`（消除离线 `U8` 量化 `FLIP 0.0006–0.0188`），有损 `JXL d=1.0` `8/8` 窗口 `FLIP` 优于展开有损，同时查明暗部有损振铃需着色器 `metallic < 0.02 → 0` 死区保护。不冒称 `0.25 bpp` 达标或产品通过。

## K3-GP（2026-12-26/27）：`GEOM554` 有效 UV 沟槽填充与目标卡 `GTX 1650 Ti` 独立可达性检验

master `79ddb34` 预注册，[研究记录](research/20261226-k3-geom554-uv-gutter-padding.md) / [实际报告](../artifacts/gate_reports/k3_uv_gutter_20261226/final_report.md) / [总决策](../artifacts/gate_reports/k3_uv_gutter_20261226/final_decision.json) / [实物清单](../artifacts/gate_reports/k3_uv_gutter_20261226/campaign_reproducibility_manifest.json)。16 个 `V4.1` 窗口 `100%` 匹配 `seal.json` SHA，全部 `72` 组独立 BC 宏块组于评测前冻结落盘。本机真实 **`NVIDIA GeForce GTX 1650 Ti`** 实测现行封存尾段 `P50 = 0.600–0.612 ms`/宏块、`288` 宏块软硬解码 `0.0` 差、`360/360` Halo 通过。全域 `10-bit GEOM554` 零阶 Voronoi 沟槽填充使 `H` 从 `15/16` 降至 `11/16`（封存尾段 `12/16 → 9/16`），按预注册停止规则证伪全域直接开启；但在第 16 窗 `vintage_radio_transceiver_0_reflection` 上将 `o2_lab_de_p95` 从 `1.4633` 压至 **`0.2235`（过门）**、`o2_slope_mean_jump_p95` 从 `0.13172` 压至 **`0.10655`（过门）**，仅剩零阶复制造成的 `o2_lean_cov_jump = 0.2266 > 0.080`，并精确锁定其余 4 窗退化由 `GEOM554` `10-bit` UV 量化裁边（`fx_minus_geom = 24..361 px`）与冻结 `Judge V3` 在未填充 `gt_maps` 上跨边界卷积共同引起。原封存 Judge/BC/V4/V4.1 一字节未改，产品 A=`12/16`、B 关闭。


## K2-B3 + K1-SG2 台阶 1（2026-12-27）：平稳内域样块净化、中尺度基底+无损 Modular 发丝裂纹分层与 `Bistro` 全景 `329` 活源槽真实大账

master `2530021` 预注册，[唯一研究记录](research/20261227-k2b3-purified-multimodal-bistro-whole-scene-rd.md) / [实际报告](../artifacts/gate_reports/step1_purified_bistro_20261227/final_report.md) / [总决策](../artifacts/gate_reports/step1_purified_bistro_20261227/final_decision.json) / [实物清单](../artifacts/gate_reports/step1_purified_bistro_20261227/campaign_reproducibility_manifest.json)。严格基于腐蚀不透明平稳内域 `I_eroded = Erode_9x9((~band)&(Alpha>240))` 最小峰度+峰值因子+零微裂隙净化 `64²` 样块、纯源侧四模态路由器（镂空/强周期晶格/`32×32` 块 Voronoi UV 沟槽一维拉伸/多区域非平稳/相位锁定结构法线自动走 `Direct-JXL`，平滑走 `0 B` 微结构 + `[-0.95,+0.95]` 全局 TPDF 抖动）以及“去气孔中尺度基底 + 零掩码税单路 `1:1` 无损 `Modular` 发丝细裂纹层 + 全局坐标 `288×288` 求值”：① 在 `NREF-1` 上彻底根除 `K2-B2` 盲坐标污染、`Plastic015A` 量化迷宫等高线与 `MicroPriorV2` 重尾 GSM 方块凹坑，五材质主集均率由 `0.4971` 压至 **`0.3482 bpp`（`b3_router`）/ `0.2514 bpp`（`b3_hextile`）/ `0.2196 bpp`（`b3_microprior_v2`）**，其中 `Tiles089` 压至 **`0.2701 / 0.3127 bpp <= 0.35 bpp`**（砖面细裂纹亮度保持率提升至 **`50.12%–50.35%`** vs 同字节 `direct_jxl` `7.93%` 与 `K2-B2` `22.23%`）、`MetalPlates011` 压至 **`0.2089 / 0.2337 bpp < 0.25 bpp`**、`GreyPlaster` 压至 **`0.0447 / 0.0872 bpp`**、`Plastic015A` 压至 **`0.0135 bpp`**（`442 B`），在 `5/5` 主集及扩展全 `8/8` `NREF-1` 材质上实现对同字节 `direct_jxl` 的 `100%` `rSWD` 只赢不输（`160/160` Halo `0.0` 差）；② 在 `Bistro` 全部 `254` 材质、`329` 张唯一 SVBRDF 源槽上落盘 `1,316` 份真实 `.oegbs3` 源槽包与 `.oegidx` 目录（`50/50` 多模态槽 Halo `0.0` 差，双侧对称 `cjxl -e 7`），编码内根治 3D 道具 UV 图集沟槽条纹（`mat 8` `Ord FLIP 0.0657`、`mat 129` `0.0484`）与 `4K` 结构法线掠射崩塌（`mat 202` `Grazing82 FLIP 0.1681 vs 0.1673`），在严格视觉不退化下将整景真实码率由 `K1-SG JXL d=1.0` 的 `1.4395 bpp`（`189.12 MB`）及同档 `Pure Slot-Direct-JXL` 的 `0.4801 / 0.3083 bpp`（`63.07 / 40.50 MB`）压至 **`Tier-HQ 0.4263 bpp`（`56.00 MB < 0.50 bpp`）与 `Tier-Target 0.2796 bpp`（`36.74 MB < 0.30 bpp`，全显示 `0.2777 bpp`，`5.15×` 压缩，12 窗均值 `rSWD 0.01269` 等价同档 `Direct-JXL` `0.01266`）**，并精确拆解距 `0.250 bpp` 最后 `0.030 bpp`（`3.89 MB`）的三项台阶 2 边界：网格有效 UV 三角形占空掩码（`19.17 MB` UV 图集）、保 NDF/LEAN 二阶矩结构法线编码（`17.69 MB` 结构法线）与在线 `SG→MR` 非黑暗电介质 `spec < 0.048 → metallic = 0` 前置保护（`15/15` 窗 `metal_leak_p99 = 0.0`）。原生产合同、Gate A (`12/16`)、Gate B（关闭）与全部封印不变。


## K2-S2A 阶段 2A（2026-12-27）：网格有效 UV 占空掩码净化攻克 `Bistro <= 0.250 bpp` 与 `2×2` 斜率协方差结构法线 `Mip 0` 诚实止损 / `Mip >= 1` 证实

master `3d816de` 预注册，[唯一研究记录](research/20261227-k2s2a-uv-mask-and-slope-covariance-bistro.md) / [实际报告](../artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/final_report.md) / [总决策](../artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/final_decision.json) / [实物清单](../artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/campaign_reproducibility_manifest.json)。针对台阶 1 剩余 `3.89 MB`（`0.2796 → 0.2500 bpp`）缺口，在 `Bistro` 全 `329` 张唯一 SVBRDF 源槽上落盘 `5 × 329 = 1,645` 份 `.oegbs2a` 实包与 `5` 份 `.oegidx` 索引（全 `5` 组多模态槽 `2,820/2,820` 宏块 Halo `0.0` 差，`14/14` 重签外层 CRC 内层篡改拒收，上游 `xirtus/Mapsynth` `f214b8b` `trace_mips.wgsl` 逐点对拍 `< 1e-6`，`bistro.gltf` 与 `GEOM554` 定点 UV 掩码 `IoU = 0.980–0.988` 且 `6 px` `M_safe` 活跃覆盖 `100.0%`）：① **机制 2（`mode = 4` `2×2` 子纹素斜率协方差）在 `Mip 0` 触发预注册止损并证伪 vs 在 `Mip >= 1` 正面证实**——在 `Mip 0` 点采样下，`mat 202` `4K` 鹅卵石 `82°` 掠射 `Grazing82 FLIP` 从 `0.219449` 恶化至 **`0.367000`（`Δ = +0.147551 > +0.015` 止损线）**，接触单确认 `1–3 px` 砂浆窄沟与倒角亮边属相位锁定地平线、不可由零均值二阶协方差随机微扰恢复，按规则立即关闭 `Mip 0` `mode = 4`（拒绝冒领 `S2A_Joint_Target` `23.573 MB` / `0.1794 bpp`）；反之在 `Mip 1..3` 经 `trace_mips.wgsl` 审计证实 `tr(ΔΣ)` 折算粗糙度稳定优于无 `ΔΣ` 普通 `1/2` 法线降采样（`Mip 3` 粗糙度偏差 `-0.01601 → -0.00151`、`Grazing82 FLIP` `0.10232 → 0.08069`、`rSWD` `0.00638 → 0.00444`）；② **单靠机制 1（`S2A_UV_Only`，`68` 张结构法线 `100%` 保留 `1:1` 原生分辨率）实打实攻克 `Bistro <= 0.250 bpp`**——全景精确 Sutherland-Hodgman `[0,1]^2` 半平面裁剪保守 UV 光栅化检出 `224/329` 张部分占空 UV 槽（平均有效占空 `62.43%`），岛内 `9×9` 腐蚀样块净化、`M_safe` 外死区沟槽平滑与 `1/16` 占空方差增益包络（配 `2×2` 单调 `Catmull-Rom` 与闭环 VarDCT `F0` 振铃抑制）将多模态覆盖从 `43` 张翻倍至 **`95` 张（`60 Hex + 35 NoMicro`）**，在 `15+3`（`18`）审计窗零掠射退化、零沟槽条纹且 `18/18` 窗 `metal_leak_p99 = 0.0` 下（`mat 202` `Grazing82 FLIP 0.2200 vs 0.2194`、`mat 8` 有效 UV `rSWD 0.05578 vs 0.05569`、`12` 窗逐材质有效 UV `rSWD 0.01740 vs 0.01707`）较台阶 1 再省 **`4,133,625 B`（`4.134 MB`）**，将整座 `Bistro` 压入 **`Tier-Target 0.248161 bpp`（`32,601,747 B = 32.602 MB <= 32.843 MB / 0.2500 bpp`，全显示 `0.246440 bpp`，较 `K1-SG JXL d=1.0` 压缩 `5.80×`、较无损源槽 `Zstd-3` 压缩 `39.17×`）** 与 **`Tier-HQ 0.374005 bpp`（`49,134,379 B = 49.134 MB`，较台阶 1 省 `6.870 MB`）**；同时明确整槽 `JXL` 冷读（`P50 = 65.3 KB / P95 = 711.0 KB`）与 `WGSL` `256×256` 瓦片化未完成范围。原生产合同、Gate A (`12/16`)、Gate B（关闭）与全部封印不变。

## 2026-12-27 治理复核

基线为 `master` 的 `0b8e5e24f4daede2967e136ed477232ab6d5cbb3`。本条记录文档整理与已归档费用复算。既有结论、预注册和证书按原时点解释。研究方向与重新启用条件见[唯一研究路线图](MASTER_EXECUTION_PLAN.md)。

### S2A 的证据范围

- [研究记录](research/20261227-k2s2a-uv-mask-and-slope-covariance-bistro.md)与[本地总决策](../artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/final_decision.json)分别记录协议和执行结果。`s2a_uv_only_target` 的 329 份包合计 32,580,564 B，加绑定 15,241 B 和目录 5,942 B 得 32,601,747 B。按 1,050,988,544 逻辑纹素计 0.248161 bpp。原 0.25 档只余 241,645 B。
- 同口径 12 个有效 UV 窗口逐材质均值如下。UV Only 相对 Direct 的 rSWD 增量 0.000330，符合原协议相应容差。相对直接编码的比较与相对原作的视觉保真分别解读。旧台阶 1 报表使用的裁窗、保护路径和聚合方式按原记录保留。

| S2A 中重新评价的 Target 路径 | 普通 FLIP | 掠射 82° FLIP | rSWD |
|---|---:|---:|---:|
| Direct | 0.076417 | 0.096529 | 0.017067 |
| 台阶 1 多模态 | 0.088897 | 0.105256 | 0.017368 |
| S2A UV Only | 0.090426 | 0.105374 | 0.017397 |

- 本轮 2,820 对 Halo 来自研究解码审计。独立有界子流经过真实 BC 尾段后的重叠字节、完整 Mip、全景镜头运动及目标卡整链仍需验证。已有封存尾段对拍另见 [K3-GP](research/20261226-k3-geom554-uv-gutter-padding.md)。
- [台阶 1 本地账本](../artifacts/gate_reports/step1_purified_bistro_20261227/final_decision.json)中，NREF-1 的 `8/8` 指八个已知 512² 窗的路由 rSWD 比较，Direct 实际命中字节上限 `5/8`。Tiles089 的 `50.12%` 是 76 个所选像素的平均亮度落差保持率。后续引用时保留样本、指标与预算命中范围。

### 预算推导的复算方法

使用 `artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227/bistro_slots_s2a/` 下 `meta/im_*.json` 的 `packets.s2a_uv_only_target`。按唯一 `im_i` 与对应 `.oegbs2a` 长度核对，字段和包括 `framing_bytes`、`base_or_meso_bytes`、`aux_and_hairline_bytes`、`micro_bytes`。以下来自已有元数据与文件长度，未重新编码或评价图像。

| 分组 | 槽数 | 载荷 B |
|---|---:|---:|
| Direct 中 `phase_locked_structured_normal_relief` | 68 | 16,358,878 |
| Direct 中 `alpha_cutout_or_translucent` | 37 | 8,050,998 |
| 其余 Direct | 129 | 6,171,265 |
| Hex 与 NoMicro | 95 | 1,999,423 |
| 合计 | 329 | 32,580,564 |

- 预算反事实。只把前两行设为免费，其他费用照付，`8 × (32,601,747 − 16,358,878 − 8,050,998) / 1,050,988,544 ≈ 0.06236`。该值只描述特定账本的剩余费用。
- 固定字段示例。逐槽计算 `ceil(W/16) × ceil(H/16)`，合计 5,862,580 格。每格固定 1 B 约占 0.04463 bpp。这里假设全覆盖、无熵压缩，未含其他字段。
- 目录示例。逐槽按宽高分别整除 2、最小为 1，计至 1×1。逐级求 `ceil(W/256) × ceil(H/256)`，基础层 22,906 块，全链 33,091 块。若额外每块 8 B，目录就要 264,728 B。该布局仅用于预算估算。
- 回退归因。按 `mode == 3` 且 `mesh_uv_occupancy < 0.98`、有效纹素至少 64 筛得 164 槽、18,972,974 B，与上表存在交集。参见[原研究编码器](../artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227/codec_s2a.py)的 `encode_bs2a_multimodal_slot_packet`。透明提前返回和结构法线回退均可返回预先生成的直接包。该组字节表示受影响的总载荷，实际可省量未知。

### 历史定位与本机可用性

本次在治理前七份活跃文档中核对了 90 个不同的本地链接目标，34 个历史产物在此工作区缺失，均位于 `artifacts/gate_reports/`。仓内[归档清单](archive/v4-20261225/manifest.json)的 15 份快照逐份 SHA-256 吻合。上文列出的三枚 `archive/*` 标签未在本地列出。`5661a03`、`355f7bd` 可解析，`7ddbd98` 在本地未解析到。此记录仅描述本机快照。

旧路线图单列的补充定位保存在此。历史路径缺失时，可先查同一研究的仓内记录及上述 Git 基线。

- [SGF 来源诊断](../artifacts/gate_reports/adaptive_phase3_20261225/sgf_author_height/source_handedness_diagnostic.json)与[源方向研究记录](research/20261225-phase3-structured-conditional-material-fields.md)。
- [官方 RTXNTC 单一 0.25 档补充协议](../artifacts/gate_reports/k2_perceptual_20261226/ntc/lowrate_probe_protocol.md)，原 SHA-256 `3490eb1c6285dc2b9da99ffa4e39cf1396d4b8512e9423d69b14b38a7aac7efd`。见 [K2-A](research/20261226-k2-perceptual-rate-distortion.md)。
- [K2-B 实际字节匹配澄清](../artifacts/gate_reports/structure_perceptual_20261226/representation/rate_match_protocol.md)，原 SHA-256 `083477e8b6c6f3c7fc9b93349f9653fd31fe0c3dd868c97785e56473e9e237fb`。见 [K2-B](research/20261226-k2b-author-structure-conditioned-microtexture.md)。


## K2-IC1（2026-12-27）：烘焙材质结构成本、法线排列归因与 Direct UV 无效域支线

预注册与结果见[唯一研究记录](research/20261227-k2-ic1-structure-capacity-direct-uv.md)。预注册提交 `03d7b7f5fe4449ee3cce2d2d5ff0626e6de740a8`，协议 SHA-256 `39f6ba48776444b7c76e4d0dd8e0b92c6d2a036317ff53dff33300d5946576d6`。本轮 12 个主线窗口、60 份容量包和 24 份 Direct 包通过 SHA、CRC、字段和、独立解码与配对测量。新增研究源码在 `scripts/research/k2_ic1/`，结果在 `artifacts/gate_reports/k2_ic1_20261227/`。

主线结构带平均占 13.31% 纹素，定位字段平均 0.05615 bpp。逐值回填的 `exact` 平均 25.06105 bpp，`band` 5.08263 bpp，`select` 5.22487 bpp。结构位置有视觉价值，但当前结构带加直接残差表示的空间费用过高，按预注册止损停止低率扫描。2×2 法线交换相对 C9 的掠射 FLIP 在 12/12 窗口恶化，平均增加 0.030760。固定到选择种子在 NREF-1 8/8、Bistro 4/4 窗口改善，但选择费用使总包略增。下一步应研究共享结构坐标、横截面参数、实例形变和稀疏例外，不应继续调当前逐值残差。

Direct 支线使用 MPEG TMC2 `f891c019fea86e46bed367532248eb25e2c49503` 的锁定源码。六槽原始 462,256 B，平滑、Smoothed Push-Pull、Harmonic Fill 分别节省 110,494、119,022、119,826 B，对应 S2A 其余账本不变的反事实基础 bpp 0.247320、0.247255、0.247249。原生有效区平均掠射 FLIP 0.068877，三臂 0.068954、0.068937、0.068877。一级 box 过滤掠射 FLIP 0.049231，三臂 0.049798、0.049992、0.049958。保留为局部工程候选，暂不升级为通用机制。

本轮未测完整生产码流、真实冷读硬界、完整 Mip、WGSL、3D 相机运动、VT 页切换、Khronos 五景或独立留出。不改变生产合同、Judge、BC 尾段、冻结参考、第一阶段 `0.18–0.21 bpp` 或长期 `0.025–0.050 bpp` 目标。


## K2-R2-POC（2026-12-28）：基于 PyTorch CUDA 的路线二因果结构与微表面逆向重编译极速样板

预注册与结果见[唯一研究记录](research/20261228-k2-r2-gpu-inverse-procedural-poc.md)。预注册提交 `49a0aa64112f4350e44e3419768a80ce11a66550`，冻结协议前缀 SHA-256 `f1886eb0c95a725f8a9611161fa8288076b8dbf268991954c1fe9435f19c5abe`。新增研究源码位于 `scripts/research/k2_r2_poc/` 并登记 `third_party/algorithms.toml`，实包、静态先验、总账与 6 幅 `1536×1624` 四列四行高清对比图归档于 `artifacts/{tmp_probes,gate_reports}/k2_r2_gpu_poc_20261228/`。

在本机 `NVIDIA GeForce GTX 1650 Ti (4 GB)` 上经 `gpu_lock` 对 `Bistro` 三套完整 `4096×4096` 九通道硬骨头材质（`mat 202` 鹅卵石、`mat 5` 剥落混凝土大砖、`mat 19` 建筑木门 3D UV 图集，合计 `50,331,648` 逻辑纹素）执行 PyTorch CUDA 逆向拟合与完全脱离真值的独立 `288×288` 乱序解码（共享静态微浮雕核包 `5,432 B`，单材质神经权重 `0 B`、像素 DCT `0 B`）：三套 `4K` 实包分别为 **`43,260 B`（`0.02063 bpp`，`32.06 s`）、`36,557 B`（`0.01743 bpp`，`26.41 s`）、`47,435 B`（`0.02262 bpp`，`6.96 s`）**，合计 **`127,252 B`（平均 `0.02023 bpp`，含未摊销静态包 `0.02109 bpp`）**，较 `S2A UV-Only`（`4,040,612 B`）真实压缩 **`31.75×`**、较 `Direct-JXL`（`5,435,664 B`）压缩 **`42.72×`**、较 `24 bpp` 标准 BC 压缩 **`1,186.6×`**；单宏块冷读 `1,130–2,086 B`，`72/72` 浮点接缝最大绝对差 `0.0`，真实 WebGPU `bc7_bc5_multimode_tail.wgsl` 硬件页 Halo 差异 `0 Bytes`（尾段中位 `0.577–0.598 ms`），`12/12` 篡改包拒收。

视觉与无截断 `1e-12` GGX 物理审查忠实定性为**系统与码率突破成立、视觉部分成立**：`mat 19` 高占空油漆木门主窗 `[0, 3584]` 在 `0.0226 bpp` 下消除 `Direct-JXL` `10.86 dB` 高频涂抹（`PSD = 0.00 dB`），强坡面方向余弦 `0.9924`，有效普通 `FLIP 0.2122` 优于 `Direct-JXL 0.2131`，`rSWD 0.0379`；`mat 5` 活跃窗 `[2560, 2048]` `rSWD 0.0334`、`PSD 0.00 dB`；但高清放大图同时暴露线性 `13×13` 卷积微浮雕在 `mat 5`/`mat 202` 上呈均匀高斯砂纸纹而未能重现离散光滑表皮/阶跃剥落陡坑与块状矿物解理面、一维整行投影在蜿蜒鹅卵石行上合并奇偶行（`ky=14` vs `28`）、以及 `mat 19` `[0, 0]` 局部斜面多边形未完备分区留有柔和过渡高光三项真实差距。下一阶段聚焦全局静态 `<= 4 MiB` 共享非线性微表面/晶胞阶跃生成核、二维连通灰缝距离场与完备平面分区。未改生产 ABI、封存 Judge、BC 尾段或任何冻结参考。


## K2-R2-MS1（2026-12-28）：`MapSynth` 二维分水岭极坐标追踪/Voronoi 晶胞忠实移植与无空隙平面分区 + 局部残差对照

预注册与结果见[唯一研究记录](research/20261228-k2-r2-ms1-mapsynth-trace-and-planar-partition.md)。预注册提交 `6f312b7a36ffc04ed744af61490f08ad5475312f`，冻结协议前缀（`8,211 B`）SHA-256 `b7ba8bc2b73644d26ba4093683aa4864a09aa2e82ffc41858df59f88c089ef59`。新增 `P2` 忠实移植研究源码位于 `scripts/research/k2_r2_ms1/` 并登记 `third_party/algorithms.toml`，实包、总账与 6 幅 `1920×1624` 五列四行 Before-vs-After 高清对比图归档于 `artifacts/{tmp_probes,gate_reports}/k2_r2_ms1_20261228/`。

首先在本机 `NVIDIA GeForce GTX 1650 Ti (4 GB)` 上通过 `xirtus/Mapsynth@f214b8b` `src/trace.rs:845` 内置 `49` 石块已知真值对拍门（检出 `49/49` 颗，64 射线轮廓误差 `0.000383 m < 0.0020 m`，双层隔离软网格 `face=159 / bed=93` 零渗色）。随后在冻结三套 `4096×4096` 九通道硬骨头材质（`mat 202`、`mat 5`、`mat 19`）上评测双臂落盘实包与零真值独立 `288×288` 乱序解码：**`Arm-MS1-Pure` 合计 `183,114 B`（均率 `0.02910 bpp`，较 `S2A` `4,040,612 B` 压缩 `22.07×`）**，**`Arm-MS1-Guarded` 合计 `277,928 B`（均率 `0.04417 bpp`，较 `S2A` 压缩 `14.54×`）**；双臂 `144/144` 浮点接缝差 `≤ 1.19e-7`、真实 WebGPU `bc7_bc5_multimode_tail.wgsl` 硬件页 Halo 差 `0 Bytes`（`P50 = 0.593–0.617 ms`）、`24/24` 恶意篡改拒收、全窗金属零泄漏。

五列原图视觉审查给出明确正反二分结论：① **微观着色核与 3D 道具平面分区成立**——`trace.wgsl` 的 `3×3` Voronoi 晶胞 `tr_crystals` 与椭球砂砾 `tr_pebbles` 彻底消除了 `K2-R2-POC` 线性卷积核的蠕虫/砂纸斜条纹（`mat 202` 棋盘谱尖峰 `28.3/62.9 → 1.06/2.18`、多尺度 `SWD 0.0243/0.0255 → 0.0205/0.0174`）；`mat 19` `100%` 无空隙拓扑平面分区 + `EPX` `4×` 斜角抗锯齿（单宏块有界冷读 `13.1–14.0 KB`）彻底根除了 `[0, 0]` 左下圆弧误切灰斑与面板椭圆透镜漏光（有效 UV `Grazing82 FLIP 0.2468 → 0.2051`、`rSWD 0.0587 → 0.0565`）；② **仅靠烘焙法线积分高度的星形极坐标分水岭在规则切石/方砖上被证伪，且暴露三项剩余视觉缺陷**——在缺乏真实激光位移图且受落叶/零斜率石心漂移影响时，欧氏内距分水岭与 64 射线星形轮廓将 `mat 202` 与 `mat 5` 的直角长方砌块圆角化/阿米巴化（`mat 202` `rSWD` 退化至 `0.0860/0.0654`）；`mat 5` 恒定 `rough=0.04` 下的法线平坦度阈值未触发双模态镜面表皮，尚未恢复 `82°` 大片亮白镜面水泥岛；错位几何边界上叠加 `64×64` 粗残差补丁会留下可见方块印。下一步应保留已证实的 Voronoi 晶胞微表面核与无空隙平面分区，将规则砌体宏观几何替换为分段直线/多边形灰缝图，并直接在法线零斜率掩码上建模镜面水泥残皮。未改生产 ABI、封存 Judge、BC 尾段或任何冻结参考。


## K2-R2-MS2（2026-12-28）：直角/波浪砌体二维灰缝图、`MapSynth` 全频段 `trace.wgsl`/`calib.rs` 无删减移植、零斜率镜面水泥残皮与 `2048²` `scikit-image` 层次 `RAG` 平面图集

预注册与结果见[唯一研究记录](research/20261228-k2-r2-ms2-ashlar-full-wgsl-mirror-and-2k-rag.md)。预注册提交 `72a0ea70bf61ecf3a016143dd284f26c584a217c`，冻结协议前缀（`8,032 B`）SHA-256 `5cd86de7ecacaddab0563cffcc4767fdeae8eee487d11ea6e7238ac700e21a3e`。新增无删减移植与成熟库调用源码位于 `scripts/research/k2_r2_ms2/` 并登记 `third_party/algorithms.toml`，实包、总账与 6 幅 `1920×1624` 五列三代演进高清对比图（`GT | S2A | POC v1 | MS1 v2 | MS2 v3`）归档于 `artifacts/{tmp_probes,gate_reports}/k2_r2_ms2_20261228/`。

首先在本机 `NVIDIA GeForce GTX 1650 Ti (4 GB)` 上通过 `Part 0A` `72` 块不等宽错缝直角切石已知真值对拍（检出 `12/12` 行、`72/72` 块，`4K` 通缝中心线误差 `0.1777 px < 1.0 px`）与 `Part 0B` `Mapsynth/src/calib.rs` 17 分位单调色调/粗糙度曲线对拍（`144 B`，分位误差 `0.000176 < 1e-3`）。随后在冻结三套 `4096×4096` 九通道硬骨头材质（`mat 202`、`mat 5`、`mat 19`）上完成零像素残差补丁的独立实包落盘与乱序 `288×288` 解码：**三套 `4K` 实包分别为 `72,372 B`（`0.03451 bpp`）、`56,249 B`（`0.02682 bpp`）、`101,574 B`（`0.04843 bpp`），合计 `230,195 B`（均率 `0.036589 bpp`，严格位于长期目标 `0.025–0.050 bpp` 区间，较 `S2A` `4,040,612 B` 压缩 `17.55×`、较 `Direct-JXL` 压缩 `23.61×`）**；`72/72` 浮点接缝最大绝对差 `0.0`、本机 `GTX 1650 Ti` 封存 WebGPU `bc7_bc5_multimode_tail.wgsl` 硬件页 Halo 差异 `0 Bytes`（`P50 = 0.569–0.598 ms`）、`12/12` 恶意篡改拒收、全窗金属零泄漏。

五列演进高清原图审查证实三项核心进展并如实界定剩余差距：① `mat 5` 检出精确 `10` 行机切笔直混凝土通缝与 `51` 块交错竖缝（`SlopeCos 0.095/0.077 → 0.352/0.346`），原生 `4K` 零斜率检测 + 残皮岛内精确 `slope=(0,0)` 在第 2 行 `82°` 极端掠射下恢复大片刺眼亮白镜面水泥岛与剥落坑二元对比（`G82_W1 0.0614/0.0474 → 0.0343/0.0395`）；② `mat 202` 根除 `MS1` 星形分水岭阿米巴团块，精确恢复 `14` 行波浪通缝、`114` 块圆角花岗岩铺路石与 `~33 px` 宽浅褐砂床（`SlopeCos 0.221 → 0.331/0.289`，棋盘谱尖峰 `1.000`，多尺度 `SWD 0.0167/0.0154`）；③ `mat 19` 升级至 `2048²` 凹槽种子 `skimage` 分水岭 + `merge_hierarchical` 层次 `RAG` 与平滑零斜率死区底色，消除绿色死区与瓦片跳变并将 `[0, 0]` 窄装饰线 `SlopeCos` 推至 `0.9954`（有效普通 `FLIP` 两窗降至 `0.2282/0.2269`）；④ 剩余肉眼差距包括 `mat 202` 砂缝离散枯叶实例与更深悬挑黑影（`G82_W1 = 0.260`）、`mat 5` `256²` 镜面池化对 `<8 px` 零星微小亮点的过滤、以及 `mat 19` 左下斜接亮斑子面片与大面板连续风化色晕（`[0, 3584] rSWD = 0.0733` vs `POC 0.0379`）。未改生产 ABI、封存 Judge、BC 尾段或任何冻结参考。

## 2026-12-28：感知品质裁决治理

用户明确批准撤除现行逐像素/逐参数及旧 Judge 数值代理的无条件品质否决。基线 `f77cb20`；历史研究、冻结 Judge/BC、原始参考和旧 A/B/Step 证据及其阈值不改，不重签历史。现行实际完整 A/B 与独立视觉审阅决定品质；真值场比较的 FLIP、SWD、频谱、LEAN、坡度和旧 veto 仅辅助定位。工程同重建 Halo/软硬件一致、几何 O(2)、真实实包/访问/安全/全Mip/GPU 不变。`run_gate2_p0.py` 将旧数值判定显式列作历史，并记录独立视觉审阅状态；`run_stage_gates.py` 的历史复现需 `--legacy-v4` 显式启用。此为治理修正，不产生新材质压缩成果或产品证书。

定向 CPU 回归：`tests/test_visual_quality_policy.py`、`tests/test_gate2_p0.py`、`tests/test_governance.py` 共 16/16 通过（67.47 s）。覆盖旧数值失败而审阅等效、旧数值通过但未审阅/可见缺陷、工程失败独立保留、实际 Gate2 入口、历史阶段显式选项与证据隔离；属于裁决策略测试，未用模拟评审代替任何真实材质视觉验收。原 v4 阈值四行与已有归档逐字相同，现行文档改为指向归档。SHA 封印验证通过（Judge `2d759fd5…`、BC `557eaab5…`）；生产源扫描 42 个/0 违规，算法登记 0 错误、原 16 个 pending 不改，运行时 ABI 第一至第三节原文完全相同。没有运行 GPU、训练或旧产品全量闭环。

最终收口复核：旧 Judge/补充诊断变为显式可选，独立视觉审阅不依赖旧裁判结果；新增无旧指标的审阅回归，品质策略测试 7/7 通过（4.55 s）。其他工程要求及历史保护不变。

## 2026-12-28 · DISTS 唯一主感知指标接入（评价器治理，非新压缩研究）

按用户要求，直接接入冻结版本官方 DISTS，不增并行主指标。使用既有 R4 真实普通 GGX PBR 渲染 1024² 完整显示预览、相同显示尺度和真实包账本；与作者直接 forward 对拍差为 0。木板历史高容量参考 18,024,898 B（34.379765 bpp）/ DISTS 0.037250，门窗高容量参考 58,434,000 B（27.863503 bpp）/ 0.014905；原版门窗无源条件 NCA 11,422 B（0.005446 bpp）/ 0.397016。以上均为旧 R4 研究锚点、含逐材质权重，非产品合规压缩；不恢复被回退的 R4 路线。固定木板 512² 同图、4 px 环绕平移、8 px 模糊控制分别为 -1.19e-7（数值零）、0.053512、0.450362；这些证明本接入在该小样上能区分重建条件和明显失真，不证明普适人眼阈值、跨材质/动态或完整产品通过。保留 `NOT_REVIEWED` / `NOT_CERTIFIED`，不引入新硬门。全部实际计算采用 2 线程 CPU（当时 GPU 正服务 FunSim），无新编码、训练或 GPU 工作。详见 [DISTS 原始测量账本](../artifacts/gate_reports/dists_visual_20261228/summary.json)。

## 2026-12-28 · 唯一目标重申

用户明确取消另设较宽松费率的研究阶段及推进门。现行唯一研发目标为全九通道完整场景真实平均 `0.025–0.050 bpp`、肉眼近乎无损并满足既有运行时约束；优先挑战 0.025、0.050 为目标区间上边界。研究以最终预算、可覆盖信息量及数量级潜力决定投入，较高率仅可作诊断或历史基线；允许困难块超均值，仍须全费用验证。仅重构现行治理与目标表达，原历史研究、源参考、Judge、DISTS、BC/ABI 和结果不重签、不删除。

### K2-UPV：最终目标预算内的程序/矢量机制竞争（2026-12-28）

[研究协议和真实结果](research/20261228-k2-ultimate-budget-program-vector-competition.md)，预注册 `e1ab362`。原作者 MapSynth 新 2K 树皮实际 7,055 B / 0.013456 bpp，独立全图重建视觉明显失真；停止有限模板。原版 GDAL 4K 门窗分类布局精确矢量化全矢量 213,622 B、择小付费 101,708 B，相比旧 101,574 B 无净收益；旧视觉误差不改善。4K 真叶片 mask-only 709,916 B / 0.338514 bpp，不是完整 PBR 包；停止精确多边形机制，不否定视觉等效真实语义实例。原版 VLMaterial/DiffMat/DiffPPTBF 已做源码和环境资格，开放图推断未运行、不作实验结论。固定 DISTS 真实整图 4 对与原生 A/B 均保留；产品/Mip/实时/完整场景未认证。唯一既定目标不变，未锁定架构、未改 ABI/Judge/BC。实际字节与原件位于 `artifacts/gate_reports/k2_upv_20261228/summary.json`，`artifacts/tmp_probes/k2_upv_20261228/`。

### K2-UPV-G / GH：真实开放图反演及铜方向场、稀疏光学事件（2026-12-28）

[开放图实验](research/20261228-k2-upv-open-graph-inversion.md)，预注册 `bd5193b`；[源锚定方向/事件实验](research/20261228-k2-upv-source-anchored-bronze.md)，预注册 `7281caf`。VLMaterial 作者权重官方入口真实404，未运行该模型；原版 ShaderAgent DSL/编译器+Blender Cycles实际运行，两个2K材质首版/结构重写共四个真实图包871–1517B、独立原生九通道A/B，铜掠射DISTS从0.4434到0.1987且视觉仍有裂网差异，树皮重写更差；停止纯图扫描。铜真实16×2048方向场9381B解释约89.1% Ny源方差，完整含源事件/index/图两实包13,105B（0.0249958）/26,202B（0.0499763），独立局部法线重建与自身整图精确一致；真实刷丝恢复，但原连贯弯划痕仍缺失/太淡，掠射0.3493/0.3272劣于纯图重写，停止当前 **LSD碎片事件**，保留方向场容量证据。没有达标、没有全场景或生产运行时认证；未来不能将离线Blender当免费≤4MiB静态包。完整实际账本 `artifacts/gate_reports/k2_upv_graph_20261228/summary.json`。唯一目标、主分支、冻结合约不变。

### K2-CS：连贯源光学曲线及跨类真实语义实例（2026-12-28）

[预注册及全部结果](research/20261228-k2-coherent-source-structures.md)，原机制`7d15758`、一次结构补充`82b0d35`。原版VTracer1.1 LineArt与SciPy实曲线恢复铜源连贯弯划痕，完整2K九通道实包13,100B（0.0249863 bpp）/23,092B（0.0440445 bpp），DISTS普通/82°0.203736/0.275684与0.137582/0.178323，较旧LSD低/上档同尺度0.249321/0.349318与0.240309/0.327245实际改善；仍可见划痕差异，场景费用小。独立高字节Bistro 4K叶图mat207，原版SAM2.1真实16 medoid原型、SciPy PoissonDisk合成九通道+alpha实包96,596B（0.0460606 bpp）；一次原VTracer裸枝49条/181 cubic+真实付费方向场修订98,551B（0.0469928 bpp），普通/掠射DISTS 0.203247/0.240277→0.185763/0.224147，裸枝区域覆盖偏差+136.91%→+13.77%仅诊断。V1/V2 实际288页全10通道与同包自身整图0差但CPU研究。真实完整同尺度视觉仍有明显叶附枝/层次、高光和孔隙差异，不签肉眼近乎无损。两上档组均0.0464031 bpp；Buxus旧独享槽4,603,772B，未来如完整合格可条件净省4,505,221B（旧整景13.82%），尚未满足视觉/Mip/运行时及整景目标。实际字节、原件、源码、图像/DISTS及局部收据集中 `artifacts/gate_reports/k2_coherent_20261228/summary.json`。不继续撒叶/局部曲线扫参，不锁架构，不改ABI/Judge/BC及历史。

### K2-RA：真复合原型与自适应连续光学场的独立反证（2026-12-28）

[预注册与全部实际结果](research/20261228-k2-relational-and-adaptive-atlas.md)，C3 `83b945d`，C4 `be1fbd4`。C3原作者IPOL真实最小误差缝+原版JXL真实160²多叶原子，6候选固定档预算内4个，4K十通道实包101,883B（0.0485854bpp）、可见法线及alpha覆盖/掠射改善，普通/82°DISTS 0.201602/0.202543（V2 0.185763/0.224147），固定128核低词典明显周期/方块边界，停止机制。C4原Mapbox Delatin及SciPy共享实际九属性三角网/显式页索引，mat8 4K 72,115B（0.0343871）、mat215 8M 37,505B（0.0357676），普通/掠射DISTS0.343079/0.374885与0.414096/0.416270；实际作者结构丢失、非物理三角高光严重，停止整图集连续场。各候选实际独立288请求与自身整图0差；非视觉/产品通过、无GPU/Mip/Halo认证。两反证分别指向有限固定原型格关系失真和UV图表跨域错误连续性，复审后转真正不同的源物理/几何图表条件与独立类别方向，不调已失败机制。完整C3/C4汇总 `artifacts/gate_reports/k2_adaptive_atlas_20261228/summary.json`。

### K2-RA连续研究复核及物理数值编码纠错（2026-12-28）

[完整实际研究与预注册](research/20261228-k2-relational-and-adaptive-atlas.md)。C5源井盖真圆群/FFT真实期相实包19,446B/.03709，作者非规则磨损/细环与重复微纹视觉缺失，停止。C7真实窗帘24双向DIS实场3,076–3,318B，低维可靠覆盖最高7.21%、无可用共享，不伪造全场码流。C6原几何图表独立场真实两个目标包100,097/52,000B，C8原母包不变真坡度微纹额外3,834B具平面掠射统计收益但真实3D三视图非稳定提升；C9另真实窗帘/散热器99,911/26,157B。发现实际RGB有损Modular JXL造成物理通道串扰：mat8粗糙原Grid51–54→0–206码，AO/Aux真实255解码非恒定；C3原型rough亦实际199–249→0–255。旧证据全部保留加限定，不能直接归因表示。C10 `8bb7b16`机械纠错为独立数值标量量化+原灰度无损JXL/Zstd，4×6选择物理场实际量化码精确往返，同格实际费用158435/67919/172105/33530B超目标，按同原规则真实费选择样本后mat8 104,048B/.049614、mat215 51,472B/.049088、mat247 102,003B/.048639、mat175 25,843B/.049292，四例均源独立全九原生和两288自身一致。原真实有效域粗糙异常全部修复。四例组283,366B/0.04913434bpp。真实同源3D修正后装饰普通/挑战/近景.042493/.036372/.122943、街灯mesh485 .130528/.110247/.242464、mesh486 .050462/.047788/.094598（细金属纹理尚失）；真实非金属窗帘mesh544同三视况 .002709/.003167/.017934，普通/挑战及近景高度接近而细纹略差，属真实目标预算的重要分类正证。近距离/复杂金属未全通过、无法认证整个场景，CPU冷解码远离正式目标GPU。四个旧独享槽2,709,567B仅未来全部满足产品和视觉条件才可省2,426,201B，仍需超过23.61MB净省。代码/原件/全部真实费用和3D SHA `artifacts/gate_reports/k2_chart_data_fix_20261228/summary.json`，历史原包资格 `artifacts/gate_reports/k2_chart_fields_20261228/summary.json`。保留分类与几何条件正证，不锁万能架构、不再扫原局部机制或叠纠错，生产ABI/Judge/BC及历史保持不变。

### K2 C11-C16: actual real-source consumer and cross-category mechanism evidence (2026-12-28)
See [complete preregistrations/results](research/20261228-k2-relational-and-adaptive-atlas.md) and `artifacts/gate_reports/k2_cross_category_campaign_20261228/summary.json`. C11 4 actual corrected chart packs 330,887 B total, real cloth/door promising, pot fails; background-confounded full-frame scores clarified by source-only focus. C12 actual original author Ebsynth NNF port 24,444/73,438 B, repeats and author surface loss; stop. C13 source-author Texton actual 7,542/4,866 B at .01439/.00928 bpp, real plaster/wood promising, actual shared two-material alias4,892 B; source period C14 8,965 B vs same-base-only5,187 B, minor actual visual improvement over cheaper shared, high expense survey only one nontrivial strong period; stop. C15 whole source original SAM2 4,221 candidates /3888 paid actual source poses, full 95,103 B, old actual V2 98,551 B real source hedge renders both close, source pose not consistently better; retain old candidate, stop. C16 original unchanged R2-MS2 three real packets +one shared prior235,627 B actual native source mesh evidence confirms masonry/door author appearance loss; no further old mechanism sweep. Conditional candidate byte savings5,672,481 B only IF all selected candidates qualify; remaining26,929,266 B vs final targets6,568,678/3,284,339 B; not product pass. Keep all original physical numerical/visual evidence, source provenance, true bytes, existing production gates and final goal unchanged.

### K2 C17–C22: physical relief / source-state boundary and exact scene source sharing (2026-12-28)

[Complete preregistered source research and result](research/20261228-k2-intrinsic-relief.md), actual consolidated artifacts/gate_reports/k2_intrinsic_relief_20261228/campaign_summary.json SHA256 276fbae22b6d7c34e31c41ac0112b65754ae32634186be3eef806d3a4a652453. Original author FFT normal integration eight actual full source slots6,944,159 B shows .659–.874 source slope projection, not visual equivalence. Actual six native C18 wavelet packets and three C19 scalar micro-height packets .047–.050bpp; preserve authors' real joint/pit layouts, real masonry detail and challenge optic improvement, still identifiable nonstationary source appearance loss. Actual C20 groups six canonical material users, original three normal source slots exact; real total268,644 B vs old unique4,325,820 B; 4,057,176 B conditional only. C21 real held-source radiometry: geometry-derived deterministic color residual predictor insufficient; stable float64 correction after initial solver warning; honest spatial statistical signal only two masonry groups. C22 actual color-only micro augmentation +4,550/+4,557 B without stable 3D improvement; stop. Original official 1.8.0 wheel independent source re-encode8/8 exact and actual local page17x3=51/51 exact nine channels despite pre-existing package metadata anomaly. Combined conditional hypothetical scene22,872,090 B vs6,568,678/3,284,339 final goals, no product credit. Source material state/nonstationary appearance is outstanding substantial risk. Genuine Yale SIGGRAPH author source inspected, next faithful compatibility/actual label-cost qualification, no current source state experiment yet. Original production contract/Judge/ABI/BC and active master retained.

### K2 C23 original multi-scale source-state author qualification (2026-12-28)

[Full preregistration and corrected evidence](research/20261228-k2-intrinsic-relief.md). Exact original Yale MIT H-SLIC/NMF source 4096 native, compatibility API contamination explicitly preserved and excluded; corrected actual author output 1,244,068 B, 2,947 complete source regions, true 13/10/4-class 128 x 128 paid states 4,029/2,048/1,003 B. Fine physical residual morphology is weakly separated despite strong source mean colour separation; do not add physical kernels based on RGB labels or tune. No complete PBR packet/visual verdict/scene credit. Full independent state receipt artifacts/gate_reports/k2_intrinsic_relief_20261228/C23_actual_label_capacity_corrected/summary.json, actual reproducible author patch + dependency provenance. Next question is physical descriptor domain capacity, not another parameter sweep. Production and final target unchanged.

### K2 C24 physical observation domain, real cross-category capacity signal (2026-12-29 local)

Actual corrected original Yale full-native author H-SLIC/NMF mat5 4K and mat105 2K on source physical shape descriptors. Paid middle states2247/905 B, mean independent held-source slope autocorrelation explanatory fraction .2925/.1645 vs actual paid C19 gain .0955/.0201; fine map .4856/.4375 with6868/2399 B. RGB author state mean .0153 for brick. Meaningful physically different state information, not claimed visual quality, no full material/scene acceptance. Actual independent receipts C24_physical_state_capacity/summary.json and C24_physical_state_capacity_mat105/summary.json in intrinsic-relief report. C25 actual true-budget single material causal comparison preregistered; no parameter sweep or production change.

### K2 C25 full true-budget conditional physical micro-height result (2026-12-29 local)

Actual complete 4K 9-channel state102,639B/.04894209; true same-inner causal control92,267B/.04399633, immutable old C19 103,196B. All 6 actual independent page requests nine codes exact. Real native/3D comparisons and actual byte receipts in intrinsic-relief mat5/state_micro and scores_C25.json. Actual 11-state bank improves flat display DISTS but real authored 3D view remains too uniform glossy with lost source weathering, slight worsening against cheaper control, actual full CPU66.90s vs7.08s. Explicitly stop expensive per-state kernel bank; old cheaper control preserves nearly same C19 appearance and releases10,929 B, still not near-lossless or accepted. C26 exact source carrier causal diagnostics only, not compression claims. Final target unchanged.

### K2 C26 source-only carrier diagnosis (2026-12-29 local)

Actual fixed real mesh raw field crossover demonstrates mat5 visible lost authored weathering mostly normal-carried (source rough .04 constant): raw source normal diagnostic detail/challenge .062435/.043177 vs true 92,267B control .161695/.138319, raw other fields .159715/.136803. Source 32px local highpass true physical slope-energy intermittency median7.526/95th103.616 vs decoded near-Gaussian2.110/7.712. Diagnostic only raw source, not valid material/byte credit. Original ASTex source actually cloned and inspected, no author algorithm run yet. Following source-grounded C27 sparse marked micro-height process at fixed actual budget preregistered, no parameter sweep or product change.

### K2 C27 sparse non-Gaussian physically marked actual near-reference result (2026-12-29 local)

Actual true104,977B packet (.050057bpp), 120B above individual experimental reference, explicitly preserved failed rate and preregistered before-image near-reference diagnostic; unchanged source-independent full native nine fields, 3 pages exact, actual original author point process501,720/22,103 retained and full CPU2.614s. Marginal slope intermittency improved, real authored mesh instead develops false random spots and does not restore coherent weathering, all real visual comparisons worse than cheaper actual control. Stop marked process (and repeated stochastic knobs); no scene credit. Original ASTex official binary and source obtained; next actual author structural decomposition qualification C28, not simplified demo.

### K2 C28 actual original ASTex structure filter and native independent port parity (2026-12-29 local)

Official original author first S/N stage full native1K mat125 actual normal, 356.7s, peak4.16GB own CPU process; actual faithful mature Torch GPU port3.435s, peak0.896GB allocated, all original native S/N codes within1 (96.817%/99.9995% exact), independent four 288 CPU vs full GPU core max1 code/max1.371e-6. This is author-filter qualification only, no full Bi-Layer synthesis/product/material pass. Original large-source CPU memory unsuitable; next same actual author mechanism full native4K structural information capacity. True source and source proofs under C28_astex_structure, no final target change.

### K2 C28 native material result and C29 closed actual scene source coverage (2026-12-29 local)

[Full results and explicit stops](research/20261228-k2-intrinsic-relief.md). Original ASTex faithful full 4K source filter 36.89s on RTX5060, actual complete101,040 B source-structural direct wavelet packet and 3 independent pages exact; real original mesh optics .107953/.232955/.268125, raw S diagnostic itself loses authored visible weathering. Stop current source-filter structure-only adaptation, not a judgement against all bi-layer research. C29 five actual sources111/191/192/75/78 in three closed source groups, combined226,962 B vs old unique1,333,248 B; all five native packets and 30 real mesh image arms actual. Visual near-view loses highlight grain, cloth weave or original aged/rough relief; no whole-group credit. Do not repeat base-only chart coverage mechanically, focus actual source texture structure. All original artifacts retained; no product pass or target change.

### K2 C30 actual original shared localized source event convolutional sparse coding (2026-12-29 local)

[Complete real evidence](research/20261228-k2-intrinsic-relief.md). Exact original SPORCO API,8 actual independent original GL training sources,64 native patches, independent original CPU/CUDA parity and actual original online CDL64 updates7.812s. Actual14,181B shared dictionary plus complete native4K/2K materials93,508/23,377B gives131,066B/.049997711 bpp,80 true source tiles, original author reconstruction parity and 6 independent local288 nine codes exact. Real near views visibly lose dense weathering/bark detail, too smooth/false spots, worse than earlier C19/C25. Stop small localized CSC, no scene/product credit. Separate actual short harmonic source-capacity hypothesis C31 preregistered, no production or sole target change.

### K2 C31 source coherent global harmonic actual fail and C32 actual original optical source diagnostic (2026-12-29 local)

[Full evidence and next fixed mechanisms](research/20261228-k2-intrinsic-relief.md). C31 15 actual normal source slots9,063,372B source harmonic capacity; three complete source groups real pairs actual64,253B/.04902 vs direct62,305B, prior old1,078,124B. Roof/doormat visibly fail; small brick initially apparent distant quality disproved by source geometry true near ~2.5 native texels/pixel (prior detail24.8); actual real ringing and lost original brick topology, no group credit, stop global finite carrier. C32 exact original Filament solveVMF actual full4K factor4 physical source .343s CPU, independent vector parity max3.68e-5, raw source mean retains original weathering region identity better than all recent paid packages but changes fine glints; vMF roughness marginal, diagnostic only. Actual effective-grid full packet research preregistered; independent narrowly supported original PPTBF cellular source candidate preregistered, no product/target change.

### K2 C32b/c effective source observation real byte/quality result (2026-12-29 local)

Actual original factor4 physical mean+roughness LERC4.1.1 cannot fit104,857/26,215B (even error64 actual389,494/120,250B, actual overbudget packets preserved only). Actual true effective mean slope wavelet native102,703/25,708B total128,411B/.0489849, six local code-parity exact, real both near views retain too little authored microdetail, stop custom slope-wavelet. One decisive original full OpenJPEG bounded unit-normal observation codec preregistered because genuine raw actual factor4 source identity signal is much stronger than our slope-quantized reconstruction. No new target/production contract or free source credit.

### K2 C33 true specialized original DiffPPTBF partial source metal improvement (2026-12-29 local)

[Full original actual evidence](research/20261228-k2-intrinsic-relief.md). Original complete OpenCL kernel actual RTX5060 compatibility limited to five illegal buffer qualifier removals and absolute tile output wrapper, repeated+local float exact. Actual source shape optimization270 evaluations9.563s, real complete material52,355B (+883B C10), separate actual shared program source cost accounted, three independent native288 nine codes exact. Original source mesh485/486 all six DISTS improve including true near .242464->.194110, but actual shade texture still visibly coarser/elongated and missing native other physical regions. Genuine local signal not visual near-lossless, stop rather than tune. No product/scene credit or target runtime claim.

### K2 C34 true mature OpenJPEG reduced-grid source representation (2026-12-29 local)

[Full actual evidence](research/20261228-k2-intrinsic-relief.md). Actual complete original OpenJPEG2.5.4 two-numeric-field tile codec, native mat5/mat105 complete103,927/24,213B aggregate128,140B/.048881531, all six true local 288 parity zero; real own source detail and challenging light fail visually, material characteristic relief and fibrous bark are noticeably smoothed/lost. No visual or scene savings. Stop the direct reduced-grid codec family at this budget. C33 supplemental source chart observations are specialized only, no new packet.

### K2 C35 real complete distinct-live source variant capacity (2026-12-29 local)

[Actual proof and scope](research/20261228-k2-intrinsic-relief.md). All329 actual source slots, 1,839 actual same-role refined relations, only42,838B optimistic exact distinct-ID duplicates; even source correlations .7 at both scales with free replacement yield136,176B direct-star hypothetical old costs (0.42% scene). Three highest nonexact pairs independently serialized actual native lossless source diagnostic residuals exceed their old source costs; no complete material packet. Stop general whole-source affine reuse; primary real artist source author history supports separate complete program topology research C36.

### K2 C36 first genuine original artist graph complete paid research (2026-12-29 local)

[Actual source fit and full original evidence](research/20261228-k2-intrinsic-relief.md). Original MIT Material Maker actual native full 2K graph plus paid source base actual22,452B, exact source-independent original raw output SHA and four numeric physical code parity0. Source topology 12×8 and broad slope statistics fit, but actual genuine authored mesh close shows squared glittery objects rather than original rounded/weathered cobbles; no visual/product/scene credit, stop #2086 source mechanism. Original CLI seconds and complete runtime dependencies explicitly not final product random-access GPU. Independent second true source-aligned authored graph qualification remains active.

C36 independent actual mat35 graph5,640B/.010757446, real author topology14×7 and teal global appearance matched better, but source close dark beveled detail/actual cracks absent and broad fake grout, no near-lossless/product credit. Stop graph parameter scan. True source-origin normalized short noninteger phase cell prototype capacity is strongly different from earlier global repeat/harmonic results and motivates actual C37 sparse source-authored exception packet; mat197 negative source fold control, not asserted general.

### K2 C37 actual source short phase cell and sparse true source exceptions (2026-12-29 local)

Actual source-cell template12,064B and actual 5/16 sparse exceptions25,849B, all16 raw residual payload69,920B over budget. Eight real native independent page parities exact; actual real roof source structure/dark seam/albedo much closer vs C36 graph, actual some source crack branches restored, but close missing many source-specific cracks and edge detail. No visual acceptance. Actual physically coherent rare source cracks motivate explicit native contour/physical profile C38, not another source dense residual knob. Actual broad source fold negative for high-cost stone/brick groups limits category coverage.

### K2 C38 actual all-source crack profile complete rate and category signal (2026-12-29 local)

Actual 37 source components/959 vertices, all16 source cells paid, actual16,872B/.032180786 and 4 local wrap code parities exact. Genuine real normal scene view strong source visual resemblance, actual crack positions restored, true close still smoother and inaccurate fine scratches/edges. Retain specific candidate pending visual review (no scene/product credit). End small mat35 mechanism study, source coverage remains insufficient. Broader physical observation-support audit C39 and independent true representative source-cell material category C40 preregistered.

### K2 C39 actual complete source scene geometry observation support (2026-12-29 local)

Actual 4.209M true instance triangles and329 unique source slot accounting, real world-scale UV singular density audit. Conditional min-axis at .1/.25/.5/1/2/5m cost-weighted ≥2.5tpp area .015/.771/2.211/7.224/50.066/97.458%, all-area old eligible at2m4.64MB, 5m18.20MB; even hypothetical free at5m leaves14.40MB, not .05. Source viewing envelope alone not a robust solution; no new camera restrictions. Actual all source roles cost and coverage math in full research file, actual source graph model availability blockers recorded.

### K2 C40 true representative source cell bank and C41 original artist graph corpus availability (2026-12-29 local)

C40 actual mat122 template8,219B and actual complete 4-source cell bank26,117B/.049814224; 8 independent local self parities exact, real close .332508→.205218 but source irregular chipped/rim/real author wear lost and repeated donor marks obvious. Stop this specialized bank, no broad scene credit. C41 actual original Material Maker public corpus metadata1831 material type0,870 CC0, actual18 relevant author graph source files660–18,201B Zstd sample without detected explicit external texture filename (source eligibility only). Real graph supervision supply may support new inverse program encoder; actual source #2087 complex bark author graph physically relevant distinct organic group prereg C42, no large model training authorization.

### K2 C42 genuine complete original organic program pair (2026-12-29 local)

Actual original #2087 artist graph plus separately paid two source physical aliases17,505B/.033388, old closed773,606B (44.19x candidate; no accepted scene credit). True native two nine-field source-independent output, graph/albedo/mask/normal original raw hash parity, independent paid reduced-grid numeric code parity. Actual authored 105 normal view closely resembles original; actual close chopped bark and moss visibly differ, 106 real twig close strong source resemblance. Candidate for user visual review, not formal acceptance. Original entire tool5.5443s/156.98MB shared research dependency, not product local runtime. With earlier conditional candidates remaining hypothetical full scene21,734,104B/.16544 still far above target. Actual source code and real A/B retained. C43 qualifies actual used original analytic graph GPU locality separately, without changing appearance or parameter scans.

### K2 C43 actual source-independent original artist used-path bounded GPU evidence (2026-12-29 local)

Actual full original TreeBark source and original normal Sobel via authoritative shader expressions, isolated original ModernGL. Genuine actual RTX5060 five independent native288 pages including repeated/overlap/wrap whole9 code parity0 across same backend. Original different API full9 code agreement~99.95%, rare 43-code max, not exact source/backend equivalence; actual source-independent four paid physical fields parity0. Actual original author GPU core ~.83ms +.006ms Sobel, explicit2.24MiB, whole native2048 actual hardware query40.344ms. CPU physical assembly/complete cold runtime, BC/Mip/WGSL/GTX1650Ti not certified. Actual high-capacity artist program at previous true17,505B group demonstrates bounded local shader execution feasibility, source appearance C42 still conditional. Continue single real high-cost brick cross-class witness C44, not new parameter series.

### K2 C44 genuine high-expense cross-class complete artist brick result and research decision (2026-12-29 local)

Actual source native4096 original #2077 true 10x5 source-compatible shape, complete source-independent original program+aliases13,911B/.006633 (old2,505,495B). Original raw and paid reduced scalar numerical source parity actual, true fully native nine fields. Actual real near/challenge original source smooth plate with authored peeling/rare holes replaced by uniform fake coarse weathering and wrong surface, no visual/product acceptance or additional C20 credit. Stop fixed original author graph selection/parameter fit series. C38/C42 conditional positive visual review and C43 real local GPU author core remain meaningful. After all previous conditional studies actual hypothetical scene21,734,104B/.16544, actual accepted credit0. Recommended genuinely new offline learned source-to-program structure inference/physical program compilation with source program supervision and blind known-program recovery, actual C41 corpus, not another single runtime latent decoder. Training/contract unchanged pending scope approval; source proof, real A/B and actual strategic checkpoint retained.

### Three independent program questions actual first checkpoint (2026-12-29)

C45 adaptive source geometry true brick: two actual linear 48,676/94,645B native9 pairs local composition parity exact (original graph height cache dependency); linear faceting and actual source optical mismatch. One pre-registered actual C1 50,626/81,705B alternative still visually fails, actual regional parity fails max255; stop TIN interpolation family. Separate mat215 true hammered metal original Moisan+real atoms+contours 52,401B/.04997 and one causal difficult .09997 diagnostic104,828B, exact local9 but source fine hammered appearance lost, stop this sparse physical event class. Q2 genuine blind original families recognised2/2 and one strong visual candidate (#2087 16,519B vs hidden true16,402B), unknown author graph #1099 failed (true1,602B, wrong13,740B); proves the two questions differ and topology search is not solved. Actual Q3 source-unique fee correction conditional22,479,142B/.17110856, actual accepted0; no new intermediate objective. Full actual evidence, scope and replay archive in [current program questions study](research/20261229-k2-program-capacity-and-blind-inference.md). Continue distinct native graph composition and high-cost source mechanism qualification; no production change.


### Q2-D unknown finite native DAG, Q1-C source morphology, and scene coverage (2026-12-29)

Actual independent sealed controlled new graph recovered overnight source-only through original stock native compiler:612B/.0011673, true684B, all7 nodes/8 typed edges/params/seeds match and actual full independent native2048 nine fields equal, actual ordinary/close/alternate optical comparison numerical zero. Narrow finite grammar, not arbitrary scans. Q1-C real 2K manhole26,167B/.04991: prior C5 source slope12.64%→actual59.17%, independent5 pages full9 exact, real close fragmented corrosion/edges lost; stop without scene credit. Real geometry mirror audit mat8 shared UV already used (73.59% exact mirror triangle area), distinctive residual small and physically differs; window15/40 no new unique texels. Exact Q3 URI cost even all shared tiling free leaves20.80MB; previous conditional+remaining tiling free leaves14.88MB. User sole final scene target remains unchanged. Continue actual new real native composed source roof13/33 and mature independent differentiable operator research; all actual evidence and existing complete results maintained in [program questions study](research/20261229-k2-program-capacity-and-blind-inference.md).


### Actual native stock program bounded execution and original differentiable refinement (2026-12-29)

D 612B actual frozen original graph actual stock compiler emits original4 shader branches. Exact stock used node/type/common/licence source archive18,017B (not product runtime); original full tool159MB cannot be assumed free. Actual independent CPU Mesa emitted GLSL mechanical local execution five288 regions all raw and nine canonical fields exact to same backend native2048 including repeat/overlap/wrap, active explicit999,952B (retaining all outputs2,327,056B); cross-stock SwiftShader numerical differences real, not a hard visual veto, actual optical comparison separate. No target GPU/BC/Mip or product ABI certification. Original DiffMat22f7976 actual isolated CPU noncommercial stock40-node author graph, eight actual source-driven parameter Adam steps, supported five-output source loss96.73% lower, warm forward.220 and backward.021s; 88 examples only1 SAT-free, original AO/height unavailable, not general topology solver or nine-field product decoder. Both actual code, exact source costs and limitations in current program questions study. Continue real source transfer and genuine authentic author graph heldout rather than new arbitrary objective.

### Actual real native composition transfer, single source edge carrier, non-tiling matching (2026-12-29)

Real roof13 geometry-aware original stock native source program1,852B, directed row optics actual but close source microstructure lost. Source edge diagnostic established source residual concentration; one actual complete paid28,058B/.01338 programme + 1D PCA edge carrier, five independent correction regions complete9 exact vs full, actual true triangle207 near/alternate visual retained more edge wear but source slate face remains over-smooth. Actual mat13 complete9; mat33 alias spec metadata paid but true source RGB differs and second alias not independently decoded/rendered. Stop, no cue to tune more. Actual separate different-UV OpenCV SIFT ground truth matching of windows15/40 and Vespa115–118: first no reliable candidate, second0.4408% occupied support only, not substantial source reuse. D stock local backend genuine same-shader finite reference and visual strong candidate cross API with local phase differences, no product/lower threshold. E authentic true unseen original13-node graph independent source sealed, search pre-registered prior to anonymous input release, continuation underway. See current programme questions study for all real receipts.

### Authentic unseen creator E graph, factorisation and one mechanical sign correction (2026-12-29)

Independent true public CC0 Evophon Media #672 Wooden Ceiling With Pattern, real13-node true native2048 complete945B/.0018024: original stock bricks3→kaleidoscope8 distinct shape field and independent real fbm2 anisotropic folds2 grain, two normal branches ordinary encoded colour Screen amount.5, original AO shape/colour branches. Original prereg source-only37 actual native program search955B/.0018215 visually entirely wrong; no source identity known. Separate source exploratory E2 real1068-vertex/AO latent geometry+native author directional stock grain full5,419B/.01034 actual complete original native nine and real optical, major real shape recovery but near grain/relief still visible mismatch. One fair original author exporter X convention correction E2C from actual candidate01 (only X sign in same512 graph), actual −.238/−.235 source direction and independently complete5,724B/.01092, visually still misses original rough wood; no further parameter scan. Original author's true Screen encoded normal composition is why global source NX/NY around−.25, not physical canonical vector blend. Formal independent authentic truth reveal verifies all three actual packets/arrays/images and true graph. Actual Q3 original Bistro254 bindings no independent AO,23 alpha-capable source closed8.01MB, cannot assume source direct AO carrier universal. Actual full public18 source-program library119,712B + real240–290B exact instance patches economical if amortized, full cost explicitly paid and actual3 cases not sufficient. Source library, representation, induction and bounded runtime distinct evidence and no product scene acceptance.

### Genuine non-tiling ironwork rod geometry programme and current three-question decision

Actual real Mat15/40 authored alpha wire silhouette→shared physical rod normal via mature medial-axis/EDT, visible raw source orientation dot median.99191 and fitted visible source energy67.48%; full paid native4096 actual104,216B/.049694, explicit source shape/skeleton/profile/scalars/normal residual, same full9 local independent5 pages exact including X wrap, actual real MASK meshes71/146 good main shape and dynamic reflection but near junction/flower edges simplified. Strong user review candidate, no product. Actual exact lossless Group4 alternative94,528B/.045074 restores original entire packet byte exactly, unchanged actual visuals. Actual source old755,886B, conditional net661,358B; with all prior conditional candidates hypothetical21,817,784B/.166074, gap15.25MB to final .05/18.53MB to .025, actual product accepted0. Actual Vespa regional Metal geometry weak normal association. No further curve/parameter scans. Authentic E truth independently exactly945B original source exists; E2/E2C partial not near, next real research should be offline multi-field/hierarchical programme structure proposal plus actual native evaluation, not fixed template or a single monolithic decoder. Detailed raw receipts and code in current programme questions study.

### Original shared spatial token evidence and genuine open author-program corpus (2026-12-29/30)

Actual shared PULSE-S/VQ adaptation trained on authorized MatSynth 8000 steps, frozen548699B prior. Fourteen actual native Bistro packages on seven representatives, private totals266007/425721B for .022059/.035304bpp, shared prior/Mip/scene cost explicitly not free. Exact independent five overlap checks for all real native packages, real full A/B and 28 actual authored-mesh visual pairs. Brick/metal/ironwork/foliage visibly wrong despite low rate and tiny same-rate source-only search benefits, no user-approved scene savings; stop this particular receiver, not a universal impossibility claim. Verified actual reports/byte ledger in existing hierarchical tokens study.

Independent public graph forward tools genuinely work without desktop GUI: MaterialX official original fractal field734B native512 replay exact; Infinigen original Procfunc stone/metal/fabric683/870/909B actual original native multi-field replay exact, and metal primitive189 nodes/242 refs without composite family calls genuine2382B native512 real field replay exact. Original Material Apprentice processed multi-bump rust program918B native512 CPU exact independent original typed DSL field replay. These are author graph expression/corpus/forward evidence, not scan compression/production. Full small archive source/license, real packet/typed graph, receipt SHA and scope retained in current multi-field study. Independently sealed native1024 T01 field input and local official multimodal sender qualification prescribed, no author identity leakage, no paid API, no product contract changes.

### Authentic blind program and real open topology training prerequisites (2026-12-29/30)

Actual T01 local Qwen3-VL-4B two-stage model, complete source-only proposal and independent real original-DSL Blender4.5.4 CPU1024 decode, frozen actual758B/.005783 bpp; visual material significantly too dark and isotropic/glittering instead of source directional smooth sheen. Actual 13 native nodes14 effective edges, two dead nodes, no second bump Height, wrong independent coat/specular/roughness, ordinary/grazing same complete640×640 optical DISTS .280562/.207543 auxiliary only. Source remains sealed; no user-approved product savings. Actual model step copied original Rubber exemplar with .94639 sequence similarity; genuine original names-only RAG/Generator+self-refinement source-conditioned challenger predeclared, no manual code changes, all actual source evidence retained. Native1024 authentic paired original scratched-metal branches physically differ, 10 actual Procfunc PRIMITIVES code carriers executable native graphs (8 distinct topo signatures), 59 base functions39 reused across families. Six true cross-category original Material Apprentice authored-program sources independently exact paid native512 CPU6/6, physical fields and native constants as authored; promising paired training supervision, not source inverse. Actual official open dataset/source availability and public graph samples verified, original VLMaterial dataset/weights missing; actual original Slang GLSL SPIR-V4/4 compile, full graph AD blocked, actual one continuous blend derivative verified CPU (not full solver/product). Current highest objective unchanged, no product acceptance, no GPU/ABI contract change. Details, actual original images/receipts/byte streams and exact source archives in current multi-field study.
### Common graph label data and actual local RAG failure (2026-12-30)

Actual original VLMaterial 35/36 rooted executable labels and native512 label-owned fields, frozen 26/9 train/creator/topology split (8 train creators, one heldout), train-only exact 26-root original statistics and actual genuine fixed-seed parameter variants. Actual official compact full-code collator2213 tokens /1248 full target, official 2B model and isolated dependencies acquired; one real complete optimizer-step hardware qualification preregistered, not yet a trained model nor product. Original RAG local challenger completed procedure/refinement with identical text; exact resumed compiler returned invalid two socket names/all-black ramps, one original API-feedback correction only. No paid candidate or accepted visual/scene savings. Actual artifacts and exact hashes in current multi-field study.

Actual 2B hardware success after single precise original host CE offload: full2213 tokens/1248 complete targets, 196 NF4 modules/8,716,288 LoRA params, finite loss.57793713 and gradient norm.50640505, actual AdamW parameter change, GPU peak4028MiB. Initial all70 real labels intact, final74 valid native original author variants and 26 original roots, balanced52 frozen; independent9 heldout truth escrow persisted before anonymous inputs. Actual RAG one repair still failed, T01 original author reveal had missing private seal file due cloud reset (anonymous inputs+commitment still verified). Four new high-complexity Infinigen true current common label conversions revealed source phase/alignment limitations, never paired inaccurate pre-conversion maps with rounded labels. No new product/scene qualification. Real matched source vs root-deranged entire-source learning pilot now prepared; all actual scripts/bytes/receipts in current study.

## 2026-12-29 场景专用 AI 工作流治理

用户明确将通用性要求从固定压缩算法移动到离线自主研究/编码工作流；允许完整源场景专用、异质表示、程序和共同模型真实全费。严格保留唯一 0.025–0.050 bpp、原生九通道、视觉判定、现有禁止逐材质权重、全局唯一≤4MiB、Halo/独立访问/目标 GPU、原 ABI 与冻结历史。既有跨场景全局训练禁污染，场景专用输入编译与新的独立观测另列证据。治理前条件事件、真实形状局部访问和外观/源重复负证见 [K2 多物理候选](research/20261229-k2-multifield-proposals.md)；冻结研究末次提交 5bbdaa0e8c8713a9c0deb62003adcf3a20724f59。新方向尚未证明目标可达；机制和先后由实际全费、作者视觉与覆盖反证决定，见[现行唯一研究路线图](MASTER_EXECUTION_PLAN.md)。

治理验证：verify_guardrails.py 实际通过，原 Judge SHA 2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3 与 BC tail SHA 557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae 一致；42条生产静态路径无违规，来源登记无结构错误、旧pending仍保留。定向 test_governance、test_visual_quality_policy、test_dists_policy 实际16/16通过。未运行产品全量或重签任何历史证书。


### 场景专用真实研究结果与科研止损（2026-12-29）

[唯一实际研究记录 K2-SC](research/20261229-k2-scene-specialized-compiler.md)：全45真实场景联合 8遍/12,800步、实付共享549,720 B；M0含现有绑定1,781,618 B，源侧目标改善40.01%，4×4无损token重启实际再省193,298 B，全部6400上下文源-free相同。但独立7组/10材质90真图60感知对照仅mat105/106当前视觉候选，6组作者结构/真实光学明显失真；真实六源共享符号128,920 B、Buxus异质付费78,723 B均视觉失败。原版Mitsuba 3.9.0/Dr.Jit 1.4.0真实源侧光学梯度同12,423 B与原平面24全局步，实际付费源目标较平面改善45.39%/20.77%，独立真近景未改善，均显著失去作者外观；进一步免费真实source high/low Normal oracle证明mat5高频有强条件信息、mat8高低频及其余物理字段共同构成瓶颈，绝非压缩成果。无新接受场景净省；不重复失败的固定mask/原型/随机生成或已证伪的相位替换。全源格式/生产ABI、Judge/BC、视觉与码率红线不变，真正下一研究需先有全场景付费表达容量的新科学证据或用户对产品观测范围的明确裁决。原图/实包保存在本地，源/安全收据已按记录提交。

### 整景异质自适应续攻（2026-12-30，非产品）

用户明确连续与自主独立审图；停证伪机理，不因阶段报停。真实混合95闭合/152材质4,317,759 B及真实blob分派，24旧A负证占位、余52组旧9.909MB；Buxus790,867 B、藤246,444 B实际强近似；井盖312,430 B近景仍可辨，砖441,581/441,696 B固定A组合失败停止。新铁艺248,061 B、Ornament319,199 B、木材七别名193,331 B源free原生实证，独立光学未完；Buxus透明条件606,076 B新候选保留真实源mask，独立光学待审。三批112组234真实槽完整付费独立native，低费近景负证保留。原历史5真实包重用，不重跑原编码；实际费用、独立范围见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)。安全源码/聚合收据SHA 408a9bb2130c01bc0c3412a16813f7f39d1d588d437c2247e67c04c6eb3b528f，实际派生包/源/评估私有全本地。继续，不签产品或修改合同。

### 全147闭合实际异构文件（2026-12-30）

真正完整Bistro 147闭合/254材质/329源槽实包9,233,346B/.070283，实际原MILP允许旧质量失败的最低费用真实完整文件6,838,562B/.052054，真实source-free parser全322/317blob及254路由、20种实际分派，四新组直接实包偏移seek页证据。没有删分母；仍高于目标且大量品质失败，不能签产品。新铁艺/ornament/木材实视觉近景反证；Buxus/藤正信号保留，守透明候选与衣料真Gabor相位共享79,410B待光学审阅。真实BC7四个高费4K原块端点/selector实压缩仍高得离谱，停止全块域机理。完整收据详见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源码/聚合证据SHA 1d72b2df2f1bfb5f6b491d5ace7e1f093fcd939da54924c2f823152d10dc92e5。保持用户连续自主授权、停失败机制非停研究。

### 完整景真实正例替换和光学分配负证（2026-12-30）

Buxus606,076B在真实独立二次三视况仍近似，完整真实147景替换后9,048,599B；保持Buxus和藤两候选同时允许其他失败的实际费用最小整景7,659,266B/.058301，仍超上限。真实mat8低预算源法线重要性集中，原Mitsuba三source views同费318,764B源残差降6.36%但独立高频光泽仍失败，停止再挪同表示数；衣料真非仿射相位实79,410B双alias交织结构未保、真实跨两高费源不支持推广，停止。官方Bistro实际11个额外高费原DDS与发布同源，未发现可用作者图。详见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源码/聚合SHA 7f209f6f56c9e3403e88e98bd7a0236b25ead6416e3ccef269fbe112920c04d4。真正完整场景视觉审阅仍进行，非阶段结案。

### 真实范围台账与跨尺度否定（2026-12-30）

真实19 canonical U8 M0严格相等组原价仅172B，两个固定真实近似候选4.299MB条件节省；未确认其余原成本27.429MB，乐观仍需4.80/11.28倍(.05/.025)压缩。四真实高费源5.333MB跨尺度自由最佳域实际微法线梯度弱，普通PIFS停止不造简化decoder。新铁艺297,922B守透明真实native源法线、原已付费旧alpha逐值相同，独立视况待审。全场景源free native导出+原实际Cycles OSL真实场景审查在进行。见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)。安全源码SHA ed024f2e49c7c47e6457d5ec4e3392659f7e152ded6540728c78538e0b3c95f7。

### 整景原生数据闭合及新增竞争方案（2026-12-30，持续）

实包9,048,599 B/.06887686；最终原生参考与候选独立配对254/254、329真实源、候选无原源fallback。原始float32与候选解码约37.84/11.27 GB非码流；真实全景渲染仍进行。街灯327,860 B和铁艺297,922 B真实近/变光仍可辨，不计成功；Vespa四alias296,839 B、28独立页0差，真实光学待验。守域普查12个全使用高费源7.368MB已超全目标上限，单一守域机制不足；旧三组账面+257,940 B未得实际旧payload，未伪造重编码；TexF原版完整源码未公开，相关UV费用/真实几何限制已记录。详见[K2-SC](research/20261229-k2-scene-specialized-compiler.md)。安全源码/聚合收据SHA 2b8887aa5736f3581ba36b533c5f64d587386396bb9e8cd3f55ae7d4af857635；无源像素/实包/权重/独立评判私有信息。连续研究正常进行，不签产品、不改合同。

### 整景真实可支付组合、方向稀疏与条件先验验证（2026-12-30，持续）

原生两臂254/254齐备并真实同场景渲染中。实际168候选纯费用最优6,836,744 B（含失败），固定两研究近似后7,657,448 B（其他失败仍可选）；均实际整景实包而非理论下界。两类真实原生法线 Wave Atom 低率容量负证，原作者 Cherel 15k训练与两999步真实源物理条件扩散诊断实际宽横带及微表面损失，原DDCM仅静态适配，不重跑早前MatFuse原作者VAE负证。真实Vespa主要源区域不能靠小补偿挽救。详见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源码/聚合收据 SHA c83c8888ed5004f7acb89f17b580f560927d5c612c6cf30cbd2acc6510047bd0；不含源像素/实包/权重/独立私有评判。目标与原生产合同不变，独立真实光学和不同物理先验研究继续。

### 独立真实光学负证与固定接收器源目标（2026-12-30，持续）

真实Cherel源条件matched/mismatch原mesh20四臂近掠射均假流波而非原纹理，实际付费基包更好。真实SWD原始12层模型作为离线目标与旧同256步固定receiver控制，街灯全native实际21,452/21,392 B（初始21,115 B），原生源特有结构仍缺失、全实付独立自身页0差，停止该loss家族；独立真实光学待完成无产品信用。196真实近/变光失败，整景全幅及同原像素首border实际RAM保护，无完成帧；不重复小图，转原版无损预计算Mip和独立本地E评估缓存。详见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源与聚合23项 SHA a33cfc2c2d374cb3e5eb830b800efdaae0986786d4d7fe9e224b6290615f333e；保持原数据/ABI/Judge/BC和唯一目标，不设新门。

### K2-SC 真实源条件与扩散轨迹反证（2026-12-30）

独立真mesh485的同模型SWD三候选都清楚失锤纹，停止固定目标扫描；实际13/33屋顶/19非平铺门可见失败后105未知、14现route已负证。原MatFusion V1 corrected与历史MatFuse VAE分离，原DDCM实293B以及原ILVR真实条件167B/加轨迹392B，独立实际重解0差，条件/轨迹均有真实源因果，但源石块边界和裂纹/掠射错误仍不可近乎无损；1.024GB权重完全付费不符合部署。停止固定机制，未计生产节省。真实全场景两臂254材料原生无损预计算Mips缓存完成；后续已完成真实全图A/B（见下一节点）。见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源码/聚合收据46成员 SHA 33163d8acadef1479feab121ae6022d9768177890dcb3d85c610cbb1e48e8bc1，保持唯一场景目标及冻结ABI/Judge/BC。


### K2-SC 首次真实完整场景目检闭合及科学源因果（2026-12-30）

真正9,048,599B/.0688769bpp完整Bistro原场景原源/付费候选在原生材质参照、同原几何、同灯、1280×720/24spp各实际完整146.484/158.547s；真普通图建筑/招牌/红篷积极，藤叶去色、摩托蓝变灰和地面结构变化仍明显，DISTS.024533只是辅助。实际源几何稀疏归因与原生M0/存储Mip证明六槽为RGB预算64B被原样alpha挤空，真正重编码保alpha、其余原源字段，实全景9,074,724B、六真实从新包原9场独立解码0差，其他248组件不变，后续真实同源整景复验见下一节点。A 28/19真实全域raw SHA标量普查70真常量正确，24低变rough源众数99.9139654%，实际A41.2334%超源范围：进行真实付费低维旁路因果，不重新训练或作硬门。见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全实证聚合31成员SHA e4b27041e1de749adb2bc438f682ca5539081c568e8f98b94eba5dbea088e675。产品仍未通过、唯一最终目标不变。


### K2-SC 整景真实色彩修复有效、rough-only作者结构反证（2026-12-30）

仅真实六槽改码的新9,074,724B/.06907572完整候选独立同原全图复验，源图严格复用、实际新候选131.703s，实见此前灰黑藤与远树恢复原绿/黄橙，DISTS .024533→.021790辅助，普通蓝摩托/石面仍真实明显差。真实118B源粗糙度旁路115/196独立全原生与4CPU页证明只有rough改、其余八场不变；真实三联即使物理源模式更对，仍丢源作者纹理和动态反射，停止扩24组不合并完整场景。实际三类源chart资格115色度83.03%强局部，8/215反证不可普适。见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全实证18成员SHA 1ced5e333785b12cccc498ac9d5ef9274c6be709478194da0f3dbd4e72a7d732。不计产品接受或数量级收益，唯一最终目标不变。


### K2-SC 115真源图表条件因果（2026-12-30）

唯一真实115 mesh259 source-only chart source资格后实际7386B付费地图+参数+CRC（参考decoder2747B额外），独立真实4096²九场和2页0差，其他四场与未选10.507M texels精确不动。真实同源冻结challenge一新臂15.116s恢复黑座/小块蓝把手，仍失整体蓝漆、掉漆/皮纹、方向高光且伪棋盘明显，chart不能作数量级或材质近无损；停单族不扩。历史296839B守源旧候选色更近但同组真实近景仍失败，不能重复称有效。见 [K2-SC](research/20261229-k2-scene-specialized-compiler.md)，安全源码与目录审计聚合11成员SHA 9816cec6712527325f2bbf492431f2ffa4f83aa8c1cd50797e5858532f9eb09a，没有产品接受或资产节省信用，唯一目标不变。


### K2-SC 实际视觉候选目录覆盖裁决（2026-12-30）

实际168候选组件SHA和现有独立可见负证逐项核定，保守留199争议以及全部未审unknown为乐观可选，只排21个明确失败，剩147候选却缺5/202/8/215/15/51/231/25八个真实闭合组，旧唯一6,531,471B；若排争议199则9组7,180,081B。exact-cover先天缺组无可行解，不再对已知坏质量目录求费最优。RGB6真实整景纠正与缺组无交集，不能当全目标逼近；rough/115 chart仅有限因果。实际安全聚合SHAee5d8a8e2eb88ccfd8b7ba55f6b8563ca8f3a0787866098f3b756023ddbb12d2，见[K2-SC](research/20261229-k2-scene-specialized-compiler.md)。现有真实候选库不可组合是可证伪实证，不是目标理论不可能；优先真实新表示/新信息，不继续重复已知失败。


### 2026-12-30 全场真实依赖/物理/训练审计整改及新机制裁决

按用户全面整肃重新核对原真实9,074,724B包、实际来源和源码。254/254实际源独立冷回放（226历史hash精确、28 A CPU/GPU非位精确）；实际容器解析、规范MASK≥、全轴Mip、DAG重复写/隐式依赖、原历史协议Git blob、明确费用诊断均有对应源码/篡改或实际文件验证。297原未跟踪项逐条清点，原295文本真本地快照、2外部repo、103历史artifact原样保留，工作产物默认忽略。条件图三臂真实640页/臂，258854 vs259624B但物理源容量反弱；MatLoom原作者13图窗口0差仅后端资格；原Stitch20/6真实作者两轮、SSA纠正26/26精确后计费仍增加、跨作者真空间宏0，不扩大训练或重复机制。详见[整肃审计](research/20261230-k2-scene-integrity-audit.md)，安全账本见源码目录。唯一目标和生产门保持；继续自适应开放研究，未做新产品承诺。


### K2-SC 真实低率QTT层级容量与独立原网格光学（2026-12-30）

原TensorLy0.10.0递归TT-SVD+原SciPy/sklearn实际4维坐标层级、目标预算真F16核，真实197石2K/8雕花4K四档12,258/24,522/48,864/101,288B，完整九场源独立、实际288自差0。真实12原mesh同视况两类两档均可见石缝/细粒/刻槽/花蕊缺失、大块棋盘与异常高光，独立参考float到历史16bit图逐码0、20,971,520源纹素全9编码成分，无转换错配，停止当前QTT机制；不冒所有张量不可行，无PuTT训练、产品或全场收益。安全源码/真实收据34,741B SHA0733c0fd2544ba9cd34d374b9e0e32d27333f165d4ebc8cbf4fa15845928cffb。详见[整肃研究报告](research/20261230-k2-scene-integrity-audit.md)，保持唯一目标，不按像素数值否决。

### 2026-12-30：实际开放空间 DAG 多输出进化

真实mat51 4K原HAL-CGP41次/7代搜索、原DiffMat真实空间算子和MatLoom绝对坐标生成。实际37,771 B图表基座+286 B图和参数=38,057 B/.018147私包；完整源自由九场与6实际真实mesh视图完成，近景补回部分刷纹（DISTS辅助.08033→.05815），仍缺作者磨损/剥落，规则纹理可见，不给近乎无损或场景节省信用。真实源参考三图逐码0；无训练GPU、产品共享费用/Mip/BC/GTX未认证。这是不同于固定模板的开放空间拓扑局部正因果，不是复杂自动反演。详见[实际科学证据](research/20261230-k2-scene-integrity-audit.md)。

真实51/75/78 paid-chart geometry来源/光学条件独立反证：真实折角关联83.02/70.09/66.87%，但局部几何切向比各chart全局对源normal微纹方向留出误差 +49.99/+6.67/+7.09%，振幅仅温和改善；双属性方向/幅度正覆盖2.64/1.89/1.69%。停此条件假设，无新编码/视觉裁决/场景收益；保留真实原始收据与安全聚合，见[本轮](research/20261230-k2-scene-integrity-audit.md)。

真实场景协同：5alpha闭组实际private−298611B、铁艺双alias真实cold OEGHSC119595/239944B私包及完整adapter费，真实实际169目录min6,458,857B/.049164；全部169/305真实冻结源端评分与13透明源31支持补充，纠正均匀源漏可见风险；原HiGHS困难组遗憾/源端质量/真实费首次实际完整选包6,519,620B/.04962657（321实blob全CRC/SHA），绝非视觉通过，14组36消费者route变化，独立实际全景/近景在执行；详见[本轮](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：真实整景M0码率首次命中、实际视觉未通过

真完整147/254/329、6,519,620B/.04962657冻结包实际全原生和评估Mip，整个真实原场景1280×720/24spp新候选242.938s，实际9.074MB→6.519MB减28.16%，DISTS .02179→.02368仅辅助。实际三图整体接近，摩托彩漆/铺石高频明显差，十组同SHA近景反证；不是产品通过。后验保留Buxus+藤两个有限近景正证的真实目录条件最小7,279,561B/.055411；现行目录8高费缺候选。真实曲线内在坐标费用不降、原raw直接作者变体复用全付费负证，均止损。110真实原始DDS作者族及26未绑定变体证明共享几何/差异物理层可供多观察逆向；共同低容量图和真实跨高费组覆盖仍待证。实际安全源码/完整费及三臂图路径：[研究证据](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：付费冷解码纠正、真实场景联合选择及高费结构反证

旧6.519MB全景图原件保留；严格冷解码发现原glTF/DDNA共享代码漏费，纠正同旧选择6,601,401B。新169/171实际候选源端选择，完整场景最小6,540,638→6,440,828B；真实品质主包6,561,178B/.04994290785，额外6个原生冷重放一致、18幅新机制真实3D对照，联合篷布色层/字形透明度净省99,810B（仅两篷布别名及一字形视觉观察，新主包未全景重渲，不授整景近无损）。合计3.552MB原大砖/铺石真实高频接缝支持位置9,848/24,987B，单独说明作者响应位置稀疏；实际变量截面/残差同费负结果和整路径留出rank4容量反证明确停止，非理论下界。共同作者砖图、植物中脊、变形石块、制造条纹及旧付费字段拼接均有实际失败边界。证据见[完整实证与修正](research/20261230-k2-scene-integrity-audit.md)，不重复阶段、不签产品门。

### 2026-12-30：真实付费场域与动态光学可替代性

真171包逐字段326blob费用闭合，直接XY 1,797,441B，RGB合1,203,612B；即全部28个PULSE及十负证排他载荷免费仍4,554,479B，.025差1,270,140B。真实12源23,503点多角观察使单角参数null大幅消失，实际有限补偿仍留明显源响应差；不是视觉门/理论下界，停该机制。13顶费法线槽903,704B全原生统计仅110,160B有较可信随机替代资格，最大G4源特有伤痕仍集中。原C13真实共享XY保留五别名其余7通道和另7别名全九、原Gloss全保留；真实172有333合法源评、主包6,508,747B/.04954381及六个原生整包冷重放同SHA，源端重新分配83/158，新独立光学待完成；无产品证书。严格守卫纠正已付glyph源码1字节历史规范身份错误。安全证据详见[研究](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：真实共享法线与高能量稀疏补偿独立反证

G4原Texton法线共享实际净省177,114B，但三个真实mesh独立18帧近景/变光丢真实天花抹痕；G72统计最合格磨砂不透明源实际源拟合5,645B，独立12帧明确多假闪点、变灯缺真实簇。其余7场保持direct不变，故不能将源分数当视觉。真173完整费用主包6,531,725B/.049718715107、335 blob、完整147/254/329；仍有上述反证，未达视觉产品。五真实高费法线top10%显式精确位置+Q8值3,784,788B vs完整旧XY579,885B；固定支持、空间分布与值费均不足，停止该具体机制，不是理论下界。全部真实新负证、源/收据及原图路径见[完整整景审计](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：外部真实工具过程资格与实际全景联合运输正证

真2032程序CC0源码归档静态审查，LLM作者映射不可冒充成熟实现；9真实高费跨类源实际工具动作关联/低维包络不支持强跨场机制。OpenCV交错切片非连续实错，原无效首件保留，同协议最小修正后所有拟合接口0错误、非轮廓数值不变。真实已编码场景外层64KiB独立块及65,536B付费字典6,561,178→5,992,661B，101块全真实原字节SHA/CRC。按冻结原源分数一次真实重分配并全付包装6,518,186B/.04961565785，完整147/254/329，109块冷复原；三真实新传输材质原生和历史独立native SHA完全一致，藤210有真实既有近似信号，110未审，井盖199仍有真实近景负证。产品未验收，.025差3,233,847B，禁止以运输代替作者结构核心突破。详[源码和原账本](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：真实源字段共同信息高容量因果对照、源码及独立光学反证

真实16闭合组/2304原生256块，576留出，原NAFNet-32两臂3,600真实训练步。实际四条独立残差流78,239,525/120,880,789/121,323,883/124,241,366B，1152记录CRC/SHA，32行无一省直接Q8，同位较同材质错配仅0.365%。真实5砖/215铸铁/207植被完整原生六oracle，其他7/6源场0差；14新真3D帧+4同SHA源复用，六方向视觉负证、第二匿名12组11明显/1争议/0认可。非产品或理论下界，不作像素门，固定机制止损、禁止盲扩训。真实源码、权重开销、原图路径、GPU暂停/恢复与证据范围见[唯一研究账本](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30：关键研究完整性整改与实际独立全目标恢复

用户明确要求实际整改。历史6996ce4不重训/不重签，未来严格V2身份/断点；原OEGCFO01固定科学机制停止新encode/resume，独立原非目标锚+固定模型实际4×1152条Q8完整恢复CRC/SHA/Direct零差，`-O`27正负真实回归；六原生真实SHA及其它字段0差，整景Wrapper源自由恢复7,122,725B/109块，三真实冷材料native/packet原SHA与288页0差，原cache读取0。治理精确DLL路径、42生产路径、冻结seal全绿。无新增场景同品质净收益，不以治理成果冒称产品突破。真实安全收据、失败转抄负控及外研止损见[唯一研究账本](research/20261230-k2-scene-integrity-audit.md)。

### 2026-12-30　实付空间坐标与新九场接收器

完整性整改与历史跨场反证在05922bf封存。跨类[密度搬运](research/20261230-k2-density-transport.md)冻8243bcb，结果d0c3658。砖与石仅部分缝带获益。两真实9场[条件法线分位表](research/20261230-k2-conditional-slope-transport.md)冻结bbbd23d，24幅原生真实图仍有作者结构损伤。[光学相位与源联合投影](research/20261230-k2-angular-carrier.md)冻结ae2919e/393ebec，实付28材质新非神经控制网求解，共编九场恢复285212672纹素，4352物理页与140次原生重取。父接收器和位置1248916 B，新研究切片887134 B。两真实mesh的作者纵裂和灯座结构丢失，六图差异明显，停止该表达，同品质整景信用0 B。独立原生静态证据与变光结论随协议归档。

### 2026-12-30　反射地址源码与既有结果归档

[RA1/RA2](research/20261230-k2-reflection-address.md)实际源码入库，协议7379bf6/8028b4e。RA1局部改善未恢复近景关键结构，RA2实际739/16378 B、两材质六幅完整评分已存，正式独立视觉仍未签发，整景收益未认定。[光学锥源码](research/20261230-k2-optical-cone-source-record.md)按执行原字节安全归档并提供LF工作副本，明确其事前预注册身份缺失、本地研究费用及未认证范围。未上传场景像素、包、权重或私有视角。

### 2026-12-30　场景共同场能力与联合微结构表示

[唯一容量研究](research/20261230-k2-scene-capacity.md)保留原NTC与8192共同点式G真实包、全60数值链及5/215动态光学反证，两实例均未获近乎无损。源侧57owner诊断确认微法线不足与恒定字段多余变化。45504d9/22c3243转向原子16叶立体投影均值/离散度与完整共同shape，避免原层级F32方差相减；592独立几何簇和全58owner选中原生tile逆能力成立，一般29自由度、实际源lambda全1。完整F32/native9边界反例保留，尚无训练后joint品质、同品质整景收益或产品资格。
### 2026-12-30　共享原生点头与真实空间表达重审

[唯一容量研究](research/20261230-k2-scene-capacity.md)追加joint16及shared-leaf v2真实反证。v2全部57owner实际8192更新、完整paid包440755293B/8.57822069734 cohort bpp，独立native5/215及16对真实动态帧保留，root原生近景均明显失真。source57目标均值大降但细RGB/rough变化收缩、Nx向Ny转移、alpha BCE几乎不动。最终qual默认3e-5偏离注册2e-6，六材质实际超限，原报告保留并独立erratum，不签工程通过。该条件点函数主攻变体停止低率扫描与机械续训；新真正邻域共同表示先核作者完整PSGAN NetG与可逆物理域接口，不以源码资格或高费诊断当压缩突破。

### 2027-01-02　Stage B（SpatialG）8192终点实包验证、v6动态光学审阅与五臂因果剥离结题

[唯一容量研究](research/20261230-k2-scene-capacity.md)完成Stage B完整57源8192次batch8更新（`frozen_step_8192.pt` SHA `a8f61a4d…`）、全费包`spatial_paid_step8192_v1/bundle`（`455,620,686 B` / `8.867539 bpp`，manifest SHA `f22d7bf8…`）、全58源/60绑定F64独立`dgemm`对拍与`-B -I`零Torch隔离资格（Tanh F32 `0`位差、UNORM9 `≤1.937e-6`、有符号法线`≤3.874e-6`、四组288窗口`0`位差、`-O`五项负控通过）及全57源只读归因（`summary.json` SHA `01e3fadf…`，总损失`2.0134→0.4281`，四尺度OT `0.5464→0.1027`，4×4法线XYZ标准差恢复真实各向同性，彻底消除`shared-leaf v2`的`Nx→Ny`单轴坍缩，但`aligned_physical_mse`占剩余损失`73.6%`，压制格内RGB RMS至源的`28%`）。

独立无源原生导出与`v6`八帧768² Cycles三维动态光学审阅（`group 215`铸铁街灯DISTS均值`0.040684`、`group 5`风化砖墙DISTS均值`0.061341`，均显著优于旧pointwise G的`0.062111/0.115`，目检收据`visual_review_group215.json`/`visual_review_group005.json`）：远景不可分辨、中近景跨格浮雕饰带与宏观灰缝清晰，但`1:1`近景与掠射背光下分别出现`4×4`竖向灯芯绒压花（`215`）与圆润水珠状颗粒高光（`5`），均裁定为`VISIBLE_DEGRADATION`。五臂受控因果剥离（`spatial_causal_ablation.py`，`summary.json` SHA `e94f24be…`）定量证伪了固定机制续训价值并严格分离四项根因：① 57源混训稀释导致单块欠拟合，但过拟合209万共享权重不可扩展至整景；② `decode_head`硬`4×4` RMS除法将`Upsample(nearest)`纹波放大40倍成灯芯绒/水珠伪影；③ 纯前向`4×4`盒均值`root10`不可逆丢弃`1–3px`亚格边缘相位；④ `/4→/1`双线性插值属秩-1低通核，无法恢复格内`1px`反照率阶跃，而微高度势梯度$\nabla \delta h$+门控`PCG3D`在`10.8k`参数下已消除法线灯芯绒并恢复掠射凹槽唇边。依协议正式停止`SpatialG + root10`扩展，转入基于`PULSE`有界`DCB + AdaLN PixelShuffle(4)`耦合微高度势与`RANS_ARM`变率稀疏编码的新一代场景专用研究。

### 2027-01-02　K2-SC-VRP Stage 1–3（`v1`–`v4`）：复杂材质近景无损表达确证、零华夫格解码器与全 60 材质 `0.049015 bpp` 独立资格通过

预注册协议 `6e9438e05a73a523641bfad9993f38d21d2cfe62`（[唯一研究记录](research/20270102-k2-coupled-variable-rate-physical-field.md)）：
1. **Stage 1 近景表达成立**：`stage1_expressive_v2/bundle`（manifest SHA `e2573e2c…`，四材质 `2.4174 bpp`，共享 `FP16` 解码器 `147,276 B`，`16 px` Halo `0` 位差）在 `v6` 八帧 `768²` Cycles 审阅中根除 `4×4` 灯芯绒与水珠颗粒，`group 215`（DISTS `0.035706`）、`group 5`（`0.051059`）、`group 207`（`0.020830`）目检达 `VISUALLY_NEAR_LOSSLESS`，`group 15`（`0.037520`）剪影锐利。
2. **Stage 2 低秩金字塔与平移不变零华夫格升级（`c319b30` → `d4a11d1` → `d00f3a0`）**：证伪硬格剪枝与 `PixelShuffle(4)` 子像素偏置纱窗纹，构建 `v4_pyr14_wafflefree`（共享解码器缩至 `43,740 B` `FP16` = `0.00033 bpp` 全景，`4×4` 周期 RGB 能量降 `100×` 至 `0.00027`）；`stage2_v4_wafflefree_target`（`0.1399 bpp`，manifest SHA `b40e5b1d…`）上 `group 15` 在 `0.0687 bpp` 达 DISTS `0.063430` 且缎面圆角优于 Stage 1。
3. **Stage 3（`v4`）全 60 材质首次全费进入 `0.025–0.050 bpp` 及近景伪彩/斑点根因隔离**：`stage3_full_cohort_v4_004bpp/bundle`（manifest SHA `fe0a9388…`）完整覆盖 58 唯一源 / 60 绑定（`411,045,888` 逻辑纹素），**全费 `2,518,410 B = 0.049015 bpp`**（折算完整 Bistro `1,050,988,544` 纹素 `0.046564 bpp`，较 `SpatialG` 缩减 `180.9×`），全 60 材质通过 `-B -I` 零 Torch、Halo `0` 位差、冷读中位 `2,548 B` 与 `-O` 5/5 负控（`qualification.json` SHA `6b43fd12…`）。`v6` 近景审阅（`prepared.json` SHA `a7279ef4…`，DISTS `15: 0.1246` / `215: 0.1520` / `5: 0.2991`）精确锁定近景退化源于 `Z16` 独立 `RGB` 粗步长 `0.25` 伪彩斑块、`OPAQUE` 双模态颗粒包络 `Z16[7]` 闲置、`cell_deadzone=0.95` 孤立脉冲斑点及 `21.06%` 有效 UV 外死区未屏蔽，直接转入 `v5_ycocg_bimodal` 攻坚。

### 2027-01-03　K2-SC-VRP Stage 3（`v5_ycocg_bimodal`）全 60 材质 `0.041950 bpp` 突破与 `C++20 / WebGPU WGSL + BC7/BC5` 运行时验证

同一协议 `6e9438e05a73a523641bfad9993f38d21d2cfe62`（[唯一研究记录](research/20270102-k2-coupled-variable-rate-physical-field.md) §6.4）：
1. **正交 `YCoCg` + 双模态微颗粒包络 + 自定界 `0x5655` 位平面与 `20 px` 护城河有效 UV 掩码（`stage3_full_cohort_v5_ycocg/bundle`）**：manifest SHA `c1119b14…`，全 58 唯一源 / 60 绑定（`411,045,888` 纹素）**全额付费 `2,155,428 B`（`2.0556 MiB`）= `0.041950 bpp`**（较 `v4` 再降 `14.4%`、较 `SpatialG` 缩减 `211.4×`，活跃源潜码中位数 **`0.02484 bpp`**，`848/5953` 分块坍缩为 `8 B` 零残差块，折算完整 Bistro `1,050,988,544` 纹素为 **`5,172,464 B = 0.039372 bpp`**）。全 60 材质独立资格通过（`qualification.json` SHA `f79eda6c…`，Torch vs NumPy `≤ 3.6359e-6`，Halo `0` 位差，冷读中位 `2,050 B`，`-B -I` 零 Torch 与 `-O` 5/5 负控通过）。
2. **零警告 `C++20` 与四遍 `WebGPU WGSL + 封存 BC7/BC5` 硬件验证（`wgsl_cpp20_runtime_report.json` SHA `8573dfab…`）**：`sc_vrp_cpu_ref.cpp`（`/W4 /WX` 零警告）与 `sc_vrp_wgsl_runtime.py` 实测 `C++20/WGSL/NumPy` 最大差 `≤ 3.6061e-6`，浮点 `16 px` Halo、宏块内四象限及跨 `288×288` 宏块 `16 px` `BC7/BC5` 物理页（`248,832 B/宏块`）重叠全部 **`0 Bytes` 差异**；瞬态 Scratch **`10.3524 MiB <= 24.0 MiB`**；RTX 5060 开发卡 32 轮 `timestamp-query` 实测 `SC-VRP` 合成 `P50 = 0.866 ms` + 封存 `BC7/BC5` 尾段 `P50 = 0.177 ms` = **端到端冷宏块 `P50 = 1.043 ms`（`P95 = 1.180 ms` << `10.0 ms`）**。
3. **`v6` 动态光学改善与 `1:1` 近景几何差距定位（`prepared.json` SHA `c9830d29…`，`dists_scores.json` SHA `d13dd3ea…`，`visual_review_stage3_v5.json`）**：在整包降率 `14.4%` 同时，四组 8 帧 `DISTS` 均值全面改善 `8.9%–13.8%`（`15: 0.107387`、`207: 0.114248`、`215: 0.132232`、`5: 0.272585 @ 0.0199 bpp`），`100%` 根除绿/洋红伪彩云斑与黑白孤立麻点；`frame_007` `1:1` 近景目检定位最后差距来自 `/4` 神经 `Z4/Z8` 拟合 `MASK` `1 px` 叶片剪影粘连及 `Z16[3,4]` 吸收局部凹坑形成 `16 px` 暗窝（`owner 5` 仅耗 `0.0199 bpp`，整包尚余 `+413.6 KB` 预算），进入显式 `1-bit` 剪影掩码与 `Z16/Z8` 频带分离近景锐化闭环。
