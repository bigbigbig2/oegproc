# V4.1 物理源参考 — 独立版本预注册（2026-12-25）

用户明确授权建立V4.1独立物理源参考并继续逐级门禁。起点 `research/source-physical-feasibility-v1` `ad74eed`，研究分支 `research/v41-physical-source-v1`。**旧 V4 所有原字节、benchmarks/v4_inputs.json、v4_sources.json、datasets/v4_fixtures/v4、全部历史证据、Judge V3/BC/2048B/8px/其它产品约束均保留不变**。AGENTS 数据集只读，故新锁定参考作为独立版本先存 `artifacts/gate_reports/v41_physical_source_20261225/reference/`，不触碰 datasets；新研究入口显式读取该版本，任何结果必须标记 V4.1，不能和旧 V4 混成一张产品证书。

## V41-0：完整来源核验（先于任何新 Judge）

- 冻结旧16窗全部 SHA256、source keys、native_shape、origin、materials、blind/regression 及 raw/active/pairs/mirror/geometry；原16不得删样。来源集合由原清单固定12个资产：7个纹理、5个模型。使用 [Poly Haven 官方 CC0 资产](https://polyhaven.com/en/license) API `https://api.polyhaven.com/files/<key>`，保存原JSON/SHA、下载URL、大小、MD5、SHA256，来源固定后才生成候选；不需下载与物理参考无关的高分辨率变体，先匹配原2K/4K。估计来源下载数百MiB，盘占用<3GiB，网络及代码以原 .venv 和独立 artifacts 运行，长任务超时、实际记录，GPU只在真实BC时使用原互斥锁。
- 有原manifest的9个 source keys：原文件 size/MD5/SHA256 全体核验；优先复用本电脑已核实的同文件（不重新下载相同SHA），官方当前API同一legacy条目的MD5对应同资产无损PNG，数据图若原已无损且API同哈希则原样复用。PNG物理映射不能凭文件名猜测：用官方同一组件/分辨率条目连接原JPEG和PNG（原名/MD5），且源原生像素尺寸和旧裁片对应通过。在缺少或不一致时明示阻塞，不把不明替代下载当成已验证原资产版本。
- 三个旧manifest遗漏 keys（old_drill_press、retro_multimeter、vintage_radio_transceiver）：不声称获得旧全资产文件SHA。先取官方原4K glTF、绑定的实际纹理与bin、API MD5；对其所有相关旧窗口使用真实 glTF 材质 texture bindings；要求原生尺寸、旧坐标的 legacy RGB/Normal XY/AO/Rough/Metal/Aux 全场九通道逐像素精确对应旧冻结raw。共享多材质键须实际绑定同一图或内容及语义一致，若不一致须用可核实旧原始图/映射，禁止按Judge或像素择拼。通过才记录“当前官方源、旧裁片精确对应；历史全文件哈希缺失，旧几何原封保留”，不通过则保留失败、请求原工程数据。
- 旧源对应验证用原 JPEG/CV2真实解码、原16-bit PNG既有8-bit解码及固定最近舍入两种明确老数据转换口径，只用于核实对应身份，不选新参考或调参。纹理资产原ARM R/G/B对应AO/rough/metal，BaseColor RGB、Normal OpenGL R/G、Aux=旧语义的unused 0。模型按 glTF PBR 元数据及旧完整raw对应的相同语义（原材质无AO绑定时默认1，不将未声明ARM R引入；保留原材质factor/alpha约定，未证实时不猜）。不改几何、坐标、UV、单位等原契约。不将任何评估参考进入共享训练、字典、超参或Judge掩码输入。
- 源身份验收：全部16个旧裁片每通道真实 legacy 对齐；仅允许确定性的PNG高位/最近舍入解码差异通过某个固定旧读入规则完整解释，不能以“看起来相似”代替匹配；lossless与legacy对应的同原生尺寸、绑定、当前API同组件身份，记录全图/裁片通道变化及真实物理金属源证据。若API不提供可验证无损、尺寸不同、对应失败、或缺失源，建立该条未覆盖账本，**不生成16窗完整冻结证书**，继续其他可核实来源并提最小数据需求。

## V41-1：定义唯一的新参考转换（决策在Judge之前冻结）

- 所有新参考仅使用官方可验证的无损PNG（已有原ARM无损则用原字节），不使用JPEG物理字段作为V4.1来源；完整Color/Normal/Data三组均统一消费官方lossless。PNG以原生通道数与bit深度读入 (OpenCV IMREAD_UNCHANGED)，确保所有输入同原生像素网格；不resize/滤波/拟合。8bit值原样，16bit UNORM 用唯一全域最近舍入 (u8=\lfloor(v+128)/257\rfloor)（整数，最大量化误差0.5 U8；不是为某一窗择优）。BaseColor存sRGB编码值，不额外gamma改，法线存原 OpenGL XY UNORM，AO/Rough/Metal 按文档线性采样；保留原raw9 U8语义和既有 loader 的物理夹紧规则，不重新定义低rough、metal阈值或人为抹纹理。不把真实金属假定全零，只取验证的原物理通道；Aux依旧unused或原材质语义。因源物理属性与旧合法规则冲突时照实报告。
- 16个source映射到原origin(y,x)，检查所有输入和新raw尺寸512×512×9及源原生尺寸，保留旧 active/pairs/mirror/geometry 原数组的dtype、shape、字节SHA和metadata（split、接缝anchor、materials、active计数）。新增source版本字段、legacy SHA、new raw SHA、来源文件hash、转换规则、fixture SHA；原旧source_sha语义不更改。新fixture确定性npz（每npy固定ZIP时间、顺序、压缩设置），逐文件重读校验、生成 manifest+来源哈希。完整16满足才 `sealed`；新证据文件与placement唯一，新版本不覆盖既有文件。新参考冻结发生在调用Judge之前，禁止按得分更换source、裁片、转换、删失败窗。
- 纯因果对照仅预定两个已经有明确JPEG污染实证的source keys（WFS、can_rusted，旧窗口原坐标），用新经核验的真实Metal通道替换旧raw的单字段形成单独标记的诊断，其他8场完全不变；另有完整 V4.1 无损9场。该单字段诊断是因果研究而非新产品参考，严禁在旧V4/新V4.1间择优、改阈值或把它当新正式codec。新完整V4.1版本只有全部16物理源可追溯时才冻结。

## V41-2：原版A真实BC控制，不混淆旧新

完整新参考冻结并核对原guardrails / SHA 后，依同一原始 `scripts/run_gate2_p0.py iter_a/evaluate/a_baseline_bc` （不改评价器、不换BC）对全部16旧和全部16新窗跑真实 A0 raw-self / A1 floor<=5 / A2 raw BC / A3 prepared真实BC，保留原物理源与原始UV/seam/O(2)，软件/硬件真实BC字节、Halo和原全部指标。既有旧A结果如完全同输入、同封存规则与硬件输出hash，核对来源；为正式对照仍全16运行实际原始入口，不删除旧失败。另两单Metal诊断进行相同A控制，只当因果检查。评估报告每版本、每种对照和全部失败单列，实际BC上限仍非OEG真实包。至少完整新版本每窗A2或A3有一项质量通过才能进入下一物理/表示假设；不得凭新数据变干净宣称B通过。预处理使物理合法但破坏源若仍失败，或BC5 normal/LEAN仍不达标，保留完整证据；下一步仅可能是预注册新的**源UV有效面积加权矩约束**物理诊断（禁止Judge派生掩码、固定成熟原BC+LEAN、同源保护，不能复跑已失败的F1机制），具体可证伪方案依A因果证据明确后再冻结。不因个别样本失败降低门限。没有A全窗可达证据，不开展B/多模式超参/量化码率/WGSL/整景证书。

## 产物与退出

独立源manifest/全部原和无损来源资产哈希、新参考构造/旧v4对齐记录、16窗新SHA和不变拓扑/原文件校验、独立原BC全A新旧结果、因果Metal对照、来源失败表和门禁决定，本地阶段提交。旧V4与新V4.1均须保持历史可审计性。不推送、不改原产品代码和红线。新A可达后，另立单个物理/表示假设；不得以本阶段代替B或为了写完路线而跳过门禁。
