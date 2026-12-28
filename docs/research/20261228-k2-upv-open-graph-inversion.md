# K2-UPV-G：真实开放图结构反演（ShaderAgent 原作者 DSL / MCP 路径）

**预注册基线** `a682c41`，2026-12-28。继续用户已授权的最终目标研究，唯一路线目标仍为场景平均 0.025–0.050 bpp、肉眼近乎无损。上一轮固定模板和精确多边形均不继续扫参。VLMaterial 作者公开权重两条官方入口均返回 404；基础 LLaVA 权重存在但不等于作者微调。Functor GPU 当前有真实 FunSim 负载，禁止占用，空闲时可用仓库 GPU 锁。

## 预注册机制和数据

采用 SIGGRAPH Asia 2026 ShaderAgent 官方源 `ee84ce7b0304873024e2178a78704884e0861659`（MIT 代码）的真实 Designer DSL、原始提示词、`ShaderGraph.from_dsl` / `validate_dsl` / `ShaderGraphParser.to_bpy` 与官方 Blender 4.5.3 Cycles。作者公开 MCP 工具支持任意视觉助手直接生成和执行图；本次使用已授权本地工作代理的视觉推理（不发送用户源图至外部 API），保留原始 Designer 输出、完整提示词、语法校验与编译器生成代码。真实原生节点求值不手写纹理算法。不是 VLMaterial 权重或完整 ShaderAgent 论文复现；不冒称 MatScorer 原版数值。MatScorer 8B/LoRA 数据未运行，评价用工程唯一主指标固定 DISTS 与真实 A/B 观察。允许基于实际观察一次有机制性质的结构修订，停止无止境数值扫参。供应链记录仅够用与可核验，非商用研究。

选择两个真实、非相同材质源：mat105 Linden Trunk（2K，上一轮负证据同一真实输入，验证结构生成能否从有限模板中解脱），mat189 Metal Bronze（2K，跨类测试金属高光与微结构联合表示；与 mat186 共享的 normal 资源不能双计场景收益）。以实际原始通道图作 Designer 物理输入，明确线性域颜色、GL 法线和真实材质语义，评估在另行冻结的同尺度普通和 82° 掠射研究渲染上进行，不提供 Judge 采样/分数。目标对象为 UV 平面 object 坐标 [-1,1]²，保留 OEG PBR 输出空间而不是改变几何：单 Principled BSDF、可解释的噪声/结构/颜色/粗糙度/金属度节点，使用原版 Bump/NormalMap 表达原有法线（覆盖作者节点指南中优先实际改变几何的条款，明确 OEG 不改变几何）。禁止图中偷用 Image Texture、源图或任何逐材质模型权重；AO/Aux真实独立付费。

## 实际执行和证据

- 先行真实生成至少一件图；第二件完全不同的金属材质用于判断机制是否只适于单个自然纹理，若第一项无法完成源码/输出则记录准确技术阻塞。独立的图编译器语法/节点/连接验证，真实流水通过 Blender 原始 Cycles PBR Bake 全 native；标准官方材质节点求值，正常切线法线 Bake，颜色从 linear 依既有 OEG 规范转换；必要的轻量接口校验只验证物理域/坐标，不充当最终算法实验。不得把纯图预览当材质验证。
- 真码流包含压缩 DSL、尺寸、属性数据、头部/长度/CRC，独立从码流解析、校验并用原作者 `to_bpy` 编译；不允许访问源图或参考结果解码。完整 9 通道、原生同尺寸普通/掠射 A/B，DISTS 全 1024 观察尺度，无武断硬门；视觉审阅结论独立于分值。组（两个 2K）真实基础容量 26,214.4–52,428.8 B，只是最高目标下的组测量，不是每材质硬限。若有生成图支持的局部坐标测试则记局部耗时/随机访问；全图 Blender CPU/GPU bake 是研究参考，不冒称生产端可实时；待证 Mip、WGSL/C++、BC/Halo、静态包、全景预算不算通过。若表现视觉明显改变且合理结构修订不解决，停止此机制证据，不否定其他更高容量生成式或联合材质表示。
- 本轮独立研究，既有 Judge/ABI/BC/产品合同不改，唯一 master，本地提交不推远端。记录完整原始输出、实际 packets 和版本与 SHA。时间优先；FunSim忙时限 CPU核心，只有真正GPU空闲才使用。不创建大规模模型训练或重走已否证 MapSynth/多边形。

## 已完成的实际结果（2026-12-28）

- VLMaterial 官方作者 checkpoint 的 Google Drive 官方直接入口和 `drive.google.com/uc` 重定向均真实 HTTP 404。不能以仅基础模型冒充作者微调结果，亦未证伪其机制。改为同类开放图生成的成熟原版 ShaderAgent，使用其公开 MCP/DSL 原始提示词、完整 `ShaderGraph.from_dsl` / `validate_dsl` / `ShaderGraphParser.to_bpy`（原始源码未修改）；实际视觉代理从源2K属性图生成图（树皮独立 Designer、铜由接手视觉 Designer）。原作者完整 MatScorer 8B/外部 API 路径没有复现，公开工具工作流不等于论文完整 benchmark。Blender 4.5.3 LTS 官方便携 ZIP 400,100,678 B，官方 SHA256 `6b657c8bdd3a7b65b07b9e1ae17eb4be7dd4aa23121da7f3d3354fc2551330a7` 实际核验匹配，真实 Cycles 执行所有图节点与 PBR Bake，独立解码无源访问。原始 DSL 和完整源/提示/校验/实际编译结果在源码与证据中保留。核心求值器并非自造算法。
- 首版树皮 28 节点实包 **1,192 B / 0.002274 bpp**（CPU完整 native bake 43.33 s），铜 18 节点 **871 B / 0.001661 bpp**（空闲 RTX5060 GPU完整 native bake 10.78 s）。根据实际源结构和同尺度 A/B，各只有一次真正结构重写；树皮 40 节点 **1,517 B / 0.002893 bpp**（CPU native 49.04 s），铜 26 节点 **1,080 B / 0.002060 bpp**（空闲 RTX5060 native 6.90 s）。图码、头部/CRC、实际 AO/Aux 费用均在包中；原初树皮普通/82° DISTS `0.293601 / 0.321926`，重写 `0.446839 / 0.499451`；铜首版 `0.325243 / 0.443367`，重写 `0.271209 / 0.198718`。DISTS 同样为实际固定1024整观察尺度，而非自动门。树皮首版形态仍过于细密均匀、重写后夸张尖凸片反而更差；铜刷丝与法线 Ny 波动接近源（原 0.03832，重写约 0.04026），掠射明显改善但独立斜划痕变为细裂网结构。实际观察仍不宜签人眼近乎无损。停止当前纯图重写循环，不声称否定所有开放程序图或生成式系统。两件纯图基础研究包合计约0.002477 bpp（修订），不构成已达完整工程目标。
- 实际从两件修订包独立取 `288×288` native 区域并原版求值：树皮 CPU同设备 1.647 s、铜 CPU 1.285 s（铜全图 GPU）；不需要源图或前一块。树皮局部对整图对应 normal max 0.321295、mean 0.001877；铜跨设备 normal max 0.057152、mean 0.001511。此处比较同一重建的一致性，不是要求原图逐像素相同，未通过严格客户端/Halo 证明，且 Blender 是高成本离线参考。Blender exe 本身约 96 MB，绝不能免费算作 ≤4 MiB 静态运行时包；未来必须使用已存在的成熟节点编译/求值内核忠实移植并独立验证、真实计费，在证据成熟前不承诺运行时性能。
- 同源铜的方向场和真实光学事件另行短协议 [K2-UPV-GH](20261228-k2-upv-source-anchored-bronze.md) 验证。图机制的价值是把可生成外观降至极小成本，**并不能凭空还原作者特有语义形状**；值得进一步研究的不是更多图结构/数值扫描，而是区分源特有且显著的连贯光学结构与可生成统计外观。当前尚无全景联合可行性证据。

实际输出 `artifacts/gate_reports/k2_upv_graph_20261228/summary.json`、四组 `mat105_initial/`、`mat105_revised/`、`mat189_initial/`、`mat189_revised/` 全原生 A/B（左原右重建）；完整包、图生成记录、Baker 日志、真实属性图和独立页在 `artifacts/tmp_probes/k2_upv_graph_20261228/`。源码 `scripts/research/k2_upv_graph/`，含真实四份 DSL，原始 ShaderAgent 在 `open_source_refs/ShaderAgent`。GPU 仅空闲时使用、用户 FunSim 占用时实际 CPU；各结果标明设备，无生产 GPU/GTX1650Ti/BC/Mip/Halo/全景验收。模型未训练、生产 ABI/Judge/BC 未变。

复现入口：在 `open_source_refs/ShaderAgent` 克隆作者仓库并固定上述 SHA，官方 Blender ZIP 解压到 `artifacts/tmp_probes/k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/`，原始源/Bistro R2档案保持实际原始路径。使用 `.venv\Scripts\python.exe scripts\research\k2_upv_graph\run_graph.py 105 --variant initial --device cpu`，另一个材料参数 `189`、修订 `--variant revised`；已有真实码流可 `--decode-only`，独立局部测试为 `--decode-only --region 504 504 288 288`。固定原版 DISTS `score_graph.py --device cpu`，用户GPU空闲时方可显式 `--device cuda`，既有GPU锁与FunSim进程检查。脚本 `graph_common.py 105/189` 只准备真实物理Designer输入，不是压缩结果。六个包的真实 SHA 和所有原始对照位置由 summary 登记。
