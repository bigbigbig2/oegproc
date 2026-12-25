# Adaptive Shared Primitives R1 — 冻结研究协议 / R0（2026-12-25）

用户明确许可按 R0-R8 提示词连续执行。主分支 `research/adaptive-shared-primitives-v1` 基线 `6a5e012`；原 LN-R1 在 `research/shared-neural-material-v1` `7ddbd98` 保留，master `5661a03` 不动。本协议为研究而非产品证书。按当前 AGENTS 原约束，未过 B 不做 C/D、WGSL 产品速度或整景新证书。每个实验证伪范围单独登记，两个假设失败停止该机制。不得写历史冷档。

## 历史区别与输入封存
启动前已阅读 AGENTS、RESEARCH_HISTORY、RESEARCH_PROTOCOL、MASTER_EXECUTION_PLAN、ARCHITECTURE_AND_ABI_CONTRACT、GATE0 合同、P0-P2 与 LN-R1 报告（后者在上述原分支）、`artifacts/gate_reports/v4_independent_direction_review.md`。v3.1 stride32 学习解码与 LN-R1 stride16 已否定当时组合；JVQ1 两窗高码率密集双索引、SCM1 周期小块/漏边、B2 60.2 bpp 高自由度不是通用下界。当前新增是 Image-GS 作者二维显式多通道图元的**空间分配**能力、同字节隐式固定位置对照、源图/BC 高自由度可达性控制、真实场景精确复用数量；不再训练单一点式全通道网络。原授权附件逐行核对一致。

原冻结 preflight 三项：四窗 SHA/MatSynth v2 prior 校验通过；Judge 56861 B SHA256 2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3；BC tail 14620 B SHA256 557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae 均通过。原 package asset DLL SHA256 ab521a9248167eb18ed11b3b00645d4a86c34ad1ef4df0852a7a68538ff205df 不覆盖。P0/P1/P2 完整 ledger 对汇总记录的 sha 全部相符，汇总 SHA256 8214fcc94bb1df2380534b1fa8e2bfd74bb52eb13bff0623309b33fd70eea829。42 个生产源码扫描 0 违规。硬件 RTX 5060 sm_120 / 8GiB、Torch2.14.1+cu130/原 .venv 不改、D: 启动约493GiB 空闲。所有研究产物用既有 artifacts，GPU 共用原互斥锁。

## R1 A+ 高自由度诊断
复跑原 A0/A1/A2/A3，源 raw 与预处理两个独立初始化对每个四窗统一执行。允许**仅诊断**512²×9 float 自由值；用同一全局源坐标 edge extension 展开四宏块、不依赖原候选 S0-S3；绝非码流，不能进入客户端。输出范围 [0,1]，normal XY 投影单位圆、rough>=.03，公共源有效区、物理目标与旧 5/255 介电地板由 _PhysicalSvbrdfLoss 原函数提供。复用 Gate2 固定 80 Adam / 45 Strong-Wolfe L-BFGS（3×15、history 12、正则及梯度裁剪为既有设置）/ 80 BC STE Adam，0/20/40/60/80 检查点经真正 WebGPU BC，以原源物理目标选择每初始化候选。两初始化均冻结之后才调用 Judge / supplementary。保留实际前后 BC、源损失、候选硬件 payload hash、Halo 检查。若失败仅能否定所测试候选及观察到的收敛范围，不宣称数学不可达；A0/A3 失败单列，不丢弃 WFS。预计 GPU 15-45min，实际记录；不以诊断密集像素作为任何产品解法。

## R2 作者 Image-GS 完整复现
SIGGRAPH 2025 Image-GS 作者官方 MIT 仓（https://github.com/NYU-ICL/image-gs）固定 03088368d42684fb54225c981cfd94b58cc0393a，作者 checkout model.py SHA256 89767620f68ae713e3c14293fc08f18354d025b5054a283de6b7467fb16ed5ac。原代码入口 main.py / model.py GaussianSplatting2D / gsplat 中 project_gaussians_2d_scale_rot 与 rasterize_gaussians_sum、作者渐进加点、topk=10、L1+SSIM、作者 QAT；官方 log bytes 为公式而 checkpoint 非真实包。需要核对依赖许可、真实 CUDA 扩展和 native SM120。原作者 Torch2.4.1/cu124 不假设支持 Blackwell；只构建单独兼容环境，所有适配仅 ABI/构建与研究可审计控制，作者核心源哈希、输入/输出范围、训练曲线均记录。不开启外部 saliency 权重，使用作者 gradient + random 初始化、gamma=1，原 raw9 数据无缩放、逐通道往返一致。作者默认 10,000 max steps/4次500-step渐进加点/3000 post min/原提前停止，源物理域额外控制另列，不能更改成玩具渲染。R2 首个真实作者九通道完整样本再决定速度；最多允许已登记兼容工具和完整渲染；如环境/真正核心执行失败标明阻塞。

## R3 先验预算与对照（只诊断）
固定 2048 B 账本名义 H64（含 8 B index）+ Q112（14维min/max保守上限）+ 128 B 物理矩 + 72×24 B（14维12bit=21 B + 3 B预留）=2032 B；16 B 余量，规范共享、真实地址与额外数据须实扣，任何原图不可外带。连续控制 G1 author adaptive N=72/宏块，G2 规则固定位置等 N=72，G3 规则隐式位置等 nominal budget 24-3=21 B/record，N=floor((2048-64-112-128)/21)=83，G4 8倍高自由度 N=576/宏块仅诊断。对于 512²全窗（4个逻辑宏块），作者全局模型 N×4 是**总预算放宽的上界**且不宣称四块各自满足 cap。固定位置对照仅更改初始化/位置梯度和同节奏加点位置，作者渲染器、高斯特征/尺度/旋转梯度、优化和损失完全保持；不手写图元渲染。先不量化，原作者默认策略和单一固定种子20261225；R2 可额外作者12-bit量化smoke，实际产品量化只通过 B 后实施。

从已有经完整 SHA 校验的 MatSynth train cache 80 dev global 材质按源原始 RGB/金属等统计确定4类：平滑（低平均线性RGB梯度）、方向性（结构张量各向异性×梯度能量）、硬结构（源metal梯度能量）、复杂随机（剩余最高梯度能量）。每组按分数固定排序、并列按材质 SHA；依次排除已有名，取各3个，首个一律作为首轮四窗。余下8个只在初步证据成立时继续，不丢弃开发负控；不使用实际评测资产动态决策。源数据 dev 只用于开发/容量诊断，冻结 LITMUS 最后回归、不改变训练数据或候选以提高已知窗分数。

判据：G1/G2 同图元与 G1/G3 同名义字节同时对照，源目标及独立实际 post-BC 质量必须报告。若高自由度仍失败且未收敛则区别求解问题；若作者机制完整且等字节无稳定收益，停止该机制；不继续盲目扫码率。仅在证明表示有效之后考虑R4，任何作者 whole-window/topk/list/超支持等结果不是产品 C++/WGSL 合规证据。

## R4–R8
R4 仅有证据时引入自适应多模式 (M0平滑/M1实例/M2硬结构/M3自适应/M4程序纹理/M5现有微先验)；S0/S3 参数层共享优先，按源数据损失和实际byte计费，不按Judge选模式。DiffVG/PPTBF/Wang只在预注册明确瓶颈后独立比较，不一次引入全部。保留原物理矩、4MiB静态上限、无逐材质网络权重/无pixel DCT/无逐纹素密集索引、局部支撑、原生必对拍。R5 同步CPU源场景精确冗余诊断：实际九通道同尺寸原始宏块连同规范halo、可行无误差O(2)变换、原有纹理/材质引用；不改变UV/几何，源数据仅编码分析不入训练/权重/字典，不将场景特定原型记免费静态库；实际冷读/引用字节净收益分列，未计算的Mip与UV可见性边界标未覆盖。R6严格 B 全通过才量化、实际独立包/索引及rANS。R7/R8产品目标仍GTX1650Ti、10ms/24MiB且需原始16/留出/真实场景整包。任何未过阶段保留阻塞记录。
