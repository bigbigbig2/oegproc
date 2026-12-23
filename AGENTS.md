# 开发约束

## 算法

- 复杂算法优先复用许可兼容的成熟库或作者源码。确需移植时固定上游版本、入口和修改，保留可独立运行的参考实现。缺乏适用实现时记录调查依据与独立真值。规则见 [研究与验证](docs/RESEARCH_PROTOCOL.md)，来源见 [算法清单](third_party/algorithms.toml)。
- 对拍覆盖数值、坐标、边界、退化输入和实际使用的统计特性。简化实现、占位分支或未收敛求解的失败只限定到本次实现。表达能力未成立时停止低码率扫描。
- 训练数据经 oegproc.data.matsynth_loader 校验来源、黑名单与法线约定。评测资产禁止进入训练、字典、静态权重与超参选择。编码器和训练损失禁止调用 Judge 或读取裁判掩码，禁止按样本、哈希或坐标特判。

## 兼容与验收

- 保持原生分辨率、零逐材质神经权重、零像素 DCT、禁逐纹素密集索引。几何与贴图分账，计真实落盘字节。性能及页布局以 [ABI](docs/ARCHITECTURE_AND_ABI_CONTRACT.md) 为准。
- 封存 Judge V3、BC 尾段、考卷和基准原字节受保护。禁止放宽容差、删除失败样本、跳过检查或手改证书。产品门禁与已知负控各自独立。
- 改动前沿调用链定位根因和最小反证，确认工具口径、量纲与估计偏差。一次一个假设，常数有推导，连续两次证伪后停止实验并重审。先静态检查再点测，运行前说明预期、时间和写盘量。全量测试及阶段推进需明确授权。讨论与审评限于分析。
- C99 改动要求零警告、Python 对拍、500 轮恶意输入隔离测试和 1,000 次 RSS 检查。测试证据标明版本、样本、失败和未测范围。

## 工作区

- 使用仓内 .venv 和 oegproc.paths。datasets 只读。运行产物仅写 artifacts 的 gate_reports、prior_checkpoints、static_bundles、scene_paks、tmp_probes。检查磁盘余量，长任务设超时，清理本次临时产物。
- CUDA 和 WebGPU 共用 oegproc.bc_tail.gpu_lock，禁止强杀外部进程。云端 CU 为零。Step 8 封板前禁止读写 EEngine 和历史冷归档。
- 源码与文档使用 UTF-8 无 BOM、LF。Git 追踪体积 <3 MiB。新增模块、依赖与测试按 [工程范围](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md) 登记，避免临时脚本和重复文档。
