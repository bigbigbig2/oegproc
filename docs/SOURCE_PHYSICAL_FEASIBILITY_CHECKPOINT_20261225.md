# Source Physical Feasibility v1：F0 来源追溯与因果诊断（2026-12-25）

预注册 `docs/SOURCE_PHYSICAL_FEASIBILITY_PROTOCOL.md`；研究分支 `research/source-physical-feasibility-v1`，起点 `ae4af41`，协议提交 `50f83f9`。本研究绝不更改冻结参考、Judge、BC、2048B/8px ABI 或任何其他红线。

## 关键新证据：WFS 的弱金属源数据是有损打包纹理污染

官方 [Poly Haven Wet Floor Sign 01](https://polyhaven.com/a/WetFloorSign_01) 为塑料标牌，CC0 [许可](https://polyhaven.com/en/license)。原 `benchmarks/v4_sources.json` 中5个文件从同一官方 URL 重新取得，每个 size/MD5/SHA256 逐一精确匹配；当前官方 API 的原 JPG/glTF 记录也逐一匹配旧 manifest。全部保存到独立研究 artifacts，未改变 datasets。
官方同资产、同2048²分辨率 lossless 16-bit ARM PNG、独立 Metallic、Roughness、Normal、Diffuse PNG 下载，核对官方 size/MD5、自算 SHA256。相同坐标的 ARM rough 16-bit 与独立 rough PNG 逐像素精确相等；JPEG/无损 rough 配准的 Pearson 0.97936、MAE 0.006284。

| 源数据 | 金属通道 |
|---|---|
| 官方独立 Metallic PNG | 全部 4,194,304 像素严格0 |
| 官方 packed ARM PNG 的 B | 全部 4,194,304 像素严格0，与独立 Metallic 完全一致 |
| 原冻结来源 packed ARM JPEG 的 B | 1,470,156 / 4,194,304 像素非零，码值0–49；JPEG 4:2:0 色度采样 |
| 冻结 WetFloorSign 裁片有效区 | 103,121像素，37,355非0；32,463个0<m≤5，4,892个m>5 |

更重要：官方旧 JPG 精确哈希匹配后，在冻结 origin(y,x)=(1536,1024) 取原生512裁片，Metal=B、Rough=G、原 Normal XY、Diffuse RGB 均与原 fixture 对应通道**逐像素100%一致、最大码差0**。对应当前官方无损金属裁片严格全0。这是来源层实证，不是由算法拟合或 Judge 回推的猜测。原冻结源把 JPEG 产生的金属假变化保留进物理场，其中仅≤5清除还遗留4,892个有效区伪金属码。本证据说明参考源与真实材质属性不一致；并非证明冻结 Judge 的所有可能合格解数学不存在，也未证明不同源版本的其他属性完整等价。官方无损源仅用于来源审计，**绝不传入求解、替换评价引用或更换冻结资产**。

依据 [Khronos glTF 2.0 metallic-roughness 定义](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)，源线性 RGB 的 Cdiff=C(1-m)，F0=0.04(1-m)+Cm；m=0时 F0=0.04 固定。在 WFS 弱金属区域严格清零时，直接源 F0 改变量最大0.011318、均值绝对0.003094；漫反射能量直接变化最大0.012102、均值0.003381。一般不能在原 ABI 下同时逐点保持两者。另观察到 WFS 有5,226个有效 rough 原数值低于.03、1个有效原 Normal XY 超出单位盘。不能通过剪枝困难区域制造通过结果。

## 原 BC 和物理组独立归因

四窗×原图/预处理共8组实际封存 WebGPU BC，重建 maps SHA 和 BC payload SHA 均与原 R1 账本严格相等；40/40实际Halo审计，HW/SW差值0。另四窗各10种冻结物理组替换诊断，非产品包、不参与任何编码选择。

修正上轮标题表：denim/mud 原 A0–A3 均通过，old_drill 原 A0/A2 因金属泄漏败、A1/A3 过；WFS 四原 A 均败。A+ 两个 drill 候选仍均过，前报告其诊断统计4/8不变。

| WFS 因果对照（prepared为源基准） | G1锁定边界IoU | G3 LEAN协方差相对误差 |
|---|---:|---:|
| prepared源，无BC | .7887 | .0000 |
| 仅RGB+Aux经过BC | .7887 | .0000 |
| 仅Normal XY经过BC | .7887 | .2058 |
| 仅AO/Rough/Metal经过BC | .7013 | .0005 |
| 全部三组经过BC | .7013 | .2059 |
| 全部BC但诊断恢复原prepared rough | .7013 | .2058 |
| 全部BC但诊断恢复原prepared metal | .7887 | .2059 |

Raw→prepared 的实际 BC 只改变 rough（62,916个样本）和 metal（73,552个样本）；其它7场逐样本相同。由此明确：源伪金属及其BC耦合是边界IoU问题，BC5 normal失真是LEAN问题；二者不是单一聚合目标能保证解决的同一机制。即使恢复原 normal，仍不能解决源伪金属锁定边界；即使恢复 prepared metal 仍不能通过冻结IoU。混合控制仅用于独立因果归因，不是真实编码器能读取源图的输出。

## F1 实现细化（候选执行前冻结）

`artifacts/tmp_probes/source_physical_feasibility_20261225/f1_implementation_contract.json` : SHA256 `39c28c0cb47f8b34176439e48d2ed1c497b57e1a68d2e25bbabc743bc635f32a`。源物理投影及约束矩机制不依 F0 判分调参。原封存代码 plane0=RGB+Aux；plane1=XY+rough；plane2=AO/rough/metal；P1/P2只区别RGB，因此 N/NR物理组拟合输入、目标及前向完全相同，可重用同一个冻结正常/粗糙校正场，全部 P1/P2 检查点仍分别真实完整BC并核验。源输入法线不合法才先最小单位盘投影，NR源 rough低于.03才合法夹紧；trust 以合法anchor计，单独统计非法源最小投影。N严格保留原rough输入，对所有方法step0保留原始物理投影基线。预注册候选选择依据完全独立源真实BC矩目标+多物理非劣保护，不读Judge。只有固定单方法全四窗过质量门禁才扩展16窗或面向B的独立假设。

## F0 完整证据

- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_wfs_source_audit.json` SHA256 `bdcb134bfed6d9278531653b80adf0d0adba20f07ad82faca190f88e7d369f44`
- `artifacts/gate_reports/source_physical_feasibility_20261225/f0_causal_diagnostics.json` SHA256 `46e886e125550999bf62cbb46d226526d0eb7de20a1468138a312e259d0ca260`，实际运行 UTC04:57:02.846–05:00:01.555（2m59s）
- `artifacts/tmp_probes/source_physical_feasibility_20261225/wfs_source_provenance.json` SHA256 `1896de4a69cbeec36da7ef46700a4684c543b4de0c74e40867b9e167f2e55428`
- `artifacts/tmp_probes/source_physical_feasibility_20261225/wfs_lossless_provenance.json` SHA256 `a189c17830ec329c2ef2938a386576fc5295f3f03e601d46a392a5852b4fb776`
- `audit_wfs_source.py`、`run_f0_causal_diagnostics.py`、实际原文件、无损来源文件、完整 BC重放场与页及manifest均同研究 artifacts。

后续 F1 为保持旧冻结评价完全不变的兼容性研究，而非将已确认的 JPEG 伪金属编码为真实材料推荐。最终应由产品方明确是否在未来**另建版本化的物理合法源参考**；旧冻结历史必须保留，未授权不得做任何替换。
