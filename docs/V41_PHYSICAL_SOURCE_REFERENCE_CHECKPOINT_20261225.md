# V4.1 物理源参考检查点（2026-12-25）

独立研究分支 `research/v41-physical-source-v1`，起点 `ad74eed`、预注册 `0ecfb2a`；用户已授权另建立参考版本。原V4冻结16窗、source/inputs清单、几何、分支、Judge V3、BC、ABI均不变。AGENTS规定 datasets只读，新锁定参考存独立 `artifacts/gate_reports/v41_physical_source_20261225/reference/`，不修改旧路径。质量评价**尚未开始**，构造已先冻结。

## V41-0/V41-1：完整12源、16窗已验证并冻结

官方 [Poly Haven CC0](https://polyhaven.com/en/license) 同资产原生2K或4K文件与API。总88个实际来源文件、940,168,022 B，76个官方下载、12个复用上轮已核实的源；下载每个size/MD5/SHA256，独立重读SHA均一致，UTC06:12:14.444–06:14:09.641（1m55s）。
原manifest的9组所有源文件历史SHA逐一匹配；原缺失旧source manifest的old_drill_press、retro_multimeter、vintage_radio_transceiver获官方4K glTF及纹理、MD5/SHA和全部旧裁片确切匹配，不声称得到未提供的历史全源文件SHA。旧16窗每一raw RGB/Normal XY/AO/Rough/Metal/Aux均用原CV2 8-bit真实读入在原native coords上100%逐像素重建，不存在缺源或按评分挑图。旧几何/UV/原接缝不从新glTF重建，全部保留冻结原数组；原材质映射和默认factor核对通过。Retro两材质同三纹理绑定、其中玻璃alphaMode=BLEND，仍保留既有Aux unused=0/原材料metadata语义，不把新独立alpha评估引入既有九场合同。

所有新源使用对应官方无损PNG，既有无损ARM原文件复用；同API组件和原生尺寸，无resampling，U8原值，16bit唯一整数最近舍入 `(v+128)//257`，颜色保持原sRGB编码，物理图原线性含义。Quatrefoil原8bit无损ARM与同官方16bit独立Metal最近舍入后75.44%码相同、最大差1码，按预注册优先原无损打包图，不能声称独立高位图精确相等。其余6个可核实独立Metal与packed B全图逐码精确。新参考全部16个，原active/pairs/mirror/geometry dtype、shape、array SHA不变、native/origin/split/materials保留；确定性npz固定zip时间与压缩布局，重读验证通过。新source_sha明确为新raw9字节哈希、并保留 legacy_source_sha256，非偷换原字段意义。全部16先冻结，另单独两项(WFS、can_rusted)只替换真实Metal的因果诊断，其他8场严格相同；它不是V4.1正式参考。

| 固定窗口 | 原有效区Metal非零数 | 新无损有效区Metal非零数 | 旧非0对应新0 |
|---|---:|---:|---:|
| denim |0|0|0|
| quatrefoil |262141|262141|0|
| wood |0|0|0|
| leather |0|0|0|
| mud |0|0|0|
| rock |0|0|0|
| rusty painted metal |0|0|0|
| WFS |37355|0|37355|
| can rusted |157134|115749|43854|
| drill |115633|78583|37187|
| drill reflection |32759|11018|21886|
| retro |51636|52|51584|
| vintage0 |85974|7828|78146|
| vintage0 reflection |77598|9846|67752|
| vintage1 |108231|49656|58578|
| vintage1 reflection |105923|64216|41726|

这是真实来源/转换统计而非质量。新无损源16bit经U8固定量化，小非零可能舍为0；不能把每个新0对应旧非0一概称为色度伪影，但WFS/can已有精确JPEG机制因果实证。所有原窗口完整保留，不能借此宣称B压缩通过。

### 新锁定参考可审计SHA

- `reference/seal.json` **`9a71398124e96fef887aeac2451ef2dfa76b4fe77364dce6e2a218ea1a5c9827`**
- `reference/v41_inputs.json` `7d0d75ce9fffc844e74b66bc9ea1b5102cc397ca14302d634d06a2b3abcc859f`
- `reference/v41_sources.json` `406e67e1b50ddf89ed6cb33e6ad8f4e61ea492e7ce3f42f92582c2ee4e2b5b31`
- `reference/causal_metal_diagnostics.json` `f4de1bfe01bf2ef1adcc5e2e0fddb9ff3d7e274b6ef64f9019dfd96bf026b3dd`
- `v41_source_identity_and_freeze.json` `c94fb2825030d0ff46bdfd48ff90a883f22936909a0616f83628469a3cd183fa`，实际UTC06:16:31.978–06:16:52.399。包含逐源bitdepth、shape、原ABI/拓扑SHA、每窗新旧raw变化及单通道统计。
- 上游 `artifacts/tmp_probes/v41_physical_source_20261225/source_api_ledger.json` `bd0882334c12de51efe323281868a9e2574db4d7488e2e78da25c3788bf87468`
- `download_plan.json` `02387add40019fb1eb2f2a3b29d820fdde8b71d0de6f37a7b299d2522665d965`
- `download_ledger.json` `6628e143b5b6b82e12a17b3e9ec77ad2d5738c2a14e93c5c7f58d37c39097d7e`
- `download_v41_sources.py` `d50bf81d2fc283ff936ec544617af61276a39be4cf53d966d20cdb802ee61278`，`construct_v41_reference.py` `2b71d926f6476231922a01dbf3780228696949975a30b15a0d847613ad144c05`

## V41-2：A控制预设（在上面冻结后才开始）

旧V4、V4.1固定配对16窗和两个单Metal因果，总34窗口各A0/A1/A2/A3。真实封存BC原输入2次/窗口，原Judge全面评估、完整Supplementary & Halo；旧已知四窗真实BC fingerprint须与上轮账本完全一致；新旧各自原源作参考，永远单列。固定有效条件：V4.1全部16至少一个真实A2/A3完整质量过，才能转新物理/表示研究。若仍存在真实A可达性失败，按预注册证据决定独立的UV源有效面积加权物理约束研究或停机；绝不擅自改变新冻结版本，也不对困难窗口降低Judge。保留每次真实BC数据及原字段，所有源先冻结再评价。
