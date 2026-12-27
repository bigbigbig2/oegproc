# K2-S2A（阶段 2A）：网格有效 UV 占空掩码净化与保 `2×2` 子纹素斜率协方差结构法线编码攻克 Bistro `<= 0.250 bpp` 实证（独立研究预注册）

## 1. 问题、历史反证与阶段 2A 授权边界

在台阶 1（`K2-B3 + K1-SG2`，提交 `faf7c6d`，见 [台阶 1 研究记录](20261227-k2b3-purified-multimodal-bistro-whole-scene-rd.md)）中，纯源侧腐蚀平稳内域样块净化与四模态路由器在严格视觉不退化前提下，将 `Bistro` 全部 `254` 个在用材质、`329` 张唯一 SVBRDF 活源槽压至 `Tier-HQ 0.4263 bpp`（`56.004 MB`）与 `Tier-Target 0.2796 bpp`（`36.735 MB`，全显示分母 `0.2777 bpp`），距离阶段目标 `0.2500 bpp`（`32,843,392 B = 32.843 MB`）尚差 **`3,891,980 B`（`3.892 MB` / `0.0296 bpp`）**。

台阶 1 实包分项归因已精确定位阻碍整景跨过 `0.250 bpp` 的两项物理与几何瓶颈：
1. **3D 道具与建筑展开 UV 图集（`objects/props` + `objects/structures` 在 `mm_target` 占 `19.17 MB` / `52.2%`；全景 `226/329` 张部分占空 UV 源槽合占 `25.02 MB`）**：由于缺乏网格有效 UV 占空掩码，台阶 1 纯图像级 `32×32` 沟槽各向异性与宏观异质门控（`uv_gutter_or_1d_extruded_streaks` `24` 槽 `2.67 MB` + `multi_region_nonstationary_atlas` `38` 槽 `3.72 MB`）为防止空白沟槽 Voronoi 拉伸条纹污染有效表面，保守将全部 `62` 张图集整张回退至 `Direct-JXL`（`mode = 3`），并对约 `35%–40%` 从不被任何三维网格三角形采样的空白沟槽高频伪边缘全额付费。
2. **相位锁定结构凹凸法线（`77` 张 `ROLE_NM & has_struct` 源槽在 `mm_target` 占 `17.69 MB`，其中 `51` 张 `>= 2048` 的 `2K/4K` 源槽占 `16.41 MB` / `92.8%`）**：台阶 1 实测证伪了在结构法线上施加 `σ = 4.0` 去气孔模糊 + 普通降采样 + 各向同性随机相位微纹替代（`mat 202` `4K` 鹅卵石因抹除 `39.7%` 斜率方差导致 `82°` 掠射 `Grazing82 FLIP` 从 `0.17` 崩塌至 `0.54`），故台阶 1 将全部 `77` 张结构法线保守回退至 `Direct-JXL`。

用户明确授权启动 **阶段 2A（`K2-S2A`）**，在不放宽任何严谨性纪律（零裁判接触、零资产名/URI 特判、真实落盘自包含源槽包与零源独立解码、全头/索引/材质表计费、跨 `288×288` 宏块 `0.0` Halo）的前提下，正面检验以下两项纯离线源侧 + 成熟开源子算子移植机制能否在 **15 个审计窗零视觉与掠射退化**下将整座 `Bistro` 实打实压进 **`<= 32.84 MB (<= 0.250 bpp)`**：
1. **机制 1（`M_uv` 网格有效 UV 占空掩码净化）**：离线编码器直接从合法输入 `bistro.gltf`（并与 `GEOM554` 量化 UV 独立交叉对拍）保守光栅化出每张源槽的真实有效 UV 岛掩码 `M_uv`，经 `9×9` 腐蚀后**仅在有效 UV 岛内部的平稳区筛选与提取 `64×64` 微纹理样块**，在 `6 px` 安全滤波护城河 `M_safe = Dilate_13x13(M_uv)` 外平滑消除死区沟槽高频伪悬崖，并用 `1/16` 占空与局部方差增益包络 `E_env` 让岛外空白沟槽与光滑金属子岛微纹理增益归零。
2. **机制 2（保 `2×2` 子纹素斜率协方差的结构法线降采样，`mode = 4`）**：吸收并忠实推广 `open_source_refs/Mapsynth`（上游提交 `f214b8b`，`MPL-2.0`）的 `Scan::rugged` 子纹素丢失斜率方差（`src/trace.rs:55-62`）与 `trace_mips.wgsl` 斜率方差折算粗糙度算子（`src/shaders/trace_mips.wgsl:7-24`），将标量 `rugged` 推广为局部块 **`2×2` 各向异性丢失斜率协方差 `ΔΣ`**（量化存储 3 个保证半正定的下三角 Cholesky 分量 `(L_00, L_10, L_11)`）：对 `>= 2048`（`2K/4K`）结构法线槽以 `1/2` 中尺度闭环预校正平均斜率底图保留 `>= 2 px` 确定性石块/浮雕相位（`im_571` 鹅卵石 `91.3%` 斜率能量确定性锁相保留），解码端在 `Mip 0` 用方差守恒插值后的 `ΔΣ` 调制与 `2×2` 均值严格正交的零均值单位协方差微斜率载波撑住 `82°` 掠射 GGX 高光波瓣，在 `Mip >= 1` 严格按 `trace_mips.wgsl` 折算进微表面粗糙度。

### 隔离声明与上游开源溯源（P1/P2）

- **零生产侵入与历史保护**：不修改 `src/oegproc/`、`csrc/`、`runtime_wgsl/`、`benchmarks/`、`datasets/`、封存 `Judge V3`、封存 `BC7/BC5` 尾段或台阶 1（`step1_purified_bistro_20261227`）任何已归档实包与账本；原生产 Gate A (`12/16`)、Gate B（关闭）不变。阶段 2A 全部源码、单测与 `1,316` 份实包独立存放于 `artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227/` 与 `artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227/`。
- **上游参考锁定**：`xirtus/Mapsynth`（本地只读副本 `open_source_refs/Mapsynth/`，固定提交 `f214b8b`，许可证 `MPL-2.0`，核心对应文件 `src/trace.rs:55-62` 与 `src/shaders/trace_mips.wgsl:7-24`），在 `test_step2a_codec.py` 中对原版斜率映射、各向同性退化等价性（`tr(ΔΣ) == rugged`）、各向异性秩-1 沟槽保持性及全方差定律 `Mip 1..3` 粗糙度折算执行独立逐点数值对拍。

---

## 2. 冻结纯源侧算法规范（零裁判回流、零资产名特判）

### 2.1 网格有效 UV 占空掩码 `M_uv` 保守光栅化与岛内净化（机制 1）

1. **纯源网格保守 UV 光栅化**：
   - 对每张唯一源槽 `im_i`（尺寸 `H × W`），汇总场景全部 `254` 个材质中绑定到 `im_i` 的 `(mat_idx, slot_role, TextureBinding)` 及引用 `mat_idx` 的全部三角形图元，按 `TextureBinding.sampled_uv`（含 `texCoord` 与 `KHR_texture_transform` 仿射变换）及采样器寻址模式（`CLAMP`、`MIRROR`、`REPEAT`）映射至纹素坐标系 `[u·W - 0.5, v·H - 0.5]`。
   - 同时光栅化三角形凸包内部（`cv2.fillConvexPoly`）与 `1 px` 闭合边周长（`cv2.polylines`），确保亚纹素细长窄条三角形所触及的纹素 `100%` 标为有效（`M_uv = True`）。记有效占空比 `occ_uv = mean(M_uv)`。
2. **有效 UV 内域样块筛选、`6 px` 护城河与 `1/16` 占空方差包络**：
   - 当 `occ_uv >= 0.98`（连续平铺材质或 `NREF-1` 九通道基准）时，保持台阶 1 `K2-B3` 原路径不变。
   - 当 `occ_uv < 0.98`（部分占空 3D UV 图集）时：
     - **护城河与死区平滑**：定义硬件双线性/`Catmull-Rom`/`BC` 安全护城河 `M_safe = Dilate_13x13(M_uv)`（外扩半径 `r_safe = 6 px` > `1/2` 网格 `Catmull-Rom` `4 px` 支撑域）。`M_safe` 内部纹素保持 `0 LSB` 原值；`M_safe` 外部死区空白沟槽经 `3 px` 羽毛过渡平滑至 `σ = 5.0 px` 高斯低通底色（既彻底消除空白沟槽中的 Voronoi 平分线 `1 px` 伪悬崖与高频噪声，又保持沟槽局部直流底色零黑边渗色）。
     - **严格岛内筛选**：`32×32` 块一维拉伸条纹检测（`gutter_1d_frac`）仅在 `mean_{32×32}(M_uv) >= 0.85` 的有效岛内块上统计；平稳内域腐蚀严格合取 `M_uv`：**`I_eroded = Erode_9x9(M_uv & (w_s == 0) & (Alpha_eff > 240))`**，从根本上杜绝从 `~M_uv` 沟槽提取条纹样块。
     - **大尺寸多岛 UV 图集（`min(H, W) >= 2048` 且 `occ_uv < 0.98`）保边多模态合成**：对 `gutter_1d_frac_uv <= 0.020` 且存在干净 `64×64` 岛内平稳块（`J <= 11.5`）的 `2K/4K` `bc/mr` UV 图集，不再因跨岛直流色差（`dc_block_std > 11.5`）整张拒收，而是：① 强制采用真 `1/2` 分辨率中尺度基底（`H//2 × W//2`，绝不降为 `1/8`），且在 `M_safe` 内仅剥离 `1/2` 网格奈奎斯特频带以上的微颗粒（`σ_strip = 1.2 px`，完整保留 `>= 2 px` 螺母、线脚与岛边界）；② 在同一 `σ_strip = 1.2 px` 尺度提取 `64×64` 样块并**强制启用 `1/16` 占空与局部方差包络 `E_env`**，令 `occ_cell < 0.05` 的空白沟槽格点增益严格为 `0`、光滑金属子岛增益按局部微方差自动趋近 `0`；③ 在 `M_uv` 全域有效纹素上执行 `meso_fidelity_guard` 与严格同档字节优势守卫（`len(pkt) < len(dir_pkt)`）。`min(H, W) < 2048` 的多区域小尺寸道具图集（如 `1024²` `mat 129` 细小六角螺母）继续保持 `mode = 3` 原生分辨率保护。

### 2.2 保 `2×2` 子纹素斜率协方差的结构法线编码（机制 2，`.oegbs2a` `mode = 4`）

针对 `min(H, W) >= 2048` 的结构法线源槽（`ROLE_NM & has_struct`，覆盖 `17.69 MB` 结构法线池中的 `16.41 MB` / `92.8%`；`min(H, W) < 2048` 的 `1K` 结构法线保持 `mode = 3`）：

1. **精确 `Mapsynth` 切线斜率空间映射与 `1/2` 闭环预校正平均斜率底图**：
   - 与 `open_source_refs/Mapsynth/src/shaders/trace_mips.wgsl:16` 严格一致，将源切线法线 `n_xy = (u8 / 255)·2 - 1` 映射至切线斜率：
     $$n_z = \sqrt{\max(1 - n_x^2 - n_y^2, \, 0.02)}, \qquad s = (s_x, s_y) = \left(-\frac{n_x}{n_z}, \, -\frac{n_y}{n_z}\right)$$
   - 计算 `2×2` 块均值斜率 `s_0 = BoxAvg_{2×2}(s)`（尺寸 `H/2 × W/2`），并针对解码端全局 `Catmull-Rom` 插值算子执行一步阻尼闭环预校正 `s_{1/2} = s_0 + 0.65 · BoxAvg_{2×2}(s - CatmullRom(s_0))` 补偿中频坡度衰减，再经逆映射 `n_{1/2} = (-s_{1/2}) / \sqrt{1 + \|s_{1/2}\|^2}` 量化为 `U8`（若含有效 `Gloss` 辅助通道则同步下采样至 `H/2 × W/2`），以 `d_nm_half = 0.90 · d_direct`（`HQ: 3.15`，`Target: 4.95`）编码。
2. **插值后未解析子纹素斜率协方差 `ΔΣ` 与 3 分量保半正定 Cholesky 量化**：
   - 重建解码端实际获得的 `Mip 0` 基底斜率场 `\hat{s}_{\text{base}} = Slope(CatmullRom(\hat{n}_{1/2}))`，计算真实未解析子纹素斜率残差 `r = s - \hat{s}_{\text{base}}`（在平滑弯曲圆顶与已解析斜坡上 `r ≈ 0`，避免将平滑曲率梯度重复计入随机微粗糙度；对孤立 `1 px` 台阶相位尖峰施加 `r_w = 1.0 · tanh(r / 1.0)` 软限幅防止悬崖边缘起雾）。
   - 在 `8×8` 原生纹素块 `B`（网格尺寸 `(H/8, W/8)`）上计算局部 `2×2` 丢失斜率协方差并投影至半正定锥：
     $$\Delta\Sigma(B) = \operatorname{ProjectPSD}_{2\times 2}\!\Big(E_B[r_w r_w^T] - E_B[r_w] E_B[r_w]^T\Big) = L(B) L(B)^T, \quad L = \begin{pmatrix} L_{00} & 0 \\ L_{10} & L_{11} \end{pmatrix}$$
     若 `occ_uv < 0.98` 且块内有效 UV 占空 `mean_B(M_uv) < 0.05`，直接置 `L(B) = 0`。
   - 对 `(L_00, L_10, L_11)` 采用平方根压扩（`L_max = 1.25`，提升鹅卵石等小斜率方差区的量化分辨率，且 `q_00=0, q_10=128, q_11=0` 精确对应零矩阵）量化为 `(H/8, W/8, 3)` `U8` 场并以 `cjxl -d 2.5` 编码。
3. **`Mip 0` 有界 `288×288`（`0.0` Halo）微法线调制与 `Mip >= 1` `trace_mips.wgsl` 粗糙度折算**：
   - **`Mip 0` 解码**：先在 `(H/8, W/8)` 格点恢复半正定协方差 `\Delta\Sigma_{\text{cell}} = L_{\text{cell}} L_{\text{cell}}^T`，按全局坐标双线性插值 `\Delta\Sigma(gx, gy)`（严格守恒二阶矩，消除直接插值 Cholesky 因子的异号抵消方差损失）后再求点态 `2×2` Cholesky 因子 `L(gx, gy)`；在每个 `2×2` 像素元 `(bx = gx >> 1, by = gy >> 1)` 上用无状态全局哈希构造与 `2×2` 均值空间严格正交的零和 Haar 高频微面元载波 `\xi(\text{seed}, gx, gy) \in \mathbb{R}^2`（`∑_{2×2} \xi ≡ 0`，`E[\xi \xi^T] = I_2`，水平/垂直/对角能量权重 `(0.42, 0.42, 0.16)` 消除奈奎斯特棋盘格尖峰），结合局部 `r=2 px` 宏悬崖保护权重 `1 - \alpha_{\text{dec}}` 合成 `\tilde{s} = \hat{s}_{\text{base}} + (1 - \alpha_{\text{dec}}) L \xi` 并投回单位圆盘切线法线 `U8`。
   - **`Mip >= 1` 解码**：严格实现 `open_source_refs/Mapsynth/src/shaders/trace_mips.wgsl:15-23` 递推——在 `Mip 1` 将子纹素丢失方差迹 `\operatorname{tr}(\Delta\Sigma) = \Delta\Sigma_{xx} + \Delta\Sigma_{yy}` 与基底 `2×2` 斜率方差一并折算进粗糙度四次方 `al = E[rough^4 + |\hat{s}_{\text{base}}|^2 + tr(ΔΣ)] - |E[\hat{s}_{\text{base}}]|^2`，输出 `rough_mip = clamp(al, 1e-4, 1.0)^(1/4)` 与归一化平均斜率法线。
   - **纯源侧字节优势守卫**：若 `mode = 4` 源槽包总字节 `>=` 同档 `Direct-JXL` 包总字节，自动回退 `mode = 3`。

---

## 3. 预注册实验消融矩阵、过关线与证伪止损线

### 3.1 全景 `329` 源槽实包消融矩阵与 `15` 窗口双口径零源审计

1. **`NREF-1` 九通道不退化回归核验**：验证当 `occ_uv == 1.0` 时，`codec_s2a.py` 在 `NREF-1` 8 材质上保持台阶 1 `K2-B3` 的 `100%` 同字节 `rSWD` 只赢不输与 `160/160` Halo `0.0` 差。
2. **`Bistro` 全 `329` 唯一 SVBRDF 源槽四组真实落盘配置（`4 × 329 = 1,316` 份 `.oegbs2a` 实包 + `4` 份 `.oegidx` 索引 + `15,241 B` `.oegbsg` 材质表）**：
   - **`S2A_UV_Only_Target`（单开机制 1，`d_direct = 5.5`）**：开启 `M_uv` 网格有效 UV 占空掩码净化与 `1/16` 占空包络，关闭机制 2（结构法线仍走 `mode = 3 Direct-JXL`），精确测量机制 1 单独解锁的整景字节收益与 `mat 8`/`mat 19` 等 UV 图集视觉表现；
   - **`S2A_Cov2x2_Only_Target`（单开机制 2，`d_direct = 5.5`）**：关闭 `M_uv`（视为全占空），开启 `mode = 4` 保 `2×2` 斜率协方差结构法线编码，精确测量机制 2 单独解锁的整景字节收益与 `mat 202` 鹅卵石掠射高光保真度；
   - **`S2A_Joint_Target`（机制 1 + 机制 2 联合主方案，`d_direct = 5.5`）**：配对台阶 1 `Pure_Slot_Direct_JXL_Target`（`40.499 MB` / `0.3083 bpp`）与 `Purified_Multimodal_Slot_Target`（`36.735 MB` / `0.2796 bpp`）；
   - **`S2A_Joint_HQ`（高保真档机制 1 + 机制 2 联合，`d_direct = 3.5`）**：配对台阶 1 `Pure_Slot_Direct_JXL_HQ`（`63.068 MB` / `0.4801 bpp`）与 `Purified_Multimodal_Slot_HQ`（`56.004 MB` / `0.4263 bpp`）。
3. **`15` 个审计窗（`12` 主窗 + `3` 边界窗）双口径零源渲染审计 + `mat 202` `Mip 1..3` `trace_mips.wgsl` 掠射专项审计**：
   - 对台阶 1 全部 `15` 个固定窗口同时报告：① 与台阶 1 完全同坐标的未掩码 `[0:512, 0:512]` 十探针 `FLIP`（普通/镜面/`Grazing82`）、`render_10probe_swd`、`grazing_82_spec_w1`、`Judge V3` 物理诊断（含 `SG→MR` 暗电介质 `F0` 前置保护）；② 真实三维网格有效 `M_uv` 纹素口径下的感知/物理指标（对 `[0:512, 0:512]` 恰好处于 `0%` 三角形死区的 `mat 75` 同步评测其最高 `M_uv` 占空的 `512×512` 活跃建筑立面块，绝不遗漏真实可见像素）。
   - 在 `mat 202`（`4K` 鹅卵石）上专项对比 `GT 4K → trace_mips.wgsl` 与 `mode = 4`（含 `ΔΣ` 折算粗糙度 vs 无 `ΔΣ` 普通降采样）在 `Mip 1..3` 的 `Grazing82` 反射与粗糙度/斜率二阶矩误差。

### 3.2 预先锁定的过关线与证伪止损线（严禁看结果后改线）

- **过关线（Pass Criteria）**：
  1. **掠射与图集视觉零退化**：在 `mat 202`（`4K` 鹅卵石掠射）、`mat 8`（`4K` 阳台 UV 图集）、`mat 19`（`4K` 门框 UV 图集）、`mat 129`（六角螺母）等全部 `15` 个审计窗口上，对比同档 `Tier-Target Direct-JXL` 视觉渲染图、`Grazing82 FLIP` 与 `render_10probe_swd` 无明显退化（其中 `mat 202` `Grazing82 FLIP` 恶化严格 **`<= +0.015`**，且 `12` 主窗均值 `render_10probe_swd` 不劣于 `Direct-JXL` `+0.0015` 容差带）；
  2. **整景真码率达标**：整座 `Bistro` `329` 唯一 SVBRDF 源槽实包 + `.oegidx` + `.oegbsg` 总体积 `B_total_bytes` 从台阶 1 的 `36,735,372 B`（`36.735 MB` / `0.2796 bpp`）**实打实压进 `<= 32,843,392 B`（`<= 32.843 MB` / `<= 0.2500 bpp`，`SVBRDF` 默认分母 `1,050,988,544`）**。
- **证伪止损线（Falsification & Stop-Loss Rule）**：
  - 若 `mode = 4` `2×2` 斜率协方差补偿在 `mat 202` 鹅卵石上依然保不住 `82°` 掠射高光（`Grazing82 FLIP` 相对同档 `Tier-Target Direct-JXL` 恶化 **`> +0.015`**），**立即按预注册规则承认结构凹凸法线在 `Mip 0` 不可降采样并止损关闭 `mode = 4` 子分支**，最终整景结果严格回退并仅保留 `S2A_UV_Only` 的有效 UV 岛净化收益，如实报告缺口，绝不靠毁高光硬凑 `0.250 bpp`。

## 4. 资源预算与执行纪律

预计 `329` 源槽 UV 光栅化（`~40 s`）+ 四组 `1,316` 份 `.oegbs2a` 实包构建 + `15` 窗口零源渲染/FLIP/Judge 审计 + `Mapsynth` `trace_mips.wgsl` 对拍与篡改单测总墙钟 `8–16` 分钟 CPU，新增 `artifacts/` 落盘 `< 220 MiB`（当前 `E:` 盘可用空间 `24.71 GiB`）。单测与静态隔离先行，一次固定参数跑完后原样锁定并归档正负结果。
