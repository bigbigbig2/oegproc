# 跨机环境恢复与开源移植参考索引（`open_source_refs/`）

本目录存放两类内容：
1. **已纳入 Git 追踪的研究文档**：本文件与第一轮开源深度调研报告 [OPEN_SOURCE_SURVEY_20261227.md](OPEN_SOURCE_SURVEY_20261227.md)（第二轮扩展调研与路线图索引见 [../docs/MASTER_EXECUTION_PLAN.md](../docs/MASTER_EXECUTION_PLAN.md) §4）。
2. **本地按需克隆、不纳入 Git 体积的第三方参考源码仓**（核心 7 个仓约 `751 MiB`，由 `.gitignore` 忽略子目录 `open_source_refs/*/`，仅供查阅与算法对拍，绝不构成隐式构建依赖）。

---

## 一、换新电脑接手完整恢复清单（4 步无缝衔接）

### 第 1 步：克隆主仓并一键拉齐 7 个开源参考仓（精确锁定 Commit SHA）

```powershell
git clone https://github.com/bigbigbig2/oegproc.git oegproc_v4
cd oegproc_v4

# 查看开源参考仓状态 / 一键克隆并切到完全相同的锁定 Commit
python scripts/sync_open_source_refs.py --status
python scripts/sync_open_source_refs.py

# （可选）若后续研究需要二轮扩展参考仓（DiffPPTBF / vtracer / DDCM / Daala PVQ / MPEG TMC2 / tinyexr / bc_packed）：
python scripts/sync_open_source_refs.py --include-extended
```

### 第 2 步：拷贝只读 `datasets/`（唯一不进 Git 的大体积原始数据集，约 `6.52 GiB`）

将旧机 `datasets/` 原样拷入仓根 `datasets/`（并保持文件只读属性，Step 1 测试会校验只读锁）：
- `datasets/bistro/`（`2.27 GiB`，Amazon Lumberyard Bistro `bistro.gltf` 与源贴图）
- `datasets/matsynth_train/`（`3.53 GiB`，4 个 `.tar`）与 `datasets/matsynth_test/`（`416 MiB`，1 个 `.tar`）
- `datasets/v4_fixtures/`（`242 MiB`，16 份封存 `.npz` 与 `r0` 夹具）
- `datasets/khronos5/`（`76 MiB`，5 个标准 `.glb`）

```powershell
# Windows 下若复制后只读位丢失，可一键恢复 datasets/ 只读保护：
Get-ChildItem -Path datasets -Recurse -File | ForEach-Object { $_.IsReadOnly = $true }
```

> **提示**：`artifacts/tmp_probes/` 下的全部 `15` 个历史实验 `.py` 源码、`bistro_254_material_bindings.oegbsg`（`15 KB`）、`.oegidx` 索引、`static_bundles/*.oegprior`、路线二三代（`POC` / `MS1` / `MS2`）超低码率 `.oegr2`/`.oegms1`/`.oegms2` 实包以及 `artifacts/gate_reports/` 下的全部证书与 `final_decision.json` / `.md` 报告**均已随 Git 追踪同步**，无需手工搬运即可直接 `import` 与复核。若希望免重跑直接读取 `S2A` 的 `329` 份 JXL 基准槽包做五列渲染对比，可顺带拷贝旧机 `artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227/bistro_slots_s2a/` 与 `artifacts/tmp_probes/step1_purified_bistro_20261227/bistro_slots/`（约 `180 MiB`）。

### 第 3 步：重建仓内 `.venv`（Windows x64 + Python 3.12 + CUDA PyTorch）

Windows x64 编译好的两个原生库 `src/oegproc/oegproc_asset.dll` 与 `src/oegproc/oegproc_kernel.dll` 已在 Git 中追踪，无需重编 CMake 即可直接使用：

```powershell
# 推荐使用 uv（与原环境一致，Python 3.12）或标准 python -m venv .venv
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
uv pip install --python .venv\Scripts\python.exe --no-build-isolation --no-deps -e .
```

> 注：WebGPU `BC7/BC5` 硬件页尾段回读由已追踪的 `probes/run_webgpu_bc_probe.mjs` 驱动（新电脑需安装 Node.js 并在 `probes/` 下执行一次 `npm install`，配合本机 Chrome/Edge WebGPU）；`FLIP 1.7` 由 `flip-evaluator==1.7` 提供。

### 第 4 步：一键自检环境、封印哈希与治理护栏

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_guardrails.py
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py
.\.venv\Scripts\python.exe -B scripts/sync_open_source_refs.py --status
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_governance.py
```

---

## 二、核心 7 个已锁定开源参考仓清单

| 本地目录 | 上游仓库 | 锁定 Commit SHA | 用途与已移植模块 |
|---|---|---|---|
| `open_source_refs/Mapsynth/` | https://github.com/xirtus/Mapsynth | `f214b8ba8571c7a2834779e0368d5d0a961302d5` | `K2-S2A`（`trace_mips.wgsl`）、`K2-R2-MS1/MS2`（`trace.rs`、`trace.wgsl` 全 5+6 频段、`calib.rs` 17 分位曲线、`masonry.rs` 圆角矩形 SDF 与残皮阶跃） |
| `open_source_refs/nntc/` | https://github.com/richgel999/nntc | `8e1864079ce4a768b3347b0580d7e5d4cbc5a5fe` | 硬件滤波闭环、双线性参数耦合交替二次求解与多分辨率 LOD 导数参考 |
| `open_source_refs/synth-6k/` | https://github.com/IanCadle/synth-6k | `c3bd764e9b9a18cf568a855a601a5259a0316e6a` | 零 DCT `2D-MED + rANS` 分层参数平面码流参考 |
| `open_source_refs/afntc/` | https://github.com/wrong-nebula/afntc | `b59e5f8e57533a9364c2802467d243210a0dd8ee` | 各向异性足迹采样、失败实验避坑与 WebGPU WGSL 性能经验 |
| `open_source_refs/BC7AnalyticalEncoder/` | https://github.com/shaderjp/BC7AnalyticalEncoder | `955f39f4ded49e5237401dc2d70a8842445dd82e` | 解析式 BC7 模式筛选与快速分区参考 |
| `open_source_refs/block_compression/` | https://github.com/hasenbanck/block_compression | `975d5fa163373f3d91d4be95a7b7a87c3802123a` | 原生 WGSL BC7/BC5 位流编码与工作组调度参考 |
| `open_source_refs/neural_upsampler/` | https://github.com/richgel999/neural_upsampler | `c33a4c6aba130e001eb1b442f69d46b392711653` | 极小共享权重局部残差上采样核参考 |
