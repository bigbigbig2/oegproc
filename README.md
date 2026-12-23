# OEG-PROC v4

OEG-PROC 研究面向 WebGPU 虚拟纹理的 3D 资产压缩。离线编译器将 glTF / GLB 的几何和材质分开编码。客户端按缺页请求重建材质，输出可供硬件采样的 BC7 / BC5 物理页。

开发状态　已有 GEOM554 几何编解码、显式材质绑定、MikkTSpace 切架、UV 接缝分析、九通道材质评测和 WebGPU 压块尾段。由[工程路线图](docs/MASTER_EXECUTION_PLAN.md)记录阶段放行条件和来源审查状态。

## 模块

| 模块 | 入口 |
|---|---|
| 资产中间表示与导入 | asset IR（src/oegproc/asset.py）、glTF I/O（src/oegproc/gltf_io.py） |
| 资产解析和几何包 | glTF I/O（src/oegproc/gltf_io.py）、geometry（src/oegproc/geometry/__init__.py）、C99（csrc/oegproc_kernel.h） |
| UV 分区与镜像接缝 | partition（src/oegproc/uv/partition.py）、seam_surface（src/oegproc/uv/seam_surface.py） |
| 数据与评测 | data（src/oegproc/data/__init__.py）、Judge V3（src/oegproc/judge/judge_v3.py）、补充诊断（src/oegproc/judge/diagnostics.py） |
| 物理页合成与回读 | bc_tail（src/oegproc/bc_tail/webgpu_bc.py）、WGSL（runtime_wgsl/bc7_bc5_multimode_tail.wgsl）、WebGPU 测量（probes/bc_roundtrip_harness.js） |

## 本地开发

当前验证环境为 Windows、Python 3.12、仓内 .venv 和 C99 DLL。硬件测试还需要 Node、支持 WebGPU 的浏览器和目标显卡。datasets 和 artifacts 为本地目录，Git 克隆仅含源码及基准清单。

在已配置环境的仓库根目录查看基础测试记录和算法来源。

```powershell
.\.venv\Scripts\python.exe -B scripts/run_stage_gates.py --status
.\.venv\Scripts\python.exe -B scripts/check_algorithm_sources.py --strict
```

Windows x64 原生库使用 CMake 统一构建，包内 DLL 需通过安装复核后更新。构建、安装和证据口径见[测试与验收](docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md)。

## 技术资料

目标与路线图（docs/MASTER_EXECUTION_PLAN.md） · 接口与指标（docs/ARCHITECTURE_AND_ABI_CONTRACT.md） · 研究与验证（docs/RESEARCH_PROTOCOL.md） · 历史结果（docs/RESEARCH_HISTORY.md） · 测试与验收（docs/STAGE_EXECUTION_AND_TEST_RUNBOOK.md）
