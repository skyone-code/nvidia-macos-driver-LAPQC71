# LAPQC71 NVIDIA Driver for macOS

[nullmoth/nvidia-macos-driver](https://github.com/nullmoth/nvidia-macos-driver) v3.4.1 全量移植的 **LAPQC71 定制版**，当前版本 **3.4.8**（标签 `v3.4.8`）。目标机型 LAPQC71D：RTX 2070 Super Max-Q（Turing，`10de:1e91`，sm_75），macOS 26。

| | |
|---|---|
| 驱动 | 五个主 kext（四个 NVIDIA 核心 NVRM/NVAccel/NVRMFB/NVRMAGDC + LAPQC71 混合输出面板驱动 `NMIntelFB.kext`，随安装器安装/回滚/进入 AuxKC）+ 辅助 kext（NVPrimarySelector/NMTrustList）+ Metal 插件 + NVK（完整 `REL=3.1` 补丁链，Mesa 26.3.2），版本统一 3.4.8 |
| CUDA 用户态 | 13 个库（cuda/cudart/cublas/cublasLt/cudnn/cufft/curand/cusolver/cusparse/cupti/nvrtc/nvvm/nvJitLink）+ NVRTC/PTX JIT + sm_75 设备镜像（当前安装 97 个 cubin，`cuda-userland` 分支 94 个 targets），随一键安装装到 `/Library/SkyOneCode/cuda-sm75`（3.4.3 起，旧版装在 `~/nvk-cuda/sm75` 会自动迁移） |
| AI 加装包 | llama.cpp b12921 + sm_75 CUDA 后端，装到 `/Library/SkyOneCode/hackintosh-cuda-sm75`（自带 uninstall.sh） |
| 自检 | `tools/run_all_tests.py` 299 passed / 0 failed；GPU 冒烟 4/12/62/6 全过 |

## 与上游的差异

全量差异：1503 个 fork 提交，78 文件 +4891/-374。按主题：

- **显示栈** —— 上游 3.3/3.4 修复逐块移植进 fork 六个核心文件（DDC/I2C、连接通知欠账、VRAM 洞记账、旋转、enableController/applyMode、热插拔）；另带 `610/615/620` 补丁家族（清单见 `kexts/NVRM/patches/README-FORK-MERGE.md`）
- **性能**（同芯片 TU104 fork 线移植，评估见 [docs/FORK-PERF-MERGE.md](docs/FORK-PERF-MERGE.md)）—— AIR 哈希复用（Geekbench Metal +22.6%）、WindowServer 图像池与竞态修复、small-BAR 编码余量（修 OBS 录制 RM 0x51）、Metal 绑定开销削减
- **电源** —— `NVRM_610_BOOST=apps` 真正落入 #685 修复分支：GPU 不再常驻 P3、面板常亮、空闲约 12 W
- **可观测性** —— NVRM telemetry 层、单写者日志块、晚 arm 重排、`NvrmMoveQuiet`、`nvrm_fbinfo`、`rmmsgctl`（运行时 fault 诊断，不重启）
- **CUDA / AI** —— 构建链按 `KERNEL_SM` 参数化；cuBLASLt/cuFFT `.local` 溢出修复；NVVM/NVRTC clang 兜底；llama.cpp Vulkan 构建链（glslc shim + Vulkan-Hpp 快照，见 `cuda-userland` 分支）

逐版变更见 [CHANGELOG.md](CHANGELOG.md) 的 3.4.2 节。

## 安装

三个文件放同一目录，双击 `install.command`（或终端 `sudo bash install.command`）：

```
install.command
nullmoth-nvidia-3.4.8.tar.gz
SHA256.txt
```

安装器自带 SHA256 校验、备份与回滚；从 3.4.1 / 3.2.1 直接覆盖装，无需卸载。装完重启生效。**首次启动先确认桌面正常，再接外接屏。**

装完验证 CUDA 用户态：

```bash
source /Library/SkyOneCode/cuda-sm75/env.sh
/Library/SkyOneCode/cuda-sm75/verify.sh
```

## 本地大模型

加装 AI 包：解压 `Hackintosh-cuda-v3.4.2-sm75.zip`，`sudo bash install.sh`（自校验 + GPU 冒烟），然后：

```bash
source /Library/SkyOneCode/hackintosh-cuda-sm75/env.sh
llama-infer -m /path/to/model.gguf
```

实测 Qwen3-8B Q4_K_M `-ngl 99`：提示处理 **810** tokens/s、生成 **33** tokens/s（llama-bench）。同机 Vulkan 后端 509/26——AI 场景用 CUDA 后端。

## 分支

| 分支 | 内容 |
|---|---|
| `main` | 驱动源码（kexts / plugin / translator / nvk / build / package） |
| `cuda-userland` | CUDA 用户态源码：13 库 C 源码、94 个 sm_75 内核 targets、sdk / tools / glslc shim；当前安装包另含 3 个新增 cubin，实际 97 个 |

Releases 发布说明 GitHub 与 Gitee 一字不差。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) | 上游原版 README：OpenCore 手动配置、1401 安装器、构建步骤、双系统 |
| [docs/FORK-PERF-MERGE.md](docs/FORK-PERF-MERGE.md) | TU104 性能移植的评估与移植清单 |
| 上游项目 | [nullmoth/nvidia-macos-driver](https://github.com/nullmoth/nvidia-macos-driver) · [1401 安装器](https://github.com/nullmoth/1401) · [troubleshooting](docs/TROUBLESHOOTING.md) |

## 许可

同上游：`plugin/` `kexts/` `build/` `package/` 为 PolyForm Noncommercial 1.0.0；`translator/` 为 LGPL-3.0；`nvk/` 改动 MIT。CUDA 用户态源自 [GeekAudio/Hackintosh-cuda](https://github.com/GeekAudio/Hackintosh-cuda)（PolyForm Noncommercial 1.0.0）。GSP 固件为 NVIDIA 再分发许可。
