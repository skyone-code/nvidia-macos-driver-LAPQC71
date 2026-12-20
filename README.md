# Hackintosh-cuda · LAPQC71 sm_75

[GeekAudio/Hackintosh-cuda](https://github.com/GeekAudio/Hackintosh-cuda) 的 **LAPQC71 sm_75 定制树**：在 Intel x86-64 macOS 上通过 NVIDIA 显卡提供一套完整的 CUDA 用户态。目标机型 LAPQC71D：RTX 2070 Super Max-Q（Turing，`10de:1e91`，sm_75），驱动为 [LAPQC71 NVIDIA 3.4.2](https://github.com/skyone-code/nvidia-macos-driver-LAPQC71)。

| | |
|---|---|
| CUDA 用户态 | 13 个 CUDA 兼容库（Runtime / Driver / cuBLAS / cuBLASLt / cuFFT / cuRAND / cuDNN / cuSPARSE / cuSOLVER / cuPTI / NVRTC / NVVM / nvJitLink）+ 95 个 sm_75 设备内核，含运行时 CUDA C 编译（NVRTC）与 PTX JIT 加载 |
| 推理 | llama.cpp b12921 + sm_75 CUDA 后端（`libggml-cuda`），四件工具：llama-infer / llama-server / llama-cli / llama-bench |
| 深度学习 | PyTorch 2.8 全量构建：linalg 验收 **22/22**（含 slogdet / pinv）、跨 dtype elementwise **11/11**、NVRTC jiterator 链路全通（构建配方见 [`cuda/pytorch/`](cuda/pytorch/README.md)） |
| 实测 | Qwen3-8B Q4_K_M `-ngl 99`：提示处理 **804** tokens/s、生成 **33** tokens/s（llama-bench pp512 / tg128） |
| 自检 | GPU 冒烟 vector_add / cublaslt / gemm_ex / batched 全过（4/12/67/6） |

## 与上游（GeekAudio）的差异

- **全链 sm_75 化**：构建脚本 / Makefile / 测试按 `KERNEL_SM` 参数化（默认 75），全库内核补齐 sm_75（上游只到 sm_86/89/120 profile）
- **挂死修复**：cublasLt tiled ptrarray 与 cufft permute3d 的 `.local` 溢出改用 shared 内存 staging；GGUF 大文件 mmap 指针误分类修复（约 5 GB 以上模型上传失败）
- **通用地址窗口**：renderer 补丁把 CB0 通用共享/局部地址窗口从 SM86 专属推广到全部 pre-Blackwell（sm_75..sm_89）——窗口留 0 时局部/共享对象寻址直接挂死提交，ATen 跨 dtype 内核正是触发点
- **运行时编译链**：NVRTC vendor 编译（官方 12.9.86，缓存于 `~/Library/Caches/GeekAudio/NVK-CUDA/`）+ worker 随库发布（`nvrtc_compile` / `ptxjit`，缺了首次运行时编译即报 INTERNAL_ERROR）+ vendor program log 内嵌 NUL 清洗——PyTorch jiterator 的依赖链
- **兜底**：NVVM / NVRTC 兼容层获得 clang codegen 兜底（llvm19 `llc` 输出损坏时自动切换）
- **路径与打包**：cusolver / cusparse 源码补 `share/` 内核路径 roots；打包 ELF 检查加 NVPTX cubin 白名单（`e_machine=190`）
- **Vulkan 构建链**：glslc → glslangValidator shim（`tools-sm75/glslc-shim/`）+ Vulkan-Hpp 合并头快照（`sdk-sm75/vulkan-merged-include/`）

工程级细节见 LAPQC71 驱动仓库的 [docs/TECHNOTES-3.4.2.md](https://github.com/skyone-code/nvidia-macos-driver-LAPQC71/blob/main/docs/TECHNOTES-3.4.2.md)。

## 安装（两条路径，装一即可）

**路径 A —— 随驱动一键安装**（推荐，装纯 CUDA 用户态）：装 LAPQC71 NVIDIA 3.4.3+ 驱动时自动装到 `/Library/SkyOneCode/cuda-sm75`（3.4.2 及更早为 `~/nvk-cuda/sm75`，装新版驱动会自动迁移）。验证：

```bash
source /Library/SkyOneCode/cuda-sm75/env.sh
/Library/SkyOneCode/cuda-sm75/verify.sh
```

**路径 B —— AI 加装包**（含 llama.cpp）：解压 `Hackintosh-cuda-v3.4.3-sm75.zip`，`sudo bash install.sh`（先 SHA256SUMS 自校验，再 GPU 冒烟），装到 `/Library/SkyOneCode/hackintosh-cuda-sm75`：

```bash
source /Library/SkyOneCode/hackintosh-cuda-sm75/env.sh
llama-infer -m /path/to/model.gguf          # 一键推理
llama-server -m /path/to/model.gguf --port 8080   # 本地 API
```

卸载：`sudo bash /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh`（不动驱动装的用户态）。

环境预设已写进 `env.sh`：`GGML_CUDA_PDL=0`（sm_75 上 PDL 探测必报错）、`LLAMA_ARG_DEVICE=CUDA0`（多后端注册时防止权重留在 CPU）。

**PyTorch**：构建配方、补丁与验收套件在 [`cuda/pytorch/`](cuda/pytorch/README.md)，独立加装包暂未发布；NVRTC 运行时编译需要先填 vendor 缓存（`kernels/cache-nvrtc.py`、`kernels/cache-nvjitlink.sh`，加装包安装器自动处理）。

## 显卡支持

| 显卡 | CUDA 目标 | 支持状态 |
| --- | --- | --- |
| RTX 20 系（Turing，sm_75） | `sm_75` | **本树目标**：13 库 + 95 内核真机全量验证（llama.cpp 与 PyTorch 双应用） |
| RTX 3080 / 4060 Ti / 50 系 等 | `sm_86` / `sm_89` / `sm_120` | 上游 profile，见 [原版 README](docs/UPSTREAM-README.md) 的支持表 |

其他 GGUF 模型、量化格式与上下文长度需按配置验证，Ollama 需单独验证 CUDA 后端。

## 获取源码

本树以 LAPQC71 驱动仓库的 [`cuda-userland` 分支](https://github.com/skyone-code/nvidia-macos-driver-LAPQC71/tree/cuda-userland)发布，CUDA 用户态、PyTorch 构建配方与发行模板同仓维护（构建现场的大体积产物不入库）。llama.cpp 侧的 sm_75 补丁在 [skyone-code/llama.cpp](https://github.com/skyone-code/llama.cpp) 的 `sm75-fa-inline` 分支（上游 b12921 + FA 内联修复）。

## 文档

| 文档 | 内容 |
|---|---|
| [`cuda/README.md`](cuda/README.md) | CUDA 用户态开发文档：构建、运行时编译、测试套件、发版链 |
| [`targets/sm_75/README.md`](targets/sm_75/README.md) | 发行 SDK 树布局与用法 |
| [`cuda/pytorch/README.md`](cuda/pytorch/README.md) | PyTorch 2.8 构建配方、补丁与验收 |
| [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) | GeekAudio 原版 README：显卡支持表、统一安装包、训练/微调说明 |
| [docs/CUDA-CONV-FFT-FASTPATH-2026-12-21.md](docs/CUDA-CONV-FFT-FASTPATH-2026-12-21.md) | cuDNN 卷积 / cuFFT 快路径适配记录：cubin 编译参数、小尺寸 ConvTranspose 回退、验收数据 |
| `cuda/GPU-PORTING.md`、`cuda/GPU-EVIDENCE.md` | 显卡移植指南与硬件证据 |
| `cuda/COMPATIBILITY.md` | API 测试覆盖 |
| [LAPQC71 驱动仓库](https://github.com/skyone-code/nvidia-macos-driver-LAPQC71) | 驱动本体、一键安装、TECHNOTES 工程记录 |

## 许可与来源

- 本树基于 [GeekAudio/Hackintosh-cuda](https://github.com/GeekAudio/Hackintosh-cuda)，PolyForm Noncommercial 1.0.0（见 `LICENSE` / `NOTICE`）
- llama.cpp 为 MIT（[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)）
- Vulkan 头文件快照：Vulkan-Hpp / Vulkan-Headers（Apache-2.0 / MIT）
