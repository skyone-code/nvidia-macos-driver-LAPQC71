# Hackintosh-cuda — macOS x86-64 的 CUDA 用户态实现（sm_75）

[English](README.md)

Hackintosh-cuda 在开放的 NVIDIA macOS 驱动和 NVK 渲染器之上实现 Intel
x86-64 macOS 的 CUDA 用户态，不依赖 NVIDIA 任何专有内核或用户态组件。覆盖
CUDA Runtime 与 Driver API、cuBLAS/cuBLASLt、cuFFT、cuRAND、cuDNN、
cuSPARSE、cuSOLVER、cuPTI、NVRTC/NVVM 与 nvJitLink，含运行时 CUDA C 编译和
PTX JIT 加载。

开发与验收在 Turing TU104 真机上进行（`sm_75`——`KERNEL_SM` 的默认值）；
`sm_86` 是上游原型期的参考机。两个应用已在真机端到端验证：

- **llama.cpp 本地推理**——以 Hackintosh-cuda 加装包发布。见
  [安装指南](inference/README.md#简体中文)与
  [支持的配置](INFERENCE-COMPATIBILITY.md#简体中文)。
- **PyTorch 2.8**——构建配方、补丁与验收套件
  （linalg 22/22，跨 dtype elementwise 11/11）在
  [cuda/pytorch](pytorch/README.md)；背景记录见
  [实验归档](experiments/README.md#简体中文)。

项目开发和发布范围均为推理与计算验收，不含训练/微调。历史框架移植、梯度
测试及通用 SDK 探针见[实验归档](experiments/README.md#简体中文)。

## 环境要求

- Intel x86-64 macOS 和 Xcode 命令行工具。
- 可用的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)
  和 NVK 渲染器。渲染器须提供 NVIDIA 计算队列、缓冲区设备地址及
  `VK_NVX_binary_import`。已验证板卡和系统版本见兼容列表。
- Khronos Vulkan-Headers。将 `VULKAN_HEADERS` 指向检出的 `include` 目录，
  默认使用 `~/Vulkan-Headers/include`。

SDK 优先加载随包附带的 `renderer/libvulkan_nouveau.dylib`，其次使用
`/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。可以通过
`CUDA_VK_ICD_LIBRARY` 为单个进程指定渲染器。
[渲染器补丁](renderer/nvk-module-globals.patch)提供设备全局符号，并把 CB0
通用共享/局部地址窗口推广到 pre-Blackwell 各代（`sm_75..sm_89`）：每次
launch 填入 `c[0x0][0x18]`/`c[0x0][0x20]`；留 0 时，任何对 `__shared__` 或
`.local` 的通用寻址都会挂死提交。Hopper（`sm_90`）保留自己的窗口设置。

## 构建与冒烟

在仓库根目录构建向量探针，并在已验证的 sm_75 配置上检查 Driver 加载与执行。

```sh
make -C cuda OUT=build-sm75        # KERNEL_SM 默认 75
cuda/build-sm75/vector_add --probe
cuda/build-sm75/vector_add cuda/kernels/vector_add.sm_75.cubin
cuda/build-sm75/vector_add --memory cuda/kernels/vector_add.sm_75.cubin
```

默认构建目录为 `cuda/build`。仓库内预编译 cubin 使测试不依赖 NVIDIA 编译器；
`cuda/kernels/` 为需要的探针备有 `sm_75`、`sm_86`、`sm_89` 三套镜像。适配
其他架构时，按[显卡移植指南](GPU-PORTING.md#简体中文)选择对应设备镜像。

发布库的构成与磁盘布局（13 个库、`nvrtc_compile` 与 `ptxjit` worker、探针
二进制、设备镜像、`verify.sh`）见
[targets/sm_75/README.md](../targets/sm_75/README.md)。

更改推理或数学库行为后，按影响范围验证[设备全局符号](tests/device_globals/README.zh-CN.md)
和 [llama.cpp CUDA 后端](tests/ggml-graph/README.zh-CN.md)。
[API 验收检查](COMPATIBILITY.zh-CN.md)列出了需要记录的显卡验证结果。

## 运行时编译 CUDA C

运行时编译器分三层：`libnvrtc_nvk` shim 与一个内嵌并运行官方 NVIDIA
NVRTC 12.9.86 的 `nvrtc_compile` worker 通信。**worker 随库发布**——
`libnvrtc_nvk.dylib` 在自身 realpath 同目录解析 worker，缺 `nvrtc_compile`
（或缺 `libcuda` 旁边的 `ptxjit`）的包在第一次运行时编译就报
`INTERNAL_ERROR`。当前发行树均已随带。

`bin/cache-nvrtc`（由 `package-sdk.sh` 从 `kernels/cache-nvrtc.py` 组装）
准备 vendor 编译器输入；离线环境用
`bin/cache-nvrtc --wheel /path/to/wheel.whl`。PTX 加载依赖单独缓存的
nvJitLink，由 `bin/cache-nvjitlink` 填充。缓存在
`~/Library/Caches/GeekAudio/NVK-CUDA/` 下，可用绝对路径
`NVK_CUDA_LIBNVRTC`、`NVK_CUDA_NVRTC_BUILTINS` 和 `NVK_CUDA_NVJITLINK`
改指其他缓存。

先调用 `nvrtcGetSupportedArchs` 查询编译器支持的架构。向
`nvrtcCompileProgram` 传入 `--gpu-architecture=sm_75`，再调用
`nvrtcGetCUBINSize` 和 `nvrtcGetCUBIN` 取得本机指令镜像。生成 PTX 时使用
虚拟目标 `compute_75`，并用 `nvrtcGetPTXSize` 和 `nvrtcGetPTX` 取得输出；
PTX 只能前向兼容，`compute_86` 镜像无法 JIT 到 sm_75。编译输出和显卡执行
是两项独立验收。

## 测试套件

- NVRTC 端到端（SASS + PTX JIT 路径，含 `--flow-callback`）：
  `make OUT=build-sm75 test-nvrtc-compile-run`
- [设备全局符号](tests/device_globals/README.zh-CN.md)与
  [llama.cpp 计算图](tests/ggml-graph/README.zh-CN.md)探针。
- PyTorch 验收：`cuda/pytorch/tests/run-all.sh`——
  linalg 22/22（含 slogdet/pinv）、跨 dtype elementwise 11/11、
  NVRTC jiterator 链路。

## 构建发布包

- `targets/sm_75/` 是发行 SDK 树：13 个库（带兼容软链）、worker、探针
  二进制、`sm_75` 设备镜像、自定位 `env.sh`、`verify.sh` 与 `SHA256SUMS`。
- `targets/hackintosh-cuda-zip/` 是 AI 加装包安装器模板：`sudo install`
  装到 `/Library/SkyOneCode/hackintosh-cuda-sm75`，随带自己的
  `uninstall.sh` 与自定位 `env.sh`。
- [inference/package.sh](inference/package.sh) 产出 llama.cpp 推理发行包；
  输入与 `VERSION` 字段见
  [llama.cpp 构建与验收指南](tests/ggml-graph/README.zh-CN.md)。
- `package-sdk.sh` 组装构建与回归所需的开发 SDK。实验命令见
  [开发 SDK 回归记录](experiments/SDK-REGRESSION.zh-CN.txt)。

发布前用校验和检查每个解压的包，并在真机跑整模型（或 PyTorch 验收套件）。
