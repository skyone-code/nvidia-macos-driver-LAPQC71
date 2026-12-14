# Hackintosh-cuda userland — NVK-CUDA sm_75

Turing (sm_75, RTX 2070 Super Max-Q / TU104) 的 CUDA 用户态，跑在 NullMoth NVRM
驱动 + NVK（Mesa nouveau Vulkan）之上。这是 CUDA 用户态的唯一来源包：驱动包不再
内嵌它，llama / pytorch 等消费者包也不再自带 CUDA 库，统一链接本包的安装目录
`/Library/SkyOneCode/cuda-sm75`。

## 安装

```sh
sudo bash install.sh
```

安装器会：
1. 用包内 `SHA256SUMS` 全量自校验
2. 安装到 `/Library/SkyOneCode/cuda-sm75`（root:wheel）
3. 准备 `/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12`
   （已有且 SHA 对则保留；用户缓存里有则迁移；否则从 PyPI 下载官方 wheel，SHA 校验）
4. 驱动 kext 已加载时跑 `verify.sh` 冒烟

先装驱动、再装本包、最后装 llama / pytorch 等消费者包。

## 布局

```
/Library/SkyOneCode/cuda-sm75/
├── env.sh                       source 后设 NVK_CUDA_ROOT / DYLD_LIBRARY_PATH / PATH / NVK_CUDA_NVJITLINK
├── verify.sh                    GPU 冒烟（vector_add / cublaslt / gemm_ex / batched）
├── lib/                         13 个库（普通名是指向 *_nvk 真文件的软链）+ ptxjit + nvrtc_compile
│   ├── libcuda_nvk.dylib        CUDA driver API
│   ├── libcudart_nvk.dylib      CUDA Runtime
│   ├── libcublas_nvk.dylib / libcublasLt_nvk.dylib
│   ├── libcudnn_nvk.dylib / libcufft_nvk.dylib / libcurand_nvk.dylib
│   ├── libcusolver_nvk.dylib / libcusparse_nvk.dylib / libcupti_nvk.dylib
│   └── libnvrtc_nvk.dylib / libnvvm_nvk.dylib / libnvJitLink_nvk.dylib
├── bin/                         vector_add / cublaslt_matmul / gemm_ex / cublas_gemm_batched_ex
├── share/nvk-cuda/kernels/      sm_75 设备镜像（dylib 按 <dylib 目录>/../share/nvk-cuda/kernels/ 定位）
└── VERSION / LICENSE / NOTICE / README.md / uninstall.sh
```

## 用法

```sh
source /Library/SkyOneCode/cuda-sm75/env.sh
/Library/SkyOneCode/cuda-sm75/verify.sh
```

`env.sh` 必须 source：dylib 靠 dyld 的 `DYLD_LIBRARY_PATH` 找到；SIP 保护的系统进程
拿不到这个变量，所以要跑在自己的 shell / 自己启动的进程里。

消费者包这样链接：
- `Hackintosh-cuda-llama-*-sm75`：env.sh 把 `/Library/SkyOneCode/cuda-sm75/lib` 放进 `DYLD_LIBRARY_PATH`
- `Hackintosh-cuda-pytorch-*-sm75`：env.sh 同样把 CUDA 查找钉到 `/Library/SkyOneCode/cuda-sm75/lib`

## 注意

- `lib/` 里的普通名（`libcuda.dylib` 等）必须是软链；不要解引用成副本，否则进程会
  同时持有两份 shim（LazyNVRTC 会用 macOS 名和 Linux 名各 dlopen 一次）。
- 只有 sm_75 镜像；内核不能用 `.local` 内存，也不能经 generic 寻址访问 shared。
- nvJitLink 没有 macOS 构建，走 `NVK_CUDA_NVJITLINK` 指向的 Linux `.so.12`
  （由 ptxjit 的 ELF loader 载入），由本包安装器准备。
- NVRTC 官方 12.9.86 编译器缓存是每用户目录 `~/Library/Caches/GeekAudio/NVK-CUDA/nvrtc-12.9.86/`，
  由消费者包（torch 侧 `tools/cache-nvrtc.py`）填，不在本包内。
- 卸载：`sudo bash /Library/SkyOneCode/cuda-sm75/uninstall.sh`（只删 cuda-sm75 与 NVK-CUDA；
  llama / pytorch 树和驱动不受影响，卸载后它们会失去 CUDA 库）。
