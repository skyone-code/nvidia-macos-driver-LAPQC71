# NVK-CUDA sm_75 (RTX 2070 Super Max-Q, TU104)

Hackintosh-cuda 用户态 CUDA 在 Turing 上的本地构建安装。运行在 nullmoth NVRM
驱动 + NVK（Mesa nouveau Vulkan）之上，不是 NVIDIA 官方 CUDA 驱动栈。

## 布局

```
sm75/
├── env.sh                      source 后设置 DYLD_LIBRARY_PATH / PATH / NVK_CUDA_NVJITLINK
├── lib/                        13 个库（每个都带 libX.dylib → libX_nvk.dylib 兼容软链）
│   ├── libcuda_nvk.dylib       CUDA driver API
│   ├── libcudart_nvk.dylib     CUDA Runtime
│   ├── libcublas_nvk.dylib / libcublasLt_nvk.dylib
│   ├── libcudnn_nvk.dylib / libcufft_nvk.dylib / libcurand_nvk.dylib
│   ├── libcusolver_nvk.dylib / libcusparse_nvk.dylib
│   ├── libcupti_nvk.dylib
│   └── libnvrtc_nvk.dylib / libnvvm_nvk.dylib / libnvJitLink_nvk.dylib
├── bin/                        vector_add / cublaslt_matmul / gemm_ex / cublas_gemm_batched_ex
└── share/nvk-cuda/kernels/     sm_75 版设备镜像（dylib 按 "../share/nvk-cuda/kernels" 相对定位）
    ├── general/vector_add.sm_75.cubin
    ├── macuda/、cublas/（13）、cublaslt/（2）
    ├── cudnn/（44）、cufft/、curand/
    ├── cusolver/（17）、cusparse/（13）
    └── legacy_argument_sizes、generic_address_spaces（driver 层测试镜像）
```

## 用法

```sh
source <安装目录>/env.sh
<安装目录>/bin/vector_add --probe
<安装目录>/bin/cublaslt_matmul
```

`env.sh` 必须 source：dylib 靠 dyld 的 DYLD_LIBRARY_PATH 找到，
SIP 保护的系统进程拿不到这个变量，所以要跑在自己的 shell / 自己启动的进程里。

## 已验证（2026-12-11，本机 GM107 实测）

- `vector_add`：Compute capability 7.5，8448 MiB device-local
- `cublaslt_matmul`：12/12 PASS（f32/f16/bf16，relu/bias/gelu，rank2/rank3）
- `gemm_ex`：62 PASS；`cublas_gemm_batched_ex`：6 PASS（f32/f16/bf16，含 tiled 路径）
- cuFFT：rank-3 FP32 R2C/C2R 与 FP64 D2Z/Z2D 全 PASS（含 CUDA Graph replay）
- cuSOLVER：eigen/syevj/gesvdj/gesvd/gesvda/lu/qr 全套 270 PASS
- cuSPARSE：bsrsv2 / bsrsm2 / bsrmm / host-threads 全 PASS
- cuDNN：norm / sdpa / batchnorm / pooling / conv 等主体 PASS
- NVRTC/NVVM：clang 兜底 codegen，端到端 IR→PTX sm_75→JIT→GPU PASS
- llama.cpp（Qwen3-8B Q4_K_M，`-ngl 99 -fa on`）：全部层上 GPU，
  提示 213.7 t/s / 生成 36.2 t/s（llama-bench pp256=694.77 / tg32=36.81）

## llama.cpp 注意事项（env.sh 已设好）

- `GGML_CUDA_PDL=0`：CUDA 后端在任何 `-ngl` 下都会探测 PDL，sm_75 上报错，必须关闭。
- `LLAMA_ARG_DEVICE=CUDA0`：CUDA+Metal+BLAS 同时注册时默认设备选择可能把权重留在
  CPU（8B 掉到 ~15 t/s），显式锁 CUDA0 才能全速。

## GPU fault 诊断

kernel 非法访存会静默 crash（NVRM kext 尚无 fault 上报，RM core 不打 Xid），
唯一征兆是完成等待超时后 context 被隔离。libcuda 对此的处理：

- 等待超时默认 30 s；设 `NVK_CUDA_WAIT_NS=<秒>`（1..600）可缩短，便于排障。
- 隔离后的报错会明确提示 "a GPU fault is the usual cause"，
  并指出 kext 侧 fault 上报尚未实现。

## 已知限制

- 只有 sm_75 镜像；sm_86/89/120 的 cubin 不能降级使用。
- 内核不能使用 `.local` 内存（运行时不映射 local frame），也不能经 generic
  寻址访问 shared——溢出到 local 的内核会挂死。
- nvJitLink 没有 macOS 构建，走 `NVK_CUDA_NVJITLINK` 指向的 Linux `.so.12`
  （由 ptxjit 的 ELF loader 载入）。
- NVRM kext 不上报 GPU fault（RM core 检测路径未接通，内核日志无 Xid）；
  fault 只能通过用户态等待超时 + context 隔离发现。
