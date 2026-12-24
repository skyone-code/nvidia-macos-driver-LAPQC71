# CUDA 用户态 12.9 Driver API 补全与 Triton 接入收口（2026-12-25）

## 背景

PyTorch 2.16 / Triton 3.9 的 Inductor 静态 CUDA 启动器和 Triton NVIDIA backend 会使用
CUDA 12.9 头里已有、但 NVK 用户态尚未完整导出/实现的 Driver API：

- `cuPointerGetAttribute` 的 `DEVICE_POINTER` / `HOST_POINTER` / `IS_MANAGED` /
  `MAPPED` / `ACCESS_FLAGS` 属性，以及批量接口 `cuPointerGetAttributes`；
- `cuCtxGetLimit` / `cuCtxSetLimit`；
- `cuFuncSetCacheConfig`；
- `cuLaunchKernelEx` / `cuLaunchKernelEx_ptsz`；
- `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` 在无法从 cubin callgraph 得出精确值时的兼容返回。

同时修复了 `cuModuleLoadData` 读取位于 VM region 末端的 ELF cubin 时被
`readable_region_end` 提前截断的问题，并补齐了 Triton 发行包模板和安装脚本。

## 修改

- `cuda/cuda_subset.h`（`cuda/include/cuda.h` 为其软链）
  - 补 `CUpointer_attribute` 完整枚举值及 access flags、`CUlimit`、`CUfunc_cache`、
    `CUlaunchAttributeID` / `CUlaunchAttributeValue` / `CUlaunchAttribute` /
    `CUlaunchConfig` 类型。
  - 声明 `cuPointerGetAttributes`、`cuCtxGetLimit`、`cuCtxSetLimit`、
    `cuFuncSetCacheConfig`、`cuLaunchKernelEx`、`cuLaunchKernelEx_ptsz`。
  - 新增 `CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY`。
- `cuda/cuda_subset.c`
  - `cuPointerGetAttribute` 支持上述 5 个属性；`cuPointerGetAttributes` 逐项循环调用。
  - `cuCtxGetLimit` / `cuCtxSetLimit` 维护进程级 bookkeeping 值；`SHMEM_SIZE` /
    `CIG_*` 的 `SetLimit` 返回 `CUDA_ERROR_NOT_SUPPORTED`，`GetLimit` 返回 0。
  - `cuFuncSetCacheConfig` 校验句柄/上下文/枚举值，按 hint 接受但不改 NVK 固定
    L1/shared carve-out。
  - `cuLaunchKernelEx` 支持零属性、`IGNORE`、`ACCESS_POLICY_WINDOW`、
    `COOPERATIVE=0`、`SYNCHRONIZATION_POLICY`、`CLUSTER_DIMENSION=1,1,1`、
    `CLUSTER_SCHEDULING_POLICY_PREFERENCE`、`PRIORITY`、`MEM_SYNC_DOMAIN*`；
    cooperative>0、cluster>1、programmatic serialization/event>0 返回
    `CUDA_ERROR_NOT_SUPPORTED`，未知属性返回 `CUDA_ERROR_INVALID_VALUE`。
  - 读取 `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` 时，若 NVK 返回
    `CUDA_ERROR_NOT_SUPPORTED`，回退到已知 frame size 或最小 stack size。
- `cuda/driver_entrypoints.c`
  - 注册 `cuPointerGetAttributes`（version 4000）、`cuCtxGetLimit` / `cuCtxSetLimit`
    （4000）、`cuFuncSetCacheConfig`（2000）、`cuLaunchKernelEx` 及
    `cuLaunchKernelEx_ptsz`（11060）；`cuLaunchKernelEx_ptsz` 把 NULL stream 映射到
    `CU_STREAM_PER_THREAD`。
  - **修复**：此前 `cuPointerGetAttributes` 已实现并导出，但漏在
    `cuGetProcAddress` 表里，按名字查询会返回 NOT_FOUND。
- `cuda/module_image.c`
  - `cuModuleLoadData` 的 ELF 路径不再把解析上界限制到首个 VM region 末尾，
    改用 `image_address + 256MB` 上界，由 ELF 头计算实际范围并通过
    `mach_vm_read_overwrite` 在未映射页上干净失败；fatbin/PTX 路径保持
    `readable_region_end`。
- `cuda/tests/driver_proc_address.c`
  - 增加 CUDA 12.9 Driver API 回归：`cuGetProcAddress` 版本/PTDS 解析、
    `cuPointerGetAttribute(s)` 新属性、context limit 往返、cache config、
    `cuLaunchKernelEx` 合法属性启动与各类非法属性拒绝。
- `targets/cuda-userland-zip/env.sh`
  - 若官方 Python 3.13 site-packages 下存在 `cuda_triton_runtime/env.sh`
    （或 `CUDA_TRITON_ENV` 指定），自动 source，使 CUDA 用户态 env 成为单入口。
- `cuda/triton/package/`
  - 新增 Triton 3.9.0 发行包模板：`stage-triton.sh` / `install.sh` /
    `uninstall.sh` / `env.sh` / `smoke.py` / `README.md`。只打包 Triton 与
    dist-info，不内嵌 CUDA 用户态库和 worker。

## 验证

- `make -C cuda OUT=build-sm75 KERNEL_SM=75 build-sm75/libcuda_nvk.dylib build-sm75/driver_proc_address`
  构建通过。
- `cuda/build-sm75/driver_proc_address cuda/kernels/vector_add.sm_75.cubin`：
  8 项 PASS（含 `PASS CUDA 12.9 cuPointerGetAttributes, context limits, cache config and cuLaunchKernelEx legacy/PTDS`）。
- `cublaslt_matmul`：13 项 PASS；`cublaslt_registry_host`：PASS；
  `cuda_graph`：13 项 PASS；`cusolver_gesvdj_gpu`：16 项 PASS。
- `targets/sm_75/verify.sh` 与 `/Library/SkyOneCode/cuda-sm75/verify.sh`：
  `vector_add PASS=4`、`cublaslt PASS=13`、`gemm_ex PASS=67`、`batched PASS=6`。
- Triton 3.9.0 + PyTorch `2.16.0a0+gitffbfc06`：
  `cuda_triton_runtime/smoke.py` 的 Triton fp32 add 和 `torch.compile` CUDA 均 PASS，
  max_err=0。
- 已把新构建的 `libcuda_nvk.dylib`、`libcudart_nvk.dylib` 和
  `bin/cublaslt_matmul` 同步到 `targets/sm_75` 和
  `/Library/SkyOneCode/cuda-sm75`；旧文件备份在
  `/tmp/cuda-sm75-backup-closeout-20261225/`。
- `cuda/kernels/cusolver/gesvdj.sm_86.ptx` 为本次构建生成物，已清理，不提交。

## 产物 SHA256

- `targets/sm_75/lib/libcuda_nvk.dylib` / 已安装 `libcuda_nvk.dylib`：
  `bb4675cd14d78c5d41a35c99d1a5ffa50480a73cf8d6764afe0fa2f6e25a6a6b`
- `targets/sm_75/lib/libcudart_nvk.dylib` / 已安装 `libcudart_nvk.dylib`：
  `0a7c0bb814d26d39bb0c9ce3138bc36e465478c32d55355b9426ddbdc045dea0`
- `targets/sm_75/lib/libcublasLt_nvk.dylib`：
  `9629c224d22c7fda0bf5270f3315f42dab1f2c488ed0fda3faf1191d02a73690`
- `targets/sm_75/lib/libcusolver_nvk.dylib`：
  `d6b08605b110643aaf7c6dcbf17dc7d207b2c65828c5b804cc1a463145c2a537`
- `targets/sm_75/share/nvk-cuda/kernels/cusolver/gesvdj.sm_75.cubin`：
  `3b01ed16e0382903831fa262e4cff5d28be0d2f3bbe25b00bfe4504e59572aae`
- `targets/sm_75/bin/cublaslt_matmul`：
  `896e4cb8c598cc56b795ffc46af6450d76b00f93fc64492f24b70f123614a7c5`

## 已知边界

- `cuCtxGetLimit` / `cuCtxSetLimit` 是进程级 bookkeeping，不改变 Vulkan/NVK 实际调度；
  `cuCtxGetLimit(CU_LIMIT_SHMEM_SIZE)` 返回 0，而 `cuCtxSetLimit` 返回 NOT_SUPPORTED。
- `cuLaunchKernelEx` 对 access policy、sync policy、priority、mem sync domain 等属性
  只做校验并按 hint 忽略；cooperative、cluster>1、programmatic serialization/event
  明确拒绝。
- `cuPointerGetAttribute` 的 UVA 语义以 NVK 当前分配模型为准：host allocation 的
  `DEVICE_POINTER` 返回对应 Vulkan buffer 地址；未注册/未知指针返回错误。
- ELF 读取上界从首个可读 region 放宽到 256MB，依赖 `mach_vm_read_overwrite` 在未映射
  内存上失败；畸形 cubin 理论上可能读取相邻已映射页，不属于正常输入路径。
- GESVDJ 的 float tolerance 下限为 8 ulp，实际收敛判据是加下限后的 tolerance。
- 未修改 CUDA / 驱动发行版本号。