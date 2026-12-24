# cuBLASLt 12.9 新 API 补全记录（2026-12-24）

PyTorch 2.16 在 `ScaledBlasDeviceUtils.cpp`、`ScaledBlas.cpp` 和 `tunable/Tunable.cpp`
中引用了 CUDA 12.9 头里已有、但 NVK `libcublasLt_nvk.dylib` 尚未导出/声明的接口，
因此需要在 CUDA 用户态侧正式补齐；PyTorch 构建树里的临时头内兼容层已删除。

## 修改内容

- `cuda/include/cublasLt.h`
  - 补声明：`cublasLtGetVersion`、`cublasLtMatmulAlgoInit`、
    `cublasLtMatmulAlgoConfigGetAttribute`。
  - 头文件已同步到 `cuda-userland/cublas-include/cublasLt.h`（两份内容一致）。
- `cuda/cublaslt_matmul.c`
  - `cublasLtGetVersion()` 返回 `CUBLAS_VERSION`（120901）。
  - `cublasLtMatmulAlgoInit()` 只接受 NVK 固定算法 ID 1，初始化固定算法 magic/id；
    其余 `algoId`、空句柄或空输出指针返回 `CUBLAS_STATUS_INVALID_VALUE` /
    `CUBLAS_STATUS_NOT_SUPPORTED`。
  - `cublasLtMatmulAlgoConfigGetAttribute()` 返回固定算法配置：
    `ID=1`、`SPLITK_NUM=1`，其余 `TILE_ID`/`STAGES_ID`/`REDUCTION_SCHEME`/
    `CTA_SWIZZLING`/`CUSTOM_OPTION`/`CLUSTER_SCHEDULING_POLICY` 及 16 位
    `INNER_SHAPE_ID`/`CLUSTER_SHAPE_ID` 均为 0。
  - `cublasLtMatmulAlgoConfigSetAttribute()` 只接受上述固定配置值；`ID` 按
    cuBLASLt 语义只读并返回 `CUBLAS_STATUS_INVALID_VALUE`，非固定配置值返回
    `CUBLAS_STATUS_NOT_SUPPORTED`。
- `cuda/tests/cublaslt_matmul.c`
  - 增加 `cublasLtGetVersion` / `AlgoInit` / `AlgoConfigGetAttribute` /
    `AlgoConfigSetAttribute` 的回归检查（含非固定 ID / 配置值拒绝）。
- 构建产物
  - `cuda/build-sm75/libcublasLt_nvk.dylib` 重编并 ad-hoc 签名。
  - 同步到 `targets/sm_75/lib/libcublasLt_nvk.dylib` 并签名。

## 验证结果

- `make -C cuda OUT=build-sm75 KERNEL_SM=75` 构建通过，导出符号包含
  `_cublasLtGetVersion`、`_cublasLtMatmulAlgoInit`、
  `_cublasLtMatmulAlgoConfigGetAttribute`。
- `cuda/build-sm75/cublaslt_matmul`：13 个 PASS（含新增 API 检查）。
- `cuda/build-sm75/cublaslt_overlap`：通过。
- `cuda/build-sm75/cublaslt_registry_host`：8 线程 x 300 次并发通过。
- `targets/sm_75/verify.sh`：全部通过（`vector_add PASS=4`、`cublaslt PASS=13`、
  `gemm_ex PASS=67`、`batched PASS=6`）。
- PyTorch 2.16 `10-toolkit.sh` 已删除 cuBLASLt 头内兼容层，改用本头文件；
  `cublas_v2.h` 兼容层与本次改动无关，保持不变。
- PyTorch 2.16 独立树重建、打包验证通过：`three.py` 3/3、`casts.py` 11/11、
  `sdpa-216.py` PASS；`probe-final.py` 除与 2.8 基线一致的 `mem released`
  阈值项外全 PASS；linalg 14/17（3 项失败在 2.8 基线复现同样错误）。

## 约束

- 未修改 CUDA / 驱动发行版本号。
- 未新增依赖。