# pytorch-probe — PyTorch CUDA 源码在本机 clang 链上的编译可行性验证

目标：证明 **PyTorch 的 .cu 能用本机 llvm19 clang + ptxjit 链编到 sm_75**（不是跑起来，
而是设备端 IR/PTX/cubin 能产出），以此判断"补全 macOS NVIDIA 栈"要投入周级还是月级。

## 目录内容

| 文件 | 作用 |
|---|---|
| `include-shim/` | `-nocudainc` 路径下替代 CUDA runtime wrapper 的一整套垫片（见下） |
| `ptflags.sh` | 统一编译参数（`pt_build <src.cu> <out.ll>`） |
| `pt-batch.sh` | 均匀抽样 aten CUDA 源文件，统计通过率 |
| `stub-disabled/` | 早期 thrust 桩（已被官方 CCCL thrust 取代，保留备查） |

## 现状（2026-12-11 凌晨，SM75 真机）

- 抽样 36 个 aten `.cu`：**PASS=36 / FAIL=0**
- **全量 208 个 aten `.cu` 批量编译已跑通（2026-12-11，Task #18 收尾）**：全过。批量结果文件当时落在 /tmp，已随系统清理；按下方"重建临时树"命令可复现复验
- 端到端链已验证：`Copy.cu → IR 4.37MB → PTX 3.98MB → cubin 2.37MB`，SM 标志 `0x4b`，外部符号 0
- 三套第三方库全部打通（`driver-repo/tools-sm75/libprobe/` 有独立探针）：
  - **CUB / libcu++**：19 个 kernel 入口，PTX 940KB，cubin 579KB
  - **cuRAND**：`curandStatePhilox4_32_10_t` / MRG32k3a / uniform / normal / poisson，cubin 94KB
  - **CUTLASS 3.4.1**：SIMT GEMM（`device::Gemm` + `Sm75`）+ Array/Converter/functional 设备端实例化，cubin 8.4KB

## 边界：这只证明"能编译"，不是"能运行"

运行层的已知硬约束（见 LAPQC71 驱动 TECHNOTES）：内核不能用 `.local` 内存、不能经 generic 寻址访问 shared（运行时不映射）。PyTorch 由 nvcc 生成的 PTX 大概率踩这两条，需要 ptxjit/libdevice 层处理或改源，是周级工作，尚未开始。官方 macOS wheel 本身无 CUDA 版，也是补全路线的终局关卡。

`torch-root/`（49 MB，PyTorch wheel 头文件）不进本仓库——按"重启后重建临时树"一节的命令重建，或从工作副本 `~/nvidia-macos/pytorch-probe/torch-root` 取用。

## 重启后重建临时树

`/tmp` 会被清空，两处输入需要重建：

```sh
# 1) PyTorch v2.2.2 源码（208 个 .cu）
mkdir -p /tmp/pt && cd /tmp/pt
curl -sL -o pt.tgz https://github.com/pytorch/pytorch/archive/refs/tags/v2.2.2.tar.gz
tar xzf pt.tgz     # → /tmp/pt/pytorch-2.2.2

# 2) 官方 wheel 里的代码生成头（torch/include，49MB）
python3 -m pip download --no-deps --only-binary=:all: \
  --platform macosx_10_9_x86_64 --python-version 39 --implementation cp --abi cp39 \
  "torch==2.2.2" -d /tmp/tw
mkdir -p /tmp/pt-wheel && cd /tmp/pt-wheel && mkdir -p x && cd x
unzip -q /tmp/tw/torch-2.2.2-*.whl "torch/include/*"
```

第三方头已固化，不随重启丢失：
`~/nvidia-macos/cuda-userland/deps/nvidia/{cuda_cccl,curand,cutlass,cuda_nvcc}`

## 编译链

```
clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc
      --cuda-path=<deps/nvidia/cuda_nvcc>        # 内联 libdevice.10.bc（精确 sqrt/log/exp/isnan）
      -Xclang -fcuda-allow-variadic-functions    # libcu++/CUTLASS 的可变参数模板
      -DNVK_HAVE_LIBDEVICE=1 -DNVK_CCCL_NEEDS_PRINTF=1
      -DCUB_WRAPPED_NAMESPACE=at_cuda_detail     # PyTorch 官方 CMake 也这么传
  → llc-shim -march=nvptx64 -mcpu=sm_75 -mattr=+ptx71
  → ptxjit --arch=sm_75 <libnvJitLink>
```

## shim 清单与每个的必需理由

- `vector_types.h` 全套向量类型（含 longlong3/4、ulonglong3/4，libcu++ 的 tuple 接口要）
- `host_defines.h`：`__launch_bounds__`、`__align__`、`__noinline__`
- `cuda_fp16.h` / `cuda_bf16.h`：`__half` / `__nv_bfloat16` 是**独立结构体**（不是 unsigned short
  typedef，否则 c10::Half 的转换构造二义）；补 `__half_raw` / `__nv_bfloat16_raw`（libcu++ 的
  `cuda/std/limits` 用）、`__half2` / `__nv_bfloat162`、半精度数学函数（`hlog`/`hexp`/…，libcu++ 的
  `cuda/std/__cmath` 直接调）、比较与转换接口（CUTLASS 的 `cutlass/half.h` 直接调）
- `cuda_fp8.h`：`__nv_fp8_storage_t` 等最小定义（CUB 的 `util_type.cuh` 无条件 include）
- `nvk_cuda_inject.h`：注入顺序（cmath → 数学补丁 → intrinsics → 原子 → launch → fp16/bf16）
- `__clang_cuda_cmath.h` 补丁副本：6 个整型参数模板移到 std using-block 之后
- `c10/util/Half.h` 补丁副本：3 处 `std::memcpy` → `__builtin_memcpy`
- `nvk_device_atomic.h`：标量 atomicAdd/…、`atomicCAS(unsigned short*)`、`atomicAdd(__half2*)` CAS 循环
- `nvk_math_extra.h`：`hypotf`/`log1pf` 的 float 设备重载、`__trap` 之外的内建补齐、
  `__cvta_*` 包装、`__nanosleep`、定位 new（CUB 的 block_load 用）、断言入口
- `nvk_libdevice_shim.h`：仅在**没有** libdevice 时生效（`-DNVK_HAVE_LIBDEVICE=1` 时整体让位）
- `cooperative_groups.h` + `cooperative_groups/memcpy_async.h`：CUB 只用到
  `this_thread_block()` / `memcpy_async` / `wait`，官方头会连带拉入整套 awbarrier 内建，桩化更稳
- `cuda/std/__exception/terminate.h` 补丁副本：`__trap()` → `__builtin_trap()`
  （clang 单趟语义分析下，未标注 host/device 的函数里调 device-only 的 `__trap` 会报错）
- `ATen/cuda/CUDAConfig.h` 桩（`AT_CUDA_ENABLED()=1`）

## 项目侧 API 表面补全（`driver-repo/cuda/include/`）

- `cuda_runtime_api.h`：补全 `cudaError`(133) / `cudaDeviceAttr`(135) 全量枚举值、
  `cudaSharedMemConfig`、纹理/表面类型与 API（`cudaResourceDesc` / `cudaTextureDesc` /
  `cudaCreateChannelDesc` 等）、`cudaOccupancyMaxPotentialBlockSize`
- `cuComplex.h`：补 `cuCrealf`/`cuCimagf`/`make_cuFloatComplex`/`cuCaddf`/`cuCmulf` 等访问器
- `cuda_runtime.h`：改为先 include `library_types.h`（curand/cublas 的版本查询要 `libraryPropertyType`）

## 已知遗留

- `c10/util/Half.h`、`__clang_cuda_cmath.h`、`cuda/std/__exception/terminate.h` 是**副本**，
  换 PyTorch / CUDA 版本时需要重新对照打补丁。
- CUTLASS 3.4.1 的 `matrix.h` 有上游拼写错误（`set_slice3x3` vs `set_slice_3x3`），
  本地已改 4 处并在此记录。
- 目前只验证"能编到 sm_75"，不代表能**跑**：运行还需要整个 CUDA 运行时 API 面
  （cuRAND host API、cuFFT、cuSPARSE、NCCL…）+ PyTorch 自身的 Python 绑定链路。
