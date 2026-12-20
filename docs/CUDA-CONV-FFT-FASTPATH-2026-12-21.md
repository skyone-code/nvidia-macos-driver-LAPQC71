# cuDNN 卷积 / cuFFT 快路径适配记录（2026-12-21）

对应提交：

- `1249cebd add fp16/bf16 convolution and backward kernels plus small batched FFT fast paths`
- `1fc60d31 preserve fast fp contraction in cudnn cubins and avoid tiny transposed conv fast path`
- `d5cb4650 document cudnn convolution and FFT fast path adaptation`

本次记录的是把新内核接入 SkyMS 的 RVC / SVC 推理、实时和训练时，在本仓库发现并修复的两个问题，以及验收数据和复现注意事项。

## 改动摘要

| 项目 | 文件 | 改动 |
|---|---|---|
| PTX 编译参数 | `cuda/kernels/cudnn/build_ptx.sh` | `-ffp-contract=off` 改回 `-ffp-contract=fast`，并重新生成 `conv2d_f32.sm_75.ptx/.cubin` |
| 小尺寸 ConvTranspose 回退 | `cuda/cudnn_api.c` (`conv_igemm_dx_try`) | 新增 stride-2、3×3、小输出尺寸的旧路径回退 |
| 编译产物 | `cuda/build-sm75/libcudnn_nvk.dylib`、`targets/sm_75/lib/libcudnn_nvk.dylib`、`targets/sm_75/share/nvk-cuda/kernels/cudnn/conv2d_f32.sm_75.cubin` | 与修复后的源码/cubin 同步 |
| 发行包 | `90-共享/发行包/3.4.6/Hackintosh-cuda-userland-v1.0.4-sm75` | 从 `targets/sm_75` 重新 stage 完整目录与 zip；更新 `VERSION`、`SHA256SUMS` 与 `.zip.sha256` |

## 1. `-ffp-contract=fast`：避免原有 f32 卷积回退

### 现象

使用新提交生成的 `conv2d_f32.sm_75.cubin` 时，新内核的数值测试全部通过，但原有 RVC 实时 fp32 从约 111ms 回退到约 130ms。分段排查后确认慢在 cudnn f32 卷积，而不是新的 `libcudnn_nvk.dylib`。

### 原因

提交 `1249cebd` 的 `build_ptx.sh` 写的是 `-ffp-contract=off`，重新生成的旧 f32 implicit-GEMM / backward / `n1` 内核的 SASS 全部变化：代码体积变大，PTX 中原本的 FMA 被拆成 mul+add，寄存器数增加。旧 cubin 实际对应 `fast` contraction 编译。

### 修复

`cuda/kernels/cudnn/build_ptx.sh` 恢复 `-ffp-contract=fast` 后重新生成：

- `conv2d_f32.sm_75.ptx` sha256：`5cf0eb1076fbf1ab7fcbff22dbca0a41741cfd6c085b72784281933633d11744`
- `conv2d_f32.sm_75.cubin` sha256：`2c8ad580dea9053eb9f18c4dc00b460432d544bda490649227c70b49ec3f071c`

修复后 18 个原有内核中有 17 个 `.text` 哈希与旧 cubin 完全一致；`nvk_cudnn_conv2d_bf16_v3` 仍与旧 cubin 不同，推测旧 cubin/PTX 对应更早源码状态，未继续深究。

### 注意

修改 `build_ptx.sh` 后必须显式重新生成 PTX 和 cubin，只改脚本不会自动更新已入库的 `.sm_75.cubin`。复现时需要保留 `-D__device__` / `-D__forceinline__` 兼容宏，否则 `conv2d_f32.cu` 的 `ig_lds4` 会编译失败。

## 2. 小尺寸 stride-2 3×3 `ConvTranspose2d` 回退

### 现象

修复 f32 cubin 后，RVC 实时 fp32 的 RMVPE f0 仍比旧库多约 2–3ms。打开 `NVK_CUDNN_CONV_GEMM_DEBUG=1` 后看到新 `conv ext-dx` 路径拦截了 5 个小尺寸 2D ConvTranspose2d，例如：

- `dy 128@4x16 -> dx 64@8x32, f 3x3, s 2x2`
- `dy 64@8x32 -> dx 32@16x64, f 3x3, s 2x2`
- `dy 32@16x64 -> dx 16@32x128, f 3x3, s 2x2`

这些形状输出元素数很小，tiled dx 内核并行度不足，比旧回退慢。

### 回退条件

在 `cuda/cudnn_api.c` 的 `conv_igemm_dx_try()` 中，参数校验通过后加入：

```c
/* Tiny stride-2 3x3 transposed-conv jobs underfill the tiled kernel; keep
 * the existing fallback for them (e.g. RMVPE decoder ConvTranspose2d). */
if (!one_d && fh == 3 && fw == 3 &&
    conv->stride[0] == 2 && conv->stride[1] == 2 &&
    (uint64_t)xd->n * xd->c * xd->h * xd->w <= (1u << 16))
  return false;
```

该条件只影响小尺寸 stride-2 3×3 2D 反卷积；大尺寸训练/推理卷积和单元测试里的 `dx2d_k4_s2`、`dx2d_k3_d2` 仍会走新内核。回退后 RMVPE f0 从约 34ms 恢复到约 **30.7ms**，与旧库 `30.68ms` 基本一致。

## 3. 验证结果

### CUDA 内核测试

使用修复后的 cubin/库，通过 `NVK_CUDA_USERLAND` 指向临时包运行：

- `cudnn_conv_igemm_ext --quick`：ALL PASS
- `cudnn_conv_igemm_bwd --quick`：BWD ALL PASS
- `cudnn_conv_igemm_graph`：GRAPH ALL PASS
- `cudnn_conv_igemm_bwd_graph`：BWD GRAPH ALL PASS
- `fft`、`fft_plan_many`、`fft_xt_workarea`：全部 PASS（新增小尺寸 batched FFT 快速路径已验证）

### PyTorch 微基准（修复后 cubin）

| 形状 | 结果 |
|---|---|
| f16 conv2d `8x64x224x224 k3 pad1` | 约 `126.9ms -> 2.33ms` |
| f16 conv1d `1x512x400 k512 k10` | 约 `5.83ms -> 0.452ms` |
| f32 conv2d `8x64x224x224 k3` | `25.8ms -> 26.1ms`（基本持平） |
| f32 conv1d `1x512x400 k512 k10` | `1.176ms -> 1.146ms`（基本持平） |
| bf16 conv2d `8x64x224x224 k3` | `15.12ms -> 14.80ms`（sm75 无原生 BF16 Tensor Core HMMA；该路径走 FP32 核心 tiled FMA，受 FP32 算力和转换开销限制，与旧标量路径接近属预期） |

### RVC / SVC 端到端

- RVC 实时 fp32：约 112ms，和旧库基线基本一致；切 fp16 后约 **62.9ms**（hubert 11.2ms / f0 30.7ms / synth 17.9ms）。
- RVC fp16 固定种子对比 fp32：相关系数 0.99825、SNR 24.55dB、最大采样差 0.10068，数值稳定。
- RVC 训练实测：旧库约 165s → 修复后约 39.8s（约 5.1×），loss 同量级。
- SVC 推理默认 fp16：`vits use time` 约 1.66s → **1.37s**，端到端可正常输出。
- SVC 训练（2 epoch，AMP fp16）：旧库 93.3s → 新库 **60.1s**（约 1.55×），epoch1 58.85→39.27s，epoch2 31.08→17.45s，loss 基本一致。

## 4. 当前安装状态与注意事项

- 仓库 `targets/sm_75` 和发行包 `3.4.6/Hackintosh-cuda-userland-v1.0.4-sm75` 已包含修复后的库与 cubin；包已从 `targets/sm_75` 重新 stage，`VERSION` 记录 CUDA 库轮次提交 `d5cb4650`，`SHA256SUMS` 全量校验通过，zip 已重打并更新 `.zip.sha256`。
- 重新打包后的包内 `libcudnn_nvk.dylib`：`3dece19ee21bb20e2f235fbf61e83bdba31dae9b4cdbb556e37f1bd3bc7482ee`；`conv2d_f32.sm_75.cubin`：`2c8ad580dea9053eb9f18c4dc00b460432d544bda490649227c70b49ec3f071c`。`verify.sh` 已在本机复跑通过（vector_add PASS=4 / cublaslt PASS=12 / gemm_ex PASS=67 / batched PASS=6）。
- 系统安装目录 `/Library/SkyOneCode/cuda-sm75` 已于 2026-12-21 通过发行包 `install.sh` 覆盖更新；安装目录中的 `libcudnn_nvk.dylib` 与 `conv2d_f32.sm_75.cubin` 哈希与发行包一致，`verify.sh` 通过。
- 安装后复跑回归：`cudnn_conv_igemm_ext_new` 35 项全 PASS；`cudnn_conv_igemm_bwd --quick`、`cudnn_conv_igemm_graph`、`cudnn_conv_igemm_bwd_graph` 全 PASS；`conv_check` 实测 1.66 ms/iter（GPU 频率波动）。
- 重新安装发行包后 App 即可实际使用新库：

```sh
sudo bash "/Users/skyone/nvidia-macos/90-共享/发行包/3.4.6/Hackintosh-cuda-userland-v1.0.4-sm75/install.sh"
```

- `build-sm75` 下入库的二进制与源码同步修改，后续改 `cudnn_api.c` 后记得重新 `make OUT=build-sm75 KERNEL_SM=75 build-sm75/libcudnn_nvk.dylib` 并同步到 `targets/sm_75` 和发行包。