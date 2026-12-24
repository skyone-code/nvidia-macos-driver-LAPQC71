# cuda-triton 发行包模板

把 Triton 3.9.0 macOS 移植构建产物固化成发行 zip：只带 Triton Python 包与运行脚本，
**不打包 CUDA 用户态**——`libcuda_nvk.dylib`、`ptxjit`、`libnvJitLink.so.12` 统一由
`Hackintosh-cuda-userland-*-sm75` 包安装到 `/Library/SkyOneCode/cuda-sm75`，本包 env.sh 指向该目录。

与 PyTorch 构建号解耦：只对齐 PyTorch 2.16.0 系列（Inductor 调 Triton 的 Python API 层面），
不绑定 torch 的 `+git<hash>` 构建号；torch 修 bug 重打后无需重打 cuda-triton。

## 包布局

```
cuda-triton-v<版本>-x86_64/
  install.sh          sudo 安装：校验 SHA256SUMS 与 Mach-O 签名，检查 Python 3.13 与 CUDA 用户态，
                      把 triton/ 与 triton-*.dist-info/ 用 ditto 装进官方 Python 3.13 site-packages
                      （root:wheel），并清掉旧的 triton 树 / 旧 build-hash dist-info / 遗留 triton-sm75.pth；
                      再把 env.sh/smoke.py/uninstall.sh/VERSION 装到 site-packages/cuda_triton_runtime/；
                      最后以调用用户身份跑 smoke（Triton kernel + torch.compile，torch 可选、不校验构建号）
  uninstall.sh        只删 manifest 里的 triton 包条目和 cuda_triton_runtime/，不动 torch 2.16/2.8 与 CUDA 用户态
  env.sh              从自身位置推导 site-packages（不设 PYTHONPATH）；DYLD_LIBRARY_PATH 前置
                      $NVK_CUDA_USERLAND/lib（默认 /Library/SkyOneCode/cuda-sm75/lib）并保留已有路径；
                      TRITON_CACHE_DIR 默认 ~/Library/Caches/cuda-triton；固定 TRITON_BACKENDS_IN_TREE=1、
                      TRITON_DEFAULT_FP_FUSION=1（不关闭 Inductor 静态 CUDA 启动器）；
                      设置 TRITON_LIBCUDA_PATH / TRITON_NVK_LIBCUDA / TRITON_NVK_PTXJIT / TRITON_NVK_LIBJITLINK
  smoke.py            冒烟：Triton fp32 add kernel（必需）+ torch.compile CUDA 小函数（torch 存在时）
  SHA256SUMS          完整性钉死（install.sh 第一件事就是校验）
  VERSION             包版本档案（triton build id、torch 2.16.0 系列备注、cp313、sm_75、外部 userland）
  triton/             zip 内暂存目录：triton/（含 _C/libtriton.so、NVIDIA/AMD backend、ptxas shim）
                      + triton-*.dist-info/；install.sh 把这里的内容展平装进官方 site-packages
```

安装后的位置：

- **triton 包**：官方 Python 3.13 site-packages，例如
  `/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/triton`
  以及 `triton-3.9.0+git<build>.dist-info/`。
- **helper 脚本**：同目录下 `cuda_triton_runtime/`（`env.sh`、`smoke.py`、`uninstall.sh`、`VERSION`、
  `installed-site-packages.txt`）。
- **CUDA 用户态**：仍由 `/Library/SkyOneCode/cuda-sm75` 提供。

## 打包流程

```sh
sh scripts/build-wheel.sh            # 出 dist/triton-*.whl
sh scripts/unpack-wheel.sh           # 解包到 pyroot/
bash package/stage-triton.sh 3.9.0   # 生成 dist/cuda-triton-v3.9.0-x86_64/ 与 .zip/.sha256
sudo bash dist/cuda-triton-v3.9.0-x86_64/install.sh
```

## 已知限制

- 只支持单卡 sm_75（Turing），不覆盖 TMA / cluster / PDL 等 sm_90+ 特性。
- Inductor 静态 CUDA 启动器依赖的驱动 API（`cuPointerGetAttribute(DEVICE_POINTER)`、
  `cuLaunchKernelEx`、`cuCtxGetLimit/SetLimit`、`cuFuncSetCacheConfig` 与 `cuModuleLoadData`）
  需要 02 包较新的 `libcuda_nvk.dylib`；配合本包的 NVK CUDA 用户态即可直接使用默认配置。
- PTX 汇编由 ptxas shim 转给 userland 的 `ptxjit --arch=sm_75 <libnvJitLink>` 完成。