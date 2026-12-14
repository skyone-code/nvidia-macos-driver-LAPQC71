# Hackintosh-cuda llama (b12921) — llama.cpp on sm_75 over the shared CUDA userland

llama.cpp 全套（llama-bench / llama-cli / llama-completion / llama-server / llama-perplexity +
libggml* / libllama* / libmtmd* dylib）。**不再自带 CUDA 用户态**：CUDA 库（13 库 + 冒烟 + cubin）
统一由单独的 `Hackintosh-cuda-userland-*-sm75` 包提供，安装在 `/Library/SkyOneCode/cuda-sm75`。

## 安装

先决条件：驱动已装、`Hackintosh-cuda-userland-v*-sm75` 已装（`/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib` 存在）。
安装器会检查该目录，缺失即停止并提示。

```sh
sudo bash install.sh
```

安装到 `/Library/SkyOneCode/hackintosh-cuda-sm75`（root:wheel）；安装前全量 SHA256SUMS 自校验，
装完用共享用户态的 `vector_add` 做 GPU 冒烟。

## 布局（安装后）

```
/Library/SkyOneCode/hackintosh-cuda-sm75/
├── env.sh          设 NVK_CUDA_ROOT、DYLD_LIBRARY_PATH（自身 bin + /Library/SkyOneCode/cuda-sm75/lib）、
│                   PATH、NVK_CUDA_NVJITLINK、GGML_CUDA_PDL=0、LLAMA_ARG_DEVICE=CUDA0
├── llama-infer     对话启动器（默认 -cnv --jinja）
├── bin/            llama-* 可执行 + libggml* / libllama* / libmtmd* dylib（不含任何 CUDA 库）
├── README.md / LICENSE / NOTICE / LICENSE.llama.cpp / uninstall.sh
```

CUDA 库不在本包内，由 `/Library/SkyOneCode/cuda-sm75/lib` 提供（env.sh / llama-infer 已接好）。

## 用法

```sh
source /Library/SkyOneCode/hackintosh-cuda-sm75/env.sh
llama-bench -m ~/models/Qwen3-8B-Q4_K_M.gguf -ngl 99
```

`GGML_CUDA_PDL=0` 与 `LLAMA_ARG_DEVICE=CUDA0` 由 env.sh 预设，sm_75 上必须。
卸载：`sudo bash /Library/SkyOneCode/hackintosh-cuda-sm75/uninstall.sh`（只删 llama 树，不碰共享用户态）。

---

## 打包模板说明（targets/hackintosh-cuda-zip/）

`targets/hackintosh-cuda-zip/` 是 `Hackintosh-cuda-llama-b<构建号>-sm75.zip` 的模板。
zip 内容 = llama 构建产物（bin/ 下 llama-* 与 libggml*/libllama*/libmtmd*，**无** CUDA 库、**无** share/kernels、
**无** verify.sh、**无** bin 下 4 个 CUDA 冒烟工具）+ 本目录五件套（install.sh / uninstall.sh / env.sh /
llama-infer / README.md）+ LICENSE / NOTICE / LICENSE.llama.cpp。

| 文件 | 用途 |
|---|---|
| `install.sh` | 安装器：SHA 自校验 → 检查 `/Library/SkyOneCode/cuda-sm75` 存在 → 装 `/Library/SkyOneCode/hackintosh-cuda-sm75` → 用共享用户态跑 GPU 冒烟；装完移除自身与 SHA256SUMS，保留 `uninstall.sh` |
| `uninstall.sh` | 只删 llama 树与 3.4.2 家目录旧位置，不碰共享用户态和驱动 |
| `env.sh` | 自定位：CUDA 库路径指向 `NVK_CUDA_USERLAND`（默认 `/Library/SkyOneCode/cuda-sm75`） |
| `llama-infer` | 启动器：DYLD_LIBRARY_PATH = 自身 bin + 共享用户态 lib |

装配清单（从上一轮 llama 全树裁掉 CUDA 部分即可，或从 llama.cpp 构建目录取）：
- 保留：`bin/{llama-*, libggml*, libllama*, libmtmd*}`、`llama-infer`、`env.sh`、`LICENSE`、`NOTICE`、`LICENSE.llama.cpp`
- 裁掉：`lib/`（全部 30 个 CUDA 库）、`share/`（kernels）、`verify.sh`、`bin/{vector_add,cublaslt_matmul,gemm_ex,cublas_gemm_batched_ex}`
- 换新：`install.sh` `uninstall.sh` `env.sh` `llama-infer` `README.md`
- 重算 SHA256SUMS、重打 zip
- **依赖闭包必查**：`for f in bin/*; do otool -L "$f"; done | grep @rpath` 列出的每个名字都必须能在包内 bin/ 或共享用户态 lib/ 找到。`libmtmd.1.dylib` 是 llama-cli / llama-server 的硬依赖（CMake 构建产物落在 `build-host/bin/`，stage 时容易漏）；缺它 `llama-cli` 会 dyld `Library not loaded: @rpath/libmtmd.1.dylib`。
- 非 CUDA 库的普通名（libmtmd.dylib / libmtmd.1.dylib）必须是指向版本文件（libmtmd.1.1.0.dylib）的**软链**——`cp -p` 会解引用成三份副本，要用 `ln -s` 重建。
