# Hackintosh-cuda — CUDA userspace for macOS x86-64 (sm_75)

[简体中文](README.zh-CN.md)

Hackintosh-cuda implements the CUDA userspace for Intel x86-64 macOS on top of
the open NVIDIA macOS driver and an NVK renderer. No NVIDIA proprietary kernel
or user-space components are involved. The suite covers the CUDA Runtime and
Driver APIs, cuBLAS/cuBLASLt, cuFFT, cuRAND, cuDNN, cuSPARSE, cuSOLVER,
cuPTI, NVRTC/NVVM and nvJitLink, including runtime CUDA C compilation and PTX
JIT loading.

Development and acceptance run on Turing TU104 (`sm_75` — the default
`KERNEL_SM`); `sm_86` remains the upstream prototype reference. Two
applications are validated end to end on real hardware:

- **llama.cpp local inference** — shipped as the Hackintosh-cuda pack. See the
  [installation guide](inference/README.md) and
  [supported configurations](INFERENCE-COMPATIBILITY.md).
- **PyTorch 2.8** — build recipes, patches and the acceptance suite
  (linalg 22/22, cross-dtype elementwise 11/11) live in
  [cuda/pytorch](pytorch/README.md); background notes are in
  [experiments](experiments/README.md).

Training and fine-tuning are outside the development and release scope. Earlier
framework ports, gradient tests, and general SDK probes are kept in
[experimental records](experiments/README.md).

## Requirements

- Intel x86-64 macOS and Xcode Command Line Tools.
- A working [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
  and an NVK renderer exposing an NVIDIA compute queue, buffer device addresses,
  and `VK_NVX_binary_import`. Use the compatibility list to identify the tested board and OS.
- Khronos Vulkan-Headers. Set `VULKAN_HEADERS` to the checkout's `include`
  directory. The default is `~/Vulkan-Headers/include`.

The SDK loads its bundled `renderer/libvulkan_nouveau.dylib` when present.
Otherwise, it uses `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. Set
`CUDA_VK_ICD_LIBRARY` to select a renderer for one process. The
[renderer patch](renderer/nvk-module-globals.patch) provides device globals
and generalizes the CB0 generic shared/local address windows to pre-Blackwell
targets (`sm_75..sm_89`): every launch fills `c[0x0][0x18]`/`c[0x0][0x20]`;
left at zero, any generic access to `__shared__` or `.local` hangs the
submission. Hopper (`sm_90`) keeps its own window setup.

## Build and smoke-test

From the repository root, build the vector probe and check Driver loading and
execution on the validated sm_75 configuration:

```sh
make -C cuda OUT=build-sm75        # KERNEL_SM defaults to 75
cuda/build-sm75/vector_add --probe
cuda/build-sm75/vector_add cuda/kernels/vector_add.sm_75.cubin
cuda/build-sm75/vector_add --memory cuda/kernels/vector_add.sm_75.cubin
```

The build directory defaults to `cuda/build`. The checked-in cubins keep the
tests independent of the NVIDIA compiler; `cuda/kernels/` carries `sm_75`,
`sm_86` and `sm_89` images for the probes that need them. For another
architecture, follow the [GPU porting guide](GPU-PORTING.md) and use a
matching device image.

The shipped library set and on-disk layout (13 libraries, the `nvrtc_compile`
and `ptxjit` workers, probe binaries, kernel images, `verify.sh`) are
described in [targets/sm_75/README.md](../targets/sm_75/README.md).

When changing inference or math behavior, verify
[device globals](tests/device_globals/README.md) and the
[llama.cpp CUDA backend](tests/ggml-graph/README.md) as applicable.
The [API acceptance checks](COMPATIBILITY.md) describe the GPU evidence to retain.

## Compile CUDA C at runtime

The runtime compiler is a three-part chain: the `libnvrtc_nvk` shim talks to a
`nvrtc_compile` worker that embeds and runs the official NVIDIA NVRTC 12.9.86.
**The worker ships beside the library** — `libnvrtc_nvk.dylib` resolves it in
its own real-path directory, so a pack without `nvrtc_compile` (and without
`ptxjit` beside `libcuda`) fails the first runtime compile with
`INTERNAL_ERROR`. The current release trees already carry both.

`bin/cache-nvrtc` (assembled by `package-sdk.sh` from
`kernels/cache-nvrtc.py`) prepares the vendor compiler inputs; offline use
`bin/cache-nvrtc --wheel /path/to/wheel.whl`. PTX loading needs the separately
cached nvJitLink, filled by `bin/cache-nvjitlink`. Caches live under
`~/Library/Caches/GeekAudio/NVK-CUDA/` and can be relocated with absolute
paths via `NVK_CUDA_LIBNVRTC`, `NVK_CUDA_NVRTC_BUILTINS` and
`NVK_CUDA_NVJITLINK`.

Call `nvrtcGetSupportedArchs` to check the compiler's architecture list. Pass
`--gpu-architecture=sm_75` to `nvrtcCompileProgram`, then use
`nvrtcGetCUBINSize` and `nvrtcGetCUBIN` to retrieve the native image. For
PTX, pass the virtual target `compute_75` and use `nvrtcGetPTXSize` and
`nvrtcGetPTX`; PTX is forward-compatible only, so a `compute_86` image cannot
JIT down to sm_75. Compiler output and GPU execution are verified separately.

## Test suite

- NVRTC end to end (SASS + PTX JIT path, `--flow-callback`):
  `make OUT=build-sm75 test-nvrtc-compile-run`
- [Device globals](tests/device_globals/README.md) and
  [llama.cpp graph](tests/ggml-graph/README.md) probes.
- PyTorch acceptance: `cuda/pytorch/tests/run-all.sh` —
  linalg 22/22 (incl. slogdet/pinv), cross-dtype elementwise 11/11,
  NVRTC jiterator chain.
- cuDNN convolution / cuFFT fast paths: see the
  [2026-12-21 adaptation record](../docs/CUDA-CONV-FFT-FASTPATH-2026-12-21.md)
  for cubin build flags, small transposed-conv fallback and benchmark results.

## Build a release

- `targets/sm_75/` is the shipped SDK tree: the 13 libraries with compatibility
  symlinks, workers, probe binaries, `sm_75` kernel images, a self-locating
  `env.sh`, `verify.sh` and `SHA256SUMS`.
- `targets/hackintosh-cuda-zip/` is the AI add-on pack installer template:
  `sudo install` to `/Library/SkyOneCode/hackintosh-cuda-sm75`, ships its own
  `uninstall.sh` and self-locating `env.sh`.
- [inference/package.sh](inference/package.sh) cuts the llama.cpp inference
  release; its inputs and `VERSION` fields are described in the
  [llama.cpp build and verification guide](tests/ggml-graph/README.md).
- `package-sdk.sh` assembles the developer SDK used as a build and regression
  input. Its experimental recipes are indexed in the
  [developer regression record](experiments/SDK-REGRESSION.txt).

Validate every extracted archive with its checksums and run a full model (or
the PyTorch suite) on real hardware before publishing.
