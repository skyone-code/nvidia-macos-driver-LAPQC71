# Hackintosh-cuda llama (llama.cpp inference over the shared CUDA userland)
# usage: source <package>/env.sh
ENV_FILE="${BASH_SOURCE[0]:-$0}"
NVK_CUDA_ROOT="$(cd "$(dirname "$ENV_FILE")" && pwd -P)"
export NVK_CUDA_ROOT
# CUDA libs (libcuda / libcudart / libcublas / libcublasLt / ...) come from the
# separate Hackintosh-cuda-userland package installed at /Library/SkyOneCode/cuda-sm75.
# Override NVK_CUDA_USERLAND only to test a staged tree.
CUDA_USERLAND="${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"
export DYLD_LIBRARY_PATH="$NVK_CUDA_ROOT/bin:$CUDA_USERLAND/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export PATH="$NVK_CUDA_ROOT/bin:$CUDA_USERLAND/bin${PATH:+:$PATH}"
# nvJitLink has no macOS build; the Linux .so is loaded through ptxjit's ELF loader.
export NVK_CUDA_NVJITLINK="/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"

# llama.cpp 必备（多后端注册时默认设备选择不可靠，必须显式指定）：
# - GGML_CUDA_PDL=0：CUDA 后端在任何 -ngl 下都会探测 PDL，sm_75 上报错，必须关闭。
# - LLAMA_ARG_DEVICE=CUDA0：CUDA+Metal+BLAS 同时注册时 auto-placement 可能把权重留在 CPU。
export GGML_CUDA_PDL=0
export LLAMA_ARG_DEVICE=CUDA0
