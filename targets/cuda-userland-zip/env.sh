# Hackintosh-cuda userland (NVK-CUDA sm_75) — self-locating; source this file.
# Installed at /Library/SkyOneCode/cuda-sm75 (root:wheel).
# Consumer packages (llama / pytorch / ...) resolve their CUDA libs from $NVK_CUDA_ROOT/lib.
ENV_FILE="${BASH_SOURCE[0]:-$0}"
NVK_CUDA_ROOT="$(cd "$(dirname "$ENV_FILE")" && pwd -P)"
export NVK_CUDA_ROOT
export DYLD_LIBRARY_PATH="$NVK_CUDA_ROOT/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export PATH="$NVK_CUDA_ROOT/bin${PATH:+:$PATH}"
# nvJitLink has no macOS build; the Linux .so is loaded through ptxjit's ELF loader.
export NVK_CUDA_NVJITLINK="/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
