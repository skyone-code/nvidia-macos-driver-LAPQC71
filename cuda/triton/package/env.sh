#!/bin/sh
# cuda-triton runtime environment (macOS x86_64 + NVK sm_75).
# Installed as <site-packages>/cuda_triton_runtime/env.sh; triton itself lives
# in the official Python 3.13 site-packages tree, so no PYTHONPATH is needed.
if [ -n "${BASH_SOURCE:-}" ]; then
  _ct_env="${BASH_SOURCE[0]}"
else
  _ct_env="$0"
fi
_site_packages=$(CDPATH= cd -- "$(dirname -- "$_ct_env")/.." && pwd)
unset _ct_env _site_packages

CUDA_USERLAND="${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"
if [ ! -f "$CUDA_USERLAND/lib/libcuda_nvk.dylib" ]; then
  echo "cuda-triton: CUDA userland not found at $CUDA_USERLAND;" \
       "install Hackintosh-cuda-userland-v*-sm75 first" >&2
fi

# Pin the dynamic loader to the shared CUDA userland.  DYLD_LIBRARY_PATH (not
# only FALLBACK) outranks any absolute LC_RPATH baked into runtime-compiled
# Triton launchers; keep pre-existing entries (e.g. cuda-torch's) behind it.
export DYLD_LIBRARY_PATH="$CUDA_USERLAND/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export DYLD_FALLBACK_LIBRARY_PATH="$CUDA_USERLAND/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"

# NVK CUDA compatibility layer for Triton's NVIDIA backend.
export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-$CUDA_USERLAND/lib}"
export TRITON_NVK_LIBCUDA="${TRITON_NVK_LIBCUDA:-$CUDA_USERLAND/lib/libcuda_nvk.dylib}"
export TRITON_NVK_PTXJIT="${TRITON_NVK_PTXJIT:-$CUDA_USERLAND/lib/ptxjit}"
export TRITON_NVK_LIBJITLINK="${TRITON_NVK_LIBJITLINK:-${NVK_CUDA_NVJITLINK:-/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12}}"

# Per-user Triton cache; the package is not tied to any project directory.
export TRITON_HOME="${TRITON_HOME:-$HOME/Library/Caches/cuda-triton}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TRITON_HOME/cache}"
mkdir -p "$TRITON_CACHE_DIR" 2>/dev/null || true

# Fast in-tree backend discovery and explicit Triton 3.9 defaults.
export TRITON_BACKENDS_IN_TREE=1
export TRITON_DEFAULT_FP_FUSION=1

unset CUDA_USERLAND