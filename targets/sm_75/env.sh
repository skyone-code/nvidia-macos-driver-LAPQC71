# NVK-CUDA (Hackintosh-cuda) sm_75 userland
# usage: source ~/nvidia-macos/runtime/sm75/env.sh
NVK_CUDA_ROOT="$HOME/nvidia-macos/runtime/sm75"
export NVK_CUDA_ROOT
export DYLD_LIBRARY_PATH="$NVK_CUDA_ROOT/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export PATH="$NVK_CUDA_ROOT/bin${PATH:+:$PATH}"
# nvJitLink has no macOS build; the Linux .so is loaded through ptxjit's ELF loader.
# 3.4.3+: the blob lives under /Library/SkyOneCode (was ~/Library/Caches/GeekAudio/NVK-CUDA).
export NVK_CUDA_NVJITLINK="/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"

# llama.cpp 必备（多后端注册时默认设备选择不可靠，必须显式指定）：
# - GGML_CUDA_PDL=0：CUDA 后端在任何 -ngl 下都会探测 PDL，sm_75 上报错，必须关闭。
# - LLAMA_ARG_DEVICE=CUDA0：CUDA+Metal+BLAS 同时注册时 auto-placement 可能把权重留在
#   CPU（Qwen3-8B 14.9 t/s）；锁 CUDA0 后 694.77 pp256 / 36.81 tg32 t/s。
# PDL 只能通过环境变量关闭（llama-cli 无 --pdl 参数）；-dev 也可用命令行 -dev CUDA0。
export GGML_CUDA_PDL=0
export LLAMA_ARG_DEVICE=CUDA0
