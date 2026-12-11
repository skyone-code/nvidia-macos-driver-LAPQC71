#!/bin/sh
set -eu

NVK_TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-}
LLC=${LLC:-}
if [ -z "$CLANG" ]; then
    for c in "$NVK_TOOLCHAIN/clang" "/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang-19"; do
        [ -x "$c" ] && { CLANG=$c; break; }
    done
fi
if [ -z "$LLC" ]; then
    for c in "$NVK_TOOLCHAIN/llc" "$HOME/nvidia-macos/cuda-userland/sdk/bin/llc-shim"; do
        [ -x "$c" ] && { LLC=$c; break; }
    done
fi

SM=${SM:-86}
SM_HEX=$(printf '%02x' "$SM")
PTXVER=${PTXVER:-71}
if [ "$SM" = 75 ]; then PTXVER=71; fi   # SM75 的 PTX ISA 上限是 7.1
PTXVER_STR=$(printf '%s.%s' "${PTXVER%?}" "${PTXVER#?}")
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-batchnorm.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
case ${2:-inference} in
  inference) base=batchnorm_inference_f32; size=128 ;;
  training) base=batchnorm_training_f32; size=280; entry_suffix=_v4 ;;
  graph) base=batchnorm_graph_f32; size=128 ;;
  *) echo "expected inference, training or graph" >&2; exit 2 ;;
esac
"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_$SM -nocudainc -nocudalib \
  '-D__global__=__attribute__((global))' -include __clang_cuda_builtin_vars.h \
  -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm "$script_dir/$base.cu" -o "$tmp/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_$SM -mattr=+ptx$PTXVER -O=2 "$tmp/device.ll" -o "$tmp/$base$PTXSUF.ptx"
"$PTXJIT" --arch=sm_$SM "$NVJITLINK" "$tmp/$base$PTXSUF.ptx" "$tmp/$base.sm_$SM.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" --entry "nvk_cudnn_$base${entry_suffix:-}" --sm "$SM" \
  --parameter-size "$size" --ptx "$tmp/$base$PTXSUF.ptx" --cubin "$tmp/$base.sm_$SM.cubin"
if [ "$base" = batchnorm_inference_f32 ]; then
  for entry in nvk_cudnn_batchnorm_inference_f16_v1 nvk_cudnn_batchnorm_inference_bf16_v1; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
      --entry "$entry" --parameter-size "$size" \
      --ptx "$tmp/$base$PTXSUF.ptx" --cubin "$tmp/$base.sm_$SM.cubin"
  done
fi
if [ "$base" = batchnorm_training_f32 ]; then
  for entry in nvk_cudnn_batchnorm_training_f16_v1 nvk_cudnn_batchnorm_training_bf16_v1; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" --sm "$SM" \
      --entry "$entry" --parameter-size "$size" \
      --ptx "$tmp/$base$PTXSUF.ptx" --cubin "$tmp/$base.sm_$SM.cubin"
  done
fi
mkdir -p "$output_dir"
cp "$tmp/$base$PTXSUF.ptx" "$tmp/$base.sm_$SM.cubin" "$output_dir/"
