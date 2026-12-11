#!/bin/sh
# 通用内核重建脚本：把一个 kernels/cusolver/*.cu 编译成指定 SM 的 ptx + cubin。
#
# 为什么需要它：仓库自带的 17 个 rebuild-*.sh 都把 sm_86 写死（含 llc 的
# -mcpu 与输出文件名），而本机 GPU 是 GM107（SM75）。把 SM 提到参数里，
# 同一套 clang/llc/ptxjit 流程就能产出 sm_75 版本。
#
# 用法：
#   SM=75 ./rebuild-kernel.sh gesvdj
#   SM=75 ./rebuild-kernel.sh            # 不带参数 = 重建全部 .cu
#
# 环境变量（与原有脚本同名，Makefile 已经会传）：
#   CLANG / LLC / PTXJIT / NVJITLINK
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-}
LLC=${LLC:-}
# GeekAudio 工具链缺失时退回本机可用的 NVPTX 工具链（llvm19 + llc-shim）。
if [ -z "$CLANG" ]; then
    for candidate in "$TOOLCHAIN/clang" \
        "/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19/bin/clang-19"; do
        [ -x "$candidate" ] && { CLANG=$candidate; break; }
    done
fi
if [ -z "$LLC" ]; then
    for candidate in "$TOOLCHAIN/llc" \
        "$HOME/nvidia-macos/cuda-userland/sdk/bin/llc-shim"; do
        [ -x "$candidate" ] && { LLC=$candidate; break; }
    done
fi
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
SM=${SM:-75}

# 无后缀的临时 PTX 在 SM≠86 时加架构后缀，避免覆盖仓库里的 sm_86 参照产物。
if [ "$SM" = 86 ]; then PTXSUF=""; else PTXSUF=".sm_$SM"; fi

# SM75 最高可用 PTX ISA 是 7.1；SM80+ 才允许 8.0。
case "$SM" in
    75) PTXVER=71 ;;
    *)  PTXVER=80 ;;
esac

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    test -x "$tool" || { echo "missing executable: $tool" >&2; exit 1; }
done
test -f "$NVJITLINK" || { echo "missing nvJitLink library: $NVJITLINK" >&2; exit 1; }

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-kernel.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

build_one() {
    name=$1
    src="$SCRIPT_DIR/$name.cu"
    test -f "$src" || { echo "no such kernel: $src" >&2; return 1; }

    "$CLANG" --cuda-device-only --cuda-gpu-arch=sm_"$SM" -nocudainc -nocudalib \
        '-D__global__=__attribute__((global))' \
        '-D__shared__=__attribute__((shared))' \
        -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
        -O2 -ffp-contract=off -S -emit-llvm \
        "$src" -o "$TEMP_DIR/$name.ll"

    "$LLC" -march=nvptx64 -mcpu=sm_"$SM" -mattr=+ptx"$PTXVER" -O=2 \
        "$TEMP_DIR/$name.ll" -o "$TEMP_DIR/$name$PTXSUF.ptx"

    # 与原有脚本同样的健全性检查：设备端代码不允许外部调用/线程局部内存
    if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
        "$TEMP_DIR/$name$PTXSUF.ptx"; then
        echo "$name PTX unexpectedly has external calls or thread-local memory" >&2
        return 1
    fi

    "$PTXJIT" --arch=sm_"$SM" "$NVJITLINK" "$TEMP_DIR/$name$PTXSUF.ptx" "$TEMP_DIR/$name.sm_$SM.cubin"

    cp "$TEMP_DIR/$name$PTXSUF.ptx"            "$SCRIPT_DIR/$name.sm_$SM.ptx"
    cp "$TEMP_DIR/$name.sm_$SM.cubin"   "$SCRIPT_DIR/$name.sm_$SM.cubin"

    sm_flag=$(od -An -j48 -N1 -tx1 "$SCRIPT_DIR/$name.sm_$SM.cubin" | tr -d ' ')
    printf '%-24s ptx=%sB cubin=%sB sm=0x%s\n' "$name" \
        "$(stat -f%z "$SCRIPT_DIR/$name.sm_$SM.ptx")" \
        "$(stat -f%z "$SCRIPT_DIR/$name.sm_$SM.cubin")" "$sm_flag"
}

if [ "$#" -gt 0 ]; then
    for name in "$@"; do build_one "$name"; done
else
    for src in "$SCRIPT_DIR"/*.cu; do
        build_one "$(basename "$src" .cu)"
    done
fi
