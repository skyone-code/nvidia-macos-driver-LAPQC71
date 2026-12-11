#!/bin/sh
# 兼容包装：老脚本按这个名字调用。真正的实现在 compile-cu-ptx.sh，
# 架构由 SM 环境变量决定（缺省仍是 86，保持旧行为）。
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
exec env SM="${SM:-86}" "$here/compile-cu-ptx.sh" "$@"
