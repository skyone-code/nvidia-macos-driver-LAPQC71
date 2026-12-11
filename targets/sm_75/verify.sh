#!/bin/sh
# Re-run the sm_75 smoke tests against this install.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
. "$ROOT/env.sh"
export DYLD_LIBRARY_PATH="$ROOT/lib"
cd /tmp
"$ROOT/bin/vector_add" --probe | tail -3
"$ROOT/bin/vector_add" "$ROOT/share/nvk-cuda/kernels/general/vector_add.sm_75.cubin" | grep -c PASS | sed 's/^/vector_add PASS=/'
"$ROOT/bin/cublaslt_matmul" | grep -c PASS | sed 's/^/cublaslt PASS=/'
"$ROOT/bin/gemm_ex" | grep -c PASS | sed 's/^/gemm_ex PASS=/'
"$ROOT/bin/cublas_gemm_batched_ex" | grep -c PASS | sed 's/^/batched PASS=/'
