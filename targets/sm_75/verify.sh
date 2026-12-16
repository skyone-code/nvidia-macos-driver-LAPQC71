#!/bin/sh
# Re-run the sm_75 smoke tests against this install.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
. "$ROOT/env.sh"
export DYLD_LIBRARY_PATH="$ROOT/lib"
cd /tmp

# Each smoke binary must exit 0; counting PASS lines alone would hide a
# failing binary behind grep's status (a test that exits 1 used to pass).
run_smoke() {
    name=$1
    shift
    out="/tmp/nvk-verify-${name}.out.$$"
    err="/tmp/nvk-verify-${name}.err.$$"
    if ! "$@" >"$out" 2>"$err"; then
        cat "$out" >&2
        cat "$err" >&2
        rm -f "$out" "$err"
        echo "$name FAILED" >&2
        exit 1
    fi
    count=$(grep -c PASS "$out" || true)
    rm -f "$out" "$err"
    echo "$name PASS=$count"
}

probe=$("$ROOT/bin/vector_add" --probe) || { printf '%s\n' "$probe" >&2; echo "vector_add probe FAILED" >&2; exit 1; }
printf '%s\n' "$probe" | tail -3
run_smoke vector_add "$ROOT/bin/vector_add" "$ROOT/share/nvk-cuda/kernels/general/vector_add.sm_75.cubin"
run_smoke cublaslt "$ROOT/bin/cublaslt_matmul"
run_smoke gemm_ex "$ROOT/bin/gemm_ex"
run_smoke batched "$ROOT/bin/cublas_gemm_batched_ex"
