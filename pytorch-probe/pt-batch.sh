#!/bin/bash
# 抽样编译 PyTorch 的 aten CUDA 源文件，统计通过率（v2：统一走 pt_build）
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/ptflags.sh"
cd "$PT/aten/src/ATen/native/cuda" || exit 1
OUT=${OUT:-/tmp/ptbatch}
mkdir -p "$OUT"
: > "$OUT/summary.txt"
N=${N:-36}

ALL=( $(ls *.cu) )
total=${#ALL[@]}
STRIDE=$(( total / N )); [ "$STRIDE" -lt 1 ] && STRIDE=1

pass=0; fail=0; n=0
for ((i=0; i<total; i+=STRIDE)); do
  f=${ALL[$i]}
  [ $n -ge $N ] && break
  n=$((n+1))
  b=${f%.cu}
  if pt_build "$f" "$OUT/$b.ll" 2> "$OUT/$b.err"; then
    pass=$((pass+1))
    echo "PASS $f $(stat -f%z "$OUT/$b.ll") B" >> "$OUT/summary.txt"
    st=PASS
  else
    fail=$((fail+1))
    first=$(grep -m1 "error:" "$OUT/$b.err" | cut -c1-150)
    echo "FAIL $f :: $first" >> "$OUT/summary.txt"
    st=FAIL
  fi
  printf "[%d] %-44s %s\n" "$n" "$f" "$st"
done

echo "=========================="
echo "抽样 $n 个：PASS=$pass FAIL=$fail"
echo "失败清单:"; grep "^FAIL" "$OUT/summary.txt" | cut -c1-170
