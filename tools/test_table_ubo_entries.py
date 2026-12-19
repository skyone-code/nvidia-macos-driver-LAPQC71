#!/usr/bin/env python3
"""The translated binding-640 table UBO must match NVMTL_TABLE_BYTES."""
import pathlib, re, sys
root = pathlib.Path(__file__).resolve().parent.parent
vk = (root / 'plugin/nvmtl_vk.c').read_text()
rs = (root / 'translator/wrapper/src/table_ubo.rs').read_text()
nbuf = int(re.search(r'#define\s+NVMTL_NBUF\s+(\d+)', vk).group(1))
ntex = int(re.search(r'#define\s+NVMTL_NTEX\s+(\d+)', vk).group(1))
expected = 2 * nbuf + ntex
got = int(re.search(r'pub\s+const\s+TABLE_ENTRIES:\s*u32\s*=\s*(\d+)\s*;', rs).group(1))
print(f'NVMTL_TABLE_BYTES entries={expected}, table_ubo.rs TABLE_ENTRIES={got}')
if got != expected:
    sys.exit(f'FAIL: TABLE_ENTRIES={got}, expected {expected}')
print('PASS')
