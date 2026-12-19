#!/usr/bin/env python3
"""Source guards for the 620 mapping-cache and VP8 payload-length fixes.
usage: test_nvencvt_620_fixes.py [repo root]"""
import pathlib, sys
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
rm = (root / 'vendor/nvenc/src/rm.c').read_text()
rmh = (root / 'vendor/nvenc/src/rm.h').read_text()
chan = (root / 'vendor/nvenc/src/channel.c').read_text()
vp8 = (root / 'vendor/nvenc/src/vp8dec.c').read_text()
dec = (root / 'vendor/nvenc/vt/nvencvt_dec.c').read_text()
fails = 0
def check(name, ok):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name)
    fails += 0 if ok else 1
check('rm.c no longer reads the removed OS33 caching type', '#define NVOS33_FLAGS_CACHING_TYPE' not in rm and '_FLAGS, _CACHING_TYPE' not in rm)
check('rm_map_cpu separates registers from vidmem', 'bool sysmem, bool registers, RmConn *conn' in rmh and 'bool sysmem, bool registers, RmConn *conn' in rm)
check('vidmem is write-combined unless it is the register page', 'const bool wc = !sysmem && !registers;' in rm)
check('memory mappings pass registers=false', 'rm_map_cpu(rm, rm->device, m->hPhys, size, sysmem, false, &m->map, &m->cpu)' in rm)
check('the doorbell page passes registers=true', 'rm_map_cpu(rm, rm->subdevice, c->hUsermode, 4096, false, true, &c->usermodeMap, &um)' in chan)
i = vp8.find('if (len < off || len - off > d->bs.size)')
j = vp8.find('memcpy(d->bs.cpu, buf + off, len - off);')
check('VP8 checks the payload fits d->bs before memcpy', i >= 0 and j > i and vp8.find('memcpy(d->bs.cpu, buf + off, len - off);', i) > i)
check('VP8 registers on Turing TU10x/TU116 and TU117 (same NVDEC 0xc4b0)', 'gNvencvtGpu == 5 || gNvencvtGpu == 2' in dec)
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)