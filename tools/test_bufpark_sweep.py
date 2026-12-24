#!/usr/bin/env python3
"""The buffer park returns idle Private VRAM even when the process stays alive and no new buffer is parked.
A destroyed MTLBuffer is parked until the same size is created again; the 5 s age was only checked on the next park,
so WindowServer or a browser GPU helper kept hundreds of MB of VRAM after every app closed until it exited.
Read from plugin/nvmtl_vk.c: parking arms a timer, the timer sweeps idle entries and re-arms while any remain."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
src = (root / 'plugin/nvmtl_vk.c').read_text()


def problems(s):
    out = []
    if '#define NVMTL_BUFPARK_SWEEP_NS' not in s:
        out.append('the periodic sweep interval is not defined')
    start = s.find('static void bpark_sweep_due(void)\n{')
    if start < 0:
        return out + ['bpark_sweep_due is missing']
    end = s.find('\nstatic int nvmtl_vk_buffer_create_body', start)
    body = s[start:end] if end > start else ''
    if 'now - g_bpark[k].parked_ns >= NVMTL_BUFPARK_AGE_NS' not in body:
        out.append('the sweep does not check the parked age')
    if 'g_bpark_bytes -= g_bpark[k].alloc' not in body or 'g_bpark_n = w' not in body:
        out.append('the sweep does not remove expired entries from the park')
    if 'if (g_bpark_n) bpark_arm_sweep();' not in body:
        out.append('the sweep does not re-arm while buffers remain')
    if 'for (unsigned k = 0; k < nev; k++) bpark_free(&ev[k]);' not in body:
        out.append('expired buffers are not freed')
    r = s.find('void nvmtl_vk_buffer_retire(nvk_buffer *b)')
    retire = s[r:r + 2600] if r >= 0 else ''
    lock = retire.find('pthread_mutex_lock(&g_bpark_lock);')
    arm = retire.find('if (g_bpark_n == 1) bpark_arm_sweep();')
    unlock = retire.find('pthread_mutex_unlock(&g_bpark_lock);', max(lock, 0))
    if lock < 0 or arm < 0 or not (lock < arm < unlock):
        out.append('parking a buffer does not arm the sweep before releasing the lock')
    a = s.find('static void bpark_arm_sweep(void)')
    if a < 0 or 'dispatch_after(' not in s[a:s.find('static void bpark_sweep_due(void)\n{', a)]:
        out.append('the sweep is not scheduled with a timer')
    return out


bad = problems(src)
ctl = problems(src.replace('    if (g_bpark_n == 1) bpark_arm_sweep();\n', ''))
if bad:
    print('FAIL:', *bad, sep='\n  '); sys.exit(1)
if not ctl:
    print('FAIL: the control (park without arming the sweep) passed'); sys.exit(1)
print('PASS: parked buffers are swept after NVMTL_BUFPARK_AGE_NS while the process lives; control without the timer fails:', ctl[0])
