#!/usr/bin/env python3
"""Integer scaling (nvfbintscale=1, live debug.nvrmfb_intscale).

For every native-raster refresh rate, the framebuffer offers the exact 1/N desktops (N = 2, 3, 4) whose width and height
both divide the raster. Each desktop pixel then maps to an N x N block on the panel. The generated method and
dtSurfaceSize() are lifted out of nvrm-fb.cpp and compiled against a small stand-in; the source checks pin the mode-list
wiring and the live switch. The control is a driver that only scales non-integrally (or not at all)."""
import importlib.util, pathlib, subprocess, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
source = (root / 'kexts/NVRMFB/fb/nvrm-fb.cpp').read_text()

def check(src):
    missing = []
    for need in [
        'SYSCTL_PROC(_debug, OID_AUTO, nvrmfb_intscale,',
        'sysctl_register_oid(&sysctl__debug_nvrmfb_intscale);',
        'gIntScale = PE_parse_boot_argn("nvfbintscale", &v, sizeof v) ? 1 : 0;',
        'unsigned NVRMNVDAFramebuffer::addIntegerScaleModes(unsigned n)',
        'n = addIntegerScaleModes(n);   // must be in the first list macOS reads, or it is never shown',
        'n = addIntegerScaleModes(n);   // before DSR\'s larger desktops; stable IDs keep the selection across rebuilds',
        'if (which == 3) { fNDT = 0; fNewIdOnce = 0; }   // rebuild the mode list with/without the integer-scaled desktops',
        'if (d->horizontalScaled && d->verticalScaled && !(d->scalerFlags & kIOScaleRotateFlags)) {',
        '*w = d->horizontalScaled; *h = d->verticalScaled;',
        'b.detailedTimingModeID = 0x50000u | (factor << 12) | hz;',
    ]:
        if need not in src: missing.append(need)
    if src.count('PE_parse_boot_argn("nvfbintscale"') != 1: missing.append('nvfbintscale parsed once')
    gdc = src[src.index('IOItemCount getDisplayModeCount()'):src.index('IOReturn getDisplayModes(')]
    if 'addKmsRefreshModes' not in gdc or 'addIntegerScaleModes' not in gdc:
        missing.append('integer modes must be added to the first list macOS reads')
    return missing

missing = check(source)
assert not missing, 'integer scaling wiring incomplete: %r' % missing
assert check(source.replace('*w = d->horizontalScaled; *h = d->verticalScaled;', '*w = d->horizontalActive; *h = d->verticalActive;', 1)), 'checker misses raster-sized surface for scaled modes'

start = source.index('unsigned NVRMNVDAFramebuffer::addIntegerScaleModes(')
method = source[start:source.index('\n}\n', start) + 3]
ds = source.index('void NVRMNVDAFramebuffer::dtSurfaceSize(')
dt_size = source[ds:source.index('\n}\n', ds) + 3]
fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
using UInt32 = uint32_t; using NvU32 = uint32_t; using NvU64 = uint64_t; using UInt64 = uint64_t;
enum { kIOScaleRotateFlags = 0x000000f0 };
#define FBLOG(...) ((void)0)
#include "nvrm-fb-safety.h"
struct IODetailedTimingInformationV2 {
    UInt64 pixelClock = 0;
    NvU32 horizontalActive = 0, verticalActive = 0, horizontalScaled = 0, verticalScaled = 0;
    NvU32 horizontalBlanking = 0, verticalBlanking = 0;
    NvU32 detailedTimingModeID = 0, scalerFlags = 0;
};
static int gIntScale = 1;
struct NVRMNVDAFramebuffer {
    unsigned fIndex = 0, fBootW = 0, fBootH = 0, fPitchAlign = 256;
    NvU64 fMemBytes = 0;
    IODetailedTimingInformationV2 fDT[32];
    unsigned addIntegerScaleModes(unsigned n);
    static void dtSurfaceSize(const IODetailedTimingInformationV2 *d, NvU32 *w, NvU32 *h);
};
''' + method + '\n' + dt_size + r'''
static IODetailedTimingInformationV2 unscaled(unsigned w, unsigned h, unsigned hz) {
    IODetailedTimingInformationV2 d;
    d.horizontalActive = w; d.verticalActive = h; d.horizontalBlanking = 160; d.verticalBlanking = 132;
    d.pixelClock = (UInt64)(w + 160) * (h + 132) * hz;
    return d;
}
int main() {
    unsigned w = 0, h = 0;
    assert(nvrmIntegerScaleSize(3840, 2160, 2, &w, &h) && w == 1920 && h == 1080);
    assert(nvrmIntegerScaleSize(3840, 2160, 3, &w, &h) && w == 1280 && h == 720);
    assert(nvrmIntegerScaleSize(3840, 2160, 4, &w, &h) && w == 960 && h == 540);
    assert(!nvrmIntegerScaleSize(3840, 2160, 1, &w, &h) && !nvrmIntegerScaleSize(3840, 2160, 5, &w, &h));
    assert(!nvrmIntegerScaleSize(2560, 1600, 3, &w, &h));          // 3 does not divide both axes
    assert(nvrmIntegerScaleSize(2560, 1600, 2, &w, &h) && w == 1280 && h == 800);
    assert(nvrmIntegerScaleSize(2560, 1600, 4, &w, &h) && w == 640 && h == 400);
    assert(!nvrmIntegerScaleSize(480, 270, 2, &w, &h));            // 240x135 is too small to offer
    assert(nvrmIntegerScaleSize(640, 360, 2, &w, &h) && w == 320 && h == 180);

    // 4K60: exactly three integer-scaled desktops, stable IDs in the 0x5xxxx range, idempotent on a second pass
    NVRMNVDAFramebuffer g; g.fBootW = 3840; g.fBootH = 2160; g.fMemBytes = 64ULL << 20;
    g.fDT[0] = unscaled(3840, 2160, 60);
    unsigned n = g.addIntegerScaleModes(1);
    assert(n == 4);
    const unsigned expW[3] = { 1920, 1280, 960 }, expH[3] = { 1080, 720, 540 };
    for (unsigned k = 0; k < 3; k++) {
        const auto &d = g.fDT[1 + k];
        assert(d.horizontalActive == 3840 && d.verticalActive == 2160);
        assert(d.horizontalScaled == expW[k] && d.verticalScaled == expH[k]);
        assert(d.detailedTimingModeID == (0x50000u | ((k + 2) << 12) | 60));
        assert(!(d.scalerFlags & kIOScaleRotateFlags));
    }
    assert(g.addIntegerScaleModes(n) == n);                       // already listed: nothing added twice

    // an existing same-size 2x mode is not duplicated; only the remaining factors are added
    NVRMNVDAFramebuffer d; d.fBootW = 3840; d.fBootH = 2160; d.fMemBytes = 64ULL << 20;
    d.fDT[0] = unscaled(3840, 2160, 60); d.fDT[1] = d.fDT[0];
    d.fDT[1].horizontalScaled = 1920; d.fDT[1].verticalScaled = 1080;
    assert(d.addIntegerScaleModes(2) == 4);                        // adds 1280x720 and 960x540 only

    // 2560x1600 has no exact 1/3 desktop: only 1280x800 and 640x400
    NVRMNVDAFramebuffer p; p.fBootW = 2560; p.fBootH = 1600; p.fMemBytes = 64ULL << 20;
    p.fDT[0] = unscaled(2560, 1600, 60);
    assert(p.addIntegerScaleModes(1) == 3);
    assert(p.fDT[1].horizontalScaled == 1280 && p.fDT[2].horizontalScaled == 640);

    // 2.5 MB of scanout memory keeps only 960x540 (960*4 pitch * 540 = 2.07 MB); the two larger ones are refused
    NVRMNVDAFramebuffer t; t.fBootW = 3840; t.fBootH = 2160; t.fMemBytes = 2621440;
    t.fDT[0] = unscaled(3840, 2160, 60);
    assert(t.addIntegerScaleModes(1) == 2 && t.fDT[1].horizontalScaled == 960);

    gIntScale = 0;
    NVRMNVDAFramebuffer off; off.fBootW = 3840; off.fBootH = 2160; off.fMemBytes = 64ULL << 20;
    off.fDT[0] = unscaled(3840, 2160, 60);
    assert(off.addIntegerScaleModes(1) == 1);                     // switch off: nothing offered

    // dtSurfaceSize: the surface is the source desktop for a non-rotated scaled mode, the raster when rotated or unscaled
    IODetailedTimingInformationV2 m = unscaled(3840, 2160, 60);
    NVRMNVDAFramebuffer::dtSurfaceSize(&m, &w, &h); assert(w == 3840 && h == 2160);
    m.horizontalScaled = 1920; m.verticalScaled = 1080;
    NVRMNVDAFramebuffer::dtSurfaceSize(&m, &w, &h); assert(w == 1920 && h == 1080);
    m.scalerFlags = 0x10;                                          // kIOScaleRotate90
    NVRMNVDAFramebuffer::dtSurfaceSize(&m, &w, &h); assert(w == 3840 && h == 2160);
    puts("PASS: exact 1/N desktops only when both axes divide, stable 0x5xxxx IDs, dedup, memory cap, switch off, scaled surface size");
}
'''
with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory)
    (path / 'test.cpp').write_text(fixture)
    subprocess.run(['clang++', '-std=c++17', '-Wall', '-Werror', '-I', str(root / 'kexts/NVRMFB/fb'),
                    str(path / 'test.cpp'), '-o', str(path / 'test')], check=True)
    subprocess.run([str(path / 'test')], check=True)

spec = importlib.util.spec_from_file_location('nullmoth_settings', root / 'tools/nullmoth_settings.py')
ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)
assert ns.live_value(ns.BY_ID['intscale'], '1') == ('debug.nvrmfb_intscale', '1')
assert ns.live_value(ns.BY_ID['intscale'], None) == ('debug.nvrmfb_intscale', '0')
assert ns.normalize(ns.BY_ID['intscale'], 'on') == '1'
print('PASS: integer scaling has a boot-arg, live sysctl and settings-tool entry')
