#!/usr/bin/env python3
"""The Screen Sharing host sets the encoder's ProfileLevel to HEVC_Main444_AutoLevel before it will offer high-performance
mode. NVEncVT lists HEVC Main 4:4:4 and Main 4:4:4 10 by default; NVMTL_NVENC_HEVC_444=0 (or NVENCVT_HEVC_444=0 in /usr/local/etc/nvencvt.conf) opts out.
Source checks (the build and export comparison are done by build/build_nvencvt.sh).

usage: test_nvencvt_hevc444.py"""
import pathlib, sys

root = pathlib.Path(__file__).resolve().parents[1]
src = (root / 'vendor/nvenc/vt/nvencvt.c').read_text()
fails = 0


def check(name, ok):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name)
    fails += 0 if ok else 1


check('the profile strings are the ones macOS spells', 'CFSTR("HEVC_Main444_AutoLevel")' in src and 'CFSTR("HEVC_Main44410_AutoLevel")' in src)
check('the profiles are listed when the 4:4:4 gate is on', 'if (hevc444_enabled()) { CFArrayAppendValue(v, NV_PROFILE_MAIN444)' in src
      and 'e[0] == \'1\' && !e[1]' in src)
fn_start = src.index('static bool hevc444_enabled(void)')
fn = src[fn_start:src.index('static CFArrayRef profiles', fn_start)]
check('the default is on when neither override is set', 'return true;' in fn and fn.count('getenv(') == 2)
check('NVMTL_NVENC_HEVC_444=0 opts out, and the config-file name NVENCVT_HEVC_444=0 does too',
      'if (getenv("NVMTL_NVENC_HEVC_444")) return env_is_1("NVMTL_NVENC_HEVC_444");' in fn
      and 'if (getenv("NVENCVT_HEVC_444")) return env_is_1("NVENCVT_HEVC_444");' in fn
      and '"NVENCVT_", 8' in src and 'conf' in src)
check('naming the profile selects 4:4:4 input formats only, so VideoToolbox converts anything else', 'if (s->want444 && !s->av1) {' in src
      and src.count('kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange') >= 3)
check('the 10-bit 4:4:4 profile selects 10-bit', 'bool ten = NV13(CFEqual(v, kVTProfileLevel_HEVC_Main10_AutoLevel), false) || CFEqual(v, NV_PROFILE_MAIN44410);' in src)
check('the profile reads back as the one asked for', 'ProfileLevel) && s->hevc && s->want444) v = CFRetain(s->ten ? NV_PROFILE_MAIN44410 : NV_PROFILE_MAIN444)' in src)
check('a frame that is not 4:4:4 under a 4:4:4 profile is refused', '(s->want444 && !s->c444) ||' in src)
sys.exit(1 if fails else 0)
