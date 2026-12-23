#!/usr/bin/env python3
"""VideoToolbox macOS 26 VBR/VBV rate-control properties on NVEncVT.

Source checks plus an instance probe that sets, reads back and checks the conflict rules for VariableBitRate, VBVMaxBitRate,
VBVBufferDuration and VBVInitialDelayPercentage. Needs a Mac with a compiler, the WebKit SPI headers and the library:
usage: test_nvencvt_ratecontrol.py <libnvencvt.dylib> <dir with CMBaseObjectSPI.h> [arch]   (arch default x86_64)
With no arguments it checks the source only."""
import pathlib, platform, shutil, subprocess, sys, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
src = (root / 'vendor/nvenc/vt/nvencvt.c').read_text()
enc = (root / 'vendor/nvenc/src/enc.c').read_text()
enc_h = (root / 'vendor/nvenc/src/enc.h').read_text()
fails = 0


def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    fails += 0 if ok else 1


check('the four macOS 26 rate-control keys are listed with the 26.0 floor',
      all(f'NV_SET(26_0, 26.0, d, kVTCompressionPropertyKey_{k}, num)' in src
          for k in ('VariableBitRate', 'VBVMaxBitRate', 'VBVBufferDuration', 'VBVInitialDelayPercentage')))
check('the four keys are handled in setProperty',
      all(f'NV_IS(26_0, 26.0, key, kVTCompressionPropertyKey_{k})' in src
          for k in ('VariableBitRate', 'VBVMaxBitRate', 'VBVBufferDuration', 'VBVInitialDelayPercentage')))
check('the four keys are readable back', src.count('NV_IS(26_0, 26.0, key, kVTCompressionPropertyKey_VariableBitRate)') >= 2
      and src.count('NV_IS(26_0, 26.0, key, kVTCompressionPropertyKey_VBVMaxBitRate)') >= 2
      and src.count('NV_IS(26_0, 26.0, key, kVTCompressionPropertyKey_VBVBufferDuration)') >= 2
      and src.count('NV_IS(26_0, 26.0, key, kVTCompressionPropertyKey_VBVInitialDelayPercentage)') >= 2)
check('VariableBitRate maps to VBR rate control', 'c.rc_mode = s->vbr ? 17 : 18' in src and 's->vbr ? (s->hasVbvMax ? s->vbvMax : s->bitrate) : s->bitrate' in src)
check('VBVBufferDuration maps to vbv_bits from the peak rate', '(double)c.max_bitrate * s->vbvDur' in src)
check('VBVInitialDelayPercentage reaches EncConfig', 'c.vbv_init_set = true; c.vbv_init_pct' in src and 'bool vbv_init_set;' in enc_h
      and 'e->cfg.vbv_init_set ? e->cfg.vbv_init_pct / 100.0 : 0.5' in enc)
check('conflicts return kVTParameterErr', src.count('st = kVTParameterErr') >= 8)

if len(sys.argv) >= 3 and platform.system() == 'Darwin' and shutil.which('clang'):
    lib, hdr = sys.argv[1], sys.argv[2]
    arch = sys.argv[3] if len(sys.argv) > 3 else 'x86_64'
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(['clang', '-arch', arch, '-mmacosx-version-min=15.0', '-Wno-unguarded-availability-new',
                            '-I', hdr, '-o', d + '/probe', str(root / 'tools/nvencvt_ratecontrol_probe.c'),
                            '-framework', 'VideoToolbox', '-framework', 'CoreMedia', '-framework', 'CoreFoundation'],
                           capture_output=True, text=True)
        check('the rate-control probe builds', r.returncode == 0, r.stderr.strip()[-300:])
        if r.returncode == 0:
            cmd = ['arch', f'-{arch}', d + '/probe', lib] if arch != platform.machine() else [d + '/probe', lib]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            print(r.stdout.rstrip())
            check('the rate-control probe passes', r.returncode == 0 and 'FAIL' not in r.stdout, r.stderr.strip()[-300:])
        re = subprocess.run(['clang', '-arch', arch, '-mmacosx-version-min=15.0', '-Wno-unguarded-availability-new', '-fobjc-arc',
                             '-o', d + '/encprobe', str(root / 'tools/vt-codec-probe/vt_ratecontrol_probe.m'),
                             '-framework', 'Foundation', '-framework', 'VideoToolbox', '-framework', 'CoreMedia', '-framework', 'CoreVideo'],
                            capture_output=True, text=True)
        check('the VBR encode probe builds', re.returncode == 0, re.stderr.strip()[-300:])
        if re.returncode == 0:
            cmd = ['arch', f'-{arch}', d + '/encprobe', lib] if arch != platform.machine() else [d + '/encprobe', lib]
            re = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            print(re.stdout.rstrip())
            check('the VBR encode probe passes', re.returncode == 0 and '=== PASS ===' in re.stdout, re.stderr.strip()[-300:])
else:
    print('skip: instance checks need a library, the SPI headers and a Mac')

print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
