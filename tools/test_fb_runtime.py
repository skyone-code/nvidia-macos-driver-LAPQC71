#!/usr/bin/env python3
"""Runtime display switching (#28): HDR10, 10-bit scanout and variable refresh can change without a restart.

The boot arguments nvfbhdr / nvfb10bit / nvfbvrr still set the start-up default. After start they live in debug.nvrmfb_hdr,
debug.nvrmfb_tenbit and debug.nvrmfb_vrr; a write re-publishes the IOFBTimingRange and notifies IOGraphics so WindowServer
re-reads the modes. VRR is committed off before the support flag is withdrawn. tools/nullmoth_settings.py applies the live
sysctl on `set --apply` and still stores the boot argument for the next start. The control is a driver that only read the
boot line once, so every one of these switches required a restart."""
import importlib.util, pathlib

root = pathlib.Path(__file__).resolve().parents[1]
fb = (root / 'kexts/NVRMFB/fb/nvrm-fb.cpp').read_text()
tool_path = root / 'tools/nullmoth_settings.py'

def check(src):
    missing = []
    for need in [
        'SYSCTL_PROC(_debug, OID_AUTO, nvrmfb_hdr,',
        'SYSCTL_PROC(_debug, OID_AUTO, nvrmfb_tenbit,',
        'SYSCTL_PROC(_debug, OID_AUTO, nvrmfb_vrr,',
        'SYSCTL_PROC(_debug, OID_AUTO, nvrmfb_intscale,',
        'nvrmfbDisplayChanged(arg2);',
        'sysctl_register_oid(&sysctl__debug_nvrmfb_hdr);', 'sysctl_register_oid(&sysctl__debug_nvrmfb_tenbit);',
        'sysctl_register_oid(&sysctl__debug_nvrmfb_vrr);', 'sysctl_register_oid(&sysctl__debug_nvrmfb_intscale);',
        'static int gHdrOn = 0, gTenBit = 0, gVrrOn = 0, gIntScale = 0;',
        'gVrrOn = PE_parse_boot_argn("nvfbvrr", &v, sizeof v) ? 1 : 0;',
        'gIntScale = PE_parse_boot_argn("nvfbintscale", &v, sizeof v) ? 1 : 0;',
        'if (which == 3) { fNDT = 0; fNewIdOnce = 0; }',
        'return gVrrOn != 0;',
        'fVrrCapable = r->vrr; fVrrSupported = fVrrCapable && vrrAllowed();',
        'if (!vrrAllowed() && fVrrOn) (void)setVrr(false);',
        'fVrrSupported = fVrrCapable && vrrAllowed();',
        'if (fTimingCapsPublished) publishTimingCaps();',
        'deliverFramebufferNotification(kIOFBNotifyDisplayModeDidChange, (void *)(uintptr_t)which);',
        'void NVRMNVDAFramebuffer::republishDisplaySetting(int which)',
        'void nvrmfbDisplayChanged(int which)\n{\n    for (unsigned i = 0; i < 16; i++) {\n        NVRMNVDAFramebuffer *fb = gFBs[i];\n        if (fb) fb->republishDisplaySetting(which);',
    ]:
        if need not in src: missing.append(need)
    if src.count('PE_parse_boot_argn("nvfbvrr"') != 1:
        missing.append('nvfbvrr parsed exactly once (in parseBootArgs)')
    start = src.index('bool NVRMNVDAFramebuffer::start(IOService *provider)')
    install = src.index('nvrmfbInstallSysctl();', start)
    parse = src.index('parseBootArgs();', start)
    init = src.index('bool kapiOk = kapiInit();', start)
    if not (install < parse < init):
        missing.append('sysctls installed before kapiInit and parseBootArgs before it')
    # free function must not use FBLOG: it expands to a static member
    fn = src[src.index('void nvrmfbDisplayChanged(int which)\n{'):]
    fn = fn[:fn.index('\n}\n') + 3]
    if 'FBLOG' in fn: missing.append('FBLOG outside a member in nvrmfbDisplayChanged')
    return missing

missing = check(fb)
assert not missing, 'runtime display switching incomplete: %r' % missing
# negative controls: old-style single-shot VRR or dropping the commit-off step must be caught
assert check(fb.replace('if (!vrrAllowed() && fVrrOn) (void)setVrr(false);', '', 1)), 'checker misses a withdrawn VRR without commit-off'
assert check(fb.replace('fVrrCapable = r->vrr; fVrrSupported = fVrrCapable && vrrAllowed();', 'fVrrSupported = r->vrr && vrrAllowed();', 1)), 'checker misses ungated VRR support'

spec = importlib.util.spec_from_file_location('nullmoth_settings', tool_path)
ns = importlib.util.module_from_spec(spec); spec.loader.exec_module(ns)
assert set(ns.LIVE_OIDS) == {'hdr', '10bit', 'vrr', 'intscale', 'bpc', 'format', 'range', 'vibrance'}, 'live display map drifted'
for sid, oid in ns.LIVE_OIDS.items():
    name = oid.split('.', 1)[1]
    assert ('SYSCTL_PROC(_debug, OID_AUTO, %s,' % name) in fb, 'tool writes %s but the framebuffer has no such sysctl' % oid
assert ns.live_value(ns.BY_ID['hdr'], '1') == ('debug.nvrmfb_hdr', '1')
assert ns.live_value(ns.BY_ID['vibrance'], '150') == ('debug.nvrmfb_color_vibrance', '50')
assert ns.live_value(ns.BY_ID['dsr'], '1') is None, 'restart-only settings must not claim a live switch'
puts = lambda s: print('PASS: ' + s)
puts('HDR10 / 10-bit / VRR / integer scaling have live sysctls, republish timing caps, notify IOGraphics and commit VRR off before withdraw; settings tool maps the same names')
