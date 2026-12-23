#!/usr/bin/env python3
"""RTD3 power-resource discovery (kexts/NVRM/nv_rtd3_acpi.h + nv_rtd3.cpp).

nvrtd3=1 no longer needs nvrtd3res: the GPU's _PR3 package names the power resource, and when its references cannot be
read, the PowerResource beside the GPU in the ACPI plane is used. The path conversions and sibling ranking are pure C and
run here on a host; source checks pin the kernel glue (evaluating _PR3, accepting device / string / bytes references,
direct evaluation on the found device, the probe before arming). The control is the old path-only implementation."""
import pathlib, shutil, subprocess, tempfile, sys

root = pathlib.Path(__file__).resolve().parents[1]
hdr = root / 'kexts/NVRM/nv_rtd3_acpi.h'
src = (root / 'kexts/NVRM/nv_rtd3.cpp').read_text()
nvrm = (root / 'kexts/NVRM/NVRM.cpp').read_text()
fails = 0

def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + ((' (') + str(detail) + ')' if detail else ''))
    fails += 0 if ok else 1

def source_check(s):
    missing = []
    for need in [
        '#include "nv_rtd3_acpi.h"',
        'evaluateObject("_PR3", &o)',
        'IOACPIPlatformDevice::kTypePowerResource',
        'pathFromPr3Object(o, chosen, sizeof chosen, &dev, 0)',
        'OSDynamicCast(IOACPIPlatformDevice, o)',
        'OSDynamicCast(OSString, o)',
        'OSDynamicCast(OSData, o)',
        'nv_rtd3_acpi_pick_sibling(gpuPath, paths, n, pathOut, cap)',
        'nv_rtd3_acpi_path_normalize(raw, g_res, sizeof g_res)',
        'g_res_dev ? g_res_dev->evaluateObject(method, &o) : acpi->evaluateObject(name, &o)',
        'extern "C" void nv_rtd3_probe_acpi(IOACPIPlatformDevice *gpu)',
    ]:
        if need not in s: missing.append(need)
    arm = nvrm.find('void NVRM::rtd3Arm()')
    if arm < 0:
        missing.append('NVRM::rtd3Arm not found')
    else:
        body = nvrm[arm:]
        probe = body.find('nv_rtd3_probe_acpi(')
        arming = body.find('nv_rtd3_arm(&ops);')
        if probe < 0:
            missing.append('NVRM::rtd3Arm probes before nv_rtd3_arm')
        elif arming < 0 or probe > arming:
            missing.append('probe runs before nv_rtd3_arm')
        elif 'rtd3Acpi(this)' not in body[:probe]:
            missing.append('probe uses rtd3Acpi(this)')
    if 'needs nvrtd3res=<ACPI path> to act' in s:
        missing.append('old path-only requirement still present')
    return missing

missing = source_check(src)
check('nv_rtd3 probes _PR3 / PowerResource siblings before arming, with direct evaluation on the found device', not missing, missing)
check('negative control: removing the _PR3 evaluation is caught',
      bool(source_check(src.replace('evaluateObject("_PR3", &o)', 'kIOReturnUnsupported'))))

check('the ACPI path header exists', hdr.exists())
if hdr.exists() and shutil.which('cc'):
    fixture = r'''
#include <stdio.h>
#include <string.h>
#include "nv_rtd3_acpi.h"
static int eq(const char *p, const char *want) { char o[96]; return nv_rtd3_acpi_path_normalize(p, o, sizeof o) && strcmp(o, want) == 0; }
int main(void) {
    char o[96], par[96];
    printf("A %d %s\n", nv_rtd3_acpi_path_from_ioreg("IOACPIPlane:/_SB/PCI0@0/PEG1@0/PG01@0", o, sizeof o), o);
    printf("B %d %s\n", nv_rtd3_acpi_path_normalize("IOACPIPlane:/_sb/pci0@0/peg0@0/pg00@0", o, sizeof o), o);
    printf("C %d\n", eq("\\_sb.pci0.peg0.pg00", "\\_SB.PCI0.PEG0.PG00"));
    printf("D %d %d %d %d\n",
        nv_rtd3_acpi_path_normalize("_SB.PCI0", o, sizeof o),
        nv_rtd3_acpi_path_normalize("\\_SB..PG00", o, sizeof o),
        nv_rtd3_acpi_path_normalize("\\_SB.PG@00", o, sizeof o),
        nv_rtd3_acpi_path_normalize("\\_SB.TOOLONG.PG00", o, sizeof o));
    printf("E %d %d\n", nv_rtd3_acpi_path_from_ioreg("IOACPIPlane:/_SB/PCI0@0/", o, sizeof o),
        nv_rtd3_acpi_path_from_ioreg("IOACPIPlane:/_SB/PCI0@0/PG00@0/", o, sizeof o));
    printf("F %d %s\n", nv_rtd3_acpi_path_parent("\\_SB.PCI0.PEG0.PG00", par, sizeof par), par);
    printf("G %d\n", nv_rtd3_acpi_path_parent("\\_SB", par, sizeof par));
    const char *c1[] = { "\\_SB.PCI0.GFX0.PG00", "\\_SB.PCI0.PEG0.PWR1", "\\_SB.PCI0.PEG0.PG01" };
    printf("H %d %s\n", nv_rtd3_acpi_pick_sibling("\\_SB.PCI0.PEG0.PEGP", c1, 3, o, sizeof o), o);
    const char *c2[] = { "\\_SB.PCI0.PEG0.PWR1", "\\_SB.PCI0.OTHER.PG00" };
    printf("I %d %s\n", nv_rtd3_acpi_pick_sibling("\\_SB.PCI0.PEG0.PEGP", c2, 2, o, sizeof o), o);
    const char *c3[] = { "\\_SB.PCI0.PG00", "\\_SB.PCI0.OTHER.PWR1" };
    printf("J %d %s\n", nv_rtd3_acpi_pick_sibling("\\_SB.PCI0.PEG0.PEGP", c3, 2, o, sizeof o), o);
    const char *c4[] = { "\\_SB.EC0.PG00", "\\_SB.PCI0.OTHER.PWR1" };
    printf("K %d\n", nv_rtd3_acpi_pick_sibling("\\_SB.PCI0.PEG0.PEGP", c4, 2, o, sizeof o));
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, 't.c').write_text(fixture)
        r = subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-I', str(hdr.parent), '-o', d + '/t', d + '/t.c'], capture_output=True, text=True)
        check('the path header compiles with no warnings', r.returncode == 0, r.stderr[-300:])
        if r.returncode == 0:
            lines = {l[0]: l[2:].strip() for l in subprocess.run([d + '/t'], capture_output=True, text=True).stdout.strip().split('\n')}
            check('IORegistry ACPI path becomes a dotted ACPI path', lines.get('A') == '1 \\_SB.PCI0.PEG1.PG01', lines.get('A'))
            check('lowercase names are uppercased and @address suffixes dropped', lines.get('B') == '1 \\_SB.PCI0.PEG0.PG00', lines.get('B'))
            check('a dotted boot-arg style path is accepted in any case', lines.get('C') == '1', lines.get('C'))
            check('missing leading backslash, empty segment, bad char and >4-char name are refused', lines.get('D') == '0 0 0 0', lines.get('D'))
            check('trailing slash is refused', lines.get('E') == '0 0', lines.get('E'))
            check('parent scope is computed', lines.get('F') == '1 \\_SB.PCI0.PEG0', lines.get('F'))
            check('a root node has no parent', lines.get('G') == '0', lines.get('G'))
            check('same-parent PowerResource with PG prefix wins over a PWR sibling and an unrelated GPU', lines.get('H') == '1 \\_SB.PCI0.PEG0.PG01', lines.get('H'))
            check('a same-parent PowerResource without PG is still the resource beside the GPU', lines.get('I') == '1 \\_SB.PCI0.PEG0.PWR1', lines.get('I'))
            check('a PG PowerResource in the grandparent scope is the fallback', lines.get('J') == '1 \\_SB.PCI0.PG00', lines.get('J'))
            check('an unrelated PowerResource is never chosen', lines.get('K') == '0', lines.get('K'))

sys.exit(1 if fails else 0)
