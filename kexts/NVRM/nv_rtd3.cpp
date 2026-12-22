/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Opt-in D3cold for a discrete laptop GPU: evaluates the platform power resource's _OFF and _ON methods
 * (nv_rtd3_policy.h has the rules). Nothing here runs unless the boot argument nvrtd3=1 is set. The power resource's
 * ACPI path comes from nvrtd3res when given; otherwise it is read from the GPU's _PR3 package, and if that package's
 * references cannot be read, the PowerResource sibling of the GPU's ACPI node is used (nv_rtd3_acpi.h has the parser).
 *
 * The callers (the driver's idle and wake paths, owned by the power-management code) ask nv_rtd3_may_off first.
 */
#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
#include <IOKit/acpi/IOACPIPlatformDevice.h>
#include <pexpert/pexpert.h>
#include <string.h>
#include "nv_rtd3_policy.h"
#include "nv_rtd3_acpi.h"

static struct nv_rtd3 g_rtd3;
static char g_res[96];
static IOACPIPlatformDevice *g_res_dev;   // the PowerResource referenced by _PR3 or found beside the GPU, when known
static int g_init;

static void nv_rtd3_init(void)
{
    if (g_init) return;
    g_init = 1;
    uint32_t v = 0;
    g_rtd3.enabled = PE_parse_boot_argn("nvrtd3", &v, sizeof v) && v == 1;
    char raw[128] = {};
    g_rtd3.have_resource = 0;
    if (PE_parse_boot_argn("nvrtd3res", raw, sizeof raw) && raw[0]) {
        if (nv_rtd3_acpi_path_normalize(raw, g_res, sizeof g_res)) g_rtd3.have_resource = 1;
        else if (g_rtd3.enabled) kprintf("NVRM-xnu: RTD3 nvrtd3res=\"%s\" is not a valid ACPI path; probing _PR3 instead\n", raw);
    }
    if (g_rtd3.enabled)
        kprintf("NVRM-xnu: RTD3 %s%s\n", g_rtd3.have_resource ? "resource " : "probing _PR3 for the power resource", g_rtd3.have_resource ? g_res : "");
}

static bool evalMethod(IOACPIPlatformDevice *acpi, const char *method)
{
    // The firmware's power-resource methods are called only with nvrtd3=1 on the boot line, read here as well as by the
    // policy above: a method of this kind behaves differently on every board.
    { uint32_t on = 0; if (!PE_parse_boot_argn("nvrtd3", &on, sizeof on) || on != 1) return false; }
    char name[128];
    snprintf(name, sizeof name, "%s.%s", g_res, method);
    OSObject *o = nullptr;
    IOReturn r = g_res_dev ? g_res_dev->evaluateObject(method, &o) : acpi->evaluateObject(name, &o);
    OSSafeReleaseNULL(o);
    kprintf("NVRM-xnu: RTD3 %s -> 0x%x\n", name, r);
    return r == kIOReturnSuccess;
}

/* ---- locating the power resource (nv_rtd3_acpi.h converts and ranks the paths) ---- */
static bool pathOfAcpiDevice(IORegistryEntry *e, char *out, size_t cap)
{
    const IORegistryPlane *plane = IORegistryEntry::getPlane("IOACPIPlane");
    char buf[512], full[528];
    int len = (int)sizeof buf;
    if (!e || !plane || !e->getPath(buf, &len, plane)) return false;
    const char *reg = buf;
    if (strncmp(reg, "IOACPIPlane:", 12) != 0 && reg[0]) {
        snprintf(full, sizeof full, "IOACPIPlane:%s%s", reg[0] == '/' ? "" : "/", reg);
        reg = full;
    }
    return nv_rtd3_acpi_path_from_ioreg(reg, out, cap) != 0;
}

// The _PR3 package is an array of references; depending on how Apple's evaluator hands them back an element is the
// IOACPIPlatformDevice itself, a path string, or path bytes. All three are accepted. Other objects (integers, binary
// references) are skipped and the PowerResource scan takes over.
static bool pathFromPr3Object(OSObject *o, char *out, size_t cap, IOACPIPlatformDevice **devOut, unsigned depth)
{
    if (!o || depth > 4) return false;
    if (IOACPIPlatformDevice *d = OSDynamicCast(IOACPIPlatformDevice, o)) {
        // _PR3 is by definition a package of PowerResource references. macOS does not always register those
        // resources in IOACPIPlane (LAPQC71: none visible), so keep the device even when its path is unavailable:
        // evalMethod() can call _OFF/_ON on it directly.
        if (!pathOfAcpiDevice(d, out, cap)) {
            const char *nm = d->getName();
            if (!nm || !nm[0]) return false;
            strlcpy(out, nm, cap);
        }
        if (devOut) *devOut = d;
        return true;
    }
    if (OSString *s = OSDynamicCast(OSString, o))
        return nv_rtd3_acpi_path_normalize(s->getCStringNoCopy(), out, cap) != 0;
    if (OSData *d = OSDynamicCast(OSData, o)) {
        const uint8_t *b = (const uint8_t *)d->getBytesNoCopy();
        const unsigned len = d->getLength();
        if (!b || len < 2 || len >= 128) return false;
        char tmp[128];
        unsigned k = 0;
        for (; k < len && b[k] && k < sizeof tmp - 1; k++) {
            if (b[k] < 0x20 || b[k] > 0x7e) return false;
            tmp[k] = (char)b[k];
        }
        tmp[k] = 0;
        return k && nv_rtd3_acpi_path_normalize(tmp, out, cap) != 0;
    }
    if (OSArray *a = OSDynamicCast(OSArray, o)) {
        for (unsigned i = 0; i < a->getCount(); i++)
            if (pathFromPr3Object(a->getObject(i), out, cap, devOut, depth + 1)) return true;
    }
    return false;
}


static void findPowerResourceNearGpu(IOACPIPlatformDevice *gpu, char *pathOut, size_t cap, IOACPIPlatformDevice **devOut)
{
    char gpuPath[96];
    if (!pathOfAcpiDevice(gpu, gpuPath, sizeof gpuPath)) { kprintf("NVRM-xnu: RTD3 GPU ACPI node has no path; pass nvrtd3res\n"); return; }
    const IORegistryPlane *plane = IORegistryEntry::getPlane("IOACPIPlane");
    IORegistryIterator *it = plane ? IORegistryIterator::iterateOver(plane, kIORegistryIterateRecursively) : nullptr;
    if (!it) return;
    char store[32][96];
    const char *paths[32];
    IOACPIPlatformDevice *devs[32];
    unsigned n = 0;
    while (n < 32) {
        IORegistryEntry *e = it->getNextObject();
        if (!e) break;
        IOACPIPlatformDevice *d = OSDynamicCast(IOACPIPlatformDevice, e);
        if (!d || d->getDeviceType() != IOACPIPlatformDevice::kTypePowerResource) continue;
        if (!pathOfAcpiDevice(d, store[n], sizeof store[n])) continue;
        paths[n] = store[n]; devs[n] = d; n++;
    }
    it->release();
    if (!n || !nv_rtd3_acpi_pick_sibling(gpuPath, paths, n, pathOut, cap)) {
        kprintf("NVRM-xnu: RTD3 no PowerResource next to GPU %s (%u PowerResource(s) seen); pass nvrtd3res\n", gpuPath, n);
        return;
    }
    for (unsigned i = 0; i < n; i++) if (strcmp(store[i], pathOut) == 0) { *devOut = devs[i]; (*devOut)->retain(); break; }
}

// Called once by NVRM::rtd3Arm with the GPU's ACPI node; fills the power resource before nv_rtd3_arm checks it.
extern "C" void nv_rtd3_probe_acpi(IOACPIPlatformDevice *gpu)
{
    nv_rtd3_init();
    if (!g_rtd3.enabled || g_rtd3.have_resource || g_res_dev) return;
    if (!gpu) { kprintf("NVRM-xnu: RTD3 no GPU ACPI node; pass nvrtd3res\n"); return; }
    char gpuPath[96] = {};
    if (pathOfAcpiDevice(gpu, gpuPath, sizeof gpuPath)) kprintf("NVRM-xnu: RTD3 probing GPU ACPI node %s\n", gpuPath);
    const IORegistryPlane *plane = IORegistryEntry::getPlane("IOACPIPlane");
    char chosen[96] = {};
    IOACPIPlatformDevice *dev = nullptr;
    IOACPIPlatformDevice *cand = gpu;
    for (unsigned depth = 0; cand && depth < 3 && !chosen[0]; depth++) {
        char candPath[96] = {};
        pathOfAcpiDevice(cand, candPath, sizeof candPath);
        OSObject *o = nullptr;
        IOReturn r = cand->evaluateObject("_PR3", &o);
        if (r == kIOReturnSuccess && o) {
            OSArray *arr = OSDynamicCast(OSArray, o);
            kprintf("NVRM-xnu: RTD3 _PR3 on %s returned %s (%u item(s))\n", candPath[0] ? candPath : cand->getName(),
                    o->getMetaClass()->getClassName(), arr ? arr->getCount() : 1u);
            if (pathFromPr3Object(o, chosen, sizeof chosen, &dev, 0)) {
                if (dev) { dev->retain(); g_res_dev = dev; }
                strlcpy(g_res, chosen, sizeof g_res);
                g_rtd3.have_resource = 1;
                kprintf("NVRM-xnu: RTD3 power resource from _PR3: %s%s\n", g_res, g_res_dev ? " (device)" : " (path)");
            } else {
                kprintf("NVRM-xnu: RTD3 _PR3 on %s -> 0x%x, no readable resource reference\n", candPath[0] ? candPath : cand->getName(), r);
            }
        } else if (depth == 0) {
            kprintf("NVRM-xnu: RTD3 _PR3 on %s -> 0x%x\n", candPath[0] ? candPath : cand->getName(), r);
        }
        OSSafeReleaseNULL(o);
        cand = plane ? OSDynamicCast(IOACPIPlatformDevice, cand->getParentEntry(plane)) : nullptr;
    }
    if (!chosen[0]) {
        findPowerResourceNearGpu(gpu, chosen, sizeof chosen, &dev);
        if (chosen[0]) {
            g_res_dev = dev;
            strlcpy(g_res, chosen, sizeof g_res);
            g_rtd3.have_resource = 1;
            kprintf("NVRM-xnu: RTD3 power resource beside GPU: %s%s\n", g_res, g_res_dev ? " (device)" : " (path)");
        }
    }
    if (!chosen[0]) {
        // LAPQC71 firmware has no _PR3 and macOS exposes no PowerResource at all; the firmware puts _OFF/_ON on the
        // GPU's own ACPI device (what SSDT-DDGPU calls). Use that device directly for the last-resort path.
        if (pathOfAcpiDevice(gpu, chosen, sizeof chosen)) {
            gpu->retain();
            g_res_dev = gpu;
            strlcpy(g_res, chosen, sizeof g_res);
            g_rtd3.have_resource = 1;
            kprintf("NVRM-xnu: RTD3 no _PR3/PowerResource; using GPU ACPI node's own _OFF/_ON: %s\n", g_res);
        }
    }
}

extern "C" int nv_rtd3_may_off(int rm_suspended, int heads_lit, int clients, unsigned idle_s)
{
    nv_rtd3_init();
    // Say why the resource stays on, once per change of reason (field reports: nvrtd3=1 that never fires, #672).
    static const char *last = nullptr;
    const char *why = nv_rtd3_refusal(&g_rtd3, rm_suspended, heads_lit, clients, idle_s);
    if (why != last && (last == nullptr || strcmp(why, last))) {
        last = why;
        kprintf("NVRM-xnu: RTD3 %s (heads %d, clients %d, idle %u s)\n", why[0] ? why : "power off allowed", heads_lit, clients, idle_s);
    }
    return nv_rtd3_may_power_off(&g_rtd3, rm_suspended, heads_lit, clients, idle_s);
}

extern "C" int nv_rtd3_reachable(void) { nv_rtd3_init(); return nv_rtd3_gpu_reachable(&g_rtd3); }

extern "C" int nv_rtd3_power_off(IOACPIPlatformDevice *acpi)
{
    nv_rtd3_init();
    if (!acpi || !g_rtd3.enabled || !g_rtd3.have_resource || g_rtd3.state != NV_RTD3_ON) return 0;
    bool ok = evalMethod(acpi, "_OFF");
    nv_rtd3_off_done(&g_rtd3, ok);
    return ok;
}

extern "C" int nv_rtd3_power_on(IOACPIPlatformDevice *acpi)
{
    nv_rtd3_init();
    if (!acpi || g_rtd3.state != NV_RTD3_OFF) return 1;
    bool ok = evalMethod(acpi, "_ON");
    nv_rtd3_on_done(&g_rtd3, ok);
    return ok;
}

/* ---- the monitor: a thread call that polls once a second while the GPU is on and four times a second while it is off,
 * so the first client or framebuffer after power-off wakes it promptly (calls that arrive meanwhile wait at the RM gate
 * the suspend closed). Armed by the driver once the adapter is up; does nothing unless nvrtd3=1. */
#include <kern/thread_call.h>
static thread_call_t g_call;
static struct nv_rtd3_ops g_ops;
static unsigned g_idle;
static volatile int g_stop;

static void nv_rtd3_poll(thread_call_param_t, thread_call_param_t)
{
    if (g_stop) return;
    const unsigned period_ms = g_rtd3.state == NV_RTD3_ON ? 1000 : 250;
    int r = nv_rtd3_tick(&g_rtd3, &g_ops, &g_idle, 1);
    if (r == NV_RTD3_TICK_POWERED_OFF) kprintf("NVRM-xnu: RTD3 GPU powered off after %u s idle\n", NV_RTD3_IDLE_SECONDS);
    else if (r == NV_RTD3_TICK_OFF_FAILED) kprintf("NVRM-xnu: RTD3 power-off failed, GPU resumed and left on\n");
    else if (r == NV_RTD3_TICK_WOKE) kprintf("NVRM-xnu: RTD3 GPU powered on for a client\n");
    else if (r == NV_RTD3_TICK_WAKE_FAILED) kprintf("NVRM-xnu: RTD3 power-on FAILED, the GPU stays unreachable\n");
    uint64_t dl; clock_interval_to_deadline(period_ms, kMillisecondScale, &dl);
    if (!g_stop) thread_call_enter_delayed(g_call, dl);
}

extern "C" void nv_rtd3_arm(const struct nv_rtd3_ops *ops)
{
    nv_rtd3_init();
    if (!g_rtd3.enabled || !g_rtd3.have_resource || g_call) return;
    g_ops = *ops;
    g_call = thread_call_allocate(nv_rtd3_poll, nullptr);
    if (!g_call) return;
    uint64_t dl; clock_interval_to_deadline(1000, kMillisecondScale, &dl);
    thread_call_enter_delayed(g_call, dl);
    kprintf("NVRM-xnu: RTD3 armed (idle %u s, resource %s)\n", NV_RTD3_IDLE_SECONDS, g_res);
}

extern "C" void nv_rtd3_disarm(void)
{
    g_stop = 1;
    // thread_call_cancel_wait is not exported to kexts (a kext that names it cannot be linked into the kernel collection):
    // cancel, and retry the free until a tick that was already running is out. The tick never re-arms once g_stop is set.
    if (g_call) {
        thread_call_cancel(g_call);
        for (int i = 0; i < 100 && !thread_call_free(g_call); i++) { IOSleep(10); thread_call_cancel(g_call); }
        g_call = nullptr;
    }
}

/* System wake: the resource must be on before the driver's own resume touches the GPU. */
extern "C" int nv_rtd3_before_system_resume(void)
{
    if (g_rtd3.state != NV_RTD3_OFF) return 1;
    int ok = g_ops.acpi_on ? g_ops.acpi_on(g_ops.ctx) : 0;
    nv_rtd3_on_done(&g_rtd3, ok);
    g_idle = 0;
    return ok;
}
