/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#include "../nvrm_off.h"
#include "../nvrm_startup_policy.h"
#include "../nvrm_caller_policy.h"
#include <sys/kauth.h>
#ifdef NMX_ACCEL
// NMXAccel: this accelerator built for the AMD and Intel GPUs that NMXGPU drives (see nmx_accel_names.h)
#include "nmx_accel_names.h"
#endif
#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
// IOPCIDevice (with its setBusMasterEnable) is marked deprecated in favour of PCIDriverKit, which runs in user space and
// cannot replace a kernel extension's PCI access; that deprecation is ignored from here on in this kext's sources.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <IOKit/pci/IOPCIDevice.h>
#include <pexpert/pexpert.h>
#include <libkern/OSKextLib.h>
#include <mach/kmod.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IORangeAllocator.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/graphics/IOGraphicsTypes.h>
#include "IOAccelerator.h"
#include "IOGraphicsAccelerator2.h"
#include "IOAccelEventMachineFast2.h"
#include "IOAccelLegacyDisplayMachine.h"
#include "IOAccelTask.h"
#include "IOAccelMemoryMap.h"
// Where Apple's video-memory object keeps its physical address (the field its own withPhysicalAddress and
// getPhysicalSegment use): +0xc8 from 10.15 on, +0xb8 on 10.12 to 10.14, whose memory base class is 16 bytes smaller,
// +0x78 on 10.11 (all three of the family's own methods that touch it agree on each release).
#if defined(NM_ERA) && NM_ERA < 1012
enum { kNvVidMemPhysOff = 0x78 };
#elif defined(NM_ERA) && NM_ERA < 1015
enum { kNvVidMemPhysOff = 0xb8 };
#else
enum { kNvVidMemPhysOff = 0xc8 };
#endif
#include "../nvrm_gpuva_abi.h"
#include "nvaccel_lock_owner.h"
#include "../nvrm_devtab.h"
#include "../nvrm_utilization_abi.h"
class NVMemoryMap;
class NVAccel;
static unsigned long long nvAccelGpuVaAlloc(IOAccelMemoryMap *map,
                                           unsigned long long len, unsigned long long align);
static void               nvAccelGpuVaFree(IOAccelMemoryMap *map);
static bool               nvAccelFlipTo(IOAccelResource2 *res);
static bool               nvAccelCopyToScanout(IOAccelResource2 *res);
void                      nvAccelSwapProbe(IOAccelResource2 *a1, IOAccelResource2 *a2);
bool                      nvAccelResHasContent(IOAccelResource2 *res);
static void               nvAccelWriteStamp(int index, unsigned int value);
#ifdef NMX_ACCEL
#define NV_LOG_TAG "NMXAccel: "
#else
#define NV_LOG_TAG "NVAccel: "
#endif
// Every ALOG goes through the rate cap (nvrm_lograte.h): 200 lines a second, and the line after a flood says how many were
// dropped. -nvaccelverbose lifts the cap. nvAccelLogGate is defined with the kernel declarations below (first use is later).
static bool nvAccelLogGate(uint32_t *dropped);
#define ALOG(fmt, ...) do { uint32_t _dr = 0; if (nvAccelLogGate(&_dr)) { \
    if (_dr) { kprintf(NV_LOG_TAG "%u log lines dropped by the rate cap (-nvaccelverbose lifts it)\n", _dr); IOLog(NV_LOG_TAG "%u log lines dropped by the rate cap\n", _dr); } \
    kprintf(NV_LOG_TAG fmt "\n", ##__VA_ARGS__); IOLog(NV_LOG_TAG fmt "\n", ##__VA_ARGS__); } } while (0)
// Per-allocation lines: WindowServer and every Metal app create resources continuously, and logging each one filled the
// system log (#242). They print only with the -nvaccelverbose boot-arg.
static bool nvaccel_verbose() { static int v = -1; if (v < 0) { int x = 0; v = PE_parse_boot_argn("-nvaccelverbose", &x, sizeof x) ? 1 : 0; } return v == 1; }
#define ALOGV(fmt, ...) do { if (nvaccel_verbose()) ALOG(fmt, ##__VA_ARGS__); } while (0)
#include <libkern/c++/OSSymbol.h>
#include "nvrm_vram_abi.h"
#include "nvrm_telemetry_abi.h"
#include <IOKit/IODeviceMemory.h>
#include "tahoe_fwd.h"   // macOS 26: inherited slots Apple no longer exports, forwarded through its vtables
#include "nvaccel_stubs.h"
// NVIDIA's open-gpu-kernel-modules headers (third-party) carry their own integer-conversion warnings under the kernel
// compiler's defaults; the exception is scoped to these includes and our code below stays checked.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wimplicit-int-conversion"
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#pragma clang diagnostic ignored "-Wc99-designator"
#include "nvkms-kapi.h"
#pragma clang diagnostic pop
#include <sys/sysctl.h>
#include <libkern/OSAtomic.h>
#include "nv_iop_pixel.h"
#include "nm_hybrid.h"
#include "nm_hybrid_abi.h"
#include "nm_hybrid_p2p.h"

// ---- GPU core temperature, published into PerformanceStatistics -------------
// Same register the out-of-tree NvidiaSensor.kext reads. nouveau's gp100_temp_get() reads
// 0x020460 as well, but it insists on the "valid" bit (0x20000000) being set and returns
// -ENODEV otherwise; a GPU whose firmware is GSP-RM never sets it, which is why
// gp100_therm_new() refuses to attach at all under GSP. Here the range is the judge instead:
// a value outside 1..125 C is treated as "no reading" rather than published.
static constexpr UInt32   kNvTsensOffset     = 0x20460;
static constexpr UInt32   kNvTsensValueMask  = 0x0001fff8u;
static constexpr unsigned kNvTempMinC        = 1;
static constexpr unsigned kNvTempMaxC        = 125;
// The family rewrites PerformanceStatistics 0.25-2 s apart, so a slower writer would be
// overwritten before iStat reads it; 250 ms keeps our key present essentially always.
static constexpr unsigned kNvTempIntervalMs  = 250;
// Nothing touches BAR0 until the GPU has settled: bring-up still runs for a while after start().
static constexpr unsigned kNvTempFirstMs     = 5000;
static constexpr unsigned kNvUtilIntervalMs  = 1000;
#ifndef NMX_ACCEL   // read only by the NVIDIA build's utilisation publisher
static constexpr uint64_t kNvUtilMaxAgeNs    = 5000000000ULL;
#endif

extern "C" {   // kern/thread_call.h and kern/clock.h clash with the family headers here, so the KPIs are declared by hand
struct thread_call *thread_call_allocate(void (*func)(void *, void *), void *param0);
int thread_call_enter_delayed(struct thread_call *call, uint64_t deadline);
void clock_interval_to_deadline(uint32_t interval, uint32_t scale_factor, uint64_t *result);
uint64_t mach_absolute_time(void);
uint64_t mach_continuous_time(void);
void absolutetime_to_nanoseconds(uint64_t abstime, uint64_t *result);
void proc_selfname(char *buf, int size);
}
#include "nvrm_lograte.h"
static bool nvAccelLogGate(uint32_t *dropped)
{
    static struct NvLogRate gLogRate;
    if (nvaccel_verbose()) { *dropped = 0; return true; }
    uint64_t ns = 0; absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
    return nvLogRateAllow(&gLogRate, ns / 1000000ULL, 200, dropped) != 0;
}
static volatile SInt64 gCntVmAlloc, gCntVmAllocBytes, gCntVmDealloc, gCntVmDeallocBytes, gCntVmRefused,
                       gCntResNew, gCntResFree, gCntMapCommit, gCntMapRelease, gCntMapFree;
static void nvaccelInstallSysctl(void);
static int gNvAccelArmed = 0;
// 1 once the headless check restored the plugin name without arming (no NVIDIA display head). The Metal plugin reads it:
// a headless GPU hands frames to another GPU's WindowServer through system memory, so IOSurfaces must be copied out.
static int gNvHeadless = 0;
static unsigned gNmFlatSkip = 0;   // boot-arg nmflatskip=<n>: frames of one flat colour held back, at most n in a row (0 = off)
static SInt64 gCntFlatHeld;
static struct nmh_flat gFlat[5];
static int gNmHybridP2P = 0;   // boot-arg nmhybridp2p (nm_hybrid_p2p.h): 0 off, 1 known-good host bridges, 2 forced; default off
static int gNmHybrid = 0;   // boot-arg nmhybrid (nm_hybrid.h): 0 off, 1 copy, 2 import; default off
#ifdef NMX_ACCEL
SYSCTL_INT(_debug, OID_AUTO, nmxaccel_headless, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, &gNvHeadless, 0,
           "1 = AMD/Intel Metal device for apps; frames are copied to the framebuffer WindowServer draws");
#else
SYSCTL_INT(_debug, OID_AUTO, nvaccel_headless, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, &gNvHeadless, 0,
           "1 = no NVIDIA display: Metal device for apps only, WindowServer on the GPU that owns the display");
#endif
// ---- the last telemetry sample, mirrored for scripts ----------------------
// PerformanceStatistics is a dictionary replaced wholesale every 0.25-2 s: reading one
// key out of it means pausing whatever else writes it, and parsing ioreg for a number in a
// shell loop is clumsy. These mirror the same sample once per second so `sysctl -a | grep
// nvgpu` answers the same question. A value of -1 means "the card does not report it" --
// distinct from 0 W, 0 MHz, which are real readings.
static volatile int gNvGpuPowerMw = -1, gNvGpuPowerAvgMw = -1, gNvGpuPowerLimitMw = -1;
static volatile int gNvGpuClockMhz = -1, gNvGpuMemClockMhz = -1;
static volatile int gNvGpuTempC = -1, gNvGpuPstate = -1;
#define NVGPU_READ(nm, var, desc) SYSCTL_INT(_debug, OID_AUTO, nm, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, (int *)&var, 0, desc)
NVGPU_READ(nvgpu_power_mw,        gNvGpuPowerMw,        "instantaneous GPU power, milliwatts (-1 = not reported)");
NVGPU_READ(nvgpu_power_avg_mw,    gNvGpuPowerAvgMw,     "GPU power averaged over the last few 1 Hz samples, milliwatts");
NVGPU_READ(nvgpu_power_limit_mw,  gNvGpuPowerLimitMw,   "enforced GPU power limit, milliwatts (-1 = not reported)");
NVGPU_READ(nvgpu_clock_mhz,       gNvGpuClockMhz,       "graphics clock, MHz");
NVGPU_READ(nvgpu_mem_clock_mhz,   gNvGpuMemClockMhz,    "memory clock, MHz");
NVGPU_READ(nvgpu_temp_c,          gNvGpuTempC,          "GPU core temperature, degrees C");
NVGPU_READ(nvgpu_pstate,          gNvGpuPstate,         "P-State (1 = P0 highest, 256 = P8 idle)");
// Outage observability: an idle GPU and a dead telemetry chain look identical from the
// -1 mirrors alone. ok counts samples that carried at least one usable group; fail
// counts everything else (gate refused, RM control failed, empty sample).
static volatile unsigned gNvTelemetryOk = 0, gNvTelemetryFail = 0;
SYSCTL_UINT(_debug, OID_AUTO, nvrm_telemetry_ok, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, (unsigned *)&gNvTelemetryOk, 0,
            "telemetry samples that returned a usable group (cumulative since load)");
SYSCTL_UINT(_debug, OID_AUTO, nvrm_telemetry_fail, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, (unsigned *)&gNvTelemetryFail, 0,
            "telemetry samples that returned nothing (cumulative since load)");
// 4 NVIDIA heads (nvfbheads=4) + 1 for an Intel built-in panel (NMIntelFB, IOFBDependentIndex 4): WindowServer composites
// that panel on the NVIDIA card and the display-pipe copy path below writes each frame into the Intel scan-out surface.
static const unsigned kNvMaxFB = 5;
static unsigned gNvHeadsPublished = 0, gNvHeadsRegistered = 0;
static unsigned gNvHeadsPiped = 0;
// The Intel built-in panel (head 4) joins only when this is 1. Enabled automatically when nmhybrid is on (the user
// switch for the whole path); the sysctl remains as an override for bring-up and can still turn it off at run time.
static int gNvIgpu = 0;
SYSCTL_INT(_debug, OID_AUTO, nvaccel_igpu, CTLFLAG_RW | CTLFLAG_LOCKED | CTLFLAG_KERN, &gNvIgpu, 0,
           "1 = give an Intel built-in panel (NMIntelFB, head 4) a display pipe on this accelerator");

extern "C" kern_return_t _start(kmod_info_t *ki, void *d); extern "C" kern_return_t _stop(kmod_info_t *ki, void *d);
#ifdef NMX_ACCEL
extern "C" { KMOD_EXPLICIT_DECL(com.nullmoth.NMXAccel, "0.1", _start, _stop) }
#else
extern "C" { KMOD_EXPLICIT_DECL(com.nullmoth.NVAccel, "0.1", _start, _stop) }
#endif
extern "C" kern_return_t _start(kmod_info_t *ki, void *d) { return KERN_SUCCESS; }
extern "C" kern_return_t _stop(kmod_info_t *ki, void *d)  { return KERN_SUCCESS; }

class NVEventMachine : public IOAccelEventMachineFast2 {
    OSDeclareDefaultStructors(NVEventMachine)
    NM_TAHOE_FWD(NVEventMachine)
public:
    void writeStamp(int s, vendevtCommandRec *r, unsigned int v) APPLE_KEXT_OVERRIDE {
        (void)r;
        nvAccelWriteStamp(s, v);
    }
    void prepareBarrier(vendevtBarrierRec *b) APPLE_KEXT_OVERRIDE { ALOGV("EM prepareBarrier(%p)", b); }
    void completeBarrier(vendevtBarrierRec *b) APPLE_KEXT_OVERRIDE { ALOGV("EM completeBarrier(%p)", b); }
    void writeBarrierElement(vendevtBarrierRec *b, int i, unsigned int v) APPLE_KEXT_OVERRIDE { ALOGV("EM writeBarrierElement(%p, %d, %u)", b, i, v); }
    bool checkGPUProgress() APPLE_KEXT_OVERRIDE { return true; }
    bool checkChannelProgress(int ch) APPLE_KEXT_OVERRIDE { return true; }
    void *eventTimeout(int stamp) APPLE_KEXT_OVERRIDE { ALOGV("EM eventTimeout(%d) — ignored, we do not use family channels", stamp); return nullptr; }
};
OSDefineMetaClassAndStructors(NVEventMachine, IOAccelEventMachineFast2)
static void (*gEnableAccel)(const char *why) = nullptr;
static int gNvScanout = 0;
static int gNvAperture = 0;
class NVDisplayMachine : public IOAccelLegacyDisplayMachine {
    OSDeclareDefaultStructors(NVDisplayMachine)
    NM_TAHOE_FWD(NVDisplayMachine)
public:
    bool displayModeWillChange() APPLE_KEXT_OVERRIDE { ALOG("DM displayModeWillChange"); return true; }
    bool displayModeDidChange() APPLE_KEXT_OVERRIDE {
        ALOG("DM displayModeDidChange -> true");
        if (gEnableAccel) gEnableAccel("displayModeDidChange");
        return true;
    }
};
OSDefineMetaClassAndStructors(NVDisplayMachine, IOAccelLegacyDisplayMachine)
#define NV_PRIVATE_VA_BASE  0x800000000000ull
#define NV_PRIVATE_VA_SIZE  0x000010000000ull
class NVTask : public IOAccelTask {
    OSDeclareDefaultStructors(NVTask)
    NM_TAHOE_FWD(NVTask)
public:
    IORangeAllocator *fVa = nullptr;
    unsigned fAllocLogged = 0, fPrivate = 0;
    unsigned long long allocate(const IOAccelMemoryMap *map) APPLE_KEXT_OVERRIDE {
        const unsigned long long len = map ? ((IOAccelMemoryMap *)map)->getLength() : 0;
        const unsigned long long align = map ? *(const volatile unsigned long long *)((const unsigned char *)map + 0x80) : 0;
        unsigned long long got = nvAccelGpuVaAlloc((IOAccelMemoryMap *)map, len, align);
        if (!got && fAllocLogged < 12)
            ALOG("NVTask::allocate: RM refused %llu bytes (align %llu) -- no GPU address", len, align);
        return got;
    }
    void deallocate(const IOAccelMemoryMap *map, unsigned long long addr) APPLE_KEXT_OVERRIDE {
        (void)addr;
        nvAccelGpuVaFree((IOAccelMemoryMap *)map);
    }
};
OSDefineMetaClassAndStructors(NVTask, IOAccelTask)
class NVMemoryMap : public IOAccelMemoryMap {
    OSDeclareDefaultStructors(NVMemoryMap)
    NM_TAHOE_FWD(NVMemoryMap)
public:
    IOAccelMemory     *fMem       = nullptr;
    unsigned int       fHVirt     = 0;
    unsigned int       fHRmMemory = 0;
    unsigned long long fGpuVa     = 0;
    unsigned long long fVaLen     = 0;
    bool               fMapped    = false;
    NVAccel           *fAccel     = nullptr;   // the accelerator that made this map (NVAccel::resolve)
    unsigned int fCommits = 0;
    bool init(IOGraphicsAccelerator2 *a, IOAccelTask *t, IOAccelMemory *m,
              unsigned int o) APPLE_KEXT_OVERRIDE {
        if (!IOAccelMemoryMap::init(a, t, m, o)) return false;
        fMem = m;
        if (fMem) fMem->retain();
        return true;
    }
    void free() APPLE_KEXT_OVERRIDE {
        if (fMem) { fMem->release(); fMem = nullptr; }
        IOAccelMemoryMap::free();
    }
    bool commitIntoGPUPageTable() APPLE_KEXT_OVERRIDE;
    void releaseFromGPUPageTable() APPLE_KEXT_OVERRIDE;
    bool updateGPUPageTable() APPLE_KEXT_OVERRIDE { return fMapped; }
};
OSDefineMetaClassAndStructors(NVMemoryMap, IOAccelMemoryMap)

#define NV_CARRIERS 32
class IOAccelNVRMCarrier : public IOService {
    OSDeclareDefaultStructors(IOAccelNVRMCarrier)
};
OSDefineMetaClassAndStructors(IOAccelNVRMCarrier, IOService)

// More than one accelerated card is opt-in (boot argument nvmultigpu=1). Without it the table below behaves as the single
// static pointer it replaces: every start sets it, nothing clears it (nvrm_devtab.h).
static bool nvaccelMultiGpu(void)
{
    static int on = -1;
    if (on < 0) { uint32_t v = 0; on = (PE_parse_boot_argn("nvmultigpu", &v, sizeof v) && v) ? 1 : 0; }
    return on == 1;
}
class NVAccel;
struct NVAccelStartScope {   // releases the start gate on every way out of start()
    bool multi; bool started;
    ~NVAccelStartScope();
};
class NVAccel : public IOGraphicsAccelerator2 {
    OSDeclareDefaultStructors(NVAccel)
    NM_TAHOE_FWD(NVAccel)
    IOAccelNVRMCarrier *fCarriers[NV_CARRIERS] = { nullptr };
    unsigned            fCarrierNext = 0;
    unsigned            fCarrierLogged = 0;
public:
    IOBufferMemoryDescriptor *fStamps = nullptr; IORangeAllocator *fRanges[32] = {};
    uint64_t  getStampMemory(unsigned int *p) APPLE_KEXT_OVERRIDE {
        if (!fStamps) { fStamps = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous, 16384, 4096); if (fStamps) { fStamps->prepare(); bzero(fStamps->getBytesNoCopy(), 16384); } }
        if (p) *p = fStamps ? 4096 : 0;
        ALOGV("getStampMemory(%p) -> descriptor %p (%u stamps, 16 KB)", p, fStamps, p ? *p : 0); return (uint64_t)fStamps; }
    OSObject *newEventMachine() APPLE_KEXT_OVERRIDE { NVEventMachine *m = OSTypeAlloc(NVEventMachine); ALOG("newEventMachine -> %p (family inits it)", m); return m; }
    OSObject *newGPUTask(const char *who) {
        for (unsigned i = 0; i < 32; i++) if (!fRanges[i]) {
            fRanges[i] = IORangeAllocator::withRange(1ULL << 40, 4096);
            if (fRanges[i]) fRanges[i]->allocateRange(0, 0x100000);
        }
        NVTask *t = OSTypeAlloc(NVTask); bool ok = t && t->init(this, 1, fRanges);
        ALOG("%s -> %p init=%d", who, t, ok); if (t && !ok) { t->release(); t = nullptr; } return t; }
    OSObject *createUserGPUTask() APPLE_KEXT_OVERRIDE { return newGPUTask("createUserGPUTask"); }
    void populateAccelConfig(IOAccelConfig *c) APPLE_KEXT_OVERRIDE {
        uint8_t *p = reinterpret_cast<uint8_t *>(c);
        if (!p) { ALOG("populateAccelConfig(NULL) — nothing to do"); return; }
        if (((uintptr_t)p & 0xFFF) + 0x70 > 0x1000) {
            ALOG("populateAccelConfig(%p) — 0x70 bytes would cross out of this page; REFUSING to touch it", p);
            return;
        }
        ALOG("populateAccelConfig(%p) — what the FAMILY pre-filled, before we write a byte:", p);
        for (unsigned i = 0; i < 0x70; i += 8)
            ALOG("   cfg+0x%02x = 0x%016llx", i, *(const uint64_t *)(p + i));

        *(uint64_t *)(p + 0x00) = (uint64_t)(uintptr_t)"NVIDIAAccelerator";
        *(uint32_t *)(p + 0x08) = 0x30844300u;
        *(uint32_t *)(p + 0x0c) = 15u;
        *(uint32_t *)(p + 0x18) = 8u;
        *(uint32_t *)(p + 0x30) = 0x40004000u;
        *(uint32_t *)(p + 0x34) = 0x00008000u;
        *(uint32_t *)(p + 0x38) = 0x00008000u;
        *(uint8_t  *)(p + 0x44) = 0;
        *(uint8_t  *)(p + 0x46) = 1;
        *(uint8_t  *)(p + 0x47) = 1;
        *(uint64_t *)(p + 0x48) = 0x0000001F0000000FULL;
        *(uint64_t *)(p + 0x50) = 0x7FFFFFFF0000001FULL;
        *(uint64_t *)(p + 0x58) = 0x0000000C00000000ULL;
        *(uint32_t *)(p + 0x64) = 0x4Bu;
        *(uint32_t *)(p + 0x28) = kNvMaxFB;
        ALOG("populateAccelConfig(%p) — filled: AccelCaps=15, flags=0x30844300, maxtex=16384x16384, maxfb=%u written (cfg+0x2c left %u)",
             p, kNvMaxFB, *(const uint32_t *)(p + 0x2c));
    }
    bool      configureDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE { ALOG("configureDevice(%p) %04x:%04x — RM owns the card (NVRM.kext); nothing to do here yet", pci, pci ? pci->configRead16(0) : 0, pci ? pci->configRead16(2) : 0); return true; }
    void      teardownDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE { ALOG("teardownDevice(%p)", pci); }
    OSObject *createKernelGPUTask() APPLE_KEXT_OVERRIDE { return newGPUTask("createKernelGPUTask"); }
    OSObject *newDisplayPipe() APPLE_KEXT_OVERRIDE {
        NVDisplayPipe *p = OSTypeAlloc(NVDisplayPipe);
        if (!p) { ALOG("newDisplayPipe: OSTypeAlloc FAILED - the family will store this NULL unchecked"); return NULL; }
        p->fAccel = this;
        ALOG("newDisplayPipe -> %p", p); return p; }
    OSObject *newDisplayMachine() APPLE_KEXT_OVERRIDE { NVDisplayMachine *d = OSTypeAlloc(NVDisplayMachine);
        fDM = d;
        ALOGV("newDisplayMachine -> %p", d); return d; }
    OSObject *newGLContext() APPLE_KEXT_OVERRIDE { NVGLContext *c = OSTypeAlloc(NVGLContext); ALOGV("newGLContext -> %p", c); return c; }
    OSObject *newCLContext() APPLE_KEXT_OVERRIDE { NVCLContext *c = OSTypeAlloc(NVCLContext); ALOGV("newCLContext -> %p", c); return c; }
    OSObject *newSurface() APPLE_KEXT_OVERRIDE { NVSurface *o = OSTypeAlloc(NVSurface); ALOGV("newSurface -> %p", o); return o; }
    OSObject *new2DContext() APPLE_KEXT_OVERRIDE { NV2DContext *c = OSTypeAlloc(NV2DContext); ALOGV("new2DContext -> %p", c); return c; }
    OSObject *newVideoContext() APPLE_KEXT_OVERRIDE { NVVideoContext *c = OSTypeAlloc(NVVideoContext); ALOGV("newVideoContext -> %p", c); return c; }
    OSObject *newSysMemory() APPLE_KEXT_OVERRIDE { NVSysMemory *m = OSTypeAlloc(NVSysMemory); ALOGV("newSysMemory -> %p", m); return m; }
    OSObject *newVidMemory() APPLE_KEXT_OVERRIDE { NVVidMemory *m = OSTypeAlloc(NVVidMemory); if (m) m->fAccel = this; ALOGV("newVidMemory -> %p", m); return m; }
    OSObject *newResource() APPLE_KEXT_OVERRIDE { NVResource *r = OSTypeAlloc(NVResource); if (r) r->fAccel = this; OSAddAtomic64(1, &gCntResNew); ALOGV("newResource -> %p", r); return r; }
    OSObject *newMemoryMap() APPLE_KEXT_OVERRIDE { NVMemoryMap *m = OSTypeAlloc(NVMemoryMap); if (m) m->fAccel = this; ALOGV("newMemoryMap -> %p", m); return m; }

    NVDisplayMachine *fDM = nullptr;
    IOPCIDevice *fPCI = nullptr;
    // GPU core temperature: BAR0 is mapped lazily on the first tick, never in start().
    IOMemoryMap        *fTempMap    = nullptr;
    volatile UInt32    *fTempRegs   = nullptr;
    IOTimerEventSource *fTempTimer  = nullptr;
    int                 fTempC      = 0;
    UInt32              fTempFails  = 0;
    bool                fTempLogged = false;
    // RM queries can sleep waiting for firmware. Keep them off the graphics work loop;
    // the temperature timer only copies the most recent result into the registry.
    IOWorkLoop         *fUtilLoop = nullptr;
    IOTimerEventSource *fUtilTimer = nullptr;
    IOService          *fUtilProvider = nullptr;
    IOLock             *fUtilLock = nullptr;
    NVRMUtilization     fUtil = {};
    uint64_t            fUtilUpdated = 0;
    bool                fUtilValid = false;
    // Sensors and clocks: the same provider and the same lock, a separate query.
    NVRMTelemetry       fTel = {};
    uint64_t            fTelUpdated = 0;
    bool                fTelValid = false;
    // Power smoothing. RUSD carries both an averaged and an instantaneous rail figure, but
    // a part that tracks only one leaves the other at timestamp 0 -- TU104, for one, has no
    // average at all (the sample dump reads "avg 0 inst <stamp>"). A ring over the last few
    // 1 Hz samples reproduces the average on such a part instead of publishing a single
    // point sample under a name that promises an average. Guarded by fUtilLock, like fTel.
    static constexpr unsigned kNvPwrRing = 8;
    unsigned            fPwrRing[kNvPwrRing] = {};
    unsigned            fPwrRingLen = 0;
    unsigned            fPwrRingIdx = 0;
    IONotifier *fFBNote = nullptr;
    IONotifier *fIntelNote = nullptr;
    IONotifier *fGopNote = nullptr;     // NMGopFB: an AMD integrated GPU's panel, published as head 4 with the hybrid switch on
    static NVAccel *gAccel;                // the primary card's accelerator: what the single-card code paths read
    static NvrmDevTab<NVAccel> gAccelTab;  // every accelerator (more than the primary only with nvmultigpu=1)
    static NvrmStartGate gAccelGate;
    static NvrmWaitQueue<IOService> gAccelWait;   // providers refused by the gate, offered again when a start finishes
    // nvmultigpu=1: tell Metal clients which accelerator is the primary (NVAccelPrimary); the plugin binds a process to one card
    static void publishPrimary() {
        if (!nvaccelMultiGpu()) return;
        for (unsigned i = 0; i < gAccelTab.count(); i++) {
            NVAccel *a = gAccelTab.at(i);
            a->setProperty("NVAccelPrimary", a == gAccelTab.primary() ? kOSBooleanTrue : kOSBooleanFalse);
        }
    }
    static void reofferNext() { if (IOService *p = gAccelWait.next()) { p->registerService(kIOServiceAsynchronous); p->release(); } }
    static unsigned count() { return gAccelTab.count(); }
    static NVAccel *at(unsigned i) { return gAccelTab.at(i); }
    friend struct NVAccelStartScope;
    // Which thread holds the accelerator lock, kept from the family's own did-lock / will-unlock calls (nvFamLock and
    // nvFamUnlock call them too). A page-off lets go of the lock for its GPU wait only when the current thread is the
    // recorded owner at one level (debug.nvaccel_pageoff_unlocked_wait).
    nvaccel_lock_owner fLockOwner;   // per accelerator: each card has its own accelerator lock
    bool mayRelease() { return nvaccel_owner_may_release(&fLockOwner, current_thread()); }
    void acceleratorDidLock(char const *f, int l) APPLE_KEXT_OVERRIDE { IOGraphicsAccelerator2::acceleratorDidLock(f, l); nvaccel_owner_did_lock(&fLockOwner, current_thread()); }
    void acceleratorWillUnlock(char const *f, int l) APPLE_KEXT_OVERRIDE { nvaccel_owner_will_unlock(&fLockOwner, current_thread()); IOGraphicsAccelerator2::acceleratorWillUnlock(f, l); }
    // Which accelerator a piece of code talks to. An object the accelerator made (memory, resource, map, pipe) holds its
    // maker in fAccel and passes it here; resolve() gives that maker, or the primary for code with no owner. With one card
    // the maker IS the primary, so every answer equals the single global the code used to read (tools/check_accel_resolution.py
    // keeps raw uses of the global out of everything else). Display, scanout and flip paths belong to the primary: it is the only
    // card with a display (NVKMS binds the primary).
    static NVAccel *resolve(NVAccel *owner) { return nvrm_resolve(owner, gAccel); }
    static NVAccel *forDisplay() { return gAccel; }
    struct NVRMRmHandles fRmHandles;
    bool fRmHandlesValid = false;
    // this accelerator's NVRM service: with nvmultigpu=1 the NVRM that is a client of the same PCI device, else the first NVRM
    IOService *locateNVRM();
    IOService *fFB = nullptr;
    IOService *volatile fFBs[kNvMaxFB] = {};
    unsigned fFBRegistered = 0;
    IOLock *fRegLock = nullptr;
    IOWorkLoop *fLateFramebufferLoop = nullptr;
    IOTimerEventSource *fLateFramebufferTimer = nullptr;
    OSObject *fMetalPlugin = nullptr;
    static void registerLateFramebuffers(OSObject *owner, IOTimerEventSource *) {
        auto *me = static_cast<NVAccel *>(owner);
        IOLockLock(me->fRegLock);
        const unsigned added = me->registerPendingLocked("hot-plug", kNvMaxFB - 1);
        if (added) me->onCountGrewLocked();
        IOService *primary = me->fFB;
        IOLockUnlock(me->fRegLock);

        // Re-probe from the open head once the new pipe is available. The
        // new framebuffer cannot signal its own connect handler before open.
        if (added && primary)
            primary->requestProbe(kIOFBUserRequestProbe);
    }
    static bool fbPublished(void *target, void *ref, IOService *newService, IONotifier *note) {
        (void)ref; (void)note;
        NVAccel *me = (NVAccel *)target;
        if (!me || !newService) return true;
        unsigned idx = 0;
        OSNumber *num = OSDynamicCast(OSNumber, newService->getProperty("IOFBDependentIndex"));
        if (num) idx = num->unsigned32BitValue();
        const char *what = "kept";
        bool added = false;
        if (idx >= kNvMaxFB) what = "OUT OF RANGE -- this head will get no pipe";
        else {
            newService->retain();
            added = OSCompareAndSwapPtr(nullptr, newService, (void *volatile *)&me->fFBs[idx]);
            if (added) OSBitOrAtomic(1u << idx, &gNvHeadsPublished);
            else { newService->release(); what = "DUPLICATE -- the first one keeps the slot"; }
        }
        newService->retain();
        if (idx == 0 && me->fFBs[0] == newService) {
            IOService *old;
            do { old = me->fFB; } while (!OSCompareAndSwapPtr(old, newService, (void *volatile *)&me->fFB));
            if (old == newService) newService->release();
            else if (old) {
                bool slotted = false;
                for (unsigned j = 0; j < kNvMaxFB; j++) if (me->fFBs[j] == old) slotted = true;
                ALOG("fFB: head 0 (%s) displaced %s, which published first (%s)", newService->getName(), old->getName(),
                     slotted ? "its extra reference returned" : "NOT slotted: keeping its reference rather than risk a reader");
                if (slotted) old->release();
            }
        // only head 0 may become the primary framebuffer: an Intel panel (index 4) publishing first became fFB (10-10 log:
        // "head 0 displaced NMIntelFB, which published first"), and on a laptop with nothing on the NVIDIA ports it stays
        } else if (idx != 0 || !OSCompareAndSwapPtr(nullptr, newService, (void *volatile *)&me->fFB)) newService->release();
        unsigned before = me->fDM ? me->fDM->getFramebufferCount() : 0xFFFFFFFFu;
        ALOG("%s published -- display machine framebuffer count = %u (index %u %s)", newService->getName(), before, idx, what);
        // Leave IOKit matching before handing the framebuffer to the display
        // machine. Boot registration still owns the initial set of pipes.
        if (added && idx < kNvMaxFB - 1 && gNvAccelArmed && gNvScanout && me->fLateFramebufferTimer)
            me->fLateFramebufferTimer->setTimeoutMS(50);
        return true;
    }
    // Headless GPU (laptops whose panel and outputs are all on the Intel or AMD GPU: issues #76, #106). NVKMS finds no
    // display, so no NVRMFB head ever publishes and the withheld MetalPluginName was never restored: Metal never offered
    // the card, although NVRM and NVK run it fine (#106: vkCreateInstance enumerates the GTX 1660 Ti). Apple's own
    // two-GPU MacBook Pros work this way: the integrated GPU drives every display and WindowServer, and the discrete GPU
    // is a second Metal device that apps choose and macOS copies their frames from. So when no head has published by the
    // deadline, the plugin name goes back on WITHOUT arming: apps get the NVIDIA device, and WindowServer (allow-listed
    // "!WindowServer" = only when armed) keeps the GPU that owns the display. Nothing here touches a display pipe or a
    // mode change. Boot-arg -nvaccelnoheadless keeps the old behaviour.
    // The check runs every few seconds rather than once at the deadline: on a laptop whose screen is on the other GPU,
    // NVKMS has listed this card's connectors, with none connected, about 7 s after start, and every app opened before
    // the plugin name comes back never sees the NVIDIA device (Ampere and Turing laptops reported "Metal device: no" at
    // first login while the name came back at 60 s). So the name goes back as soon as both are true: NVKMS reports no
    // display on any of this card's connectors, and another GPU's framebuffer already shows the desktop. A desktop whose
    // monitor is slow to wake has no other GPU's framebuffer and still waits for the deadline.
    static constexpr uint32_t kHeadlessDeadlineSec = 60;   // chosen: NVRMFB heads publish within ~20 s of auto-go's bring-up (#76 log)
    // base wait counted from the end of auto-go's settle delay, not from this accelerator's start
    uint32_t fHeadlessDeadlineSec = kHeadlessDeadlineSec;
    static constexpr uint32_t kHeadlessPollSec = 2;        // chosen: a small fraction of the ~7 s NVKMS takes to enumerate
    struct thread_call *fHeadlessCall = nullptr;
    uint32_t fHeadlessWaited = 0;
    // true when NVKMS enumerated this card's connectors (NVRMFB writes connected-displays on each display nub it
    // enumerates) and found a display on none of them
    static bool headlessNoDisplayHere() {
        bool seen = false, none = true;
        if (OSIterator *it = getMatchingServices(serviceMatching("NVRMDisplay"))) {
            while (OSObject *o = it->getNextObject()) {
                IOService *s = OSDynamicCast(IOService, o);
                OSNumber *cd = s ? OSDynamicCast(OSNumber, s->getProperty("connected-displays")) : nullptr;
                if (!cd) continue;
                seen = true;
                if (cd->unsigned32BitValue() > 0) none = false;
            }
            it->release();
        }
        return seen && none;
    }
    // true when an accelerator that names a Metal plugin sits under this PCI device (two levels covers the accelerators
    // macOS's own GPU drivers publish: the accelerator is a child of the PCI device or of its framebuffer controller)
    static bool gpuHasMetalAccelerator(IORegistryEntry *pci) {
        if (!pci) return false;
        bool found = false;
        if (OSIterator *it = pci->getChildIterator(gIOServicePlane)) {
            while (!found) {
                IORegistryEntry *c = OSDynamicCast(IORegistryEntry, it->getNextObject());
                if (!c) break;
                if (c->getProperty("MetalPluginName")) { found = true; break; }
                if (OSIterator *it2 = c->getChildIterator(gIOServicePlane)) {
                    while (IORegistryEntry *g = OSDynamicCast(IORegistryEntry, it2->getNextObject()))
                        if (g->getProperty("MetalPluginName")) { found = true; break; }
                    it2->release();
                }
            }
            it->release();
        }
        return found;
    }
    // the first framebuffer that is not one of this driver's heads; *other is set when it sits on another vendor's GPU
    // that can give WindowServer a Metal device
    static void headlessDisplayOwner(char *owner, size_t len, bool *other) {
        *other = false;
        OSIterator *it = getMatchingServices(serviceMatching("IOFramebuffer"));
        if (!it) return;
        while (OSObject *o = it->getNextObject()) {
            IOService *s = OSDynamicCast(IOService, o);
            if (!s || s->metaCast("NVRMNVDAFramebuffer")) continue;
            strlcpy(owner, s->getMetaClass()->getClassName(), len);
            // the Intel panel driver publishes as a head of this accelerator, so it is not another GPU's desktop here
            if (s->metaCast("NMIntelFB")) break;
            // the same for the firmware-framebuffer panel provider (an AMD integrated GPU's panel), with the switch on
            if (gNmHybrid && s->metaCast("NMGopFB")) break;
            // with the hybrid switch on, an AMD or Intel panel driven by NMXGPU is also a head of this accelerator
            if (gNmHybrid && s->metaCast("NMXGPUFB")) break;
            IORegistryEntry *e = s->getProvider();
            for (int up = 0; e && up < 8 && !e->metaCast("IOPCIDevice"); up++) e = e->getParentEntry(gIOServicePlane);
            OSData *v = e ? OSDynamicCast(OSData, e->getProperty("vendor-id")) : nullptr;
            if (v && v->getLength() >= 2) {
                const uint8_t *b = (const uint8_t *)v->getBytesNoCopy();
                *other = (uint16_t)(b[0] | (b[1] << 8)) != 0x10de;
            }
            // Another GPU only takes the desktop if it can give WindowServer a Metal device. A framebuffer with no
            // Metal accelerator on its GPU (IONDRVFramebuffer on an integrated GPU macOS 26 no longer accelerates) cannot:
            // treating it as the desktop's GPU made the plugin refuse WindowServer, and with no Metal device anywhere
            // WindowServer aborted at start ("Failed to create MetalDevice") every ten seconds, a black screen with a cursor.
            if (*other && !gpuHasMetalAccelerator(e)) {
                *other = false;
                strlcat(owner, " without a Metal accelerator", len);
            }
            break;
        }
        it->release();
    }
    void armHeadlessCheck() {
        int off = 0;
        if (PE_parse_boot_argn("-nvaccelnoheadless", &off, sizeof off)) { ALOG("headless check: off (-nvaccelnoheadless)"); return; }
        fHeadlessCall = thread_call_allocate(&NVAccel::headlessCheck, this);
        if (!fHeadlessCall) { ALOG("headless check: thread_call_allocate FAILED -- a GPU with no display stays hidden from Metal"); return; }
        fHeadlessWaited = 0;
        {   // auto-go publishes its settle delay on the PCI device; heads cannot exist before it has passed
            uint32_t settleMs = 0;
            if (IORegistryEntry *pci = getProvider())
                if (OSNumber *n = OSDynamicCast(OSNumber, pci->getProperty("nvrm-autogo-settle-ms"))) settleMs = n->unsigned32BitValue();
            fHeadlessDeadlineSec = nvrmHeadlessDeadlineSec(kHeadlessDeadlineSec, settleMs);
        }
        uint64_t when = 0;
        clock_interval_to_deadline(kHeadlessPollSec, kSecondScale, &when);
        thread_call_enter_delayed(fHeadlessCall, when);
        ALOG("headless check: armed, every %u s for up to %u s", kHeadlessPollSec, fHeadlessDeadlineSec);
    }
    static void headlessCheck(void *p0, void *) {
        NVAccel *me = (NVAccel *)p0;
        if (!me || me != gAccel) return;
        if (me->fRegLock) IOLockLock(me->fRegLock);
        // A placeholder framebuffer (NVRMFB boot-arg nvfbphantom=1) is published with no display attached. It is in the
        // display list WindowServer built, but it is not a head that can show anything yet: counting it here would keep
        // MetalPluginName withheld for good and leave the display a plug later adopts with no GPU to composite on.
        const bool phantomHead = me->fFB && me->fFB->getProperty("NVRMPhantom") != nullptr;
        const char *why = (me->fFB && !phantomHead) ? "a display head published" : !me->fMetalPlugin ? "no plugin name to restore"
                        : me->getProperty("MetalPluginName") ? "the plugin name is already back" : nullptr;
        me->fHeadlessWaited += kHeadlessPollSec;
        if (why) {
            ALOG("headless check: not headless (%s) -- nothing to do", why);
        } else {
            // name the GPU that owns the display, so a log says which driver WindowServer is on
            char owner[64] = "none found";
            bool other = false;
            headlessDisplayOwner(owner, sizeof owner, &other);
            const bool early = other && headlessNoDisplayHere();
            if (!early && me->fHeadlessWaited < me->fHeadlessDeadlineSec) {
                uint64_t when = 0;
                clock_interval_to_deadline(kHeadlessPollSec, kSecondScale, &when);
                thread_call_enter_delayed(me->fHeadlessCall, when);
                if (me->fRegLock) IOLockUnlock(me->fRegLock);
                return;
            }
            // 2.5.3 field logs (desktops whose only GPU is this card): no head by the deadline and no other GPU showing the
            // desktop. With the name back, CoreDisplay asked this GPU's Metal plugin for WindowServer's device, the plugin
            // refuses WindowServer on a headless GPU, and WindowServer aborted at start ("Failed to create MetalDevice")
            // every ten seconds. With no other GPU there is no display to hand frames to, so the name stays withheld:
            // WindowServer runs unaccelerated on the firmware framebuffer and the desktop comes up, as before the check.
            if (!other && strcmp(owner, "NMIntelFB") != 0 && !(gNmHybrid && (strcmp(owner, "NMXGPUFB") == 0 || strcmp(owner, "NMGopFB") == 0))) {
                ALOG("headless check: no NVIDIA display head after %u s and no other GPU shows the desktop (%s) -- "
                     "MetalPluginName stays withheld so WindowServer starts on the firmware framebuffer",
                     me->fHeadlessWaited, owner);
                if (me->fRegLock) IOLockUnlock(me->fRegLock);
                return;
            }
            me->setProperty("MetalPluginName", me->fMetalPlugin);
            me->setProperty("NVAccelHeadless", kOSBooleanTrue);
            gNvHeadless = 1;
            ALOG("headless check: %s after %u s -- MetalPluginName restored WITHOUT arming: apps get "
                 "the NVIDIA Metal device, WindowServer stays on the display's GPU (%s)",
                 early ? "no display on any NVIDIA connector and another GPU shows the desktop" : "no NVIDIA display head, another GPU shows the desktop",
                 me->fHeadlessWaited, owner);
            // Not a good start for the boot guard: a card whose connectors carry no display clears the guard in the
            // framebuffer's own enumeration (nvrm-fb.cpp), with the connector list as evidence. Reaching this deadline
            // without that means the framebuffer never enumerated at all, which is a failure the guard must keep counting.
        }
        if (me->fRegLock) IOLockUnlock(me->fRegLock);
    }
    void deliverModeChange() {
        if (!fDM) return;
        uint8_t *dm = (uint8_t *)fDM;
        ALOG("  delivering display_mode_will_change/did_change (nest %u, pipes %u)",
             *(const volatile uint32_t *)(dm + 0x10c), *(const volatile uint32_t *)(dm + 0x108));
        fDM->display_mode_will_change(0);
        fDM->display_mode_did_change(0);
        reportPipeGates("after deliverModeChange");
    }
    void reportPipeGates(const char *when) {
        // Log-only read of the family's accelerator flags byte. Its offset moves per release: read in the family's
        // unlock_busy on 10.11 to 10.14; not located on 10.15, where the line is skipped instead of guessed.
#if defined(NM_ERA) && NM_ERA == 1015
        const unsigned kGateOff = 0;
#elif defined(NM_ERA) && NM_ERA < 1012
        const unsigned kGateOff = 0xbd0;
#elif defined(NM_ERA) && NM_ERA < 1013
        const unsigned kGateOff = 0xc48;
#elif defined(NM_ERA) && NM_ERA < 1015
        const unsigned kGateOff = 0xc58;
#else
        const unsigned kGateOff = 0xc78;
#endif
        if (kGateOff) {
            uint8_t accelFlags = *(const volatile uint8_t *)((const uint8_t *)this + kGateOff);
            ALOG("  GATES %s: accel+0x%x = 0x%02x (enabled bit 0x2 %s)",
                 when, kGateOff, accelFlags, (accelFlags & 0x2) ? "SET" : "CLEAR <- kIOReturnNotReady");
        }
        if (!fDM) return;
        uint8_t *dm = (uint8_t *)fDM;
        uint32_t n = *(const volatile uint32_t *)(dm + 0x108);
        if (n > 8) { ALOG("  GATES %s: implausible pipe count %u -- not walking it", when, n); return; }
        for (uint32_t i = 0; i < n; i++) {
            uint8_t *p = *(uint8_t **)(dm + 0x88 + 8 * i);
            if (!p) { ALOG("  GATES %s: pipe %u is NULL", when, i); continue; }
            ALOG("  GATES %s: pipe %u active(+0x298) = %u, wsaaDefer(+0x282) = %u",
                 when, i, *(const volatile uint8_t *)(p + 0x298), *(const volatile uint8_t *)(p + 0x282));
        }
    }
    unsigned registerPendingLocked(const char *why, unsigned slotCount = kNvMaxFB) {
        unsigned added = 0;
        for (unsigned i = 0; i < slotCount; i++) {
            IOService *fb = fFBs[i];
            if (!fb) {
                // The Intel panel (index 4, NMIntelFB) does not wait for NVIDIA heads that never publish: a machine with one
                // monitor publishes only head 0, and the walk stopped there, so the Intel head got no pipe (measured,
                // published 0x11 registered 0x1). Pipes are found by their framebuffer pointer, not their number.
                if (gNvIgpu && i < 4 && ((gNvHeadsPublished >> 4) & 1)) { i = 3; continue; }
                if (gNvHeadsPublished >> i)
                    ALOG("  %s: index %u has not published (published 0x%x): stopping, so no head above it gets a pipe "
                         "this walk", why, i, gNvHeadsPublished);
                break;
            }
            if (fFBRegistered & (1u << i)) continue;
            if (i == 4 && !gNvIgpu) break;   // the Intel panel waits for debug.nvaccel_igpu=1
            unsigned b = fDM->getFramebufferCount();
            ALOG("  %s: calling found_framebuffer(%s index %u) -- count before %u", why, fb->getName(), i, b);
            fDM->found_framebuffer((IOFramebuffer *)fb);
            unsigned c = fDM->getFramebufferCount();
            fFBRegistered |= 1u << i;
            gNvHeadsRegistered = fFBRegistered;
            if (c != b + 1) {
                ALOG("  %s: index %u -- count went %u -> %u; the family did not add it (already known, or the cap "
                     "accel+0xcb0 = %u refused it). Stopping here so no later head takes this one's pipe number.",
                     why, i, b, c, *(const volatile uint32_t *)((const uint8_t *)this + 0xcb0));
                break;
            }
            uint8_t *dm = (uint8_t *)fDM;
            void *pipe = (b < 16) ? *(void *const volatile *)(dm + 0x88 + 8 * b) : nullptr;
            if (!pipe) {
                *(volatile uint32_t *)(dm + 0x108) = b;
                ALOG("  %s: index %u -- the family stored a NULL pipe in slot %u (0xe3b5, unchecked) and counted it; "
                     "count put back %u -> %u so no broadcast dereferences it (0xe320). This head gets no pipe this boot.",
                     why, i, b, c, fDM->getFramebufferCount());
                break;
            }
            IOService *pfb = *(IOService *const volatile *)((const uint8_t *)pipe + 0x98);
            if (pfb != fb) {
                ALOG("  %s: index %u -- pipe %u (%p) drives %p, not %s %p; keeping the pipe (it is real), stopping "
                     "the walk so no later head's pipe number is off by this one", why, i, b, pipe, pfb, fb->getName(), fb);
                break;
            }
            ALOG("  %s: index %u -> pipe %u (%p), count %u", why, i, b, pipe, c);
            gNvHeadsPiped |= 1u << i;
            added++;
        }
        return added;
    }
    void onCountGrewLocked() {
        deliverModeChange();
        gNvAccelArmed = 1;
        if (fMetalPlugin && !getProperty("MetalPluginName")) {
            setProperty("MetalPluginName", fMetalPlugin);
            ALOG("  MetalPluginName restored -- a NEW process that asks Metal for this accelerator "
                 "can now load the plugin (already-running ones will not)");
        }
        if (!getProperty("IOGLBundleName")) {
            setProperty("IOGLBundleName", "AppleMetalOpenGLRenderer");
            ALOG("  IOGLBundleName=AppleMetalOpenGLRenderer -- NEW GL processes get a hardware renderer over Metal");
        }
        ALOG("  debug.nvaccelfb now reads 1 -- armed-only Metal clients may have a device THIS BOOT ONLY "
             "(heads published 0x%x, registered 0x%x, piped 0x%x)", gNvHeadsPublished, gNvHeadsRegistered, gNvHeadsPiped);
    }
    void registerFramebuffer(int how) {
        if (fRegLock) IOLockLock(fRegLock);
        registerFramebufferLocked(how);
        if (fRegLock) IOLockUnlock(fRegLock);
    }
    bool registerFramebufferLocked(int how) {
        if (!fDM) { ALOG("registerFramebuffer(%d): no display machine", how); return false; }
        if (!fFB) { ALOG("registerFramebuffer(%d): no framebuffer has published yet", how); return false; }
        unsigned before = fDM->getFramebufferCount();
        ALOG("registerFramebuffer(%d): framebuffer count before = %u", how, before);
        if (how == 2) {
            if (before != 0) ALOG("  already %u -- refusing to re-run the family's sweep", before);
            else { ALOG("  re-running IOAccelDisplayMachine::start(pci) -- the family's own sweep"); fDM->start(fPCI); }
        } else {
            registerPendingLocked("sysctl");
        }
        unsigned after = fDM->getFramebufferCount();
        ALOG("  framebuffer count after = %u", after);
        if (after > before) { onCountGrewLocked(); return true; }
        return false;
    }
    const OSSymbol *fSymAlloc = nullptr, *fSymFree = nullptr;
    IOReturn askFramebufferForVram(struct NVRMVramRequest *r, bool alloc) {
        if (!fFB) return kIOReturnNotAttached;
        if (!fSymAlloc) fSymAlloc = OSSymbol::withCStringNoCopy(NVRM_VRAM_FN_ALLOC);
        if (!fSymFree)  fSymFree  = OSSymbol::withCStringNoCopy(NVRM_VRAM_FN_FREE);
        const OSSymbol *fn = alloc ? fSymAlloc : fSymFree;
        if (!fn) return kIOReturnNoMemory;
        return fFB->callPlatformFunction(fn, false, r, nullptr, nullptr, nullptr);
    }
    IOReturn askFramebufferForScanout(struct NVRMVramRequest *r, IOService *fb = nullptr) {
        if (!fb) fb = fFB;
        if (!fb) return kIOReturnNotAttached;
        if (!fSymScanout) fSymScanout = OSSymbol::withCStringNoCopy(NVRM_VRAM_FN_SCANOUT);
        return fb->callPlatformFunction(fSymScanout, false, r, nullptr, nullptr, nullptr);
    }
    const OSSymbol *fSymScanout = nullptr;
    IOService *pipeFramebuffer(const void *pipe, unsigned *idx) {
        if (!pipe) return nullptr;
        IOService *fb = *(IOService *const volatile *)((const uint8_t *)pipe + 0x98);
        if (!fb) return nullptr;
        for (unsigned i = 0; i < kNvMaxFB; i++)
            if (fFBs[i] == fb) { if (idx) *idx = i; return fb; }
        return nullptr;
    }
    IOService *fNVRM = nullptr;
    IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
                           IOUserClient **handler) APPLE_KEXT_OVERRIDE {
        if ((type & 0xFFFF0000u) != 0x4E560000u) {
            IOReturn fr = IOGraphicsAccelerator2::newUserClient(owningTask, securityID, type, handler);
            if (fUcLogged < 40) { fUcLogged++;
                ALOGV("newUserClient(type %u / 0x%x) -> family returned 0x%x, client %s",
                     (unsigned)type, (unsigned)type, (unsigned)fr,
                     (handler && *handler) ? (*handler)->getMetaClass()->getClassName() : "(none)"); }
            return fr;
        }
#ifdef NMX_ACCEL
        // NVIDIA RM clients are NVK's; RADV and ANV talk to NMXGPU's DRM device nodes instead
        ALOG("newUserClient(0x%x): an NVIDIA RM client type on an AMD/Intel accelerator -- refused", type);
        return kIOReturnUnsupported;
#endif

        if (!locateNVRM()) { ALOG("newUserClient(0x%x): no NVRM service", type); return kIOReturnNotAttached; }

        const OSSymbol *fnSym = OSSymbol::withCStringNoCopy("nvNewAccelClient");
        if (!fnSym) return kIOReturnNoMemory;
        IOUserClient *uc = nullptr;
        IOReturn r = fNVRM->callPlatformFunction(fnSym, false, (void *)owningTask,
                                                 (void *)(uintptr_t)(type & 0xFFFFu), &uc, nullptr);
        fnSym->release();
        if (r != kIOReturnSuccess || !uc) { ALOG("newUserClient(0x%x): NVRM refused (0x%x)", type, r); return r ? r : kIOReturnNoResources; }

        IOService *carrier = nullptr;
        for (unsigned i = 0; i < NV_CARRIERS && !carrier; i++)
            carrier = fCarriers[(fCarrierNext + i) % NV_CARRIERS];
        fCarrierNext++;
        if (!carrier) {
            ALOG("newUserClient(0x%x): NO CARRIER available -- refusing rather than attaching to the "
                 "accelerator, which sleeps at ~1019 children", type);
            uc->release(); return kIOReturnNoResources;
        }
        if (!uc->attach(carrier))  { ALOG("newUserClient(0x%x): attach failed", type); uc->release(); return kIOReturnInternalError; }
        if (!uc->start(carrier))   { ALOG("newUserClient(0x%x): start failed", type); uc->detach(carrier); uc->release(); return kIOReturnInternalError; }
        ALOGV("newUserClient(0x%x) -> %s on the ACCELERATOR (rm type %u)", type, uc->getMetaClass()->getClassName(), type & 0xFFFFu);
        *handler = uc;
        return kIOReturnSuccess;
    }
    static void triggerFromSysctl(int how) {
        if (!gAccel) { ALOG("sysctl debug.nvaccelfb=%d but no NVAccel is running", how); return; }
        if (how >= 4) gNvAperture = 1;
        if (how >= 3) {
            gNvScanout = 1;
            ALOG("  level %d: registering any published head that has no pipe yet", how);
            if (gAccel->fRegLock) IOLockLock(gAccel->fRegLock);
            if (gAccel->registerFramebufferLocked(1))
                ALOG("sysctl debug.nvaccelfb=%d: scanout-backed display pipe ENABLED; the registration just delivered the mode "
                     "change -- not delivering it twice", how);
            else {
                ALOG("sysctl debug.nvaccelfb=%d: scanout-backed display pipe ENABLED, re-delivering the mode change", how);
                gAccel->deliverModeChange();
            }
            if (gAccel->fRegLock) IOLockUnlock(gAccel->fRegLock);
            return;
        }
        gAccel->registerFramebuffer(how);
    }
    static void enableFromHook(const char *why) {
        if (!gAccel) return;
        gAccel->enableAccelerator();
        gAccel->fEnableCount++;
        ALOG("enableAccelerator() from %s (call #%u)", why, gAccel->fEnableCount);
        gAccel->setProperty("NVAccelEnabledFrom", why);
        gAccel->setProperty("NVAccelEnableCount", gAccel->fEnableCount, 32);
    }
    unsigned fEnableCount = 0;
    unsigned fUcLogged = 0;
    virtual IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE {
        ALOG("probe(%s) score %d", provider ? provider->getName() : "?", score ? (int)*score : 0);
        if (IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider)) {
            const unsigned cls = pci->configRead8(0x0B), sub = pci->configRead8(0x0A);
            const unsigned ven = pci->configRead16(0x00), dev = pci->configRead16(0x02);
#ifdef NMX_ACCEL
            static const char *const kind = "AMD/Intel";
            if (cls != 0x03 || (ven != 0x1002 && ven != 0x8086)) {
#else
            static const char *const kind = "NVIDIA";
            if (cls != 0x03 || (sub != 0x00 && sub != 0x02) || ven != 0x10de || dev < 0x0020) {
#endif
                ALOG("%04x:%04x class %02x.%02x is not an %s display device we support - not claiming",
                     ven, dev, cls, sub, kind);
                return NULL;
            }
            ALOG("%s display device %04x:%04x class %02x.%02x - claiming", kind, ven, dev, cls, sub);
        }
        return IOGraphicsAccelerator2::probe(provider, score);
    }
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE {
        { if (nvrm_driver_off()) return false; }
        // Without nvmultigpu=1 the gate is absent. With it, one accelerator starts at a time and an unmarked card waits for the
        // marked one, so cards never run overlapping start-ups (the four-card report).
        NVAccelStartScope scope = { nvaccelMultiGpu(), false };
        {
            uint32_t selector = 0; PE_parse_boot_argn("nvselector", &selector, sizeof selector);
            const bool marked = provider && provider->getProperty("nullmoth-auto-primary") == kOSBooleanTrue;
            if (!nvrm_gate_enter(&gAccelGate, scope.multi, marked, selector != 0)) {
                ALOG("nvmultigpu: another card is starting, or the primary card is not running yet; this one waits to be offered again");
                scope.multi = false;   // nothing was entered, so nothing to leave
                if (provider && gAccelWait.add(provider)) provider->retain();
                if (!__atomic_load_n(&gAccelGate.starting, __ATOMIC_ACQUIRE)) reofferNext();
                return false;
            }
        }
#ifdef NMX_ACCEL
        // NMXGPU decides which AMD/Intel GPUs are driven (nmxamd=1 / nmxintel=1 / nullmoth-gpu); this accelerator only
        // starts on a device it has claimed, so a GPU macOS drives itself never gets a second accelerator
        // No waiting here: NMXGPU attaches from a thread once the disks with its firmware are mounted, and mounting waits
        // for matching to settle - a start() that blocked matching for the claim would hold the boot at the logo. NMXGPU
        // re-runs matching on the device (registerService) after it sets nmxgpu-claimed, which offers it here again.
        if (IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider)) {
            if (pci->getProperty("nmxgpu-claimed") != kOSBooleanTrue) {
                ALOG("NMXGPU has not claimed %04x:%04x yet - not starting now; offered again when it does",
                     pci->configRead16(0x00), pci->configRead16(0x02));
                return false;
            }
            ALOG("NMXGPU drives %04x:%04x - starting", pci->configRead16(0x00), pci->configRead16(0x02));
        }
#else
        uint32_t gate = 0;
        if (!PE_parse_boot_argn("nvaccel", &gate, sizeof gate) || !gate) { ALOG("boot-arg nvaccel=1 absent: NOT starting (boot-loop guard)"); return false; }
        if (IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider)) {
            unsigned waited = 0;
            while (pci->getProperty("nvrm-claimed") != kOSBooleanTrue && waited < 300) { IOSleep(100); waited++; }
            if (pci->getProperty("nvrm-claimed") != kOSBooleanTrue) {
                ALOG("NVRM never claimed %04x:%04x in 30 s - NOT starting the accelerator on a GPU with no RM",
                     pci->configRead16(0x00), pci->configRead16(0x02));
                return false;
            }
            ALOG("NVRM owns %04x:%04x (waited %u ms) - starting", pci->configRead16(0x00), pci->configRead16(0x02), waited * 100);
        }
#endif
        ALOG("start(%s): calling IOGraphicsAccelerator2::start — the family's own bring-up", provider ? provider->getName() : "?");
        bool r = IOGraphicsAccelerator2::start(provider);
        ALOG("IOGraphicsAccelerator2::start -> %d", r);
        if (r) {
            // Tells the Metal plugin that NVResource::pageoff waits for a surface WindowServer's GPU is still writing
            // (nvSurfWaitReady). Only then does the plugin mark WindowServer's surfaces newest in VRAM at commit; with an
            // accelerator that does not wait, that mark would let a CPU lock or a copied present read a surface before
            // its pixels landed, so the plugin keeps marking them after the GPU finishes.
            setProperty("NVAccelSurfaceWait", 1ULL, 32);
            // Properties an Apple accelerator publishes that programs read when they walk the registry for the GPU in use
            // (game engines list IOAccelerator services to pick the primary GPU, and the OpenGL renderer id ties a
            // display GPU to a CGL renderer). Only added when nothing else has set them.
            if (!getProperty("IOAccelRevision")) setProperty("IOAccelRevision", 2ULL, 32);
            if (!getProperty("IOVARendererID")) setProperty("IOVARendererID", 0x01020000ULL | (gAccelTab.count() & 0xffff), 32);
            registerService(); ALOG("registerService() called — Metal can now find MetalPluginName=%s", "NVMTLDriver");
            gAccelTab.add(this, scope.multi, provider->getProperty("nullmoth-auto-primary") == kOSBooleanTrue);
            gAccel = gAccelTab.primary(); gEnableAccel = &NVAccel::enableFromHook;
            publishPrimary();
            scope.started = true;
            for (unsigned i = 0; i < NV_CARRIERS; i++) {
                IOAccelNVRMCarrier *c = OSTypeAlloc(IOAccelNVRMCarrier);
                if (!c) break;
                if (!c->init()) { c->release(); break; }
                if (!c->attach(this)) { c->release(); break; }
                if (!c->start(this)) { c->detach(this); c->release(); break; }
                fCarriers[i] = c;
            }
            { unsigned n = 0; for (unsigned i = 0; i < NV_CARRIERS; i++) if (fCarriers[i]) n++;
              ALOG("user-client carriers: %u of %u ready (each holds ~1019 clients before "
                   "IOService::attach starts sleeping)", n, (unsigned)NV_CARRIERS); }
            enableFromHook("start");
            fPCI = OSDynamicCast(IOPCIDevice, provider);
            startTemperature();
            startUtilization();
            ALOG("display machine framebuffer count after the family sweep = %u", fDM ? fDM->getFramebufferCount() : 0xFFFFFFFFu);
            fRegLock = IOLockAlloc();
            ALOG("multi-head: up to %u heads, registration lock %p%s", kNvMaxFB, fRegLock,
                 fRegLock ? "" : " -- NULL: two sysctl writers could interleave a registration");
#ifdef NMX_ACCEL
            // AMD/Intel: the Metal device is for apps; WindowServer draws into NMXGPU's framebuffer, and the plugin copies
            // finished frames into the IOSurfaces it reads (the headless path NVIDIA laptops use)
            nvaccelInstallSysctl();
            gNvHeadless = 1;
            setProperty("NMXAccelHeadless", kOSBooleanTrue);
            ALOG("AMD/Intel accelerator up: Metal device for apps, frames copied to the framebuffer WindowServer draws");
            OSDictionary *fbm = nullptr;
#else
            OSDictionary *fbm = serviceMatching("NVRMNVDAFramebuffer");
#endif
            if (fbm) {
                if (fRegLock && (fLateFramebufferLoop = IOWorkLoop::workLoop())) {
                    fLateFramebufferTimer = IOTimerEventSource::timerEventSource(this, registerLateFramebuffers);
                    if (!fLateFramebufferTimer ||
                        fLateFramebufferLoop->addEventSource(fLateFramebufferTimer) != kIOReturnSuccess) {
                        OSSafeReleaseNULL(fLateFramebufferTimer);
                        OSSafeReleaseNULL(fLateFramebufferLoop);
                        ALOG("late framebuffer registration worker could not start");
                    }
                }
                fFBNote = addMatchingNotification(gIOFirstPublishNotification, fbm, &NVAccel::fbPublished, this, nullptr, 0);
                fbm->release();
                ALOG("watching for NVRMFramebuffer to publish -> notifier %p", fFBNote);
                // a laptop whose built-in panel is on the Intel GPU: NMIntelFB publishes as head 4 of this accelerator
                if (OSDictionary *im = serviceMatching("NMIntelFB")) {
                    fIntelNote = addMatchingNotification(gIOFirstPublishNotification, im, &NVAccel::fbPublished, this, nullptr, 0);
                    im->release();
                    ALOG("watching for an Intel built-in panel (NMIntelFB) -> notifier %p", fIntelNote);
                }
                if (gNmHybrid) if (OSDictionary *gm = serviceMatching("NMGopFB")) {
                    fGopNote = addMatchingNotification(gIOFirstPublishNotification, gm, &NVAccel::fbPublished, this, nullptr, 0);
                    gm->release();
                    ALOG("watching for a firmware-framebuffer panel (NMGopFB) -> notifier %p", fGopNote);
                }
                nvaccelInstallSysctl();
                if (getProperty("MetalPluginName")) {
                    OSObject *mp = getProperty("MetalPluginName"); if (mp) mp->retain();
                    fMetalPlugin = mp;
                    removeProperty("MetalPluginName");
                    ALOG("MetalPluginName withheld -- nothing will load the Metal plugin until "
                         "`sysctl -w debug.nvaccelfb=1` puts it back, and a reboot takes it away again");
                    armHeadlessCheck();
                }
            } else ALOG("serviceMatching(NVRMFramebuffer) returned NULL -- cannot watch for the framebuffer");
        }
        return r;
    }
    // ---- GPU core temperature ------------------------------------------------
    // Published into our own PerformanceStatistics as "Temperature(C)", the key iStat Menus
    // shows on the GPU panel. NVAccel already owns the IOPCIDevice, so no second kext and no
    // helper process are involved: that is the whole point of doing it here.
    void startTemperature() {
        if (fTempTimer || !fPCI) return;
        IOWorkLoop *wl = getWorkLoop();
        if (!wl) { ALOG("temperature: no work loop -- no temperature will be published"); return; }
        fTempTimer = IOTimerEventSource::timerEventSource(this, &NVAccel::tempTimerFired);
        if (!fTempTimer) { ALOG("temperature: timerEventSource FAILED"); return; }
        if (wl->addEventSource(fTempTimer) != kIOReturnSuccess) {
            ALOG("temperature: addEventSource FAILED");
            fTempTimer->release(); fTempTimer = nullptr; return;
        }
        fTempTimer->setTimeoutMS(kNvTempFirstMs);
        ALOG("temperature: will read TSENS 0x%05x every %u ms", kNvTsensOffset, kNvTempIntervalMs);
    }

    void stopTemperature() {
        if (fTempTimer) {
            fTempTimer->cancelTimeout();
            if (IOWorkLoop *wl = getWorkLoop()) wl->removeEventSource(fTempTimer);
            fTempTimer->release(); fTempTimer = nullptr;
        }
        if (fTempMap) { fTempMap->release(); fTempMap = nullptr; }
        fTempRegs = nullptr;
    }

    static void tempTimerFired(OSObject *owner, IOTimerEventSource *sender) {
        (void)sender;
        // Registered with `this` as the owner, so the cast cannot fail; OSDynamicCast is not
        // used because it needs the complete class, and this body sits inside the class.
        NVAccel *me = (NVAccel *)owner;
        if (!me) return;
        me->sampleTemperature();
        me->publishStatistics();
        if (me->fTempTimer) me->fTempTimer->setTimeoutMS(kNvTempIntervalMs);
    }

    void sampleTemperature() {
        if (!fTempRegs) {
            fTempMap = fPCI->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0, 0);
            if (!fTempMap) { ALOG("temperature: BAR0 map FAILED -- giving up"); return; }
            fTempRegs = (volatile UInt32 *)fTempMap->getVirtualAddress();
            if (!fTempRegs) { ALOG("temperature: BAR0 has no virtual address -- giving up"); return; }
        }
        UInt32 raw = fTempRegs[kNvTsensOffset / 4];
        unsigned val = (raw & kNvTsensValueMask) >> 8;
        // A GPU in a low power state can answer 0xffffffff, and 0 means the sensor has not been
        // clocked yet: both fall outside the range and are left unpublished rather than guessed.
        if (raw == 0xffffffffu || val < kNvTempMinC || val > kNvTempMaxC) {
            if (fTempFails++ == 0)
                ALOG("temperature: TSENS raw=0x%08x outside %u..%u C -- not publishing",
                     raw, kNvTempMinC, kNvTempMaxC);
            return;
        }
        fTempFails = 0;
        if (!fTempLogged) { fTempLogged = true; ALOG("temperature: first reading raw=0x%08x -> %u C", raw, val); }
        fTempC = (int)val;
        gNvGpuTempC = (int)val;
    }

    void startUtilization() {
#ifndef NMX_ACCEL
        if (!fPCI || fUtilLoop) return;
        fUtilLock = IOLockAlloc();
        fUtilLoop = IOWorkLoop::workLoop();
#if defined(NM_ERA) && NM_ERA < 1013
        // The options form arrived in 10.13; the plain timer runs on the same private work loop.
        fUtilTimer = IOTimerEventSource::timerEventSource(this, &NVAccel::utilTimerFired);
#else
        fUtilTimer = IOTimerEventSource::timerEventSource(kIOTimerEventSourceOptionsPriorityWorkLoop,
                                                        this, &NVAccel::utilTimerFired);
#endif
        if (!fUtilLock || !fUtilLoop || !fUtilTimer ||
            fUtilLoop->addEventSource(fUtilTimer) != kIOReturnSuccess) {
            ALOG("utilization: cannot create sampling work loop");
            stopUtilization();
            return;
        }
        fUtilTimer->setTimeoutMS(kNvTempFirstMs);
        ALOG("telemetry: 1 Hz sampling; %u-sample power ring; publishing Core Clock(MHz), "
             "Memory Clock(MHz), Total Power(W), Fan Speed(RPM), vramUsedBytes; "
             "sysctl debug.nvgpu_{power,power_avg,power_limit,clock,mem_clock,temp,pstate}",
             kNvPwrRing);
#endif
    }

    void stopUtilization() {
        if (fUtilTimer) {
            fUtilTimer->cancelTimeout();
            // Removing the source takes the loop gate, so an in-flight RM query finishes
            // before its provider reference and the cache lock can be released.
            if (fUtilLoop && fUtilTimer->getWorkLoop()) fUtilLoop->removeEventSource(fUtilTimer);
            // The callback may have rearmed itself while removal waited for the gate.
            fUtilTimer->cancelTimeout();
            fUtilTimer->release(); fUtilTimer = nullptr;
        }
        if (fUtilLoop) { fUtilLoop->release(); fUtilLoop = nullptr; }
        if (fUtilProvider) { fUtilProvider->release(); fUtilProvider = nullptr; }
        if (fUtilLock) { IOLockFree(fUtilLock); fUtilLock = nullptr; }
        fUtilValid = false;
    }

    static void utilTimerFired(OSObject *owner, IOTimerEventSource *sender) {
        NVAccel *me = (NVAccel *)owner;
        me->sampleUtilization();
        // The sensor sweep is a second RM client call, so it runs at the same 1 Hz as the
        // utilization ring rather than with the 250 ms temperature timer.
        me->sampleTelemetry();
        sender->setTimeoutMS(kNvUtilIntervalMs);
    }

    void sampleUtilization() {
        if (fUtilProvider && fUtilProvider->isInactive()) {
            fUtilProvider->release(); fUtilProvider = nullptr;
        }
        if (!fUtilProvider) {
            // Match the RM service on this PCI device, rather than a global GPU 0.
            OSIterator *clients = fPCI->getClientIterator();
            if (clients) {
                while (OSObject *o = clients->getNextObject()) {
                    IOService *service = OSDynamicCast(IOService, o);
                    if (service && service->metaCast("NVRM") && !service->isInactive()) {
                        service->retain(); fUtilProvider = service; break;
                    }
                }
                clients->release();
            }
        }
        NVRMUtilization sample = {};
        sample.version = NVRM_UTILIZATION_ABI_VERSION;
        IOReturn status = kIOReturnNotAttached;
        if (fUtilProvider && !fUtilProvider->isInactive()) {
            const OSSymbol *fn = OSSymbol::withCStringNoCopy(NVRM_UTILIZATION_FN);
            if (fn) {
                status = fUtilProvider->callPlatformFunction(fn, false, &sample, nullptr, nullptr, nullptr);
                fn->release();
            }
        }
        IOLockLock(fUtilLock);
        if (status == kIOReturnSuccess && sample.version == NVRM_UTILIZATION_ABI_VERSION &&
            sample.timestamp && sample.gr <= 10000 && sample.fb <= 10000 &&
            sample.nvenc <= 10000 && sample.nvdec <= 10000) {
            // A successful query may return the same firmware sample. That must not
            // indefinitely refresh a cached value after the GPU stops sampling.
            if (!fUtilUpdated || sample.timestamp != fUtil.timestamp) {
                fUtil = sample;
                fUtilUpdated = mach_continuous_time();
            }
            fUtilValid = true;
        } else {
            fUtilValid = false;
        }
        IOLockUnlock(fUtilLock);
    }

    // The sensors and clocks ride on the same provider and lock as the utilization
    // sample; only the platform function and the cached structure differ.
    void sampleTelemetry() {
        if (fUtilProvider && fUtilProvider->isInactive()) {
            fUtilProvider->release(); fUtilProvider = nullptr;
        }
        if (!fUtilProvider) {
            OSIterator *clients = fPCI->getClientIterator();
            if (clients) {
                while (OSObject *o = clients->getNextObject()) {
                    IOService *service = OSDynamicCast(IOService, o);
                    if (service && service->metaCast("NVRM") && !service->isInactive()) {
                        service->retain(); fUtilProvider = service; break;
                    }
                }
                clients->release();
            }
        }
        NVRMTelemetry sample = {};
        sample.version = NVRM_TELEMETRY_ABI_VERSION;
        IOReturn status = kIOReturnNotAttached;
        if (fUtilProvider && !fUtilProvider->isInactive()) {
            const OSSymbol *fn = OSSymbol::withCStringNoCopy(NVRM_TELEMETRY_FN);
            if (fn) {
                status = fUtilProvider->callPlatformFunction(fn, false, &sample, nullptr, nullptr, nullptr);
                fn->release();
            }
        }
        if (status == kIOReturnSuccess) OSIncrementAtomic((SInt32 *)&gNvTelemetryOk);
        else OSIncrementAtomic((SInt32 *)&gNvTelemetryFail);
        IOLockLock(fUtilLock);
        if (status == kIOReturnSuccess && sample.version == NVRM_TELEMETRY_ABI_VERSION &&
            sample.timestamp && sample.valid) {
            fTel = sample;
            fTelUpdated = mach_continuous_time();
            fTelValid = true;
            // The ring holds whatever the part meters: its averaged figure when it tracks
            // one, otherwise the instantaneous one, which is all TU104 offers.
            unsigned mw = 0;
            if (sample.valid & NVRM_TELEMETRY_VALID_POWER)      mw = sample.powerMw;
            if (!mw && (sample.valid & NVRM_TELEMETRY_VALID_INST_POWER)) mw = sample.instPowerMw;
            if (mw) {
                fPwrRing[fPwrRingIdx] = mw;
                fPwrRingIdx = (fPwrRingIdx + 1) % kNvPwrRing;
                if (fPwrRingLen < kNvPwrRing) fPwrRingLen++;
            }
            gNvGpuPowerMw = mw ? (int)mw : -1;
            gNvGpuPowerAvgMw = fPwrRingLen ? (int)powerRingAvgMw() : -1;
            gNvGpuPowerLimitMw = (sample.valid & NVRM_TELEMETRY_VALID_POWER_LIMIT) ? (int)sample.powerLimitMw : -1;
            gNvGpuClockMhz = (sample.valid & NVRM_TELEMETRY_VALID_CLOCK) ? (int)sample.clockGraphicsMhz : -1;
            gNvGpuMemClockMhz = (sample.valid & NVRM_TELEMETRY_VALID_CLOCK) ? (int)sample.clockMemoryMhz : -1;
            gNvGpuPstate = (sample.valid & NVRM_TELEMETRY_VALID_PSTATE) ? (int)sample.pstate : -1;
        } else {
            fTelValid = false;
            // A sample that stopped arriving is not a GPU pulling 0 W: drop the window so
            // the average cannot survive a sleep, a reset or a detached provider.
            fPwrRingLen = fPwrRingIdx = 0;
            gNvGpuPowerMw = gNvGpuPowerAvgMw = gNvGpuPowerLimitMw = -1;
            gNvGpuClockMhz = gNvGpuMemClockMhz = gNvGpuPstate = -1;
        }
        IOLockUnlock(fUtilLock);
    }

    // Caller holds fUtilLock. Rounded mean of the ring, in milliwatts.
    unsigned powerRingAvgMw() const {
        if (!fPwrRingLen) return 0;
        unsigned long long sum = 0;
        for (unsigned i = 0; i < fPwrRingLen; i++) sum += fPwrRing[i];
        return (unsigned)((sum + fPwrRingLen / 2) / fPwrRingLen);
    }

    // Read-copy-modify-write: the family keeps 70-odd keys in this dictionary and replaces it
    // wholesale every 0.25-2 s, so the copy is taken from whatever is in it at this moment.
    void publishStatistics() {
        OSObject *property = copyProperty("PerformanceStatistics");
        OSDictionary *cur = OSDynamicCast(OSDictionary, property);
        OSDictionary *d = cur ? OSDynamicCast(OSDictionary, cur->copyCollection()) : nullptr;
        if (property) property->release();
        if (!d) { d = OSDictionary::withCapacity(8); if (!d) return; }
        if (fTempC) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)fTempC, 32);
            if (n) { d->setObject("Temperature(C)", n); n->release(); }
        }
#ifndef NMX_ACCEL
        NVRMUtilization sample = {};
        bool valid = false;
        if (fUtilLock) {
            IOLockLock(fUtilLock);
            uint64_t age = 0;
            if (fUtilValid) absolutetime_to_nanoseconds(mach_continuous_time() - fUtilUpdated, &age);
            valid = fUtilValid && age <= kNvUtilMaxAgeNs;
            sample = fUtil;
            IOLockUnlock(fUtilLock);
        }
        const char *keys[] = { "Device Utilization %", "GPU Core Utilization %",
                               "GPU Memory Utilization %", "GPU Video Engine Utilization %",
                               "GPU Video Decode Utilization %" };
        const unsigned values[] = { sample.gr, sample.gr, sample.fb, sample.nvenc, sample.nvdec };
        for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
            if (valid) {
                OSNumber *n = OSNumber::withNumber((unsigned long long)((values[i] + 50) / 100), 32);
                if (n) { d->setObject(keys[i], n); n->release(); }
            } else {
                // Missing telemetry is not an idle GPU; remove stale values instead of
                // turning errors, sleep or an unsupported firmware command into 0%.
                d->removeObject(keys[i]);
            }
        }
#endif
        publishTelemetry(d);
        setProperty("PerformanceStatistics", d);
        d->release();
    }

    // The thermal sensors and the clocks, under the names the rest of the family and the
    // sensor utilities already use. A reading that was not obtained is removed rather
    // than published as zero, so a missing key means "not available", not "0 degrees".
    static const char *sensorKey(unsigned int target) {
        switch (target) {
            case NVRM_TELEMETRY_TARGET_GPU:          return "GPU Core Temperature(C)";
            case NVRM_TELEMETRY_TARGET_MEMORY:       return "GPU Memory Temperature(C)";
            case NVRM_TELEMETRY_TARGET_BOARD:        return "GPU Board Temperature(C)";
            case NVRM_TELEMETRY_TARGET_POWER_SUPPLY: return "GPU Power Supply Temperature(C)";
            default:                                 return nullptr;
        }
    }

    // Two shorthands so the block below reads as a list of readings rather than as forty
    // repetitions of the same three lines.
    static void pubNum(OSDictionary *d, const char *key, unsigned long long value) {
        OSNumber *n = OSNumber::withNumber(value, 32);
        if (n) { d->setObject(key, n); n->release(); }
    }

    static void pubProfile(OSDictionary *d, unsigned profile, const char *field, unsigned value) {
        char key[64];
        snprintf(key, sizeof key, "GPU Profile %u %s", profile, field);
        if (value) pubNum(d, key, value);
    }

    void publishTelemetry(OSDictionary *d) {
        NVRMTelemetry t = {};
        bool valid = false;
        unsigned avgMw = 0;
        if (fUtilLock) {
            IOLockLock(fUtilLock);
            uint64_t age = 0;
            if (fTelValid) absolutetime_to_nanoseconds(mach_continuous_time() - fTelUpdated, &age);
            valid = fTelValid && age <= kNvUtilMaxAgeNs;
            t = fTel;
            avgMw = powerRingAvgMw();
            IOLockUnlock(fUtilLock);
        }

        // Every key this method can publish, so a value that stops being available is
        // removed instead of left behind from an earlier sample.
        static const char *const kKeys[] = {
            "GPU Core Temperature(C)", "GPU Memory Temperature(C)",
            "GPU Board Temperature(C)", "GPU Power Supply Temperature(C)",
            "GPU Core Clock(MHz)", "GPU Memory Clock(MHz)",
            "GPU Video Clock(MHz)", "GPU SM Clock(MHz)",
            "GPU Core Clock Max(MHz)", "GPU Memory Clock Max(MHz)",
            "GPU PState",
            "GPU Power(W)", "GPU Power Limit(W)", "GPU Power GPU(W)", "GPU Power Memory(W)",
            "GPU Power Instant(W)",
            "GPU Throttle Mask",
            // v2: the link, the fan, the engines and the memory's health.
            "GPU PCIe Generation", "GPU PCIe Width",
            "GPU PCIe Max Generation", "GPU PCIe Max Width",
            "GPU PCIe Line Code Errors", "GPU PCIe CRC Errors", "GPU PCIe NAKs",
            "GPU PCIe L0s Exits", "GPU PCIe Correctable Errors",
            "GPU PCIe Nonfatal Errors", "GPU PCIe Fatal Errors",
            "GPU PCIe Unsupported Requests",
            "GPU Fan RPM", "GPU Fan Count",
            "GPU Memory Controller Utilization %", "GPU NVENC Utilization %",
            "GPU NVDEC Utilization %", "GPU NVJPG Utilization %", "GPU NVOFA Utilization %",
            "GPU ECC Corrected Volatile", "GPU ECC Corrected Aggregate",
            "GPU ECC Uncorrected Volatile", "GPU ECC Uncorrected Aggregate",
            "GPU Row Remap Correctable", "GPU Row Remap Uncorrectable", "GPU Row Remap Pending",
            // v3: framebuffer occupancy, in bytes (64-bit -- an 8 GB card overflows 32).
            "GPU VRAM Used(Bytes)", "GPU VRAM Total(Bytes)",
            // v4: the same readings under the key names iStat Menus and its peers look
            // for on a real Mac's accelerator node. Our own names carry a "GPU" prefix,
            // which is right for the registry but invisible to a tool expecting Apple's.
            "Core Clock(MHz)", "Memory Clock(MHz)", "Total Power(W)", "GPU Power Avg(W)",
            "Fan Speed(RPM)", "vramUsedBytes",
        };
        for (unsigned i = 0; i < sizeof kKeys / sizeof kKeys[0]; i++) d->removeObject(kKeys[i]);
        // The clock table's keys carry the profile number, so they are formatted rather
        // than listed; same cleanup rule.
        for (unsigned p = 0; p < NVRM_TELEMETRY_MAX_LEVELS; p++) {
            static const char *const kFields[] = {
                "Graphics(MHz)", "Graphics Min(MHz)", "Graphics Max(MHz)",
                "Memory(MHz)", "Memory Min(MHz)", "Memory Max(MHz)",
            };
            char key[64];
            for (unsigned f = 0; f < sizeof kFields / sizeof kFields[0]; f++) {
                snprintf(key, sizeof key, "GPU Profile %u %s", p, kFields[f]);
                d->removeObject(key);
            }
        }

        if (!valid) return;

        if (t.valid & NVRM_TELEMETRY_VALID_SENSORS) {
            for (unsigned i = 0; i < t.sensorCount && i < NVRM_TELEMETRY_MAX_SENSORS; i++) {
                const char *key = sensorKey(t.sensors[i].target);
                if (!key) continue;
                // Two sensors can report the same target on some boards; the first is the
                // one the family has always published, so later ones do not overwrite it.
                if (d->getObject(key)) continue;
                OSNumber *n = OSNumber::withNumber((unsigned long long)(long long)t.sensors[i].value, 32);
                if (n) { d->setObject(key, n); n->release(); }
            }
        }

        // Power in watts, rounded from the milliwatts the firmware reports. A part that
        // does not meter it leaves the flag clear and nothing is published, so a missing
        // key still means "not available" rather than "draws nothing".
        if (t.valid & NVRM_TELEMETRY_VALID_POWER) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)((t.powerMw + 500) / 1000), 32);
            if (n) { d->setObject("GPU Power(W)", n); n->release(); }
        }
        if (t.valid & NVRM_TELEMETRY_VALID_POWER_LIMIT) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)((t.powerLimitMw + 500) / 1000), 32);
            if (n) { d->setObject("GPU Power Limit(W)", n); n->release(); }
        }
        if (t.gpuPowerMw) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)((t.gpuPowerMw + 500) / 1000), 32);
            if (n) { d->setObject("GPU Power GPU(W)", n); n->release(); }
        }
        if (t.memoryPowerMw) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)((t.memoryPowerMw + 500) / 1000), 32);
            if (n) { d->setObject("GPU Power Memory(W)", n); n->release(); }
        }
        // Averaged draw, in watts. "Total Power(W)" is the name the monitoring tools read
        // on an Apple accelerator node; "GPU Power Avg(W)" is ours. Both are the ring mean
        // because on a part without a firmware average a single sample would be a lie.
        if (avgMw) {
            pubNum(d, "Total Power(W)", (avgMw + 500) / 1000);
            pubNum(d, "GPU Power Avg(W)", (avgMw + 500) / 1000);
        }
        if (t.valid & NVRM_TELEMETRY_VALID_THROTTLE) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)t.throttleMask, 32);
            if (n) { d->setObject("GPU Throttle Mask", n); n->release(); }
        }

        if (t.valid & NVRM_TELEMETRY_VALID_CLOCK) {
            struct { const char *key; unsigned value; } clocks[] = {
                { "GPU Core Clock(MHz)",        t.clockGraphicsMhz },
                { "GPU Memory Clock(MHz)",      t.clockMemoryMhz },
                { "GPU Video Clock(MHz)",       t.clockVideoMhz },
                { "GPU SM Clock(MHz)",          t.clockSmMhz },
                { "GPU Core Clock Max(MHz)",    t.clockGraphicsMaxMhz },
                { "GPU Memory Clock Max(MHz)",  t.clockMemoryMaxMhz },
            };
            for (unsigned i = 0; i < sizeof clocks / sizeof clocks[0]; i++) {
                if (!clocks[i].value) continue;
                OSNumber *n = OSNumber::withNumber((unsigned long long)clocks[i].value, 32);
                if (n) { d->setObject(clocks[i].key, n); n->release(); }
            }
            // Apple's names, for the tools that only know those.
            if (t.clockGraphicsMhz) pubNum(d, "Core Clock(MHz)", t.clockGraphicsMhz);
            if (t.clockMemoryMhz)   pubNum(d, "Memory Clock(MHz)", t.clockMemoryMhz);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_PSTATE) {
            OSNumber *n = OSNumber::withNumber((unsigned long long)t.pstate, 32);
            if (n) { d->setObject("GPU PState", n); n->release(); }
        }

        // ---- v2 -------------------------------------------------------------------
        if (t.valid & NVRM_TELEMETRY_VALID_INST_POWER) pubNum(d, "GPU Power Instant(W)", (t.instPowerMw + 500) / 1000);

        if (t.valid & NVRM_TELEMETRY_VALID_PCIE) {
            // A width of zero means the register said "undefined", which a real link never
            // does; publishing it as 0 lanes would read as broken hardware.
            if (t.pcieMaxGen)   pubNum(d, "GPU PCIe Max Generation", t.pcieMaxGen);
            if (t.pcieMaxWidth) pubNum(d, "GPU PCIe Max Width", t.pcieMaxWidth);
            if (t.pcieCurGen)   pubNum(d, "GPU PCIe Generation", t.pcieCurGen);
            if (t.pcieCurWidth) pubNum(d, "GPU PCIe Width", t.pcieCurWidth);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_PCIE_ERRORS) {
            pubNum(d, "GPU PCIe Line Code Errors", t.pcieLinecodeErrors);
            pubNum(d, "GPU PCIe CRC Errors", t.pcieCrcErrors);
            pubNum(d, "GPU PCIe NAKs", t.pcieNaks);
            pubNum(d, "GPU PCIe L0s Exits", t.pcieL0sExits);
            pubNum(d, "GPU PCIe Correctable Errors", t.pcieCorrectableErrors);
            pubNum(d, "GPU PCIe Nonfatal Errors", t.pcieNonfatalErrors);
            pubNum(d, "GPU PCIe Fatal Errors", t.pcieFatalErrors);
            pubNum(d, "GPU PCIe Unsupported Requests", t.pcieUnsupportedRequests);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_FAN) {
            pubNum(d, "GPU Fan RPM", t.fanRpm);
            pubNum(d, "GPU Fan Count", t.fanCount);
            // Apple's spelling. A card whose firmware reports no fan leaves both keys out;
            // a percentage would have to be invented from min/max, which is not published.
            if (t.fanRpm) pubNum(d, "Fan Speed(RPM)", t.fanRpm);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_RUSD_UTIL) {
            pubNum(d, "GPU Memory Controller Utilization %", t.utilMemory);
            pubNum(d, "GPU NVENC Utilization %", t.utilEnc);
            pubNum(d, "GPU NVDEC Utilization %", t.utilDec);
            pubNum(d, "GPU NVJPG Utilization %", t.utilJpg);
            pubNum(d, "GPU NVOFA Utilization %", t.utilOfa);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_ECC) {
            pubNum(d, "GPU ECC Corrected Volatile", t.eccCorrectedVolatile);
            pubNum(d, "GPU ECC Corrected Aggregate", t.eccCorrectedAggregate);
            pubNum(d, "GPU ECC Uncorrected Volatile", t.eccUncorrectedVolatile);
            pubNum(d, "GPU ECC Uncorrected Aggregate", t.eccUncorrectedAggregate);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_ROW_REMAP) {
            pubNum(d, "GPU Row Remap Correctable", t.rowRemapCorrectable);
            pubNum(d, "GPU Row Remap Uncorrectable", t.rowRemapUncorrectable);
            pubNum(d, "GPU Row Remap Pending", t.rowRemapPending);
        }

        if (t.valid & NVRM_TELEMETRY_VALID_LEVELS) {
            for (unsigned p = 0; p < t.levelCount && p < NVRM_TELEMETRY_MAX_LEVELS; p++) {
                const NVRMTelemetryLevel &l = t.levels[p];
                pubProfile(d, p, "Graphics(MHz)",       l.graphicsMhz);
                pubProfile(d, p, "Graphics Min(MHz)",   l.graphicsMinMhz);
                pubProfile(d, p, "Graphics Max(MHz)",   l.graphicsMaxMhz);
                pubProfile(d, p, "Memory(MHz)",         l.memoryMhz);
                pubProfile(d, p, "Memory Min(MHz)",     l.memoryMinMhz);
                pubProfile(d, p, "Memory Max(MHz)",     l.memoryMaxMhz);
            }
        }

        // ---- v3 -------------------------------------------------------------------
        // Framebuffer occupancy in bytes. 64-bit numbers: an 8 GB card does not fit
        // in 32 bits, so this bypasses the 32-bit pubNum helper.
        if (t.valid & NVRM_TELEMETRY_VALID_VRAM) {
            if (t.vramUsedBytes) {
                OSNumber *n = OSNumber::withNumber(t.vramUsedBytes, 64);
                if (n) { d->setObject("GPU VRAM Used(Bytes)", n); n->release(); }
                // iStat reads the occupancy out of this spelling.
                n = OSNumber::withNumber(t.vramUsedBytes, 64);
                if (n) { d->setObject("vramUsedBytes", n); n->release(); }
            }
            if (t.vramTotalBytes) {
                OSNumber *n = OSNumber::withNumber(t.vramTotalBytes, 64);
                if (n) { d->setObject("GPU VRAM Total(Bytes)", n); n->release(); }
            }
        }
    }

    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE {
        ALOG("stop");
        if (fFBNote) { fFBNote->remove(); fFBNote = nullptr; }
        if (fIntelNote) { fIntelNote->remove(); fIntelNote = nullptr; }
        if (fLateFramebufferTimer) {
            fLateFramebufferTimer->cancelTimeout();
            fLateFramebufferLoop->removeEventSource(fLateFramebufferTimer);
            OSSafeReleaseNULL(fLateFramebufferTimer);
            OSSafeReleaseNULL(fLateFramebufferLoop);
        }
        stopTemperature();
        stopUtilization();
        gAccelTab.remove(this, nvaccelMultiGpu());   // a no-op without nvmultigpu=1
        gAccel = gAccelTab.primary();
        publishPrimary();
        IOGraphicsAccelerator2::stop(provider);
    }
    virtual IOReturn callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4) APPLE_KEXT_OVERRIDE;
};
OSDefineMetaClassAndStructors(NVAccel, IOGraphicsAccelerator2)
NVAccel *NVAccel::gAccel = nullptr;
NvrmDevTab<NVAccel> NVAccel::gAccelTab;
NvrmStartGate NVAccel::gAccelGate;
NvrmWaitQueue<IOService> NVAccel::gAccelWait;
NVAccelStartScope::~NVAccelStartScope() { nvrm_gate_leave(&NVAccel::gAccelGate, multi, started); if (multi) NVAccel::reofferNext(); }

IOAccelMemory *NVDisplayPipe::initFramebufferResource(unsigned int index, IOAccelResource2 *res)
{
    if (!gNvScanout) {
        ALOG("NVDisplayPipe::initFramebufferResource(index %u): scanout gate CLOSED -- returning NULL, "
             "which is the family's own default (sysctl debug.nvaccelfb=3 opens it)", index);
        return nullptr;
    }
    NVAccel *a = NVAccel::resolve(fAccel);
    if (!a || !res) { ALOG("NVDisplayPipe::initFramebufferResource: no accelerator or no resource"); return nullptr; }
    unsigned head = 0;
    IOService *fb = a->pipeFramebuffer(this, &head);
    if (!fb) {
        ALOG("NVDisplayPipe::initFramebufferResource(index %u): pipe %p drives framebuffer %p, which is none of ours -- "
             "refusing (never head 0's pages: that IS the bug)", index, this,
             *(void *const volatile *)((const uint8_t *)this + 0x98));
        return nullptr;
    }

    struct NVRMVramRequest r;
    for (unsigned i = 0; i < sizeof r; i++) ((volatile unsigned char *)&r)[i] = 0;
    r.version = NVRM_VRAM_ABI_VERSION;
    IOReturn ret = a->askFramebufferForScanout(&r, fb);
    if (ret == kIOReturnSuccess && r.kva && !r.phys) {
        // Another GPU's panel (NMIntelFB on a laptop without a MUX): its scanout is Intel memory with a CPU mapping and
        // no NVIDIA VRAM address. No vidmem may stand for it (addToAperture/getApertureMemoryDescriptor would hand
        // BAR1 offset 0 to the GPU), and none may be allocated in its place (fresh VRAM mapped here is the 10-10
        // os_map_kernel_space hang shape). NULL is the family's own default: frames reach this panel only through
        // performTransaction's copy into kva (debug.nvaccel_iop_ok_h4 counts them).
        // The family marks a pipe active only after init_framebuffer_resource() gets a non-NULL IOAccelMemory and the
        // scanout resource's prepare() succeeds. This pipe has no vidmem on purpose, so its active byte (+0x298) stays
        // 0 and IOAccelDisplayPipeUserClient2::transaction_end() rejects every frame with kIOReturnNotReady (0x2d8)
        // before performTransaction() is reached. Mark it active here instead; frames still go through the CPU copy.
        *(volatile unsigned char *)((unsigned char *)this + 0x298) = 1;
        ALOG("NVDisplayPipe::initFramebufferResource(head %u, index %u): CPU-only scanout %u x %u pitch %u (another GPU's "
             "panel) -- no framebuffer resource, pipe marked active (+0x298=1), frames are copied", head, index, r.width, r.height, r.pitch);
        return nullptr;
    }
    if (ret != kIOReturnSuccess || !r.phys || !r.actualSize) {
        ALOG("NVDisplayPipe::initFramebufferResource: framebuffer would not describe its scanout (0x%x)", (unsigned)ret);
        return nullptr;
    }

    OSObject *o = a->createVidMemory(nullptr, res, r.actualSize, nullptr);
    NVVidMemory *m = OSDynamicCast(NVVidMemory, o);
    if (!m) {
        ALOG("NVDisplayPipe::initFramebufferResource: createVidMemory gave %p, not an NVVidMemory", o);
        if (o) o->release();
        return nullptr;
    }
    m->fScanout = true;
    m->fPhys    = r.phys;
    m->fBytes   = r.actualSize;
    *(volatile unsigned long long *)((unsigned char *)m + kNvVidMemPhysOff) = r.phys;
    ALOG("NVDisplayPipe::initFramebufferResource(head %u, index %u, res %p) -> vidmem %p over the LIVE SCANOUT "
         "phys 0x%llx %u x %u pitch %u (%llu bytes)",
         head, index, res, m, (unsigned long long)r.phys, r.width, r.height, r.pitch,
         (unsigned long long)r.actualSize);
    return (IOAccelMemory *)m;
}

static NVVidMemory *nvres_vidmem(IOAccelResource2 *r)
{
    if (!r) return nullptr;
    OSObject *o = *(OSObject **)((unsigned char *)r + kNvResVidMem);
    return OSDynamicCast(NVVidMemory, o);
}

bool NVResource::addToAperture()
{
    NVVidMemory *m = nvres_vidmem(this);
    // A GPU-only surface (phys 0, handle-backed VRAM) is still a valid vidmem resource here: the family's normal
    // path already gets nullptr from getApertureMemoryDescriptor while the aperture gate is closed (debug.nvaccelfb=1).
    // Returning true preserves that behaviour without pretending a BAR1 physical address exists.
    if (fApLogged < 4) { fApLogged++;
        ALOG("NVResource::addToAperture -> true (vidmem %p phys 0x%llx %llu bytes, %s)",
             m, m ? m->fPhys : 0ull, m ? m->fBytes : 0ull,
             (m && m->fPhys) ? "already in BAR1" : "GPU-only VRAM, no persistent BAR1 mapping"); }
    return m && m->fBytes;
}

void NVResource::removeFromAperture() { }

void *NVResource::getApertureMemoryDescriptor(unsigned long long *a0)
{
    if (a0) *a0 = 0;
    if (!gNvAperture) {
        if (fApLogged < 4) { fApLogged++;
            ALOG("NVResource::getApertureMemoryDescriptor: aperture gate CLOSED -- returning nullptr "
                 "(sysctl debug.nvaccelfb=4 opens it)"); }
        return nullptr;
    }
    if (fApDesc) return fApDesc;
    NVVidMemory *m = nvres_vidmem(this);
    if (!m || !m->fPhys || !m->fBytes) {
        if (fApLogged < 8) { fApLogged++;
            ALOG("NVResource::getApertureMemoryDescriptor: no BAR1-backed vidmem at +0x88 (mem %p)", m); }
        return nullptr;
    }
    IODeviceMemory *d = IODeviceMemory::withRange((IOPhysicalAddress)m->fPhys, (IOPhysicalLength)m->fBytes);
    if (!d) { ALOG("NVResource::getApertureMemoryDescriptor: IODeviceMemory::withRange(0x%llx, %llu) FAILED",
                   m->fPhys, m->fBytes); return nullptr; }
    fApDesc = d;
    if (fApLogged < 8) { fApLogged++;
        ALOG("NVResource::getApertureMemoryDescriptor -> %p over BAR1 phys 0x%llx (%llu bytes), offset 0",
             d, m->fPhys, m->fBytes); }
    return fApDesc;
}

static void nvSVForgetResource(NVResource *resource);

void NVResource::free()
{
    nvSVForgetResource(this);
    if (fApDesc) { fApDesc->release(); fApDesc = nullptr; }
    OSAddAtomic64(1, &gCntResFree);
    IOAccelResource2::free();
}

// 1 = a surface keeps its VRAM across the family's deallocPhysical/allocPhysical (see deallocPhysical).
static int gVmSticky = 1;
static SInt64 gCntVmParked, gCntVmUnparked, gCntVmParkReleased;

bool NVVidMemory::allocPhysical()
{
    if (fScanout) {
        if (!fPhys || !fBytes) { ALOG("NVVidMemory::allocPhysical(%p): scanout with no address", this); return false; }
        *(volatile unsigned long long *)((unsigned char *)this + kNvVidMemPhysOff) = fPhys;
        ALOG("NVVidMemory::allocPhysical(%p): SCANOUT phys 0x%llx (%llu bytes) -- already backed, nothing allocated",
             this, fPhys, fBytes);
        return true;
    }
    if (fRmHandle) {
        ALOG("NVVidMemory::allocPhysical(%p): already backed by 0x%llx (%llu bytes) -- false, as AMD's does",
             this, fPhys, fBytes);
        return false;
    }
    const unsigned long long want = *(const volatile unsigned long long *)((const unsigned char *)this + 0x40);
    if (!want) { ALOG("NVVidMemory::allocPhysical(%p): length at +0x40 is 0 -- nothing to back", this); return false; }
    NVAccel *const owner = NVAccel::resolve(fAccel);
    if (!owner) { ALOG("NVVidMemory::allocPhysical(%p): no accelerator", this); return false; }
    if (fParkHandle) {
        if (fParkBytes >= want) {
            fRmHandle = fParkHandle; fKva = fParkKva; fPhys = fParkPhys; fBytes = fParkBytes; fAllocationCookie = fParkCookie;
            fParkHandle = nullptr; fParkKva = nullptr; fParkPhys = fParkBytes = fParkCookie = 0;
            *(volatile unsigned long long *)((unsigned char *)this + kNvVidMemPhysOff) = fPhys;
            OSAddAtomic64(1, &gCntVmUnparked);
            return true;
        }
        releaseParked();   // the resource grew: its old VRAM cannot hold it
    }

    struct NVRMVramRequest r;
    for (unsigned i = 0; i < sizeof r; i++) ((volatile unsigned char *)&r)[i] = 0;
    r.version = NVRM_VRAM_ABI_VERSION;
    r.size    = want;
    IOReturn ret = owner->askFramebufferForVram(&r, true);
    if (ret != kIOReturnSuccess || !r.handle || !r.actualSize) {
        // A full BAR1 window refuses every frame (~100/s on a 256 MB BAR1, a third of everything the machine logs:
        // #387). Same throttle as the framebuffer's nvAllocVram: the first eight, then every 256th with the count;
        // debug.nvaccel_vm_refused keeps the exact total.
        const SInt64 nRefused = OSAddAtomic64(1, &gCntVmRefused) + 1;
        if (nRefused <= 8 || (nRefused & 255) == 0)
            ALOG("NVVidMemory::allocPhysical(%p): %llu bytes REFUSED by the framebuffer (0x%x, #%lld)",
                 this, want, (unsigned)ret, (long long)nRefused);
        // once per boot: how much of the window this side holds as sticky parks (kept across the family's dealloc)
        static volatile SInt32 said = 0;
        if (OSCompareAndSwap(0, 1, &said))
            ALOG("VRAM refused: %lld allocs (%lld bytes), %lld deallocs (%lld bytes), %lld parked now",
                 (long long)gCntVmAlloc, (long long)gCntVmAllocBytes, (long long)gCntVmDealloc, (long long)gCntVmDeallocBytes,
                 (long long)(gCntVmParked - gCntVmUnparked - gCntVmParkReleased));
        return false;
    }
    fRmHandle = r.handle; fKva = r.kva; fPhys = r.phys; fBytes = r.actualSize; fAllocationCookie = r.allocationCookie;
    OSAddAtomic64(1, &gCntVmAlloc); OSAddAtomic64((SInt64)fBytes, &gCntVmAllocBytes);
    *(volatile unsigned long long *)((unsigned char *)this + kNvVidMemPhysOff) = fPhys;
    ALOGV("NVVidMemory::allocPhysical(%p): %llu bytes of REAL VRAM -- %s phys 0x%llx kva %p [BAR1 mapped %llu]",
         this, fBytes, fPhys ? "BAR1-backed" : "GPU-only (handle backed, no persistent BAR1 map)",
         fPhys, fKva, r.mappedTotal);
    return true;
}

void NVVidMemory::deallocPhysical()
{
    if (fScanout) {
        ALOG("NVVidMemory::deallocPhysical(%p): SCANOUT -- not ours to free, only forgetting it", this);
        fPhys = 0; fBytes = 0; fScanout = false;
        *(volatile unsigned long long *)((unsigned char *)this + kNvVidMemPhysOff) = 0;
        return;
    }
    if (!fRmHandle) return;
    OSAddAtomic64(1, &gCntVmDealloc); OSAddAtomic64((SInt64)fBytes, &gCntVmDeallocBytes);
    // The family frees a surface's VRAM after copying it back for the CPU, and backs the surface with new VRAM when the
    // GPU needs it again. The Metal plugin imported the old VRAM once and keeps drawing into it, so from then on the
    // display and every copy-back read new, never-written VRAM: black frames, and windows black until a drag made
    // WindowServer import the surface again. Parked instead, this VRAM is what the next allocPhysical hands back, so the
    // surface keeps the memory the plugin draws into. It is released when the resource goes away or outgrows it.
    if (gVmSticky) {
        releaseParked();
        fParkHandle = fRmHandle; fParkKva = fKva; fParkPhys = fPhys; fParkBytes = fBytes; fParkCookie = fAllocationCookie;
        OSAddAtomic64(1, &gCntVmParked);
    } else {
        releaseVram(fRmHandle, fKva, fBytes, fAllocationCookie);
    }
    fRmHandle = nullptr; fKva = nullptr; fPhys = 0; fBytes = 0; fAllocationCookie = 0;
    *(volatile unsigned long long *)((unsigned char *)this + kNvVidMemPhysOff) = 0;
}

void NVVidMemory::releaseVram(void *handle, void *kva, unsigned long long bytes, unsigned long long cookie)
{
    struct NVRMVramRequest r;
    for (unsigned i = 0; i < sizeof r; i++) ((volatile unsigned char *)&r)[i] = 0;
    r.version = NVRM_VRAM_ABI_VERSION;
    r.handle = handle; r.kva = kva; r.actualSize = bytes; r.allocationCookie = cookie;
    if (NVAccel *owner = NVAccel::resolve(fAccel)) owner->askFramebufferForVram(&r, false);
}

void NVVidMemory::releaseParked()
{
    if (!fParkHandle) return;
    releaseVram(fParkHandle, fParkKva, fParkBytes, fParkCookie);
    fParkHandle = nullptr; fParkKva = nullptr; fParkPhys = fParkBytes = fParkCookie = 0;
    OSAddAtomic64(1, &gCntVmParkReleased);
}

void NVVidMemory::free()
{
    if (fRmHandle && !fScanout) {
        releaseVram(fRmHandle, fKva, fBytes, fAllocationCookie);
        fRmHandle = nullptr; fKva = nullptr; fPhys = 0; fBytes = 0; fAllocationCookie = 0;
    }
    releaseParked();
    IOAccelVidMemory::free();
}

#if defined(NM_ERA) && NM_ERA < 1015
// macOS 10.13 and 10.14: the IOSurface kext exports no id, size or format accessors (drivers read the object), and its
// memory-descriptor accessor is not const. The fields are where 10.15's own accessors read them (id +0xc, width +0x90,
// height +0x94, bytes per row +0x98, pixel format +0xa4); every 10.14 method that touches them on 10.15 still does.
extern "C" void *_ZN9IOSurface19getMemoryDescriptorEv(void *surface);
class IOSurface {
    template <typename T> T nmField(unsigned off) const { return *(const volatile T *)((const unsigned char *)this + off); }
public:
    IOMemoryDescriptor *getMemoryDescriptor() const { return (IOMemoryDescriptor *)_ZN9IOSurface19getMemoryDescriptorEv((void *)this); }
    unsigned long long  getWidth() const { return nmField<unsigned int>(0x90); }
    unsigned long long  getHeight() const { return nmField<unsigned int>(0x94); }
    unsigned long long  getBytesPerRow() const { return nmField<unsigned int>(0x98); }
    unsigned int        getPixelFormat() const { return nmField<unsigned int>(0xa4); }
    unsigned int        getSurfaceID() const { return nmField<unsigned int>(0xc); }
};
#else
class IOSurface {
public:
    IOMemoryDescriptor *getMemoryDescriptor() const;
    unsigned long long  getWidth() const;
    unsigned long long  getHeight() const;
    unsigned long long  getBytesPerRow() const;
    unsigned int        getPixelFormat() const;
    unsigned int        getSurfaceID() const;
};
#endif
class IOAccelDisplayPipeTransaction2 {
public:
    IOSurface *getPlaneIOSurface(unsigned int, unsigned int) const;
    OSObject  *getPlaneResource(unsigned int, unsigned int) const;
};

static int    gNvIop = 0;
static SInt64 gCntIopOk, gCntIopFail, gCntIopEmpty, gCntIopSrcRes, gCntIopSrcSurf, gCntIopBlank;
static SInt64 gCntIopOkHead[kNvMaxFB];
static SInt64 gCntIop30, gCntIopHalf;       // frames written to a 30-bit scanout; frames converted from half-float RGhA
static SInt64 gCntIopL10r;                 // frames narrowed from 10-bit l10r (login window, lock screen)
// hybrid laptops (nm_hybrid.h)
static SInt64 gCntHyFrames, gCntHyWords, gCntHyWordsSkipped, gCntHyFlips, gCntHyImportFail, gCntHyOwned, gCntHyDma, gCntHyDmaTimeout, gCntHyP2p;
static int gHyAsync = 1;
static SInt64 gCntHyAsync, gCntHyAsyncDrop;
static int gHyAsyncWaitMaxUs;
// Level 4 DMA per-stage timing (diagnostic only): wait_render / lookup+acquire / copy / present / whole frame.
static SInt64 gCntHyDmaTries;
static SInt64 gHyDmaWaitTotalUs, gHyDmaWaitMaxUs, gHyDmaWaitLastUs;
static SInt64 gHyDmaLookupTotalUs, gHyDmaLookupMaxUs, gHyDmaLookupLastUs;
static SInt64 gHyDmaAcquireTotalUs, gHyDmaAcquireMaxUs, gHyDmaAcquireLastUs;
static SInt64 gHyDmaCopyTotalUs, gHyDmaCopyMaxUs, gHyDmaCopyLastUs;
static SInt64 gHyDmaPresentTotalUs, gHyDmaPresentMaxUs, gHyDmaPresentLastUs;
static SInt64 gHyDmaFrameTotalUs, gHyDmaFrameMaxUs, gHyDmaFrameLastUs;
static int gHyDmaAsync = 1;   // debug.nvaccel_hybrid_dma_async: 1 = submit CE copy, release family lock, wait outside
static SInt64 gCntHyDmaAsync;
// Level 4 miss/fallback attribution: why frames that enter the staged path do not reach an async CE copy.
static SInt64 gCntHyDmaMissRender, gCntHyDmaMissLock, gCntHyDmaMissFmt, gCntHyDmaMissSize;
static SInt64 gCntHyDmaMissNotVram, gCntHyDmaMissDmaLen, gCntHyDmaMissOther;
static SInt64 gCntHyDmaAcquireFail, gCntHyDmaBeginFail, gCntHyDmaSync, gCntHyDmaPresentFail;
#define NVIOP_LOG_MAX 40
static unsigned gIopLogs = 0;
static SInt32 gIopK6Logs;
#define NVIOPLOG(fmt, ...) do { if (gIopLogs < NVIOP_LOG_MAX) { gIopLogs++; ALOG("iop: " fmt, ##__VA_ARGS__); } } while (0)
#define NVIOP_FAIL(rc, fmt, ...) do { OSAddAtomic64(1, &gCntIopFail); NVIOPLOG(fmt, ##__VA_ARGS__); return (rc); } while (0)

void NVDisplayPipe::iopDropSources()
{
    for (unsigned i = 0; i < kIopSrcSlots; i++) {
        NVIopSrc *e = &fIopSrc[i];
        if (e->map) { e->map->release(); e->map = nullptr; }
        if (e->md)  { e->md->complete(); e->md->release(); e->md = nullptr; }
        e->id = 0;
    }
}

void NVDisplayPipe::free()
{
    iopDropSources();
    IOAccelLegacyDisplayPipe::free();
}

const void *NVDisplayPipe::iopMapSurface(unsigned id, IOMemoryDescriptor *md, unsigned long long need)
{
    for (unsigned i = 0; i < kIopSrcSlots; i++)
        if (fIopSrc[i].md == md && fIopSrc[i].id == id && fIopSrc[i].map)
            return (fIopSrc[i].map->getLength() >= need) ? (const void *)fIopSrc[i].map->getVirtualAddress() : nullptr;
    if (md->getLength() < need) return nullptr;
    NVIopSrc *e = &fIopSrc[fIopNext % kIopSrcSlots]; fIopNext++;
    if (e->map) { e->map->release(); e->map = nullptr; }
    if (e->md)  { e->md->complete(); e->md->release(); e->md = nullptr; }
    e->id = 0;
    if (md->prepare() != kIOReturnSuccess) return nullptr;
    IOMemoryMap *m = md->map(kIOMapReadOnly);
    if (!m) { md->complete(); return nullptr; }
    md->retain(); e->md = md; e->map = m; e->id = id;
    NVIOPLOG("mapped source surface 0x%x (%llu bytes) into slot %u", id, (unsigned long long)m->getLength(), (fIopNext - 1) % kIopSrcSlots);
    return (const void *)m->getVirtualAddress();
}

IOReturn NVDisplayPipe::validateTransaction(IOAccelDisplayPipeTransaction2 *)
{
    return kIOReturnSuccess;
}

static bool nvAccelIopAsyncBusy(const void *pipe);
bool NVDisplayPipe::isTransactionComplete(IOAccelDisplayPipeTransaction2 *)
{
    return gNvIop != 0 && !nvAccelIopAsyncBusy(this);
}

static void nvAccelSurfScanoutSync(IOSurface *s);
static bool nvAccelSurfCopyReady(IOSurface *s, unsigned head);
static bool nvAccelIopFlip(IOService *fb, unsigned head, IOSurface *s, void *pipe);
static bool nvSurfWaitReady(unsigned int id);
static bool nvAccelHybridImport(IOService *fb, unsigned head, IOSurface *s, NVVidMemory *vram);
static bool nvAccelHybridAsyncStart(void *pipe, IOService *fb, unsigned head, IOSurface *s);
static bool nvAccelHybridAsyncBusy(const void *pipe);
static bool nvAccelHybridDma(NVDisplayPipe *pipe, IOService *fb, unsigned head, IOSurface *s);
static bool nvAccelHybridOwned(IOService *fb, unsigned head, const volatile unsigned int *src, unsigned w, unsigned h, unsigned pitch, bool from10, unsigned dpitch);
static bool nvSVPend(unsigned id, int op, NVResource *resource);
static bool nvAccelFlatHeld(NVDisplayPipe *pipe, unsigned head, IOSurface *s);
static struct nmh_shadow *nvAccelHybridShadow(unsigned head, unsigned w, unsigned h);
static void nvAccelHybridHome(IOService *fb, unsigned head);
static void nvAccelIopHome(IOService *fb, unsigned head);
static int    gIopBars;        // debug.nvaccel_bars
static SInt64 gCntIopBars;     // transactions that painted a strip
// Read-back of the scanout destination (debug.nvaccel_dst_hash / _dst_nz / _src_hash / _src_nz). These are sampled
// from the memory the framebuffer itself told us to fill, so they do not depend on what NVKMS believes the head is
// reading -- the CRC counters do. Comparing them is how "our writes never land there" is told apart from "the head
// reads another surface".
static int    gDstHash, gDstNz, gSrcHash, gSrcNz;
static SInt64 gCntDstSamples;  // transactions that sampled the destination after the copy

// Shared scan-out copy for paths that hand over a CPU-visible source (IOSurface fallback or our own VRAM resource).
static IOReturn nvAccelCopyScanout(NVAccel *a, IOService *fb, unsigned head, const volatile unsigned int *src, unsigned w,
                                   unsigned h, unsigned pitch, unsigned srcFmt, bool from10, bool fromRes)
{
    struct NVRMVramRequest q;
    for (unsigned i = 0; i < sizeof q; i++) ((volatile unsigned char *)&q)[i] = 0;
    q.version = NVRM_VRAM_ABI_VERSION;
    IOReturn ret = a->askFramebufferForScanout(&q, fb);
    if (ret != kIOReturnSuccess || !q.kva || q.pitch < 4 || !q.height) NVIOP_FAIL(kIOReturnNotReady, "framebuffer would not describe its scanout (0x%x kva %p pitch %u)", (unsigned)ret, q.kva, q.pitch);
    if (w != q.width || h != q.height) NVIOP_FAIL(kIOReturnBadArgument, "source %ux%u is not the scanout's %ux%u", w, h, q.width, q.height);

    nvAccelIopHome(fb, head);
    // The framebuffer says in the reply when its scanout is 30-bit (X2B10G10R10): a 10-bit mode set (NVRM_VRAM_SCANOUT_30BIT).
    const int dst30 = (q.flags & NVRM_VRAM_SCANOUT_30BIT) != 0;
    const unsigned bppSrc = NV_IOP_BYTES_PER_PIXEL(srcFmt);
    if (q.pitch < 4u * w) NVIOP_FAIL(kIOReturnBadArgument, "scanout pitch %u is under 4*%u", q.pitch, w);
    const unsigned spr = pitch / 4, dpr = q.pitch / 4;
    volatile unsigned int *d = (volatile unsigned int *)q.kva;
    // the hybrid copy takes 8-bit BGRA and l10r into an 8-bit panel; HDR sources (half float) or a 30-bit scanout use the
    // general converter below
    bool ownedDone = false;
    if (gNmHybrid >= NMH_OWNED && !q.phys && !fb->metaCast("NVRMNVDAFramebuffer") && !dst30
        && (srcFmt == NV_IOP_FMT_BGRA || srcFmt == NV_IOP_FMT_L10R))
        ownedDone = nvAccelHybridOwned(fb, head, src, w, h, pitch, from10, q.pitch);
    if (ownedDone) {
        OSAddAtomic64(1, &gCntHyOwned);
    } else if (gNmHybrid >= NMH_COPY && !q.phys && !fb->metaCast("NVRMNVDAFramebuffer") && !dst30
        && (srcFmt == NV_IOP_FMT_BGRA || srcFmt == NV_IOP_FMT_L10R)) {
        // another GPU's panel (nm_hybrid.h): store only the pixels that changed since the previous frame
        struct nmh_shadow *sh = nvAccelHybridShadow(head, w, h);
        nvAccelHybridHome(fb, head);
        struct nmh_stats st;
        if (nmh_present(sh, src, w, h, pitch, from10 ? 1 : 0, d, q.pitch, &st))
            NVIOP_FAIL(kIOReturnBadArgument, "hybrid: source %ux%u pitch %u cannot be presented to a scanout of pitch %u", w, h, pitch, q.pitch);
        const SInt64 nf = OSAddAtomic64(1, &gCntHyFrames);
        OSAddAtomic64(st.words, &gCntHyWords);
        OSAddAtomic64((SInt64)(w < spr ? w : spr) * h - st.words, &gCntHyWordsSkipped);
        if (nf == 0) ALOG("hybrid: first frame presented by copy (%u rows, %u pixels, head %u)", st.rows, st.words, head);
    } else {
    for (unsigned y = 0; y < h; y++) {
        const volatile unsigned int *sp = src + (unsigned long)y * spr;
        volatile unsigned int *dp = d + (unsigned long)y * dpr;
        (void)nv_iop_convert_row(dp, sp, w, srcFmt, dst30);
    }
    }
    // debug.nvaccel_bars: prove that the destination described by the framebuffer is the memory the head scans. The
    // strip is painted after the copy -- the last write before the flip -- on every 8th transaction, and its colour
    // order rotates each time so a live strip visibly moves. A strip on the panel means these writes reach the
    // display; no strip means the copy lands elsewhere no matter what the counters say.
    if (gIopBars) {
        const SInt64 nb = OSAddAtomic64(1, &gCntIopBars);
        if ((nb & 7) == 0) nv_iop_paint_bars(d, dpr, w, h, dst30, 40u, (unsigned)((nb >> 3) & 7u));
    }
    // Sample the destination straight after the copy, in the same 8x8 grid the source sampling below uses. src_hash
    // moving while dst_hash does not means the copy is not landing in the memory we were handed; dst_hash moving
    // while the compositor CRC stays put means the head is scanning some other surface.
    {
        unsigned nzd = 0, nzs = 0, hd = 2166136261u, hs = 2166136261u;
        for (unsigned bi = 0; bi < 8; bi++) for (unsigned bj = 0; bj < 8; bj++) {
            unsigned sx = (w * (2 * bj + 1)) / 16;
            const unsigned sy = (h * (2 * bi + 1)) / 16;
            unsigned dxx = sx; if (dxx >= dpr) dxx = dpr - 1;
            unsigned sxx = sx; if (sxx >= spr) sxx = spr - 1;
            const unsigned vd = d[(unsigned long)sy * dpr + dxx] & 0xffffffu;
            const unsigned vs = src[(unsigned long)sy * spr + sxx] & 0xffffffu;
            if (vd) nzd++;
            if (vs) nzs++;
            hd = (hd ^ vd) * 16777619u;
            hs = (hs ^ vs) * 16777619u;
        }
        gDstHash = (int)hd; gDstNz = (int)nzd;
        gSrcHash = (int)hs; gSrcNz = (int)nzs;
        OSAddAtomic64(1, &gCntDstSamples);
    }
    (void)bppSrc;
    if (dst30) OSAddAtomic64(1, &gCntIop30);
    if (srcFmt == NV_IOP_FMT_RGHA) OSAddAtomic64(1, &gCntIopHalf);
    if (from10) OSAddAtomic64(1, &gCntIopL10r);
    OSAddAtomic64(1, fromRes ? &gCntIopSrcRes : &gCntIopSrcSurf);
    const SInt64 n = OSAddAtomic64(1, &gCntIopOk);
    const SInt64 nh = OSAddAtomic64(1, &gCntIopOkHead[head]);
    unsigned nz = 0, varied = 0; const unsigned first = src[0] & 0xffffffu;
    for (unsigned i = 0; i < 8; i++) for (unsigned j = 0; j < 8; j++) {
        unsigned sx = (w * (2 * j + 1)) / 16; if (sx >= spr) sx = spr - 1;
        const unsigned v = src[(unsigned long)((h * (2 * i + 1)) / 16) * spr + sx] & 0xffffffu;
        if (v) nz++;
        if (v != first) varied++;
    }
    if (!varied) OSAddAtomic64(1, &gCntIopBlank);
    if ((n <= 3 || n == 600 || nh == 0) && gIopK6Logs < 12) {
        OSIncrementAtomic(&gIopK6Logs);
        ALOG("iop: K6 transaction #%lld (head %u #%lld) on the panel: %ux%u pitch %u from %s — 64 samples: nonzero %u varied %u", (long long)n, head, (long long)nh, w, h, pitch,
             fromRes ? "our VRAM resource" : "the IOSurface's memory", nz, varied);
    }
    return kIOReturnSuccess;
}

static IOReturn nvAccelCopySurface(NVDisplayPipe *pipe, NVAccel *a, IOService *fb, unsigned head, IOSurface *s)
{
    // A copied frame must come from the surface's newest pixels. Copying while they were still only in VRAM put a
    // stale, one-colour buffer on the panel every other frame: full-screen flicker, 5 of 40 flicker recordings
    // (1.13-1.14.1), nvaccel_iop_blank about half of every copied frame, never on machines whose frames all flip.
    // Such a frame now keeps the previous picture on the panel instead.
    nvSurfWaitReady(s->getSurfaceID());   // a copied frame is read here, so its GPU work must be done first
    if (!nvAccelSurfCopyReady(s, head)) return kIOReturnSuccess;
    const unsigned fmt = s->getPixelFormat();
    const bool from10 = (fmt == NV_IOP_FMT_L10R);   // nv_iop_pixel.h: narrowed to the 8-bit scanout (or swapped into a 30-bit one) while copying
    if (fmt != NV_IOP_FMT_BGRA && !from10 && fmt != NV_IOP_FMT_RGHA) NVIOP_FAIL(kIOReturnUnsupported, "surface 0x%x format 0x%08x is not BGRA, l10r or RGhA", s->getSurfaceID(), fmt);
    const unsigned long long bpp = NV_IOP_BYTES_PER_PIXEL(fmt);
    const unsigned long long W = s->getWidth(), H = s->getHeight(), P = s->getBytesPerRow();
    if (!W || !H || P < 4 || W > 16384 || H > 16384 || P > 16384ull * 8) NVIOP_FAIL(kIOReturnBadArgument, "surface geometry %llux%llu pitch %llu", W, H, P);
    if (P < bpp * W || (P & 3)) NVIOP_FAIL(kIOReturnBadArgument, "surface %llux%llu: row pitch %llu is under %llu*W or not word-aligned", W, H, P, bpp);
    IOMemoryDescriptor *md = s->getMemoryDescriptor();
    if (!md) NVIOP_FAIL(kIOReturnNoMemory, "surface 0x%x has no memory descriptor", s->getSurfaceID());
    const volatile unsigned int *src = (const volatile unsigned int *)pipe->iopMapSurface(s->getSurfaceID(), md, H * P);
    if (!src) NVIOP_FAIL(kIOReturnVMError, "surface 0x%x would not prepare/map %llu bytes", s->getSurfaceID(), H * P);
    return nvAccelCopyScanout(a, fb, head, src, (unsigned)W, (unsigned)H, (unsigned)P, fmt, from10, false);
}

IOReturn NVDisplayPipe::performTransaction(IOAccelDisplayPipeTransaction2 *txn)
{
    if (!gNvIop) return (IOReturn)0xe00002c7;
    if (!txn) NVIOP_FAIL(kIOReturnBadArgument, "performTransaction(NULL)");
    NVAccel *a = NVAccel::resolve(fAccel);
    unsigned head = 0;
    IOService *fb = a ? a->pipeFramebuffer(this, &head) : nullptr;
    if (!fb) NVIOP_FAIL(kIOReturnNotAttached, "no accelerator, or pipe %p drives a framebuffer that is none of ours", this);

    IOSurface *s  = txn->getPlaneIOSurface(0, 0);
    OSObject  *ro = txn->getPlaneResource(0, 0);
    if (!s && !ro) { OSAddAtomic64(1, &gCntIopEmpty); return kIOReturnSuccess; }

    const volatile unsigned int *src = nullptr; unsigned w = 0, h = 0, pitch = 0; bool fromRes = false, from10 = false;
    unsigned srcFmt = NV_IOP_FMT_BGRA;   // the pixel layout of what is copied (nv_iop_pixel.h)
    NVResource *res = OSDynamicCast(NVResource, ro);
    NVVidMemory *vm = res ? nvres_vidmem(res) : nullptr;
    if (gIopK6Logs < 6) {
        OSIncrementAtomic(&gIopK6Logs);
        const unsigned char *kr = (const unsigned char *)res;
        ALOG("iop: K6 plane 0: surface %s id 0x%x %ux%u row %u fmt 0x%08x | resource %s w %u h %u +0xb8 %u +0xc0 %u vidmem %llu bytes kva %d scanout %d",
             s ? "yes" : "NO", s ? (unsigned)s->getSurfaceID() : 0u, s ? (unsigned)s->getWidth() : 0u, s ? (unsigned)s->getHeight() : 0u,
             s ? (unsigned)s->getBytesPerRow() : 0u, s ? (unsigned)s->getPixelFormat() : 0u,
             ro ? ro->getMetaClass()->getClassName() : "(none)",
             res ? (unsigned)*(const volatile unsigned short *)(kr + 0xb0) : 0u, res ? (unsigned)*(const volatile unsigned short *)(kr + 0xb2) : 0u,
             res ? *(const volatile unsigned int *)(kr + 0xb8) : 0u, res ? *(const volatile unsigned int *)(kr + 0xc0) : 0u,
             vm ? (unsigned long long)vm->fBytes : 0ull, (vm && vm->fKva) ? 1 : 0, vm ? (int)vm->fScanout : -1);
    }
    if (s && gHyAsync && gNmHybrid >= NMH_IMPORT && !gNmHybridP2P && head < kNvMaxFB && fb->metaCast("NMIntelFB")) {
        // The hybrid display pipe used to wait for the NVIDIA composite, copy and arm the next frame on WindowServer's
        // thread. A fast window drag then queued input behind every present; hand the whole transaction to a per-head
        // worker instead, keeping one frame in flight and the newest one queued behind it.
        if (nvAccelHybridAsyncStart(this, fb, head, s)) return kIOReturnSuccess;
    }
    if (!s && vm && vm->fKva) {
        const unsigned char *rr = (const unsigned char *)res;
        w     = *(const volatile unsigned short *)(rr + 0xb0);
        h     = *(const volatile unsigned short *)(rr + 0xb2);
        pitch = *(const volatile unsigned int   *)(rr + 0xb8);
        if ((unsigned long long)pitch < 4ull * w) NVIOP_FAIL(kIOReturnBadArgument, "resource %ux%u: +0xb8 reads %u, which is not a row pitch (need >= %u) — not a surface buffer", w, h, pitch, 4u * w);
        if ((unsigned long long)h * pitch > vm->fBytes) NVIOP_FAIL(kIOReturnOverrun, "resource %ux%u pitch %u exceeds its %llu bytes", w, h, pitch, (unsigned long long)vm->fBytes);
        src = (const volatile unsigned int *)vm->fKva; fromRes = true;
        if (!w || !h || pitch < 4) NVIOP_FAIL(kIOReturnBadArgument, "source geometry %ux%u pitch %u", w, h, pitch);
        return nvAccelCopyScanout(a, fb, head, src, w, h, pitch, srcFmt, from10, fromRes);
    }
    if (!s) NVIOP_FAIL(kIOReturnUnsupported, "plane resource %p is not an NVResource with a CPU mapping, and there is no IOSurface", ro);
    if (gNmFlatSkip && head < 5 && fb->metaCast("NVRMNVDAFramebuffer") && nvAccelFlatHeld(this, head, s)) {
        // a frame of one flat colour, held back: the previous picture stays (nmflatskip)
        OSAddAtomic64(1, &gCntFlatHeld);
        return kIOReturnSuccess;
    }
    if (nvAccelIopFlip(fb, head, s, this)) {
        OSAddAtomic64(1, &gCntIopSrcSurf); OSAddAtomic64(1, &gCntIopOk); OSAddAtomic64(1, &gCntIopOkHead[head]);
        return kIOReturnSuccess;
    }
    if (gNmHybrid >= NMH_DMA && nvAccelHybridDma(this, fb, head, s)) {
        // the copy engine wrote the frame into a buffer the panel driver owns, and the plane was flipped to it (nmhybrid=4)
        OSAddAtomic64(1, &gCntIopSrcSurf); OSAddAtomic64(1, &gCntIopOk); OSAddAtomic64(1, &gCntIopOkHead[head]);
        return kIOReturnSuccess;
    }
    if (gNmHybrid >= NMH_IMPORT && nvAccelHybridImport(fb, head, s, gNmHybridP2P ? vm : nullptr)) {
        // zero copy where possible; at levels 3/4 this runs for frames the DMA path did not take (surface still in system memory)
        OSAddAtomic64(1, &gCntIopSrcSurf); OSAddAtomic64(1, &gCntIopOk); OSAddAtomic64(1, &gCntIopOkHead[head]);
        return kIOReturnSuccess;
    }
    return nvAccelCopySurface(this, a, fb, head, s);
}

static int nvacceliop_sysctl SYSCTL_HANDLER_ARGS
{
    int v = gNvIop;
    int err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || req->newptr == 0) return err;
    NVAccel *a = NVAccel::forDisplay();
    if (!a) return ENXIO;
    if (v) {
        OSDictionary *caps = OSDictionary::withCapacity(2);
        if (!caps) return ENOMEM;
        caps->setObject("DisplayPipeSupported", kOSBooleanTrue);
        caps->setObject("TransactionsSupported", kOSBooleanTrue);
        a->setProperty("IOAccelDisplayPipeCapabilities", caps);
        caps->release();
        gNvIop = 1;
        ALOG("iop: debug.nvaccel_iop=1 -- capabilities published, transaction hooks OPEN");
    } else {
        gNvIop = 0;
        a->removeProperty("IOAccelDisplayPipeCapabilities");
        ALOG("iop: debug.nvaccel_iop=0 -- capabilities removed, transaction hooks answer as the base class");
    }
    return 0;
}
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_iop, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED | CTLFLAG_KERN,
            NULL, 0, nvacceliop_sysctl, "I",
            "K3: 1 = publish IOAccelDisplayPipeCapabilities and perform display-pipe transactions, 0 = behave as the base class (default)");

static int nvaccelfb_sysctl SYSCTL_HANDLER_ARGS
{
    int v = gNvAccelArmed;
    int err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || req->newptr == 0) return err;
    NVAccel::triggerFromSysctl(v);
    return 0;
}
SYSCTL_PROC(_debug, OID_AUTO, nvaccelfb, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED | CTLFLAG_KERN,
            NULL, 0, nvaccelfb_sysctl, "I",
            "register the NVIDIA framebuffer with the accelerator display machine (1 = found_framebuffer, 2 = family sweep)");
#define NVACCEL_CNT(nm, var, desc) SYSCTL_QUAD(_debug, OID_AUTO, nm, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&var, desc)
NVACCEL_CNT(nvaccel_vm_alloc,         gCntVmAlloc,        "NVVidMemory::allocPhysical successes");
NVACCEL_CNT(nvaccel_vm_alloc_bytes,   gCntVmAllocBytes,   "bytes of VRAM granted to NVVidMemory");
NVACCEL_CNT(nvaccel_vm_dealloc,       gCntVmDealloc,      "NVVidMemory::deallocPhysical calls with a handle");
NVACCEL_CNT(nvaccel_vm_dealloc_bytes, gCntVmDeallocBytes, "bytes of VRAM given back by NVVidMemory");
NVACCEL_CNT(nvaccel_vm_refused,       gCntVmRefused,      "allocPhysical refused by the framebuffer");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_vm_sticky, CTLFLAG_RW | CTLFLAG_LOCKED, &gVmSticky, 0, "1 = a surface keeps its VRAM across the family's dealloc/alloc (the memory the plugin draws into)");
NVACCEL_CNT(nvaccel_vm_parked,        gCntVmParked,       "VRAM kept when the family freed a surface's VRAM");
NVACCEL_CNT(nvaccel_vm_unparked,      gCntVmUnparked,     "allocations answered with the surface's kept VRAM");
NVACCEL_CNT(nvaccel_vm_park_released, gCntVmParkReleased, "kept VRAM released (resource freed or grown)");
NVACCEL_CNT(nvaccel_res_new,          gCntResNew,         "NVResource objects created");
NVACCEL_CNT(nvaccel_res_free,         gCntResFree,        "NVResource objects freed");
NVACCEL_CNT(nvaccel_map_commit,       gCntMapCommit,      "GPU page-table commits (MAP_MEMORY_DMA ok)");
NVACCEL_CNT(nvaccel_map_release,      gCntMapRelease,     "GPU page-table releases (UNMAP_ONLY)");
NVACCEL_CNT(nvaccel_map_free,         gCntMapFree,        "GPU VA ranges freed (nvAccelGpuVaFree)");
NVACCEL_CNT(nvaccel_iop_ok,           gCntIopOk,          "K3: display-pipe transactions copied to the panel");
NVACCEL_CNT(nvaccel_iop_ok_h0,        gCntIopOkHead[0],   "frames copied to head 0's panel");
NVACCEL_CNT(nvaccel_iop_ok_h1,        gCntIopOkHead[1],   "frames copied to head 1's panel");
NVACCEL_CNT(nvaccel_iop_ok_h2,        gCntIopOkHead[2],   "frames copied to head 2's panel");
NVACCEL_CNT(nvaccel_iop_ok_h3,        gCntIopOkHead[3],   "frames copied to head 3's panel");
NVACCEL_CNT(nvaccel_iop_ok_h4,        gCntIopOkHead[4],   "frames copied to head 4 (an Intel built-in panel, NMIntelFB)");
SYSCTL_UINT(_debug, OID_AUTO, nvaccel_heads_published, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, &gNvHeadsPublished, 0,
            "bit i = head i's framebuffer has published to the accelerator");
SYSCTL_UINT(_debug, OID_AUTO, nvaccel_heads_registered, CTLFLAG_RD | CTLFLAG_LOCKED, &gNvHeadsRegistered, 0,
            "bit i = head i's framebuffer was handed to the display machine (found_framebuffer)");
SYSCTL_UINT(_debug, OID_AUTO, nvaccel_heads_piped, CTLFLAG_RD | CTLFLAG_LOCKED, &gNvHeadsPiped, 0,
            "bit i = head i has a display pipe that drives ITS OWN framebuffer (pipe+0x98 read back)");
static_assert(kNvMaxFB == 5, "kNvMaxFB changed: add debug.nvaccel_iop_ok_h<i> for every new head");
NVACCEL_CNT(nvaccel_iop_fail,         gCntIopFail,        "K3: transactions refused (see the capped iop: log lines)");
NVACCEL_CNT(nvaccel_iop_empty,        gCntIopEmpty,       "K3: transactions with no plane (gamma/options only)");
NVACCEL_CNT(nvaccel_iop_src_res,      gCntIopSrcRes,      "K3: frames sourced from our VRAM resource");
NVACCEL_CNT(nvaccel_iop_src_surf,     gCntIopSrcSurf,     "K3: frames sourced from the IOSurface memory");
NVACCEL_CNT(nvaccel_iop_30bit,         gCntIop30,          "frames written to a 30-bit scanout");
NVACCEL_CNT(nvaccel_iop_half,          gCntIopHalf,        "frames converted from half-float RGhA");
NVACCEL_CNT(nvaccel_iop_l10r,         gCntIopL10r,        "frames narrowed from 10-bit l10r to the 8-bit scanout");
NVACCEL_CNT(nvaccel_iop_blank,        gCntIopBlank,       "K6: frames copied whose 64 samples were all ONE colour (a blank frame)");
static SInt64 gCntIopCopySkip;
NVACCEL_CNT(nvaccel_iop_copy_skip,    gCntIopCopySkip,    "frames kept on the panel because the surface's newest pixels were not yet in system memory");
static int    gIopFlip = 0;
static SInt64 gCntIopFlip, gCntIopFlipHome, gCntIopFlipNo[8];
SYSCTL_INT(_debug, OID_AUTO, nvaccel_iop_flip, CTLFLAG_RW | CTLFLAG_LOCKED | CTLFLAG_KERN, &gIopFlip, 0, "1 = scan the composited IOSurface out of its own VRAM (no copy)");
NVACCEL_CNT(nvaccel_iop_flips,        gCntIopFlip,        "frames scanned out of the surface's own VRAM (zero copy)");
NVACCEL_CNT(nvaccel_iop_flip_home,    gCntIopFlipHome,    "flips back to the boot scanout before a copied frame");
NVACCEL_CNT(nvaccel_iop_flip_lock,    gCntIopFlipNo[3],   "copied because the accelerator lock was busy");
NVACCEL_CNT(nvaccel_iop_flip_novram,  gCntIopFlipNo[4],   "copied because the surface has no RM VRAM");
NVACCEL_CNT(nvaccel_iop_flip_stale,   gCntIopFlipNo[5],   "copied because system memory holds the newest copy");
NVACCEL_CNT(nvaccel_iop_flip_refused, gCntIopFlipNo[7],   "copied because the framebuffer refused the flip");
static SInt64 gCntIopUnwritten, gCntIopCopyUnwritten;
// hybrid laptops (nm_hybrid.h): boot-arg nmhybrid, default off
SYSCTL_INT(_debug, OID_AUTO, nmhybrid, CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_KERN, &gNmHybrid, 0,
           "hybrid laptop path: 0 off, 1 copy changed pixels to the other GPU's panel, 2 scan out the composited surface in place");
NVACCEL_CNT(nmhybrid_owned,        gCntHyOwned,        "hybrid: frames written into the panel driver's own buffers and flipped to");
NVACCEL_CNT(nmhybrid_dma,          gCntHyDma,          "hybrid: frames the copy engine wrote straight into the panel driver's buffers");
NVACCEL_CNT(nmhybrid_dma_timeouts, gCntHyDmaTimeout,   "hybrid: copy-engine frames that timed out (buffer quarantined)");
NVACCEL_CNT(nmflat_held,            gCntFlatHeld,       "frames of one flat colour held back from the flip (nmflatskip)");
NVACCEL_CNT(nmhybrid_frames,        gCntHyFrames,       "hybrid: frames presented by copy to another GPU's panel");
NVACCEL_CNT(nmhybrid_words,         gCntHyWords,        "hybrid: pixels stored to the other GPU's scan-out");
NVACCEL_CNT(nmhybrid_words_skipped, gCntHyWordsSkipped, "hybrid: pixels not stored because they had not changed");
NVACCEL_CNT(nmhybrid_flips,         gCntHyFlips,        "hybrid: frames scanned out in place (zero copy)");
NVACCEL_CNT(nmhybrid_p2p,           gCntHyP2p,          "hybrid: frames scanned out of the NVIDIA GPU's memory through BAR1 (nmhybridp2p)");
NVACCEL_CNT(nmhybrid_import_fail,   gCntHyImportFail,   "hybrid: surfaces that could not be scanned out in place (copied instead)");
SYSCTL_INT(_debug, OID_AUTO, nmhybrid_async, CTLFLAG_RW | CTLFLAG_LOCKED, &gHyAsync, 0,
           "hybrid: 1 = wait/copy/present runs on a per-head worker, 0 = the old synchronous transaction");
NVACCEL_CNT(nmhybrid_async_frames,   gCntHyAsync,        "hybrid: frames completed by the asynchronous worker");
NVACCEL_CNT(nmhybrid_async_drop,     gCntHyAsyncDrop,    "hybrid: queued frames replaced by a newer one before the worker reached them");
SYSCTL_INT(_debug, OID_AUTO, nmhybrid_async_wait_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gHyAsyncWaitMaxUs, 0,
           "hybrid: longest WindowServer wait for the previous async transaction, us");
// Level 4 DMA stage timing (all in microseconds; average = total / nmhybrid_dma_tries).
NVACCEL_CNT(nmhybrid_dma_tries, gCntHyDmaTries, "hybrid: level-4 DMA frames that entered the staged frame path");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_wait_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaWaitLastUs, "DMA wait_render last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_wait_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaWaitMaxUs, "DMA wait_render max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_wait_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaWaitTotalUs, "DMA wait_render total us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_lookup_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaLookupLastUs, "DMA lock/lookup last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_lookup_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaLookupMaxUs, "DMA lock/lookup max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_lookup_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaLookupTotalUs, "DMA lock/lookup total us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_acquire_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaAcquireLastUs, "DMA acquire last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_acquire_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaAcquireMaxUs, "DMA acquire max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_acquire_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaAcquireTotalUs, "DMA acquire total us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_copy_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaCopyLastUs, "DMA ce_copy wall last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_copy_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaCopyMaxUs, "DMA ce_copy wall max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_copy_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaCopyTotalUs, "DMA ce_copy wall total us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_present_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaPresentLastUs, "DMA present last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_present_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaPresentMaxUs, "DMA present max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_present_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaPresentTotalUs, "DMA present total us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_frame_last_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaFrameLastUs, "DMA whole-frame last us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_frame_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaFrameMaxUs, "DMA whole-frame max us");
SYSCTL_QUAD(_debug, OID_AUTO, nmhybrid_dma_frame_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gHyDmaFrameTotalUs, "DMA whole-frame total us");
SYSCTL_INT(_debug, OID_AUTO, nmhybrid_dma_async, CTLFLAG_RW | CTLFLAG_LOCKED, &gHyDmaAsync, 0,
           "hybrid: 1 = level-4 copy submits asynchronously and waits without the accelerator/RM locks, 0 = old synchronous copy");
NVACCEL_CNT(nmhybrid_dma_async_frames, gCntHyDmaAsync, "hybrid: level-4 DMA frames copied with the lock-free async CE wait");
NVACCEL_CNT(nmhybrid_dma_miss_render, gCntHyDmaMissRender, "hybrid: level-4 frames skipped because the surface was not ready yet");
NVACCEL_CNT(nmhybrid_dma_miss_lock, gCntHyDmaMissLock, "hybrid: level-4 frames skipped because the accelerator family lock was busy");
NVACCEL_CNT(nmhybrid_dma_miss_fmt, gCntHyDmaMissFmt, "hybrid: level-4 frames skipped because the surface is not 8-bit BGRA");
NVACCEL_CNT(nmhybrid_dma_miss_size, gCntHyDmaMissSize, "hybrid: level-4 frames skipped because the surface does not match scan-out size/pitch");
NVACCEL_CNT(nmhybrid_dma_miss_notvram, gCntHyDmaMissNotVram, "hybrid: level-4 frames skipped because the newest pixels are already in system memory");
NVACCEL_CNT(nmhybrid_dma_miss_dmalen, gCntHyDmaMissDmaLen, "hybrid: level-4 frames skipped because the surface is longer than its GPU memory or panel buffer");
NVACCEL_CNT(nmhybrid_dma_miss_other, gCntHyDmaMissOther, "hybrid: level-4 frames skipped for another lock/lookup refusal");
NVACCEL_CNT(nmhybrid_dma_acquire_fail, gCntHyDmaAcquireFail, "hybrid: level-4 frames skipped because no panel buffer could be acquired");
NVACCEL_CNT(nmhybrid_dma_begin_fail, gCntHyDmaBeginFail, "hybrid: level-4 frames whose async CE begin failed and fell back to sync copy");
NVACCEL_CNT(nmhybrid_dma_sync, gCntHyDmaSync, "hybrid: level-4 frames that took the synchronous CE copy path");
NVACCEL_CNT(nmhybrid_dma_present_fail, gCntHyDmaPresentFail, "hybrid: level-4 frames whose panel flip failed after the copy");
NVACCEL_CNT(nvaccel_iop_flip_unwritten, gCntIopUnwritten,     "copied because the family marked VRAM newest on a copy the plugin never wrote");
NVACCEL_CNT(nvaccel_iop_copy_unwritten, gCntIopCopyUnwritten, "copied frames that skipped the page-off because the plugin never wrote the VRAM copy");
// The two decisions the display pipe makes from the family's validity bits, kept as pure functions so they can be
// exercised outside the kernel (tools/test_iop_flip_gate.py). vramNewest is the family's bit (valid[6] & plane);
// sysmemCurrent is valid[0] & plane; pluginWrote is nvAccelPluginWrote(): the resource's recorded write cookie equals the
// allocation cookie of the VRAM it holds now.
// A zero-copy flip scans VRAM out directly, so it needs a VRAM copy that holds a frame: the family's bit alone is not
// enough, the plugin must have written it (its dirty escape sets both).
static inline bool nvAccelIopVramFlippable(bool vramNewest, bool pluginWrote) { return vramNewest && pluginWrote; }
// A copied frame is read from system memory. When the family says that copy is stale, the resource is paged off VRAM
// first; a VRAM copy the plugin never wrote holds nothing worth paging, and paging it would overwrite the pixels the
// plugin copied out. Such a surface is read as it is.
static inline bool nvAccelIopCopyNeedsPageoff(bool sysmemCurrent, bool pluginWrote) { return !sysmemCurrent && pluginWrote; }
static inline bool nvAccelPluginWrote(unsigned long long wroteCookie, unsigned long long allocCookie) { return wroteCookie != 0 && wroteCookie == allocCookie; }
static bool nvAccelResPluginWrote(NVResource *res) { NVVidMemory *vm = res ? nvres_vidmem(res) : nullptr; return vm && nvAccelPluginWrote(res->fPluginWroteCookie, vm->fAllocationCookie); }
static SInt64 gCntIopFlipHit, gCntIopFlipMiss;
NVACCEL_CNT(nvaccel_iop_flip_hit,     gCntIopFlipHit,     "swaps resolved from the cache (no accelerator lock)");
NVACCEL_CNT(nvaccel_iop_flip_miss,    gCntIopFlipMiss,    "swaps that resolved under the accelerator lock");
static int    gIopAsync = 1;

/*
 * Frame completion off WindowServer's thread. NVIDIA's display path never makes the compositor wait for the GPU: a flip
 * completes on the display engine's flip event, and a flip ordered behind a fence waits for it in a worker
 * (nvidia-drm-modeset.c:636/692). Here WindowServer waited for every composite to finish on the GPU before swapping
 * (issue #196: ~1.3 ms of each 6.9 ms frame at 144 Hz, ~95-105 presents/s). Now the plugin marks the surfaces a
 * WindowServer command buffer renders as pending when it commits and ready when the GPU has finished them, and the swap
 * waits for that here: on the async flip thread for a zero-copy flip, before reading for a copied frame. A mark answers
 * 0 while this is on; the plugin keeps WindowServer's own wait when it answers anything else.
 */
static int gSurfGpuOn = 1;
static SInt64 gCntSurfMarks, gCntSurfWaits, gCntSurfTimeouts;
static int gSurfWaitMaxUs;
static const unsigned kSurfGpuWaitMs = 100;   // a GPU that has not finished a composite in 100 ms is hung; flip anyway
struct NVSurfPending { unsigned int id; unsigned int seq; };
static NVSurfPending gSurfPend[32];
static unsigned int gSurfPendSeq;
static IOLock *gSurfPendLock;
static IOLock *nvSurfLock()
{
    if (!gSurfPendLock) { IOLock *l = IOLockAlloc(); if (l && !OSCompareAndSwapPtr(nullptr, l, (void *volatile *)&gSurfPendLock)) IOLockFree(l); }
    return gSurfPendLock;
}
static void nvSurfMark(unsigned int id, bool pending)
{
    IOLock *l = nvSurfLock();
    if (!l || !id) return;
    IOLockLock(l);
    unsigned slot = 32, oldest = 0;
    for (unsigned i = 0; i < 32; i++) {
        if (gSurfPend[i].id == id) { slot = i; break; }
        if (slot == 32 && !gSurfPend[i].id) slot = i;
        if (gSurfPend[i].seq < gSurfPend[oldest].seq) oldest = i;
    }
    if (pending) {
        if (slot == 32) slot = oldest;   // 32 surfaces in flight at once is not a compositor; the oldest mark goes
        gSurfPend[slot].id = id; gSurfPend[slot].seq = ++gSurfPendSeq;
    } else if (slot < 32 && gSurfPend[slot].id == id) {
        gSurfPend[slot].id = 0;
        IOLockWakeup(l, gSurfPend, false);
    }
    IOLockUnlock(l);
    OSAddAtomic64(1, &gCntSurfMarks);
}
static bool nvSurfWaitReady(unsigned int id)
{
    IOLock *l = gSurfPendLock;
    if (!l || !id || !gSurfGpuOn) return true;   // switched off: marks left from before never hold a swap
    uint64_t start = mach_absolute_time(), deadline = 0;
    clock_interval_to_deadline(kSurfGpuWaitMs, kMillisecondScale, &deadline);
    bool waited = false, ready = true;
    IOLockLock(l);
    for (;;) {
        unsigned i = 0;
        while (i < 32 && gSurfPend[i].id != id) i++;
        if (i == 32) break;
        if (mach_absolute_time() >= deadline) { gSurfPend[i].id = 0; ready = false; break; }
        waited = true;
        IOLockSleepDeadline(l, gSurfPend, deadline, THREAD_UNINT);
    }
    IOLockUnlock(l);
    if (waited) {
        uint64_t ns = 0; absolutetime_to_nanoseconds(mach_absolute_time() - start, &ns);
        if ((int)(ns / 1000) > gSurfWaitMaxUs) gSurfWaitMaxUs = (int)(ns / 1000);
        OSAddAtomic64(1, ready ? &gCntSurfWaits : &gCntSurfTimeouts);
    }
    return ready;
}
// True when a GPU write to this surface is still marked pending (no wait).
static bool nvSurfIsPending(unsigned int id)
{
    IOLock *l = gSurfPendLock;
    if (!l || !id || !gSurfGpuOn) return false;
    bool p = false;
    IOLockLock(l);
    for (unsigned i = 0; i < 32 && !p; i++) p = gSurfPend[i].id == id;
    IOLockUnlock(l);
    return p;
}
// Unlocked page-off wait. A CPU lock of a surface WindowServer's GPU is still writing waits for that write inside
// NVResource::pageoff, which the family calls with the accelerator lock held; the wait (up to 100 ms) held that lock and
// every RM call that needs it (VRAM imports, allocations, dirty marks) queued behind it. With this on, the page-off lets go
// of the lock while it waits, only when the current thread owns it at one level, and takes it back before it goes on.
// On by default after field testing on RTX 3070 (#791: desktop-switch freezes 100-300 ms -> gone, stable);
// debug.nvaccel_pageoff_unlocked_wait=0 still turns it off.
static int gPoUnlocked = 1;
static SInt64 gCntPoUnlocked, gCntPoNotOwner;
static int gPoUnlockedMaxUs;
SYSCTL_INT(_debug, OID_AUTO, nvaccel_pageoff_unlocked_wait, CTLFLAG_RW | CTLFLAG_LOCKED, &gPoUnlocked, 0, "1 = a page-off waits for the GPU without the accelerator lock");
NVACCEL_CNT(nvaccel_pageoff_unlocked_waits,   gCntPoUnlocked, "page-offs that waited for the GPU without the accelerator lock");
NVACCEL_CNT(nvaccel_pageoff_locked_not_owner, gCntPoNotOwner, "page-offs with a pending surface that waited locked because the thread was not the lock's owner at one level");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_pageoff_unlocked_wait_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gPoUnlockedMaxUs, 0, "longest unlocked page-off wait, us");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_surface_gpu, CTLFLAG_RD | CTLFLAG_LOCKED, &gSurfGpuOn, 0, "1 = WindowServer swaps wait for GPU completion here (same value as nvaccel_surface_gpu_on)");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_surface_gpu_on, CTLFLAG_RW | CTLFLAG_LOCKED, &gSurfGpuOn, 0, "0 = WindowServer waits for its own composites again (the plugin re-asks every second)");
NVACCEL_CNT(nvaccel_surface_gpu_marks,    gCntSurfMarks,    "pending/ready marks from WindowServer");
NVACCEL_CNT(nvaccel_surface_gpu_waits,    gCntSurfWaits,    "swaps that waited here for their composite to finish");
NVACCEL_CNT(nvaccel_surface_gpu_timeouts, gCntSurfTimeouts, "swaps whose composite did not finish within 100 ms");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_surface_gpu_wait_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gSurfWaitMaxUs, 0, "longest swap wait for a composite, us");
static SInt64 gCntIopAsync, gCntIopAsyncRefused, gCntIopAsyncDrop;
SYSCTL_INT(_debug, OID_AUTO, nvaccel_iop_async, CTLFLAG_RW | CTLFLAG_LOCKED, &gIopAsync, 0, "1 = the swap runs on a thread call and completes through signalTransactionInterrupt (Apple's shape); 0 = the earlier synchronous flip");
NVACCEL_CNT(nvaccel_iop_async_flips,   gCntIopAsync,        "swaps completed asynchronously");
NVACCEL_CNT(nvaccel_iop_async_refused, gCntIopAsyncRefused, "async swaps NVKMS refused (that frame stayed off the panel)");
NVACCEL_CNT(nvaccel_iop_async_drop,    gCntIopAsyncDrop,    "frames dropped because a flip was still in flight past a refresh period");
static SInt64 gCntIopLate;
NVACCEL_CNT(nvaccel_iop_late,          gCntIopLate,         "frames kept on the panel because the previous flip had not reached it yet (framebuffer answered busy)");
// debug.nvaccel_bars: paint a colour strip into the scanout destination from inside the copy transaction. This is the
// one measurement the CRC counters cannot make -- they read what NVKMS believes the head is reading, this shows what
// the panel is actually being fed. Non-zero = on.
SYSCTL_INT(_debug, OID_AUTO, nvaccel_bars, CTLFLAG_RW | CTLFLAG_LOCKED, &gIopBars, 0,
           "1 = paint a colour strip into the scanout destination every 8th copy: visible on the panel means the accelerator's writes reach the head that scans");
NVACCEL_CNT(nvaccel_bars_paints, gCntIopBars, "colour strips painted into the scanout destination");
// The read-back pair. Sampled from the destination itself, so unlike the CRC counters these cannot be explaining away
// by "NVKMS thinks". Run the same scene twice (booted with a panel vs booted headless then hot-plugged) and diff them.
SYSCTL_INT(_debug, OID_AUTO, nvaccel_dst_hash, CTLFLAG_RD | CTLFLAG_LOCKED, &gDstHash, 0,
           "scanout-readback: 64-point hash of the destination right after the copy (what our writes actually left there)");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_dst_nz, CTLFLAG_RD | CTLFLAG_LOCKED, &gDstNz, 0,
           "scanout-readback: nonzero samples out of 64 in the destination right after the copy");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_src_hash, CTLFLAG_RD | CTLFLAG_LOCKED, &gSrcHash, 0,
           "scanout-readback: 64-point hash of the source surface for the same transaction");
SYSCTL_INT(_debug, OID_AUTO, nvaccel_src_nz, CTLFLAG_RD | CTLFLAG_LOCKED, &gSrcNz, 0,
           "scanout-readback: nonzero samples out of 64 in the source surface");
NVACCEL_CNT(nvaccel_dst_samples, gCntDstSamples, "transactions that sampled the scanout destination after the copy");
static int gCrcHead = 0;
SYSCTL_INT(_debug, OID_AUTO, nvaccel_crc_head, CTLFLAG_RW | CTLFLAG_LOCKED, &gCrcHead, 0, "b85k-crc: which head debug.nvaccel_crc reads");
static int nvaccel_crc_sysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_crc, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, 0, nvaccel_crc_sysctl, "I",
            "b85k-crc: display CRC32 of what head nvaccel_crc_head is showing (0 = unavailable)");
static int nvaccel_crccomp_sysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_crc_comp, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, 0, nvaccel_crccomp_sysctl, "I",
            "b85k-crc: compositor CRC32 only == the surface the head reads from memory (0 = unsupported)");
static int nvaccel_crcout_sysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_crc_out, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, 0, nvaccel_crcout_sysctl, "I",
            "b85k-crc: output/SOR CRC32 only == what the encoder actually sends down the link (0 = unsupported)");
static int nvaccel_crcsup_sysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_crc_sup, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, 0, nvaccel_crcsup_sysctl, "I",
            "b85k-crc: bitmask of CRC sources this head supports (1 compositor, 2 output, 4 query failed)");

// ---- head hardware-state debug (ogkm patch 620-head-hwstate-debug) --------
// One reader, many names: each oid's arg2 selects the field.  Head fields
// come from the head nvaccel_crc_head selects; the counters are kapi-global
// (display events that reached kapi's dispatcher since load).
enum {
    kHsHeadActive = 0, kHsConnDriven, kHsConnActive, kHsOrType, kHsOrProto,
    kHsOrMask, kHsOwnerHead, kHsHwHeads, kHsDpys, kHsRmId, kHsFmt, kHsRate,
    kEvtDpyChanged, kEvtDynConn, kEvtFlip, kEvtTotal,
};
static int nvaccel_headstate_sysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_active, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsHeadActive, nvaccel_headstate_sysctl, "I",
            "head hwstate: 1 = api head active (activeDpys non-empty)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_conn, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsConnDriven, nvaccel_headstate_sysctl, "I",
            "head hwstate: 1 = headState.pConnectorEvo != NULL (head drives a connector)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_connact, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsConnActive, nvaccel_headstate_sysctl, "I",
            "head hwstate: 1 = the connector's primary OR is owned by a head");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_ortype, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsOrType, nvaccel_headstate_sysctl, "I",
            "head hwstate: connector or.type (NV0073_CTRL_SPECIFIC_OR_TYPE_*, 0xff = none)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_orproto, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsOrProto, nvaccel_headstate_sysctl, "I",
            "head hwstate: connector or.protocol (NV0073_CTRL_SPECIFIC_OR_PROTOCOL_*, 0xff = none)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_ormask, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsOrMask, nvaccel_headstate_sysctl, "I",
            "head hwstate: connector OR mask (0 = no OR assigned -- encoder cannot run)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_owner, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsOwnerHead, nvaccel_headstate_sysctl, "I",
            "head hwstate: head mask owning the connector's primary OR");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_hwhm, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsHwHeads, nvaccel_headstate_sysctl, "I",
            "head hwstate: hwHeadsMask of the api head");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_dpys, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsDpys, nvaccel_headstate_sysctl, "I",
            "head hwstate: activeDpys opaque mask");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_rmid, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsRmId, nvaccel_headstate_sysctl, "I",
            "head hwstate: activeRmId (nonzero only while a mode is being driven by this head)");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_fmt, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsFmt, nvaccel_headstate_sysctl, "I",
            "head hwstate: colorFormat the head drives");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_hs_rate, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kHsRate, nvaccel_headstate_sysctl, "I",
            "head hwstate: display rate the head drives");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_evt_dpych, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kEvtDpyChanged, nvaccel_headstate_sysctl, "I",
            "kapi events: NVKMS_EVENT_TYPE_DPY_CHANGED count");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_evt_dynconn, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kEvtDynConn, nvaccel_headstate_sysctl, "I",
            "kapi events: NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED count");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_evt_flip, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kEvtFlip, nvaccel_headstate_sysctl, "I",
            "kapi events: NVKMS_EVENT_TYPE_FLIP_OCCURRED count");
SYSCTL_PROC(_debug, OID_AUTO, nvaccel_evt_total, CTLTYPE_INT | CTLFLAG_RD | CTLFLAG_LOCKED, 0, kEvtTotal, nvaccel_headstate_sysctl, "I",
            "kapi events: all display events that reached kapi's dispatcher");

static bool gSysctlInstalled = false;
static void nvaccelInstallSysctl(void)
{
    if (gSysctlInstalled) return;
#ifdef NMX_ACCEL
    // only this one: the NVIDIA accelerator may be loaded too, and owns the debug.nvaccel* names
    sysctl_register_oid(&sysctl__debug_nmxaccel_headless);
    gSysctlInstalled = true;
#else
    sysctl_register_oid(&sysctl__debug_nvaccelfb);
    sysctl_register_oid(&sysctl__debug_nvaccel_headless);
    sysctl_register_oid(&sysctl__debug_nvgpu_power_mw);
    sysctl_register_oid(&sysctl__debug_nvgpu_power_avg_mw);
    sysctl_register_oid(&sysctl__debug_nvgpu_power_limit_mw);
    sysctl_register_oid(&sysctl__debug_nvgpu_clock_mhz);
    sysctl_register_oid(&sysctl__debug_nvgpu_mem_clock_mhz);
    sysctl_register_oid(&sysctl__debug_nvgpu_temp_c);
    sysctl_register_oid(&sysctl__debug_nvgpu_pstate);
    sysctl_register_oid(&sysctl__debug_nvrm_telemetry_ok);
    sysctl_register_oid(&sysctl__debug_nvrm_telemetry_fail);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_alloc);       sysctl_register_oid(&sysctl__debug_nvaccel_vm_alloc_bytes);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_dealloc);     sysctl_register_oid(&sysctl__debug_nvaccel_vm_dealloc_bytes);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_refused);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_sticky);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_parked);      sysctl_register_oid(&sysctl__debug_nvaccel_vm_unparked);
    sysctl_register_oid(&sysctl__debug_nvaccel_vm_park_released);
    sysctl_register_oid(&sysctl__debug_nvaccel_res_new);        sysctl_register_oid(&sysctl__debug_nvaccel_res_free);
    sysctl_register_oid(&sysctl__debug_nvaccel_map_commit);     sysctl_register_oid(&sysctl__debug_nvaccel_map_release);
    sysctl_register_oid(&sysctl__debug_nvaccel_map_free);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok);         sysctl_register_oid(&sysctl__debug_nvaccel_iop_fail);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_empty);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_src_res);    sysctl_register_oid(&sysctl__debug_nvaccel_iop_src_surf); sysctl_register_oid(&sysctl__debug_nvaccel_iop_l10r); sysctl_register_oid(&sysctl__debug_nvaccel_iop_30bit); sysctl_register_oid(&sysctl__debug_nvaccel_iop_half);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_blank);      sysctl_register_oid(&sysctl__debug_nvaccel_iop_copy_skip);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip);       sysctl_register_oid(&sysctl__debug_nvaccel_iop_flips);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_home);  sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_lock);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_novram); sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_stale);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_unwritten); sysctl_register_oid(&sysctl__debug_nvaccel_iop_copy_unwritten);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_refused);
    sysctl_register_oid(&sysctl__debug_nvaccel_crc_head);       sysctl_register_oid(&sysctl__debug_nvaccel_crc);
    sysctl_register_oid(&sysctl__debug_nvaccel_crc_comp);       sysctl_register_oid(&sysctl__debug_nvaccel_crc_out);
    sysctl_register_oid(&sysctl__debug_nvaccel_crc_sup);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_active);      sysctl_register_oid(&sysctl__debug_nvaccel_hs_conn);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_connact);     sysctl_register_oid(&sysctl__debug_nvaccel_hs_ortype);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_orproto);     sysctl_register_oid(&sysctl__debug_nvaccel_hs_ormask);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_owner);       sysctl_register_oid(&sysctl__debug_nvaccel_hs_hwhm);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_dpys);        sysctl_register_oid(&sysctl__debug_nvaccel_hs_rmid);
    sysctl_register_oid(&sysctl__debug_nvaccel_hs_fmt);         sysctl_register_oid(&sysctl__debug_nvaccel_hs_rate);
    sysctl_register_oid(&sysctl__debug_nvaccel_evt_dpych);      sysctl_register_oid(&sysctl__debug_nvaccel_evt_dynconn);
    sysctl_register_oid(&sysctl__debug_nvaccel_evt_flip);       sysctl_register_oid(&sysctl__debug_nvaccel_evt_total);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_hit);   sysctl_register_oid(&sysctl__debug_nvaccel_iop_flip_miss);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_async);      sysctl_register_oid(&sysctl__debug_nvaccel_iop_async_flips);
    { extern struct sysctl_oid sysctl__debug_nvaccel_svdiag; sysctl_register_oid(&sysctl__debug_nvaccel_svdiag); }
    sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu);    sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu_on);
    sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu_marks); sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu_waits);
    sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu_timeouts); sysctl_register_oid(&sysctl__debug_nvaccel_surface_gpu_wait_max_us);
    sysctl_register_oid(&sysctl__debug_nvaccel_pageoff_unlocked_wait); sysctl_register_oid(&sysctl__debug_nvaccel_pageoff_unlocked_waits);
    sysctl_register_oid(&sysctl__debug_nvaccel_pageoff_locked_not_owner); sysctl_register_oid(&sysctl__debug_nvaccel_pageoff_unlocked_wait_max_us);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_async_refused); sysctl_register_oid(&sysctl__debug_nvaccel_iop_async_drop);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_late);    sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok_h0);      sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok_h1);
    sysctl_register_oid(&sysctl__debug_nvaccel_bars);        sysctl_register_oid(&sysctl__debug_nvaccel_bars_paints);
    sysctl_register_oid(&sysctl__debug_nvaccel_dst_hash);    sysctl_register_oid(&sysctl__debug_nvaccel_dst_nz);
    sysctl_register_oid(&sysctl__debug_nvaccel_src_hash);    sysctl_register_oid(&sysctl__debug_nvaccel_src_nz);
    sysctl_register_oid(&sysctl__debug_nvaccel_dst_samples);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok_h2);      sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok_h3);
    { int lv = 0; const int present = PE_parse_boot_argn("nmhybrid", &lv, sizeof lv);
      gNmHybrid = nmh_level_parse(present, lv);
      if (present) ALOG("hybrid: switch level %d (boot-arg nmhybrid=%d)%s", gNmHybrid, lv, gNmHybrid ? "" : " -- not 1 or 2, so OFF");
      if (gNmHybrid) {
          gNvIgpu = 1;
          ALOG("hybrid: head 4 display pipe enabled automatically (debug.nvaccel_igpu=1)");
      } }
    { int pv = 0; const int present = PE_parse_boot_argn("nmhybridp2p", &pv, sizeof pv);
      gNmHybridP2P = nmp_parse(present, pv);
      if (present) ALOG("hybrid: zero-copy from VRAM mode %d (boot-arg nmhybridp2p=%d)", gNmHybridP2P, pv); }
    { int fv = 0; const int present = PE_parse_boot_argn("nmflatskip", &fv, sizeof fv);
      gNmFlatSkip = nmh_flat_parse(present, fv);
      if (gNmFlatSkip) ALOG("flat frames: up to %u in a row are held back (boot-arg nmflatskip)", gNmFlatSkip); }
    sysctl_register_oid(&sysctl__debug_nmflat_held);
    sysctl_register_oid(&sysctl__debug_nmhybrid_p2p); sysctl_register_oid(&sysctl__debug_nmhybrid_owned); sysctl_register_oid(&sysctl__debug_nmhybrid_dma); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_timeouts);
    sysctl_register_oid(&sysctl__debug_nmhybrid);
    sysctl_register_oid(&sysctl__debug_nmhybrid_frames);        sysctl_register_oid(&sysctl__debug_nmhybrid_words);
    sysctl_register_oid(&sysctl__debug_nmhybrid_words_skipped); sysctl_register_oid(&sysctl__debug_nmhybrid_flips);
    sysctl_register_oid(&sysctl__debug_nmhybrid_import_fail);
    sysctl_register_oid(&sysctl__debug_nmhybrid_async);       sysctl_register_oid(&sysctl__debug_nmhybrid_async_frames);
    sysctl_register_oid(&sysctl__debug_nmhybrid_async_drop);  sysctl_register_oid(&sysctl__debug_nmhybrid_async_wait_max_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_tries);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_async); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_async_frames);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_render); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_lock);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_fmt); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_size);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_notvram); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_dmalen);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_miss_other); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_acquire_fail);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_begin_fail); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_sync);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_present_fail);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_wait_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_wait_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_wait_total_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_lookup_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_lookup_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_lookup_total_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_acquire_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_acquire_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_acquire_total_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_copy_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_copy_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_copy_total_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_present_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_present_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_present_total_us);
    sysctl_register_oid(&sysctl__debug_nmhybrid_dma_frame_last_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_frame_max_us); sysctl_register_oid(&sysctl__debug_nmhybrid_dma_frame_total_us);
    sysctl_register_oid(&sysctl__debug_nvaccel_iop_ok_h4);      sysctl_register_oid(&sysctl__debug_nvaccel_igpu);
    sysctl_register_oid(&sysctl__debug_nvaccel_heads_published); sysctl_register_oid(&sysctl__debug_nvaccel_heads_registered);
    sysctl_register_oid(&sysctl__debug_nvaccel_heads_piped);
    gSysctlInstalled = true;
    ALOG("sysctl debug.nvaccelfb installed -- `sudo sysctl -w debug.nvaccelfb=1` registers the framebuffer");
#endif
}

static inline void nvAccelZero(void *p, unsigned long n)
{ volatile unsigned char *b = (volatile unsigned char *)p; while (n--) *b++ = 0; }

static unsigned nvRmHandlesLogged;

static bool nvAccelRmHandles(NVAccel *owner, struct NVRMRmHandles *out)
{
    NVAccel *a = NVAccel::resolve(owner);
    if (!a) {
        if (nvRmHandlesLogged < 8) { nvRmHandlesLogged++;
            ALOG("nvAccelRmHandles: no NVAccel instance yet -- too early"); }
        return false;
    }
    if (!a->fFB) {
        if (nvRmHandlesLogged < 8) { nvRmHandlesLogged++;
            ALOG("nvAccelRmHandles: no framebuffer has published yet -- will retry"); }
        return false;
    }
    const OSSymbol *sym = OSSymbol::withCStringNoCopy(NVRM_GPUVA_FN_HANDLES);
    if (!sym) {
        if (nvRmHandlesLogged < 8) { nvRmHandlesLogged++;
            ALOG("nvAccelRmHandles: OSSymbol allocation failed"); }
        return false;
    }
    struct NVRMRmHandles h;
    nvAccelZero(&h, sizeof h);
    h.version = NVRM_GPUVA_ABI_VERSION;
    IOReturn r = a->fFB->callPlatformFunction(sym, false, &h, nullptr, nullptr, nullptr);
    sym->release();
    if (r != kIOReturnSuccess || !h.kapiDevice) {
        // The framebuffer rebuilds its NVKMS device when the first display appears (nvfbredev): the handle we cached
        // before that is a freed device, so drop the cache instead of handing it out again.
        a->fRmHandlesValid = false;
        if (nvRmHandlesLogged < 8) { nvRmHandlesLogged++;
            ALOG("nvAccelRmHandles: framebuffer gave no kapi device (ret 0x%x, kapiDevice %p)",
                 (unsigned)r, h.kapiDevice); }
        return false;
    }
    if (a->fRmHandlesValid && a->fRmHandles.kapiDevice != h.kapiDevice)
        ALOG("RM handles: the framebuffer rebuilt its NVKMS device (%p -> %p) -- the old handle is dead, using the new one",
             a->fRmHandles.kapiDevice, h.kapiDevice);
    a->fRmHandles = h; a->fRmHandlesValid = true;
    static unsigned nvRmHandlesAnnounced;
    if (nvRmHandlesAnnounced++ < 2)
        ALOG("RM handles: kapiDevice %p (hClient/hDevice resolved inside NVRM by name) "
             "*** the accelerator can now build GPU page tables ***", h.kapiDevice);
    *out = h;
    return true;
}

IOService *NVAccel::locateNVRM()
{
    if (fNVRM) return fNVRM;
    if (nvaccelMultiGpu()) {
        // the NVRM that attached to this accelerator's own PCI device, not whichever matches first
        if (IOService *prov = getProvider()) {
            if (OSIterator *it = prov->getClientIterator()) {
                while (OSObject *o = it->getNextObject()) {
                    IOService *c = OSDynamicCast(IOService, o);
                    if (c && !strcmp(c->getMetaClass()->getClassName(), "NVRM")) { fNVRM = c; break; }
                }
                it->release();
            }
            if (fNVRM) return fNVRM;
        }
    }
    OSDictionary *m = IOService::serviceMatching("NVRM");
    if (m) fNVRM = IOService::waitForMatchingService(m, 100ULL * 1000 * 1000);
    // Kepler/Maxwell/Pascal: no NVRM, but NVRMLegacy (NVIDIA's own resource manager behind NullMoth's bridge) serves the
    // same connections. Looked for only when NVRM is absent, so an RTX card's path is unchanged.
    if (!fNVRM) {
        OSDictionary *l = IOService::serviceMatching("NVRMLegacy");
        if (l) fNVRM = IOService::waitForMatchingService(l, 100ULL * 1000 * 1000);
    }
    return fNVRM;
}
static IOService *nvAccelNVRM(NVAccel *owner)
{
    NVAccel *a = NVAccel::resolve(owner);
    return a ? a->locateNVRM() : nullptr;
}

static IOReturn nvAccelGpuVaCall(NVAccel *owner, const char *fn, struct NVRMGpuVaRequest *g)
{
    IOService *nvrm = nvAccelNVRM(owner);
    if (!nvrm) return kIOReturnNotAttached;
    const OSSymbol *sym = OSSymbol::withCStringNoCopy(fn);
    if (!sym) return kIOReturnNoMemory;
    IOReturn r = nvrm->callPlatformFunction(sym, false, g, nullptr, nullptr, nullptr);
    sym->release();
    return r;
}

#define NVRM_SS_KERNEL_ABI 1
#include "../nvrm_surfshare_abi.h"
extern "C" {
void *_ZN13IOSurfaceRoot13lookupSurfaceEjP4task(void *root, unsigned int id, task_t task);
void *_ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej(void *accel, void *surface, unsigned int plane);
void  _ZN16IOAccelVidMemory4wireEv(void *vidmem);
void  _ZN20IOSurfaceDeviceCache10setCurrentEv(void *cache);
#if defined(NM_ERA) && NM_ERA < 1015
}
static inline void *_ZNK9IOSurface19getMemoryDescriptorEv(void *surface) { return _ZN9IOSurface19getMemoryDescriptorEv(surface); }
static inline unsigned int _ZNK9IOSurface12getSurfaceIDEv(void *surface) { return ((const IOSurface *)surface)->getSurfaceID(); }
extern "C" {
#else
void *_ZNK9IOSurface19getMemoryDescriptorEv(void *surface);
unsigned int _ZNK9IOSurface12getSurfaceIDEv(void *surface);
#endif
void  _ZN22IOGraphicsAccelerator29lock_busyEv(void *accel);
void  _ZN22IOGraphicsAccelerator211unlock_busyEv(void *accel);
}
static bool nvFamLock(NVAccel *a, bool tryOnly)
{
    unsigned char *b = (unsigned char *)a;
    IOLock *lk = *(IOLock *volatile *)(b + 0x88);
    if (!lk) return false;
    if (tryOnly) { if (!IOLockTryLock(lk)) return false; }
    else {
#if defined(NM_ERA) && NM_ERA < 1100
        // The waiter count beside the lock is not confirmed on these releases; the lock itself is (same place on all).
        IOLockLock(lk);
#else
        OSIncrementAtomic((volatile SInt32 *)(b + 0x90));
        IOLockLock(lk);
        OSDecrementAtomic((volatile SInt32 *)(b + 0x90));
#endif
    }
    _ZN22IOGraphicsAccelerator29lock_busyEv(a);
    a->acceleratorDidLock("", 0);
    return true;
}
static void nvFamUnlock(NVAccel *a)
{
    a->acceleratorWillUnlock("", 0);
    _ZN22IOGraphicsAccelerator211unlock_busyEv(a);
    IOLockUnlock(*(IOLock *volatile *)((unsigned char *)a + 0x88));
}
static unsigned gNVSVLockMiss;
enum { kNVSVPend = 512 };
static unsigned gNVSVPendId[kNVSVPend];
static NVResource *gNVSVPendResource[kNVSVPend];
static IOSimpleLock *gNVSVPendLock;
static bool nvSVPend(unsigned id, int op, NVResource *resource = nullptr)
{
    if (!id) return op == 1 ? false : false;
    if (!gNVSVPendLock) return op == 1 ? false : false;
    bool r = false; int freeSlot = -1;
    IOSimpleLockLock(gNVSVPendLock);
    for (int i = 0; i < kNVSVPend; i++) {
        if (gNVSVPendId[i] == id) {
            r = true;
            if (op == 0) { gNVSVPendId[i] = 0; gNVSVPendResource[i] = nullptr; }
            else if (op == 1) gNVSVPendResource[i] = resource;
            break;
        }
        if (!gNVSVPendId[i] && freeSlot < 0) freeSlot = i;
    }
    if (op == 1 && !r) { if (freeSlot >= 0) { gNVSVPendId[freeSlot] = id; gNVSVPendResource[freeSlot] = resource; r = true; } }
    else if (op == 1) r = true;
    IOSimpleLockUnlock(gNVSVPendLock);
    return r;
}
// A pending mark belongs to the resource that last dirtied the surface. Never
// dereference a device cache during destruction, or clear a newer owner's mark.
static void nvSVForgetResource(NVResource *resource)
{
    if (!resource || !gNVSVPendLock) return;
    IOSimpleLockLock(gNVSVPendLock);
    for (unsigned i = 0; i < kNVSVPend; i++) if (gNVSVPendResource[i] == resource) {
        gNVSVPendId[i] = 0;
        gNVSVPendResource[i] = nullptr;
    }
    IOSimpleLockUnlock(gNVSVPendLock);
}
static void    *gNVSVRoot;
static unsigned gNVSVOk, gNVSVRefused;
static inline void nvSVZero(void *p, unsigned long n) { volatile unsigned char *b = (volatile unsigned char *)p; while (n--) *b++ = 0; }

static unsigned gNVSVDirty, gNVSVDirtyRefused, gNVSVPageoff, gNVSVPageoffFail;
// sysctl debug.nvaccel_svdiag=N logs the next N surface dirty marks and page-offs (surface, result, path); 0 = off
static int gSVDiag;
SYSCTL_INT(_debug, OID_AUTO, nvaccel_svdiag, CTLFLAG_RW | CTLFLAG_LOCKED, &gSVDiag, 0, "log the next N surface dirty marks and page-offs");
static bool nvSVDiag() { return gSVDiag > 0 && OSDecrementAtomic(&gSVDiag) > 0; }
static unsigned nvAccelSurfDirty(void *cache, NVResource *res, unsigned plane)
{
    volatile unsigned char *r = (volatile unsigned char *)res;
    unsigned char type = r[kNvResType];
    unsigned int fl = *(volatile unsigned int *)(r + kNvResFlags);
    volatile unsigned short *valid = *(unsigned short *volatile *)(r + kNvResValid);
    if (type != 0xc0 || (fl & 0x8000) || !valid || plane > 15) return NVRM_SS_NO_CACHE;
    if (!gNVSVPendLock) gNVSVPendLock = IOSimpleLockAlloc();
    if (!nvSVPend(_ZNK9IOSurface12getSurfaceIDEv(*(void *volatile *)((unsigned char *)cache + 0x10)), 1, res)) return NVRM_SS_NO_CACHE;
    _ZN20IOSurfaceDeviceCache10setCurrentEv(cache);
    valid[6] |= (unsigned short)(1u << plane);
    valid[0] &= (unsigned short)~(1u << plane);
    { NVVidMemory *vm = nvres_vidmem(res); res->fPluginWroteCookie = vm ? vm->fAllocationCookie : 0; }
    return 0;
}
// The caller holds the accelerator family lock. The plugin can still write a
// retained allocation after the family unwires it; make that same backing active
// before marking the GPU copy current. Never allocate fresh memory for this case.
static bool nvAccelRestoreParkedForDirty(NVResource *res, NVVidMemory *vm, unsigned plane)
{
    if (!res || !vm || vm->fRmHandle || !vm->fParkHandle) return true;
    const volatile unsigned char *r = (const volatile unsigned char *)res;
    const unsigned flags = *(const volatile unsigned *)(r + kNvResFlags);
    const volatile unsigned short *valid = *(unsigned short *volatile const *)(r + kNvResValid);
    const unsigned long long want = *(const volatile unsigned long long *)((const unsigned char *)vm + 0x40);
    if (vm->fScanout || r[kNvResType] != 0xc0 || (flags & 0x8000) || !valid || plane > 15 ||
        !want || vm->fParkBytes < want)
        return true;  // Preserve the original refusal and CPU-copy fallback.
    // GPU-only parked backing has fParkPhys == 0 and fParkKva == null; it is still the same VRAM handle the plugin
    // draws into, so wire() must restore it here instead of refusing the dirty mark and forcing a CPU copy.
    void *const handle = vm->fParkHandle;
    void *const mapping = vm->fParkKva;
    const unsigned long long bytes = vm->fParkBytes, phys = vm->fParkPhys, cookie = vm->fParkCookie;
    // IOAccelVidMemory::wire calls allocPhysical and updates family accounting;
    // it does not page CPU pixels in. The size check above selects allocPhysical's
    // retained-allocation branch, which moves the existing backing without copying.
    _ZN16IOAccelVidMemory4wireEv(vm);
    return vm->fRmHandle == handle && vm->fKva == mapping && vm->fPhys == phys &&
        vm->fBytes == bytes && vm->fAllocationCookie == cookie && !vm->fParkHandle;
}
// The marks arrive through NVK's surface escape (NVRM_ESC_SURF_DIRTY with plane NVRM_SS_PLANE_GPU_MARK | pending): the
// WindowServer sandbox denies sysctl writes. Only WindowServer's own marks are taken, so no other process can hold a swap.
// The process name alone is not an identity (any user can run a binary called WindowServer), so the caller must also be
// the window server's account (or root).
static unsigned nvSurfGpuEscape(const struct NVRMSurfShareEsc *p)
{
    if (!gSurfGpuOn) return NVRM_SS_OFF;
    char nm[32] = { 0 };
    proc_selfname(nm, sizeof nm);
    if (strcmp(nm, "WindowServer") || !nvrm_uid_privileged((uint32_t)kauth_getuid())) return NVRM_SS_OFF;
    if (p->surfaceID) nvSurfMark(p->surfaceID, (p->plane & 1u) != 0);
    return 0;
}
static IOReturn nvAccelSurfVram(NVAccel *owner, struct NVRMSurfShareEsc *p, task_t task, unsigned cmd)
{
    if (p->version == NVRM_SURFSHARE_VERSION && cmd == NVRM_ESC_SURF_DIRTY && (p->plane & NVRM_SS_PLANE_GPU_MARK)) {
        p->hSrcClient = p->hSrcMemory = 0;
        p->status = nvSurfGpuEscape(p);
        return kIOReturnSuccess;
    }
    p->hSrcClient = p->hSrcMemory = 0;
    if (p->version != NVRM_SURFSHARE_VERSION) { p->status = NVRM_SS_BAD_VERSION; return kIOReturnSuccess; }
    // The plugin re-marks a surface after its last GPU write on the thread that releases the pending marks. A page-off
    // waiting for one of those marks holds the accelerator lock, so that re-mark must not wait for the lock: it is
    // dropped instead, and the mark taken at commit stands.
    const bool tryOnly = cmd == NVRM_ESC_SURF_DIRTY && (p->plane & NVRM_SS_PLANE_TRYLOCK);
    p->plane &= ~(NVRM_SS_PLANE_TRYLOCK | NVRM_SS_PLANE_GPU_MARK);
    // plane is a full uint32 from the caller and reaches IOGraphicsAccelerator2::deviceCacheForIOSurface
    // below. The plane > 15 refusals further down run after that call, and only on the dirty path.
    if (p->plane > 15) { p->status = NVRM_SS_NO_CACHE; return kIOReturnSuccess; }
    NVAccel *a = NVAccel::resolve(owner);
    struct NVRMRmHandles h; nvSVZero(&h, sizeof h);
    if (!task || !a || !nvAccelRmHandles(a, &h)) { p->status = NVRM_SS_OFF; return kIOReturnSuccess; }
    if (!gNVSVRoot) {
        OSDictionary *m = IOService::serviceMatching("IOSurfaceRoot");
        if (m) { gNVSVRoot = IOService::waitForMatchingService(m, 5ULL * 1000 * 1000 * 1000); m->release(); }
        if (!gNVSVRoot) { p->status = NVRM_SS_OFF; return kIOReturnSuccess; }
    }
    void *surf = _ZN13IOSurfaceRoot13lookupSurfaceEjP4task(gNVSVRoot, p->surfaceID, task);
    if (!surf) { p->status = NVRM_SS_NO_SURFACE; gNVSVRefused++; return kIOReturnSuccess; }
    if (!nvFamLock(a, tryOnly)) { ((OSObject *)surf)->release(); p->status = tryOnly ? NVRM_SS_BUSY : NVRM_SS_OFF; return kIOReturnSuccess; }
    void *cache = _ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej((void *)a, surf, p->plane);
    OSObject *ctx = cache ? *(OSObject *volatile *)((unsigned char *)cache + 0x20) : nullptr;
    NVResource *res = OSDynamicCast(NVResource, ctx);
    NVVidMemory *vm = res ? nvres_vidmem(res) : nullptr;
    if (cmd == NVRM_ESC_SURF_DIRTY) {
        const bool sameBacking = nvAccelRestoreParkedForDirty(res, vm, p->plane);
        p->status = (sameBacking && cache && res && vm && vm->fRmHandle)
            ? nvAccelSurfDirty(cache, res, p->plane) : NVRM_SS_NO_CACHE;
        if (p->status == 0) gNVSVDirty++; else gNVSVDirtyRefused++;
        if (nvSVDiag()) ALOG("SVDIAG dirty surface %u plane %u -> %#x (cache %d res %d vm %d)", p->surfaceID, p->plane, p->status,
                             cache ? 1 : 0, res ? 1 : 0, (vm && vm->fRmHandle) ? 1 : 0);
        if (gNVSVDirty + gNVSVDirtyRefused <= 6 || ((gNVSVDirty + gNVSVDirtyRefused) & 4095) == 0)
            ALOG("surfvram dirty: surface %u plane %u type 0x%x -> %#x (dirty %u, refused %u)", p->surfaceID, p->plane,
                 res ? (unsigned)((volatile unsigned char *)res)[kNvResType] : 0u, p->status, gNVSVDirty, gNVSVDirtyRefused);
        if (cache) ((OSObject *)cache)->release();
        nvFamUnlock(a);
        ((OSObject *)surf)->release();
        return kIOReturnSuccess;
    }
    if (vm && !vm->fRmHandle && !vm->fScanout) _ZN16IOAccelVidMemory4wireEv(vm);
    if (!cache || !res) p->status = NVRM_SS_NO_CACHE;
    else if (!vm || !vm->fRmHandle || !vm->fBytes) p->status = NVRM_SS_NO_VRAM;
    else if (p->size > vm->fBytes) p->status = NVRM_SS_TOO_SMALL;
    else {
        struct NVRMSurfShareRm g; nvSVZero(&g, sizeof g);
        g.version = NVRM_SS_RM_VERSION; g.op = NVRM_SS_RM_SHARE_KAPI;
        g.kapiDevice = h.kapiDevice; g.kapiMemory = vm->fRmHandle; g.target = p->hClient; g.status = NVRM_SS_OFF;
        IOService *nvrm = nvAccelNVRM(a);
        const OSSymbol *sym = OSSymbol::withCStringNoCopy(NVRM_SS_FN_RM);
        if (nvrm && sym && nvrm->callPlatformFunction(sym, false, &g, nullptr, nullptr, nullptr) == kIOReturnSuccess) {}
        if (sym) sym->release();
        p->status = g.status; p->hSrcClient = g.hClient; p->hSrcMemory = g.hObject; p->size = vm->fBytes;
    }
    if (p->status == 0) gNVSVOk++; else gNVSVRefused++;
    if (gNVSVOk + gNVSVRefused <= 8 || ((gNVSVOk + gNVSVRefused) & 1023) == 0)
        ALOG("surfvram: surface %u plane %u -> cache %p res %p vidmem %p (%llu B) -> client %#x mem %#x status %#x (ok %u, refused %u)",
             p->surfaceID, p->plane, cache, res, vm, vm ? vm->fBytes : 0ull, p->hSrcClient, p->hSrcMemory, p->status, gNVSVOk, gNVSVRefused);
    if (cache) ((OSObject *)cache)->release();
    nvFamUnlock(a);
    ((OSObject *)surf)->release();
    return kIOReturnSuccess;
}

#include <mach/mach_time.h>
static IOLock *volatile gNVSVStageLock;
static IOBufferMemoryDescriptor *gNVSVStageBuf;
static unsigned gNVSVStaged, gNVSVStageNoBuf, gNVSVStageBackoff;
static IOLock *nvSVStageLock(void)
{
    if (!gNVSVStageLock) {
        IOLock *l = IOLockAlloc();
        if (l && !OSCompareAndSwapPtr(nullptr, l, (void *volatile *)&gNVSVStageLock)) IOLockFree(l);
    }
    return gNVSVStageLock;
}
static IOBufferMemoryDescriptor *nvSVStage(unsigned long long len)
{
    if (gNVSVStageBuf && gNVSVStageBuf->getLength() >= len) return gNVSVStageBuf;
    if (len > (64ull << 20) || gNVSVStageBackoff) { if (gNVSVStageBackoff) gNVSVStageBackoff--; return nullptr; }
    const unsigned long long want = (len + 0xFFFFFull) & ~0xFFFFFull;
    IOBufferMemoryDescriptor *b = IOBufferMemoryDescriptor::withOptions(kIODirectionInOut | kIOMemoryPhysicallyContiguous,
                                                                      (vm_size_t)want, PAGE_SIZE);
    if (b && b->prepare() != kIOReturnSuccess) { b->release(); b = nullptr; }
    if (!b) {
        gNVSVStageNoBuf++; gNVSVStageBackoff = 1024;
        ALOG("surfvram pageoff: no %llu B physically contiguous staging buffer (miss %u) -- per-page copies for the next 1024", want, gNVSVStageNoBuf);
        return nullptr;
    }
    if (gNVSVStageBuf) { gNVSVStageBuf->complete(); gNVSVStageBuf->release(); }
    gNVSVStageBuf = b;
    ALOG("surfvram pageoff: staging buffer %llu B, physically contiguous", want);
    return b;
}

// The family's own page-off. From 10.12 on it forwards to the short form, whose base body is empty; before 10.12 the
// family has no body at all, so there is nothing to call.
#if defined(NM_ERA) && NM_ERA < 1012
#define NV_FAM_PAGEOFF(ev, a1, out, a3) ((void)(ev), (void)(a1), (void)(out), (void)(a3))
#else
#define NV_FAM_PAGEOFF(ev, a1, out, a3) IOAccelResource2::pageoff(ev, a1, out, a3)
#endif
void NVResource::pageoff(IOAccelEvent *ev, bool a1, bool *out, unsigned long long a3)
{
    volatile unsigned char *r = (volatile unsigned char *)this;
    void *cache = *(void *volatile *)(r + kNvResCache);
    NVVidMemory *vm = nvres_vidmem(this);
    struct NVRMRmHandles h; nvSVZero(&h, sizeof h);
    void *surf = (r[kNvResType] == 0xc0 && cache) ? *(void *volatile *)((unsigned char *)cache + 0x10) : nullptr;
    if (nvSVDiag()) {
        volatile unsigned short *vd = *(unsigned short *volatile *)(r + kNvResValid);
        ALOG("SVDIAG pageoff surface %u type 0x%x vm %d rm %d scanout %d valid0 %#x valid6 %#x", surf ? _ZNK9IOSurface12getSurfaceIDEv(surf) : 0u,
             (unsigned)r[kNvResType], vm ? 1 : 0, (vm && vm->fRmHandle) ? 1 : 0, vm ? (int)vm->fScanout : -1, vd ? vd[0] : 0xffff, vd ? vd[6] : 0xffff);
    }
    if (!surf || !vm || !vm->fRmHandle || vm->fScanout || !vm->fBytes || !nvAccelRmHandles(fAccel, &h)) {
        NV_FAM_PAGEOFF(ev, a1, out, a3);
        return;
    }
    // a CPU lock that arrives while WindowServer's GPU is still writing this surface waits for that write first, as a
    // normal IOSurfaceLock does on Apple's drivers (the commit marked it pending; see nvmtl_ws_mark_pending)
    // While the accelerator lock is free (the unlocked wait below) another thread may drop the last reference to this
    // resource or to its accelerator. Both are held until this function returns, so nothing here ever reads freed memory;
    // whatever the family changed meanwhile is read again after the lock is back.
    struct NVHold { OSObject *o = nullptr; ~NVHold() { if (o) o->release(); } } holdRes, holdAccel;
    {   const unsigned sid = _ZNK9IOSurface12getSurfaceIDEv(surf);
        NVAccel *a = NVAccel::resolve(fAccel);
        if (gPoUnlocked && a && nvSurfIsPending(sid) && a->mayRelease()) {
            const uint64_t t0 = mach_absolute_time();
            retain(); holdRes.o = this;
            a->retain(); holdAccel.o = a;
            nvFamUnlock(a);
            nvSurfWaitReady(sid);
            nvFamLock(a, false);
            uint64_t ns = 0; absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
            if ((int)(ns / 1000) > gPoUnlockedMaxUs) gPoUnlockedMaxUs = (int)(ns / 1000);
            OSAddAtomic64(1, &gCntPoUnlocked);
            // while the lock was free the family may have changed the resource: read everything again
            cache = *(void *volatile *)(r + kNvResCache);
            vm = nvres_vidmem(this);
            surf = (r[kNvResType] == 0xc0 && cache) ? *(void *volatile *)((unsigned char *)cache + 0x10) : nullptr;
            if (!surf || !vm || !vm->fRmHandle || vm->fScanout || !vm->fBytes || !nvAccelRmHandles(fAccel, &h)) { NV_FAM_PAGEOFF(ev, a1, out, a3); return; }
        } else {
            if (gPoUnlocked && a && nvSurfIsPending(sid)) OSAddAtomic64(1, &gCntPoNotOwner);
            nvSurfWaitReady(sid);
        }
    }
    IOMemoryDescriptor *md = (IOMemoryDescriptor *)_ZNK9IOSurface19getMemoryDescriptorEv(surf);
    if (!md || md->prepare(kIODirectionNone) != kIOReturnSuccess) {
        gNVSVPageoffFail++;
        ALOG("surfvram pageoff: res %p surface pages could not be wired (md %p) -- family pageoff instead", this, md);
        NV_FAM_PAGEOFF(ev, a1, out, a3);
        return;
    }
    bool mayUnwire = true;
    unsigned long long len = md->getLength();
    if (len > vm->fBytes) len = vm->fBytes;
    unsigned long long pages = (len + 4095) >> 12;
    bool ok = false; unsigned st = NVRM_SS_OFF; unsigned long long usec = 0, cpuUs = 0;
    bool staged = false;
    if (IOLock *lk = nvSVStageLock()) {
        IOLockLock(lk);
        IOBufferMemoryDescriptor *sb = nvSVStage(len);
        IOByteCount sl = 0;
        addr64_t sp = sb ? sb->getPhysicalSegment(0, &sl, kIOMemoryMapperNone) : 0;
        unsigned long long *spa = (sp && sl >= len && pages) ? (unsigned long long *)IOMalloc(pages * sizeof *spa) : nullptr;
        if (spa) {
            for (unsigned long long k = 0; k < pages; k++) spa[k] = sp + k * 4096;
            struct NVRMSurfPageoff q; nvSVZero(&q, sizeof q);
            q.version = NVRM_SS_RM_VERSION; q.status = NVRM_SS_OFF; q.kapiDevice = h.kapiDevice; q.kapiMemory = vm->fRmHandle;
            q.pages = spa; q.pageCount = pages; q.length = len;
            IOService *nvrm = nvAccelNVRM(fAccel);
            const OSSymbol *sym = OSSymbol::withCStringNoCopy(NVRM_SS_FN_PAGEOFF);
            if (nvrm && sym) nvrm->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
            if (sym) sym->release();
            st = q.status; usec = q.usec;
            if (st == 0) {
                const uint64_t t0 = mach_absolute_time();
                const IOByteCount w = md->writeBytes(0, sb->getBytesNoCopy(), (IOByteCount)len);
                cpuUs = (mach_absolute_time() - t0) / 1000;
                ok = (w == (IOByteCount)len);
                if (!ok) st = NVRM_SS_TOO_SMALL;
                else gNVSVStaged++;
            } else if (st == 0x65u) {
                ALOG("surfvram pageoff: CE copy TIMED OUT into the staging buffer -- abandoning it (%llu B)", (unsigned long long)sb->getLength());
                gNVSVStageBuf = nullptr;
            }
            staged = true;
            IOFree(spa, pages * sizeof *spa);
        }
        IOLockUnlock(lk);
    }
    unsigned long long *pa = (!staged && pages) ? (unsigned long long *)IOMalloc(pages * sizeof *pa) : nullptr;
    if (pa) {
        unsigned long long i = 0;
        for (IOByteCount off = 0; i < pages; ) {
            IOByteCount seglen = 0;
            addr64_t phys = md->getPhysicalSegment(off, &seglen, kIOMemoryMapperNone);
            if (!phys || !seglen) break;
            for (IOByteCount k = 0; k < seglen && i < pages; k += 4096, off += 4096) pa[i++] = phys + k;
        }
        if (i == pages) {
            struct NVRMSurfPageoff q; nvSVZero(&q, sizeof q);
            q.version = NVRM_SS_RM_VERSION; q.status = NVRM_SS_OFF; q.kapiDevice = h.kapiDevice; q.kapiMemory = vm->fRmHandle;
            q.pages = pa; q.pageCount = pages; q.length = len;
            IOService *nvrm = nvAccelNVRM(fAccel);
            const OSSymbol *sym = OSSymbol::withCStringNoCopy(NVRM_SS_FN_PAGEOFF);
            if (nvrm && sym) nvrm->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
            if (sym) sym->release();
            st = q.status; usec = q.usec; ok = st == 0;
            if (st == 0x65u) mayUnwire = false;
        }
        IOFree(pa, pages * sizeof *pa);
    }
    if (mayUnwire) md->complete(kIODirectionNone);
    else ALOG("surfvram pageoff: res %p CE copy TIMED OUT -- surface pages stay wired (%llu B)", this, len);
    if (ok) {
        nvSVPend(_ZNK9IOSurface12getSurfaceIDEv(surf), 0);
        volatile unsigned short *valid = *(unsigned short *volatile *)(r + kNvResValid);
        if (valid) valid[0] |= 1;
        gNVSVPageoff++;
    } else gNVSVPageoffFail++;
    if (out) *out = ok;
    if (gNVSVPageoff + gNVSVPageoffFail <= 8 || ((gNVSVPageoff + gNVSVPageoffFail) & 1023) == 0)
        ALOG("surfvram pageoff: res %p %llu B on the copy engine -> %#x in %llu us%s + cpu %llu us (ok %u, failed %u, staged %u)",
             this, len, st, usec, staged ? " (staged)" : " (per page)", cpuUs, gNVSVPageoff, gNVSVPageoffFail, gNVSVStaged);
}

static IOSurface *gIopFlipFront[kNvMaxFB], *gIopFlipPrev[kNvMaxFB];
static bool gIopFlipped[kNvMaxFB];
static unsigned gIopFlipLogs;
static bool nvAccelIopFlipNo(int why) { OSAddAtomic64(1, &gCntIopFlipNo[why & 7]); return false; }
struct NVIopFlipCache { IOSurface *s; NVResource *res; NVVidMemory *vm; void *kmem; unsigned long long bytes; unsigned long long use; };
static NVIopFlipCache gIopFlipCache[8];
static IOSimpleLock *gIopFlipCacheLock;
static unsigned long long gIopFlipCacheTick;
static bool nvAccelIopCacheGet(IOSurface *s, NVResource **res, NVVidMemory **vm, void **kmem, unsigned long long *bytes)
{
    if (!gIopFlipCacheLock) return false;
    bool hit = false;
    IOSimpleLockLock(gIopFlipCacheLock);
    for (unsigned i = 0; i < 8; i++) if (gIopFlipCache[i].s == s) {
        NVVidMemory *v = gIopFlipCache[i].vm;
        if (v && v->fRmHandle == gIopFlipCache[i].kmem && v->fBytes == gIopFlipCache[i].bytes) {
            *res = gIopFlipCache[i].res; *vm = v; *kmem = gIopFlipCache[i].kmem; *bytes = gIopFlipCache[i].bytes;
            gIopFlipCache[i].use = ++gIopFlipCacheTick; hit = true;
        }
        break;
    }
    IOSimpleLockUnlock(gIopFlipCacheLock);
    return hit;
}
static void nvAccelIopCachePut(IOSurface *s, NVResource *res, NVVidMemory *vm, void *kmem, unsigned long long bytes)
{
    if (!gIopFlipCacheLock) { IOSimpleLock *l = IOSimpleLockAlloc(); if (l && !OSCompareAndSwapPtr(nullptr, l, (void *volatile *)&gIopFlipCacheLock)) IOSimpleLockFree(l); }
    if (!gIopFlipCacheLock) return;
    IOSurface *drop = nullptr;
    ((OSObject *)s)->retain();
    IOSimpleLockLock(gIopFlipCacheLock);
    unsigned k = 0;
    for (unsigned i = 0; i < 8; i++) {
        if (gIopFlipCache[i].s == s) { k = i; break; }
        if (!gIopFlipCache[i].s) { k = i; break; }
        if (gIopFlipCache[i].use < gIopFlipCache[k].use) k = i;
    }
    drop = gIopFlipCache[k].s;
    gIopFlipCache[k].s = s; gIopFlipCache[k].res = res; gIopFlipCache[k].vm = vm; gIopFlipCache[k].kmem = kmem;
    gIopFlipCache[k].bytes = bytes; gIopFlipCache[k].use = ++gIopFlipCacheTick;
    IOSimpleLockUnlock(gIopFlipCacheLock);
    if (drop) ((OSObject *)drop)->release();
}
extern "C" {
#if defined(NM_ERA) && NM_ERA < 1015
// one display-pipe class on these releases, so the same function carries that class's name
void _ZN19IOAccelDisplayPipe226signalTransactionInterruptEPv(void *pipe, void *arg);
#define _ZN18IOAccelDisplayPipe26signalTransactionInterruptEPv _ZN19IOAccelDisplayPipe226signalTransactionInterruptEPv
#else
void _ZN18IOAccelDisplayPipe26signalTransactionInterruptEPv(void *pipe, void *arg);
#endif
struct thread_call *thread_call_allocate(void (*func)(void *, void *), void *param0);
int thread_call_enter(struct thread_call *call);
}
// next/nextF: one frame WindowServer presented while the previous flip was still in flight past the bound, taken by
// the worker as soon as that flip lands (guarded by gIopAsLock, like busy's clearing).
struct NVIopAsync { void *pipe; IOService *fb; IOSurface *s; struct NVRMFlipRequest f; volatile SInt32 busy; struct thread_call *call;
                    IOSurface *next; struct NVRMFlipRequest nextF; };
static NVIopAsync gIopAs[kNvMaxFB];
static SInt32 gIopAsyncRefuseRun;
// WindowServer's next present waits here while the previous asynchronous flip is still on its way to the panel. It
// waited in IOSleep(1) steps, each overshooting by a millisecond or more - a large slice of a 6.9 ms frame at 144 Hz,
// where the desktop then ran near half the panel rate. The flip's worker wakes the waiter when it finishes; the busy
// flag is still re-read at least every 250 us. The bound is one refresh period and a quarter, published by the
// framebuffer from its mode (NVRMFlipWaitUs): a flip in flight lands at the next vblank, so a wait past that only
// holds WindowServer's thread; the frame is dropped instead and the next one follows the flip.
static IOLock *gIopAsLock;
static uint64_t nvAccelFlipWaitUs(IOService *fb)
{
    // A retained copy: a mode switch republishes the property, which releases the number getProperty would return.
    OSObject *o = fb ? fb->copyProperty("NVRMFlipWaitUs") : nullptr;
    OSNumber *n = OSDynamicCast(OSNumber, o);
    const uint64_t us = n ? n->unsigned64BitValue() : 0;
    if (o) o->release();
    return us ? us : 50000;   // before the framebuffer has a mode, the old 50 ms
}
// What the framebuffer's answer to a flip means for the frame: on the panel, kept (busy: the flip before it is still
// landing, the next present follows it), or refused (copied, and three in a row turn the asynchronous swap off).
enum { kNvFlipShown = 0, kNvFlipKept = 1, kNvFlipRefused = 2, kNvFlipAsleep = 3 };
static int nvAccelFlipOutcome(IOReturn rr)
{
    // NotReady: the framebuffer's head is in display sleep or the GPU is in standby (NVKMS answers "pm running"). That is not a
    // refusal: the frame has nowhere to go, and three of them in a row used to switch the asynchronous swap off for the rest of
    // the boot (issue 470: the hang after display sleep followed that switch).
    return rr == kIOReturnSuccess ? kNvFlipShown : rr == kIOReturnBusy ? kNvFlipKept : rr == kIOReturnNotReady ? kNvFlipAsleep : kNvFlipRefused;
}
static bool nvAccelIopAsyncBusy(const void *pipe)
{
    if (nvAccelHybridAsyncBusy(pipe)) return true;
    for (unsigned h = 0; h < kNvMaxFB; h++)
        if (gIopAs[h].pipe == pipe && __atomic_load_n(&gIopAs[h].busy, __ATOMIC_ACQUIRE)) return true;
    return false;
}
static void nvAccelIopAsyncRun(void *p0, void *)
{
    NVIopAsync *e = (NVIopAsync *)p0;
    const unsigned head = (unsigned)(e - gIopAs);
    IOSurface *s = e->s; e->s = nullptr;
  again:
    nvSurfWaitReady(s->getSurfaceID());   // WindowServer did not wait for this composite; the flip does, off its thread
    const OSSymbol *sym = OSSymbol::withCStringNoCopy("nvFlipToSurfacePure");
    IOReturn rr = sym ? e->fb->callPlatformFunction(sym, false, &e->f, nullptr, nullptr, nullptr) : kIOReturnNoMemory;
    if (sym) sym->release();
    const int outcome = nvAccelFlipOutcome(rr);
    if (outcome == kNvFlipShown) {
        gIopAsyncRefuseRun = 0;
        if (gIopFlipPrev[head]) ((OSObject *)gIopFlipPrev[head])->release();
        gIopFlipPrev[head] = gIopFlipFront[head]; gIopFlipFront[head] = s; gIopFlipped[head] = true;
        const SInt64 n = OSAddAtomic64(1, &gCntIopFlip); OSAddAtomic64(1, &gCntIopAsync);
        if (n < 4 || n == 600 || (n & 0xffff) == 0)
            ALOG("iop: ASYNC swap #%lld head %u: surface 0x%x %ux%u pitch %u scanned out of its own VRAM (flipResult %d)",
                 (long long)n + 1, head, s->getSurfaceID(), e->f.width, e->f.height, e->f.pitch, e->f.flipResult);
    } else if (outcome == kNvFlipKept) {
        OSAddAtomic64(1, &gCntIopLate);
        ((OSObject *)s)->release();
    } else if (outcome == kNvFlipAsleep) {
        ((OSObject *)s)->release();   // dropped without a strike against the asynchronous swap
    } else {
        OSAddAtomic64(1, &gCntIopAsyncRefused); OSAddAtomic64(1, &gCntIopFlipNo[7]);
        if (gIopFlipLogs < 8) { gIopFlipLogs++; ALOG("iop: async flip REFUSED (0x%x, flipResult %d) head %u -- that frame is not on the panel",
                                                     (unsigned)rr, e->f.flipResult, head); }
        if (++gIopAsyncRefuseRun >= 3 && gIopAsync) {
            gIopAsync = 0;
            ALOG("iop: b89k 3 async refusals in a row -- debug.nvaccel_iop_async=0 (synchronous flip, which copies on refusal)");
        }
        ((OSObject *)s)->release();
    }
    // A frame queued behind this flip follows it at once; otherwise the worker is free and the waiter is woken.
    IOSurface *queued = nullptr;
    if (gIopAsLock) {
        IOLockLock(gIopAsLock);
        queued = e->next; e->next = nullptr;
        if (queued) { for (unsigned i = 0; i < sizeof e->f; i++) ((volatile unsigned char *)&e->f)[i] = ((const volatile unsigned char *)&e->nextF)[i]; }
        else { __atomic_store_n(&e->busy, 0, __ATOMIC_RELEASE); IOLockWakeup(gIopAsLock, (event_t)&e->busy, false); }
        IOLockUnlock(gIopAsLock);
    } else {
        __atomic_store_n(&e->busy, 0, __ATOMIC_RELEASE);
    }
    _ZN18IOAccelDisplayPipe26signalTransactionInterruptEPv(e->pipe, nullptr);
    if (queued) { s = queued; goto again; }
}
static bool nvAccelIopAsyncStart(void *pipe, IOService *fb, unsigned head, IOSurface *s, const struct NVRMFlipRequest *f)
{
    NVIopAsync *e = &gIopAs[head];
    if (!gIopAsLock) { IOLock *l = IOLockAlloc(); if (l && !OSCompareAndSwapPtr(nullptr, l, (void *volatile *)&gIopAsLock)) IOLockFree(l); }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE)) {
        uint64_t end = 0; clock_interval_to_deadline((uint32_t)nvAccelFlipWaitUs(fb), kMicrosecondScale, &end);
        while (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && mach_absolute_time() < end) {
            if (!gIopAsLock) { IOSleep(1); continue; }
            uint64_t next = 0; clock_interval_to_deadline(250, kMicrosecondScale, &next);
            if (next > end) next = end;
            IOLockLock(gIopAsLock);
            if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE))
                IOLockSleepDeadline(gIopAsLock, (event_t)&e->busy, next, THREAD_UNINT);
            IOLockUnlock(gIopAsLock);
        }
    }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && gIopAsLock) {
        // Still in flight past the bound: this frame is queued for the worker instead of holding WindowServer any
        // longer, replacing an older queued frame (that one is the dropped frame the counter names).
        IOLockLock(gIopAsLock);
        if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && e->pipe == pipe && e->fb == fb) {
            IOSurface *old = e->next;
            ((OSObject *)s)->retain();
            e->next = s;
            for (unsigned i = 0; i < sizeof *f; i++) ((volatile unsigned char *)&e->nextF)[i] = ((const unsigned char *)f)[i];
            IOLockUnlock(gIopAsLock);
            if (old) { OSAddAtomic64(1, &gCntIopAsyncDrop); ((OSObject *)old)->release(); }
            return true;
        }
        IOLockUnlock(gIopAsLock);
    }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE)) {
        OSAddAtomic64(1, &gCntIopAsyncDrop);
        return true;
    }
    if (!e->call) e->call = thread_call_allocate(nvAccelIopAsyncRun, e);
    if (!e->call) return false;
    ((OSObject *)s)->retain();
    e->pipe = pipe; e->fb = fb; e->s = s;
    for (unsigned i = 0; i < sizeof *f; i++) ((volatile unsigned char *)&e->f)[i] = ((const unsigned char *)f)[i];
    __atomic_store_n(&e->busy, 1, __ATOMIC_RELEASE);
    thread_call_enter(e->call);
    return true;
}
static bool nvAccelIopFlip(IOService *fb, unsigned head, IOSurface *s, void *pipe)
{
    if (!gIopFlip || !fb || !s || head >= kNvMaxFB) return false;
    // zero-copy scan-out is an NVIDIA display-engine flip; another vendor's panel (NMIntelFB) always takes the copy
    if (!fb->metaCast("NVRMNVDAFramebuffer")) return false;
    NVAccel *a = NVAccel::forDisplay();
    if (!a) return nvAccelIopFlipNo(1);
    if (s->getPixelFormat() != 0x42475241u) return nvAccelIopFlipNo(2);
    NVResource *res = nullptr; NVVidMemory *vm = nullptr; void *kmem = nullptr; unsigned long long bytes = 0;
    if (nvAccelIopCacheGet(s, &res, &vm, &kmem, &bytes)) {
        OSAddAtomic64(1, &gCntIopFlipHit);
    } else {
        if (!nvFamLock(a, true)) return nvAccelIopFlipNo(3);
        void *cache = _ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej((void *)a, (void *)s, 0);
        OSObject *ctx = cache ? *(OSObject *volatile *)((unsigned char *)cache + 0x20) : nullptr;
        res = OSDynamicCast(NVResource, ctx);
        vm = res ? nvres_vidmem(res) : nullptr;
        kmem = (vm && vm->fRmHandle && vm->fBytes && !vm->fScanout) ? vm->fRmHandle : nullptr;
        bytes = vm ? vm->fBytes : 0;
        if (cache) ((OSObject *)cache)->release();
        nvFamUnlock(a);
        OSAddAtomic64(1, &gCntIopFlipMiss);
        if (kmem) nvAccelIopCachePut(s, res, vm, kmem, bytes);
    }
    volatile unsigned short *valid = res ? *(unsigned short *volatile *)((volatile unsigned char *)res + kNvResValid) : nullptr;
    const bool vramNewest = valid && (valid[6] & 1u);
    if (!kmem) return nvAccelIopFlipNo(4);
    if (!vramNewest) return nvAccelIopFlipNo(5);
    // Checked against the allocation this flip submits (vm, resolved above and cached), not re-resolved from the
    // resource: this runs outside the family lock, and the record must describe the VRAM that is about to be scanned.
    if (!nvAccelIopVramFlippable(vramNewest, nvAccelPluginWrote(res->fPluginWroteCookie, vm->fAllocationCookie))) {
        const SInt64 n = OSAddAtomic64(1, &gCntIopUnwritten);
        if (n < 4 || (n & 0xfff) == 0)
            ALOG("iop: surface 0x%x: VRAM marked newest but the plugin never wrote it -- copying its system memory instead of flipping (%lld so far)",
                 s->getSurfaceID(), (long long)n + 1);
        return false;
    }
    const unsigned long long W = s->getWidth(), H = s->getHeight(), P = s->getBytesPerRow();
    if (!W || !H || P < 4 * W || H * P > bytes) return nvAccelIopFlipNo(6);
    struct NVRMFlipRequest f; nvSVZero(&f, sizeof f);
    f.version = NVRM_FLIP_ABI_VERSION; f.kapiMemory = kmem; f.allocationCookie = vm->fAllocationCookie; f.width = (unsigned)W; f.height = (unsigned)H; f.pitch = (unsigned)P;
    if (gIopAsync && pipe) return nvAccelIopAsyncStart(pipe, fb, head, s, &f);
    nvSurfWaitReady(s->getSurfaceID());
    const OSSymbol *sym = OSSymbol::withCStringNoCopy("nvFlipToSurfacePure");
    IOReturn rr = sym ? fb->callPlatformFunction(sym, false, &f, nullptr, nullptr, nullptr) : kIOReturnNoMemory;
    if (sym) sym->release();
    if (nvAccelFlipOutcome(rr) == kNvFlipKept) { OSAddAtomic64(1, &gCntIopLate); return true; }
    if (nvAccelFlipOutcome(rr) == kNvFlipAsleep) return true;   // display asleep: nothing to show, nothing to copy   // the frame on the panel stays
    if (rr != kIOReturnSuccess) {
        if (gIopFlipLogs < 8) { gIopFlipLogs++; ALOG("iop: flip REFUSED (0x%x, flipResult %d) head %u %llux%llu pitch %llu -- copying",
                                                     (unsigned)rr, f.flipResult, head, W, H, P); }
        return nvAccelIopFlipNo(7);
    }
    ((OSObject *)s)->retain();
    if (gIopFlipPrev[head]) ((OSObject *)gIopFlipPrev[head])->release();
    gIopFlipPrev[head] = gIopFlipFront[head]; gIopFlipFront[head] = s; gIopFlipped[head] = true;
    const SInt64 n = OSAddAtomic64(1, &gCntIopFlip);
    if (n < 4 || n == 600 || (n & 0xffff) == 0)
        ALOG("iop: zero-copy swap #%lld head %u: surface 0x%x %llux%llu pitch %llu scanned out of its own VRAM (flipResult %d)",
             (long long)n + 1, head, s->getSurfaceID(), W, H, P, f.flipResult);
    return true;
}
// Reads both CRC sources for gCrcHead. Returns false when the query itself failed, so a handler can tell
// "this head has no output" apart from "the driver could not ask".
static bool nvaccelReadCrcs(struct NvKmsKapiCrcs *c)
{
    nvSVZero(c, sizeof *c);
    NVAccel *a = NVAccel::forDisplay();
    IOService *fb = a ? a->fFB : nullptr;
    IOService *nub = fb ? fb->getProvider() : nullptr;
    struct NVRMDisplayPointers displayPtrs = {};
    displayPtrs.version = NVRM_DISPLAY_PTRS_ABI_VERSION;
    if (nub) {
        const OSSymbol *displayPtrsFn = OSSymbol::withCString(NVRM_DISPLAY_PTRS_FN);
        if (displayPtrsFn) { nub->callPlatformFunction(displayPtrsFn, false, &displayPtrs, NULL, NULL, NULL); displayPtrsFn->release(); }
    }
    struct NvKmsKapiFunctionsTable *k = (struct NvKmsKapiFunctionsTable *)displayPtrs.kapi;
    struct NVRMRmHandles h; nvSVZero(&h, sizeof h);
    if (!k || !k->getCRC32 || gCrcHead < 0 || gCrcHead >= 8) return false;
    if (!nvAccelRmHandles(NVAccel::forDisplay(), &h) || !h.kapiDevice) return false;
    return k->getCRC32((struct NvKmsKapiDevice *)h.kapiDevice, (NvU32)gCrcHead, c) ? true : false;
}
static struct NvKmsKapiFunctionsTable *nvaccelKapiTable(void)
{
    NVAccel *a = NVAccel::forDisplay();
    IOService *fb = a ? a->fFB : nullptr;
    IOService *nub = fb ? fb->getProvider() : nullptr;
    struct NVRMDisplayPointers displayPtrs = {};
    displayPtrs.version = NVRM_DISPLAY_PTRS_ABI_VERSION;
    if (nub) {
        const OSSymbol *displayPtrsFn = OSSymbol::withCString(NVRM_DISPLAY_PTRS_FN);
        if (displayPtrsFn) { nub->callPlatformFunction(displayPtrsFn, false, &displayPtrs, NULL, NULL, NULL); displayPtrsFn->release(); }
    }
    return (struct NvKmsKapiFunctionsTable *)displayPtrs.kapi;
}
// Reads the debug head-state snapshot for gCrcHead (ogkm patch 630). Returns false when the query itself
// failed, so a handler can tell "head dead" apart from "the driver could not ask".
static bool nvaccelReadHeadState(struct NvKmsKapiHeadHwState *s)
{
    nvSVZero(s, sizeof *s);
    struct NvKmsKapiFunctionsTable *k = nvaccelKapiTable();
    struct NVRMRmHandles h; nvSVZero(&h, sizeof h);
    if (!k || !k->getHeadHwState || gCrcHead < 0 || gCrcHead >= 8) return false;
    if (!nvAccelRmHandles(NVAccel::forDisplay(), &h) || !h.kapiDevice) return false;
    return k->getHeadHwState((struct NvKmsKapiDevice *)h.kapiDevice, (NvU32)gCrcHead, s) ? true : false;
}
static int nvaccel_headstate_sysctl SYSCTL_HANDLER_ARGS
{
    int out = 0;
    const int field = arg2;
    if (field <= kHsRate) {
        struct NvKmsKapiHeadHwState s;
        if (nvaccelReadHeadState(&s)) {
            switch (field) {
                case kHsHeadActive:  out = s.headActive ? 1 : 0; break;
                case kHsConnDriven:  out = s.connectorDriven ? 1 : 0; break;
                case kHsConnActive:  out = s.connectorActive ? 1 : 0; break;
                case kHsOrType:      out = s.orType; break;
                case kHsOrProto:     out = s.orProtocol; break;
                case kHsOrMask:      out = (int)s.orMask; break;
                case kHsOwnerHead:   out = (int)s.orOwnerHeadMask; break;
                case kHsHwHeads:     out = (int)s.hwHeadsMask; break;
                case kHsDpys:        out = (int)s.activeDpysMask; break;
                case kHsRmId:        out = (int)s.activeRmId; break;
                case kHsFmt:         out = (int)s.colorFormat; break;
                case kHsRate:        out = (int)s.displayRate; break;
            }
        }
    } else {
        NvU32 dpyChanged = 0, dynConn = 0, flip = 0, total = 0;
        struct NvKmsKapiFunctionsTable *k = nvaccelKapiTable();
        if (k && k->getEventCounters) k->getEventCounters(&dpyChanged, &dynConn, &flip, &total);
        switch (field) {
            case kEvtDpyChanged: out = (int)dpyChanged; break;
            case kEvtDynConn:    out = (int)dynConn; break;
            case kEvtFlip:       out = (int)flip; break;
            case kEvtTotal:      out = (int)total; break;
        }
    }
    return sysctl_handle_int(oidp, &out, 0, req);
}
static int nvaccel_crc_sysctl SYSCTL_HANDLER_ARGS
{
    unsigned v = 0;
    struct NvKmsKapiCrcs c;
    if (nvaccelReadCrcs(&c))
        v = c.compositorCrc32.supported ? c.compositorCrc32.value : (c.outputCrc32.supported ? c.outputCrc32.value : 0);
    int out = (int)v;
    return sysctl_handle_int(oidp, &out, 0, req);
}
static int nvaccel_crccomp_sysctl SYSCTL_HANDLER_ARGS
{
    unsigned v = 0;
    struct NvKmsKapiCrcs c;
    if (nvaccelReadCrcs(&c) && c.compositorCrc32.supported) v = c.compositorCrc32.value;
    int out = (int)v;
    return sysctl_handle_int(oidp, &out, 0, req);
}
static int nvaccel_crcout_sysctl SYSCTL_HANDLER_ARGS
{
    unsigned v = 0;
    struct NvKmsKapiCrcs c;
    if (nvaccelReadCrcs(&c) && c.outputCrc32.supported) v = c.outputCrc32.value;
    int out = (int)v;
    return sysctl_handle_int(oidp, &out, 0, req);
}
static int nvaccel_crcsup_sysctl SYSCTL_HANDLER_ARGS
{
    unsigned v = 4;   // query failed unless proven otherwise
    struct NvKmsKapiCrcs c;
    if (nvaccelReadCrcs(&c)) {
        v = 0;
        if (c.compositorCrc32.supported) v |= 1;
        if (c.outputCrc32.supported)     v |= 2;
    }
    int out = (int)v;
    return sysctl_handle_int(oidp, &out, 0, req);
}
static void nvAccelIopHome(IOService *fb, unsigned head)
{
    if (!fb || head >= kNvMaxFB || !gIopFlipped[head] || !fb->metaCast("NVRMNVDAFramebuffer")) return;
    struct NVRMFlipRequest f; nvSVZero(&f, sizeof f);
    f.version = NVRM_FLIP_ABI_VERSION; f.flags = 1u;
    const OSSymbol *sym = OSSymbol::withCStringNoCopy("nvFlipToSurfacePure");
    IOReturn rr = sym ? fb->callPlatformFunction(sym, false, &f, nullptr, nullptr, nullptr) : kIOReturnNoMemory;
    if (sym) sym->release();
    OSAddAtomic64(1, &gCntIopFlipHome);
    // Busy: the flip before HOME is still landing and HOME was not submitted, so the panel is not home yet and the
    // next copied frame tries again. Clearing the flag here left every later copy offscreen behind that flip.
    if (rr == kIOReturnBusy) return;
    if (rr != kIOReturnSuccess && gIopFlipLogs < 8) { gIopFlipLogs++; ALOG("iop: HOME flip refused (0x%x) head %u", (unsigned)rr, head); }
    gIopFlipped[head] = false;
}
static void nvAccelSurfScanoutSync(IOSurface *s)
{
    if (!s || !NVAccel::forDisplay() || !nvSVPend(_ZNK9IOSurface12getSurfaceIDEv((void *)s), 2)) return;
    NVAccel *a = NVAccel::forDisplay();
    if (!nvFamLock(a, true)) {
        if (++gNVSVLockMiss <= 8 || (gNVSVLockMiss & 1023) == 0)
            ALOG("surfvram scanout: accelerator lock busy, surface %u stays pending (misses %u)",
                 _ZNK9IOSurface12getSurfaceIDEv((void *)s), gNVSVLockMiss);
        return;
    }
    void *cache = _ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej((void *)a, (void *)s, 0);
    OSObject *ctx = cache ? *(OSObject *volatile *)((unsigned char *)cache + 0x20) : nullptr;
    NVResource *res = OSDynamicCast(NVResource, ctx);
    bool out = false;
    if (res) res->pageoff(nullptr, true, &out, 0);
    if (!out) nvSVPend(_ZNK9IOSurface12getSurfaceIDEv((void *)s), 0);
    if (cache) ((OSObject *)cache)->release();
    nvFamUnlock(a);
}
// True when the surface's system memory holds its newest pixels, after moving them there if the GPU drew them into VRAM.
// Unlike nvAccelSurfScanoutSync it waits a few ms for the accelerator lock and does not clear the pending mark when the
// page-off fails. At most 4 frames in a row are held back per head: a surface that never syncs is copied as before
// rather than freezing the panel.
static unsigned gIopCopyHeld[kNvMaxFB];
static bool nvAccelSurfCopyReady(IOSurface *s, unsigned head)
{
    NVAccel *a = NVAccel::forDisplay();
    if (!s || !a) return true;
    const unsigned id = _ZNK9IOSurface12getSurfaceIDEv((void *)s);
    bool ready = !nvSVPend(id, 2);
    if (!ready) {
        bool locked = false;
        for (unsigned i = 0; i < 8 && !(locked = nvFamLock(a, true)); i++) IOSleep(1);
        if (locked) {
            void *cache = _ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej((void *)a, (void *)s, 0);
            OSObject *ctx = cache ? *(OSObject *volatile *)((unsigned char *)cache + 0x20) : nullptr;
            NVResource *res = OSDynamicCast(NVResource, ctx);
            volatile unsigned short *valid = res ? *(unsigned short *volatile *)((volatile unsigned char *)res + kNvResValid) : nullptr;
            if (!res || !valid || (valid[0] & 1u)) ready = true;
            else if (!nvAccelIopCopyNeedsPageoff(false, nvAccelResPluginWrote(res))) { ready = true; OSAddAtomic64(1, &gCntIopCopyUnwritten); }
            else { bool out = false; res->pageoff(nullptr, true, &out, 0); ready = out || (valid[0] & 1u); }
            if (ready) nvSVPend(id, 0);
            if (cache) ((OSObject *)cache)->release();
            nvFamUnlock(a);
        }
    }
    if (head >= kNvMaxFB) return true;
    if (ready) { gIopCopyHeld[head] = 0; return true; }
    if (++gIopCopyHeld[head] > 4) { gIopCopyHeld[head] = 0; return true; }
    OSAddAtomic64(1, &gCntIopCopySkip);
    return false;
}

// nmflatskip: 64 samples of the surface's system-memory copy. Judged only when that copy is the newest one (no page-off
// pending); a surface whose newest pixels are still in VRAM is never called flat, because its old system copy says nothing.
static bool nvAccelFlatHeld(NVDisplayPipe *pipe, unsigned head, IOSurface *s)
{
    if (s->getPixelFormat() != NV_IOP_FMT_BGRA) { gFlat[head].held = 0; return false; }
    const unsigned id = s->getSurfaceID();
    const unsigned long long W = s->getWidth(), H = s->getHeight(), P = s->getBytesPerRow();
    if (!W || !H || P < 4 * W || (P & 3) || W > 16384 || H > 16384) return false;
    if (nvSVPend(id, 2, nullptr)) { gFlat[head].held = 0; return false; }
    IOMemoryDescriptor *md = s->getMemoryDescriptor();
    if (!md) return false;
    const volatile unsigned int *src = (const volatile unsigned int *)pipe->iopMapSurface(id, md, H * P);
    if (!src) return false;
    uint32_t smp[64];
    const unsigned long spr = (unsigned long)(P / 4);
    for (unsigned i = 0; i < 8; i++) for (unsigned j = 0; j < 8; j++)
        smp[i * 8 + j] = src[(unsigned long)((H * (2 * i + 1)) / 16) * spr + (unsigned long)((W * (2 * j + 1)) / 16)];
    return nmh_flat_hold(&gFlat[head], nmh_samples_flat(smp, 64), gNmFlatSkip) != 0;
}

// ---- hybrid laptops (nm_hybrid.h) ---------------------------------------------------------------------------------------
// Shadow of the previous frame sent to another GPU's panel, one per head: ordinary cached memory, so finding what changed
// costs reads, and the write-combined scan-out gets stores only for those pixels.
static struct { struct nmh_shadow sh; unsigned long long bytes; } gHyShadow[kNvMaxFB];
static struct nmh_shadow *nvAccelHybridShadow(unsigned head, unsigned w, unsigned h)
{
    if (head >= kNvMaxFB) return nullptr;
    const unsigned long long need = (unsigned long long)w * h * 4;
    if (gHyShadow[head].sh.buf && gHyShadow[head].bytes != need) {
        IOFree(gHyShadow[head].sh.buf, gHyShadow[head].bytes); gHyShadow[head].sh.buf = nullptr; gHyShadow[head].bytes = 0;
    }
    if (!gHyShadow[head].sh.buf) {
        gHyShadow[head].sh.buf = (uint32_t *)IOMalloc(need);
        if (!gHyShadow[head].sh.buf) return nullptr;     // no shadow: every frame is a full copy, as before
        gHyShadow[head].bytes = need; gHyShadow[head].sh.valid = 0;
    }
    gHyShadow[head].sh.w = w; gHyShadow[head].sh.h = h;
    return &gHyShadow[head].sh;
}

// import slots: the memory descriptor behind each slot is held (wired, retained) while the other GPU's table maps its pages
static IOMemoryDescriptor *gHyMd[kNvMaxFB][NMH_SLOTS];
static unsigned gHyMdId[kNvMaxFB][NMH_SLOTS];
static bool gHyOnSlot[kNvMaxFB];      // the panel's plane is on an imported surface, not the boot surface
static unsigned gHyFailLogs;

static void nvAccelHybridRelease(unsigned head, int slot)
{
    if (gHyMd[head][slot]) { gHyMd[head][slot]->complete(); gHyMd[head][slot]->release(); gHyMd[head][slot] = nullptr; }
    gHyMdId[head][slot] = 0;
}

// The copy path writes into the boot surface, so the plane has to be there first, and the shadow no longer describes it.
static void nvAccelHybridHome(IOService *fb, unsigned head)
{
    if (head >= kNvMaxFB || !gHyOnSlot[head]) return;
    NMHybridReq q; nvSVZero(&q, sizeof q);
    q.version = NMH_ABI_VERSION; q.op = NMH_OP_HOME;
    const OSSymbol *sym = OSSymbol::withCStringNoCopy(NMH_FN_IMPORT);
    IOReturn rr = sym ? fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr) : kIOReturnNoMemory;
    if (sym) sym->release();
    gHyOnSlot[head] = false;
    nmh_shadow_invalidate(&gHyShadow[head].sh);
    if (rr != kIOReturnSuccess && gHyFailLogs < 8) { gHyFailLogs++; ALOG("hybrid: HOME refused (0x%x) head %u", (unsigned)rr, head); }
}

// Level 4: the copy engine writes the frame, which is still only in the GPU's memory, into a buffer the panel driver owns. The
// order of the steps, and where the accelerator lock is held, is nm_hybrid.h's nmh_dma_frame: the GPU is waited for with no
// lock, the lock covers the resource lookup and the copy, and it is released before the flip, whose wait for the next vertical
// blank (up to 40 ms) would otherwise stall every other WindowServer thread that needs the accelerator. The lock is taken and
// given back by this function itself (nvFamLock / nvFamUnlock), so no lock-owner bookkeeping is needed, as there is for a
// page-off that the family calls with the lock already held.
struct NVHyDmaCtx {
    NVDisplayPipe *pipe; IOService *fb; IOSurface *s; const OSSymbol *sym; NVResource *res; NVVidMemory *vm; NVRMRmHandles h;
    NMHybridReq q; unsigned long long len; unsigned id; void *cache; NVAccel *accel;
    int dmaSlot; bool unlocked;   // async CE copy slot, and whether the accelerator family lock was already given back
};
static inline void hyDmaTime(uint64_t t0, SInt64 *total, SInt64 *max, SInt64 *last)
{
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
    const SInt64 us = (SInt64)(ns / 1000);
    OSAddAtomic64(us, total);
    *last = us;
    if (us > *max) *max = us;
}
static int hyDmaRender(void *c) { NVHyDmaCtx *x = (NVHyDmaCtx *)c; const uint64_t t0 = mach_absolute_time(); const bool ready = nvSurfWaitReady(x->id); if (!ready) OSAddAtomic64(1, &gCntHyDmaMissRender); hyDmaTime(t0, &gHyDmaWaitTotalUs, &gHyDmaWaitMaxUs, &gHyDmaWaitLastUs); return 0; }
static int hyDmaLockLookup(void *c)
{
    const uint64_t t0 = mach_absolute_time();
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    // The family lock is held briefly by WindowServer's surface marks and submits; retry instead of
    // dropping this frame to Level 2 on the first try. This runs on the detached hybrid worker, not on
    // the display flip path; 64 x 4 us bounds the wait at about 256 us, which covers bursts of submits
    // while the async surface copies keep WindowServer's main thread busy, and still falls back before
    // a frame deadline if the lock is really held.
    bool locked = nvFamLock(x->accel, true);
    for (unsigned i = 0; !locked && i < 64; i++) { IODelay(4); locked = nvFamLock(x->accel, true); }
    if (!locked) { OSAddAtomic64(1, &gCntHyDmaMissLock); hyDmaTime(t0, &gHyDmaLookupTotalUs, &gHyDmaLookupMaxUs, &gHyDmaLookupLastUs); return -1; }
    x->cache = _ZN22IOGraphicsAccelerator223deviceCacheForIOSurfaceEP9IOSurfacej((void *)x->accel, (void *)x->s, 0);
    OSObject *ctx = x->cache ? *(OSObject *volatile *)((unsigned char *)x->cache + 0x20) : nullptr;
    x->res = OSDynamicCast(NVResource, ctx);
    x->vm = x->res ? nvres_vidmem(x->res) : nullptr;
    struct NVRMVramRequest sq; nvSVZero(&sq, sizeof sq); sq.version = NVRM_VRAM_ABI_VERSION;
    const IOReturn sr = x->accel->askFramebufferForScanout(&sq, x->fb);
    // the copy is of what is still only in the GPU's memory; nvSVPend was true when the frame was chosen
    const int why = (x->vm && x->vm->fRmHandle && !x->vm->fScanout && sr == kIOReturnSuccess && nvAccelRmHandles(x->pipe->fAccel, &x->h))
        ? nmh_dma_eligible(gNmHybrid, 1, x->s->getPixelFormat(), (unsigned)x->s->getWidth(), (unsigned)x->s->getHeight(), (unsigned)x->s->getBytesPerRow(),
                           sq.width, sq.height, sq.pitch, x->vm->fBytes, (unsigned long long)sq.pitch * sq.height)
        : NMH_E_NOTVRAM;
    if (why == NMH_OK) { hyDmaTime(t0, &gHyDmaLookupTotalUs, &gHyDmaLookupMaxUs, &gHyDmaLookupLastUs); return 0; }
    switch (why) {
        case NMH_E_FMT:     OSAddAtomic64(1, &gCntHyDmaMissFmt); break;
        case NMH_E_SIZE:    OSAddAtomic64(1, &gCntHyDmaMissSize); break;
        case NMH_E_NOTVRAM: OSAddAtomic64(1, &gCntHyDmaMissNotVram); break;
        case NMH_E_DMALEN:  OSAddAtomic64(1, &gCntHyDmaMissDmaLen); break;
        default:            OSAddAtomic64(1, &gCntHyDmaMissOther); break;
    }
    if (x->cache) { ((OSObject *)x->cache)->release(); x->cache = nullptr; }
    nvFamUnlock(x->accel);
    hyDmaTime(t0, &gHyDmaLookupTotalUs, &gHyDmaLookupMaxUs, &gHyDmaLookupLastUs);
    return -1;
}
static void hyDmaUnlock(void *c)
{
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    if (x->unlocked) return;
    x->unlocked = true;
    if (x->cache) { ((OSObject *)x->cache)->release(); x->cache = nullptr; }
    nvFamUnlock(x->accel);
}
static int hyDmaAcquire(void *c, int *idx)
{
    const uint64_t t0 = mach_absolute_time();
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    nvSVZero(&x->q, sizeof x->q);
    x->q.version = NMH_ABI_VERSION; x->q.op = NMH_OP_ACQUIRE; x->q.flags = NMH_REQ_DEVICE_WRITES;
    IOReturn rr = x->fb->callPlatformFunction(x->sym, false, &x->q, nullptr, nullptr, nullptr);
    const int ok = (rr == kIOReturnSuccess && x->q.pages && x->q.npages && (unsigned long long)x->q.npages * 4096 >= x->len);
    if (ok) *idx = x->q.slot; else OSAddAtomic64(1, &gCntHyDmaAcquireFail);
    hyDmaTime(t0, &gHyDmaAcquireTotalUs, &gHyDmaAcquireMaxUs, &gHyDmaAcquireLastUs);
    return ok ? 0 : -1;
}
static int hyDmaCopy(void *c, int idx)
{
    const uint64_t t0 = mach_absolute_time();
    NVHyDmaCtx *x = (NVHyDmaCtx *)c; (void)idx;
    struct NVRMSurfPageoff p; nvSVZero(&p, sizeof p);
    p.version = NVRM_SS_RM_VERSION; p.status = NVRM_SS_OFF; p.kapiDevice = x->h.kapiDevice; p.kapiMemory = x->vm->fRmHandle;
    p.pages = x->q.pages; p.pageCount = (x->len + 4095) >> 12; p.length = x->len;
    IOService *nvrm = nvAccelNVRM(x->pipe->fAccel);
    // One cached symbol for the life of the driver: the page-off runs for every displayed frame, and creating and
    // releasing the symbol each time was per-frame allocation work on the display worker.
    static const OSSymbol *sym;
    if (!sym) sym = OSSymbol::withCStringNoCopy(NVRM_SS_FN_PAGEOFF);
    int rc = 1;
    if (!nvrm || !sym) return 1;
    bool async = false;
    if (gHyDmaAsync) {
        p.op = NVRM_SS_PAGEOFF_BEGIN;
        nvrm->callPlatformFunction(sym, false, &p, nullptr, nullptr, nullptr);
        if (p.status == 0) {
            async = true;
            x->dmaSlot = (int)p.slot;
            // The DMA is queued: give the accelerator family lock back now, so WindowServer's GPU work runs while the
            // copy engine fills the panel buffer instead of queueing behind a 1 ms page-off.
            hyDmaUnlock(x);
            struct NVRMSurfPageoff w; nvSVZero(&w, sizeof w);
            w.version = NVRM_SS_RM_VERSION; w.op = NVRM_SS_PAGEOFF_WAIT; w.slot = p.slot;
            nvrm->callPlatformFunction(sym, false, &w, nullptr, nullptr, nullptr);
            if (w.status == 0) { rc = 0; OSAddAtomic64(1, &gCntHyDmaAsync); }
            else if (w.status == 0x65u || w.status == 60u) rc = 2;
            else rc = 1;
            x->dmaSlot = -1;
        } else {
            if (OSAddAtomic64(1, &gCntHyDmaBeginFail) == 0)
                ALOG("hybrid: async page-off begin failed (status 0x%x), falling back to sync CE copy", (unsigned)p.status);
        }
    }
    if (!async) {
        OSAddAtomic64(1, &gCntHyDmaSync);
        p.op = NVRM_SS_PAGEOFF_SYNC;
        nvrm->callPlatformFunction(sym, false, &p, nullptr, nullptr, nullptr);
        rc = p.status == 0 ? 0 : (p.status == 0x65u || p.status == 60u ? 2 : 1);
    }
    if (rc == 2) OSAddAtomic64(1, &gCntHyDmaTimeout);
    hyDmaTime(t0, &gHyDmaCopyTotalUs, &gHyDmaCopyMaxUs, &gHyDmaCopyLastUs);
    return rc;
}
static int hyDmaPresent(void *c, int idx)
{
    const uint64_t t0 = mach_absolute_time();
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    x->q.op = NMH_OP_PRESENT; x->q.slot = idx;
    const int rc = x->fb->callPlatformFunction(x->sym, false, &x->q, nullptr, nullptr, nullptr) == kIOReturnSuccess ? 0 : -1;
    if (rc) OSAddAtomic64(1, &gCntHyDmaPresentFail);
    hyDmaTime(t0, &gHyDmaPresentTotalUs, &gHyDmaPresentMaxUs, &gHyDmaPresentLastUs);
    return rc;
}
static void hyDmaAbort(void *c, int idx)
{
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    x->q.op = NMH_OP_ABORT; x->q.slot = idx; x->fb->callPlatformFunction(x->sym, false, &x->q, nullptr, nullptr, nullptr);
}
static void hyDmaQuarantine(void *c, int idx)
{
    NVHyDmaCtx *x = (NVHyDmaCtx *)c;
    x->q.op = NMH_OP_QUARANTINE; x->q.slot = idx; x->fb->callPlatformFunction(x->sym, false, &x->q, nullptr, nullptr, nullptr);
}
static bool nvAccelHybridDma(NVDisplayPipe *pipe, IOService *fb, unsigned head, IOSurface *s)
{
    if (!pipe || !fb || !s || head >= kNvMaxFB || fb->metaCast("NVRMNVDAFramebuffer")) return false;
    NVHyDmaCtx x; nvSVZero(&x, sizeof x);
    x.pipe = pipe; x.fb = fb; x.s = s; x.id = s->getSurfaceID();
    x.len = (unsigned long long)s->getBytesPerRow() * s->getHeight();
    x.accel = NVAccel::resolve(pipe->fAccel);
    if (!x.accel || !nvSVPend(x.id, 2, nullptr)) return false;           // the newest pixels are not only in the GPU's memory: level 3
    static const OSSymbol *importSym;
    if (!importSym) importSym = OSSymbol::withCStringNoCopy(NMH_FN_IMPORT);
    x.sym = importSym;
    if (!x.sym) return false;
    struct nmh_dma_ops ops = { &x, hyDmaRender, hyDmaLockLookup, hyDmaUnlock, hyDmaAcquire, hyDmaCopy, hyDmaPresent, hyDmaAbort, hyDmaQuarantine };
    const uint64_t tFrame = mach_absolute_time();
    OSAddAtomic64(1, &gCntHyDmaTries);
    const int rc = nmh_dma_frame(&ops);
    hyDmaTime(tFrame, &gHyDmaFrameTotalUs, &gHyDmaFrameMaxUs, &gHyDmaFrameLastUs);
    const bool done = rc == NMH_DMA_DONE;
    if (!done && rc != NMH_DMA_NOT_ELIGIBLE && gHyFailLogs < 8) { gHyFailLogs++; ALOG("hybrid: fallback to copy: copy-engine frame not shown (step result %d)", rc); }
    if (done) {
        gHyOnSlot[head] = true;
        nmh_shadow_invalidate(&gHyShadow[head].sh);
        if (OSAddAtomic64(1, &gCntHyDma) == 0) ALOG("hybrid: first frame written by the copy engine into the panel's own buffer");
    }
    return done;
}

// Level 3: the frame is written into a buffer the panel driver owns (cached memory), and the plane is flipped to it.
// Returns true when the frame is on its way to the screen, false when the caller must copy the old way.
static bool nvAccelHybridOwned(IOService *fb, unsigned head, const volatile unsigned int *src, unsigned w, unsigned h,
                               unsigned pitch, bool from10, unsigned dpitch)
{
    if (!fb || head >= kNvMaxFB) return false;
    const OSSymbol *sym = OSSymbol::withCStringNoCopy(NMH_FN_IMPORT);
    if (!sym) return false;
    struct Guard { const OSSymbol *s; ~Guard() { s->release(); } } guard = { sym };
    NMHybridReq q; nvSVZero(&q, sizeof q);
    q.version = NMH_ABI_VERSION; q.op = NMH_OP_ACQUIRE;
    IOReturn rr = fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
    if (rr != kIOReturnSuccess || !q.kva || q.pitch != dpitch) return false;
    const int idx = q.slot;
    struct nmh_stats st;
    if (nmh_present(nullptr, src, w, h, pitch, from10 ? 1 : 0, (volatile uint32_t *)q.kva, dpitch, &st)) {
        q.op = NMH_OP_ABORT; q.slot = idx; fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
        return false;
    }
    q.op = NMH_OP_PRESENT; q.slot = idx;
    rr = fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
    if (rr != kIOReturnSuccess) {
        q.op = NMH_OP_ABORT; q.slot = idx; fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
        gHyOnSlot[head] = true;     // the plane may be on a buffer: the copy that follows goes home first
        if (gHyFailLogs < 8) { gHyFailLogs++; ALOG("hybrid: fallback to copy: %s (owned buffer, 0x%x)", nmh_why_name(q.result ? q.result : NMH_E_STUCK), (unsigned)rr); }
        return false;
    }
    gHyOnSlot[head] = true;
    nmh_shadow_invalidate(&gHyShadow[head].sh);        // the boot surface no longer holds the last frame
    return true;
}

// Scan the composited surface out in place. Returns true when the frame is dealt with (shown, or deliberately held back),
// false when the caller must copy it.
// Can the integrated GPU's display engine read this frame out of the NVIDIA GPU's BAR1 window? (nm_hybrid_p2p.h) The facts come from the PCI
// devices; the answer is cached per head and logged once. Refused unless the boot-arg allows it.
static bool nvAccelP2pAllowed(IOService *fb, unsigned head, unsigned long long frame)
{
    static int verdict[kNvMaxFB]; static bool known[kNvMaxFB];
    if (head >= kNvMaxFB) return false;
    if (!known[head]) {
        struct nmp_topo t; nvSVZero(&t, sizeof t);
        IORegistryEntry *prov = fb->getProvider();
        IORegistryEntry *par = prov ? prov->getParentEntry(gIOServicePlane) : nullptr;
        IOPCIDevice *ipci = OSDynamicCast(IOPCIDevice, prov);
        if (ipci && par) {
            if (OSIterator *it = par->getChildIterator(gIOServicePlane)) {
                while (OSObject *o = it->getNextObject()) {
                    IOPCIDevice *c = OSDynamicCast(IOPCIDevice, o);
                    if (c && c->getBusNumber() == ipci->getBusNumber() && c->getDeviceNumber() == 0 && c->getFunctionNumber() == 0) {
                        t.host_vendor = c->configRead16(kIOPCIConfigVendorID); t.host_device = c->configRead16(kIOPCIConfigDeviceID); }
                }
                it->release();
            }
        }
        NVAccel *a = NVAccel::forDisplay();
        if (a && a->fPCI) {
            const uint32_t b1 = a->fPCI->configRead32(0x14);          // BAR1: the framebuffer window; bit 3 prefetchable, bits 2:1 == 2 for 64-bit
            t.dgpu_reachable = 1;
            t.bar1_64bit_prefetch = ((b1 & 0x6u) == 0x4u) && (b1 & 0x8u);
            t.bar1_bytes = NVRM_VRAM_BAR1_BUDGET;                      // the part of the window the driver hands out
        }
        t.igpu_dma_translated = 0;                                     // the system-memory import already relies on untranslated DMA
        verdict[head] = nmp_decide(gNmHybridP2P, &t, frame);
        known[head] = true;
        ALOG("hybrid: zero-copy from VRAM, head %u: %s (host bridge %04x:%04x)", head, nmp_name(verdict[head]), t.host_vendor, t.host_device);
    }
    return nmp_allowed(verdict[head]);
}

static bool nvAccelHybridImport(IOService *fb, unsigned head, IOSurface *s, NVVidMemory *vram)
{
    if (!fb || !s || head >= kNvMaxFB || fb->metaCast("NVRMNVDAFramebuffer")) return false;
    const OSSymbol *sym = OSSymbol::withCStringNoCopy(NMH_FN_IMPORT);
    if (!sym) return false;
    struct Guard { const OSSymbol *s; ~Guard() { s->release(); } } guard = { sym };
    const unsigned id = s->getSurfaceID();
    NMHybridReq q; nvSVZero(&q, sizeof q);
    q.version = NMH_ABI_VERSION; q.op = NMH_OP_QUERY; q.surfaceId = id; q.format = s->getPixelFormat();
    q.width = (unsigned)s->getWidth(); q.height = (unsigned)s->getHeight(); q.pitch = (unsigned)s->getBytesPerRow();
    IOReturn rr = fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
#define HYFAIL(why) do { OSAddAtomic64(1, &gCntHyImportFail); \
        if (gHyFailLogs < 8) { gHyFailLogs++; ALOG("hybrid: fallback to copy: %s (surface 0x%x, 0x%x)", nmh_why_name(why), id, (unsigned)rr); } \
        return false; } while (0)
    if (rr != kIOReturnSuccess) HYFAIL(q.result ? q.result : NMH_E_PROVIDER);
    const int slot = q.slot;
    if (slot < 0 || slot >= NMH_SLOTS) HYFAIL(NMH_E_BUSY);
    if (q.evictedId) for (int i = 0; i < NMH_SLOTS; i++) if (gHyMd[head][i] && gHyMdId[head][i] == q.evictedId) nvAccelHybridRelease(head, i);
    // the surface's pixels must be final: the GPU done with them, and in system memory where the other GPU reads them
    nvSurfWaitReady(id);
    const unsigned long long len = (unsigned long long)q.pitch * q.height;
    // zero copy: the frame stays in the NVIDIA GPU's memory and the table entries point at its BAR1 window. The GPU's memory is the newest
    // copy, so there is nothing to page out or flush; a frame that does not fit the window or sits off a page boundary takes the paths below.
    const bool p2p = vram && vram->fPhys && !(vram->fPhys & 4095ull) && len <= vram->fBytes && nvAccelP2pAllowed(fb, head, len);
    if (!p2p && !nvAccelSurfCopyReady(s, head)) return true;       // keep the previous picture, as the copy path does
    IOMemoryDescriptor *md = p2p ? nullptr : s->getMemoryDescriptor();
    if (!p2p && (!md || md->getLength() < len)) HYFAIL(NMH_E_PAGES);
    // The descriptor behind an IOSurface can change even while the surface id stays the same (colour-profile switches
    // rebuild the surface). A slot is mapped only with a descriptor we prepared; remap when that identity changes so a
    // later flush can never run on an unwired descriptor.
    const bool mapNeeded = p2p ? q.needMap : (q.needMap || gHyMd[head][slot] != md || gHyMdId[head][slot] != id);
    if (mapNeeded) {
        nvAccelHybridRelease(head, slot);
        const unsigned npages = (unsigned)nmh_pages_for(q.pitch, q.height);
        unsigned long long *pa = (unsigned long long *)IOMalloc((size_t)npages * sizeof *pa);
        if (!pa) HYFAIL(NMH_E_PAGES);
        if (!p2p && md->prepare() != kIOReturnSuccess) { IOFree(pa, (size_t)npages * sizeof *pa); HYFAIL(NMH_E_PAGES); }
        bool ok = true;
        for (unsigned i = 0; i < npages && ok; i++) {
            if (p2p) { if (i == 0 && !nmp_pages(vram->fPhys, vram->fBytes, len, pa, npages)) ok = false; continue; }
            IOByteCount seg = 0;
            addr64_t a = md->getPhysicalSegment((IOByteCount)i * 4096, &seg, kIOMemoryMapperNone);
            if (!a || seg < 4096 || (a & 4095)) ok = false; else pa[i] = a;
        }
        if (ok) { q.op = NMH_OP_MAP; q.npages = npages; q.pages = pa; rr = fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr); ok = rr == kIOReturnSuccess; }
        IOFree(pa, (size_t)npages * sizeof *pa);
        if (!ok) { if (md) md->complete(); HYFAIL(q.result ? q.result : NMH_E_PAGES); }
        if (md) { md->retain(); gHyMd[head][slot] = md; } else gHyMd[head][slot] = nullptr;
        gHyMdId[head][slot] = id;
    }
    IOMemoryDescriptor *slotMd = p2p ? nullptr : gHyMd[head][slot];
    if (!p2p && (!slotMd || gHyMdId[head][slot] != id)) HYFAIL(NMH_E_PAGES);
    // the plugin wrote these pixels with the CPU; the other GPU reads memory, so they have to have left the CPU's caches (not needed for VRAM)
    if (slotMd) slotMd->performOperation(kIOMemoryIncoherentIOFlush, 0, (IOByteCount)len);
    if (p2p && OSAddAtomic64(1, &gCntHyP2p) == 0) ALOG("hybrid: first frame scanned out of the NVIDIA GPU's memory (zero copy, head %u)", head);
    q.op = NMH_OP_FLIP; q.slot = slot;
    rr = fb->callPlatformFunction(sym, false, &q, nullptr, nullptr, nullptr);
    if (rr != kIOReturnSuccess) { gHyOnSlot[head] = true; HYFAIL(q.result ? q.result : NMH_E_STUCK); }   // HOME on the copy that follows
    gHyOnSlot[head] = true;
    OSAddAtomic64(1, &gCntHyFlips);
    return true;
#undef HYFAIL
}

// The hybrid display pipe's transaction (wait for the composite, copy or import, arm the next flip) used to run on
// WindowServer's thread. That made fast window drags queue input behind every synchronous GPU wait and DMA copy.
// Each head now has one worker and keeps the newest incoming frame as its "next"; a frame that arrives while the
// worker is busy replaces the previous queued one instead of extending a queue. The worker reports completion through
// signalTransactionInterrupt, the same transaction contract as the NVIDIA flip worker above.
struct NVHybridAsync {
    void *pipe;
    IOService *fb;
    IOSurface *s;
    volatile SInt32 busy;
    struct thread_call *call;
    IOSurface *next;
};
static NVHybridAsync gHyAs[kNvMaxFB];
static IOLock *gHyAsLock;

static bool nvAccelHybridAsyncBusy(const void *pipe)
{
    for (unsigned h = 0; h < kNvMaxFB; h++)
        if (gHyAs[h].pipe == pipe && __atomic_load_n(&gHyAs[h].busy, __ATOMIC_ACQUIRE)) return true;
    return false;
}

static void nvAccelHybridFrame(NVDisplayPipe *pipe, IOService *fb, unsigned head, IOSurface *s)
{
    NVAccel *a = pipe ? NVAccel::resolve(pipe->fAccel) : nullptr;
    if (!a || !fb || !s || head >= kNvMaxFB) return;
    if (gNmHybrid >= NMH_DMA && nvAccelHybridDma(pipe, fb, head, s)) {
        OSAddAtomic64(1, &gCntIopSrcSurf); OSAddAtomic64(1, &gCntIopOk); OSAddAtomic64(1, &gCntIopOkHead[head]);
        return;
    }
    if (gNmHybrid >= NMH_IMPORT && nvAccelHybridImport(fb, head, s, nullptr)) {
        OSAddAtomic64(1, &gCntIopSrcSurf); OSAddAtomic64(1, &gCntIopOk); OSAddAtomic64(1, &gCntIopOkHead[head]);
        return;
    }
    (void)nvAccelCopySurface(pipe, a, fb, head, s);
}

static void nvAccelHybridAsyncRun(void *p0, void *)
{
    NVHybridAsync *e = (NVHybridAsync *)p0;
    const unsigned head = (unsigned)(e - gHyAs);
    IOSurface *s = e->s; e->s = nullptr;
    for (;;) {
        if (s) {
            nvAccelHybridFrame((NVDisplayPipe *)e->pipe, e->fb, head, s);
            OSAddAtomic64(1, &gCntHyAsync);
            ((OSObject *)s)->release();
        }
        IOSurface *queued = nullptr;
        if (gHyAsLock) {
            IOLockLock(gHyAsLock);
            queued = e->next; e->next = nullptr;
            if (queued) e->s = queued;
            else { __atomic_store_n(&e->busy, 0, __ATOMIC_RELEASE); IOLockWakeup(gHyAsLock, (event_t)&e->busy, false); }
            IOLockUnlock(gHyAsLock);
        } else {
            __atomic_store_n(&e->busy, 0, __ATOMIC_RELEASE);
        }
        _ZN18IOAccelDisplayPipe26signalTransactionInterruptEPv(e->pipe, nullptr);
        if (!queued) break;
        s = queued;
    }
}

static bool nvAccelHybridAsyncStart(void *pipe, IOService *fb, unsigned head, IOSurface *s)
{
    if (!gHyAsync || !pipe || !fb || !s || head >= kNvMaxFB) return false;
    NVHybridAsync *e = &gHyAs[head];
    if (!gHyAsLock) { IOLock *l = IOLockAlloc(); if (l && !OSCompareAndSwapPtr(nullptr, l, (void *volatile *)&gHyAsLock)) IOLockFree(l); }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE)) {
        uint64_t start = mach_absolute_time(), end = 0;
        clock_interval_to_deadline((uint32_t)nvAccelFlipWaitUs(fb), kMicrosecondScale, &end);
        bool waited = false;
        while (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && mach_absolute_time() < end) {
            waited = true;
            if (!gHyAsLock) { IOSleep(1); continue; }
            uint64_t next = 0; clock_interval_to_deadline(250, kMicrosecondScale, &next);
            if (next > end) next = end;
            IOLockLock(gHyAsLock);
            if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE))
                IOLockSleepDeadline(gHyAsLock, (event_t)&e->busy, next, THREAD_UNINT);
            IOLockUnlock(gHyAsLock);
        }
        if (waited) {
            uint64_t ns = 0; absolutetime_to_nanoseconds(mach_absolute_time() - start, &ns);
            const int us = (int)(ns / 1000ull);
            if (us > gHyAsyncWaitMaxUs) gHyAsyncWaitMaxUs = us;
        }
    }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && gHyAsLock) {
        IOLockLock(gHyAsLock);
        if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE) && e->pipe == pipe && e->fb == fb) {
            IOSurface *old = e->next;
            ((OSObject *)s)->retain();
            e->next = s;
            IOLockUnlock(gHyAsLock);
            if (old) { OSAddAtomic64(1, &gCntHyAsyncDrop); ((OSObject *)old)->release(); }
            return true;
        }
        IOLockUnlock(gHyAsLock);
    }
    if (__atomic_load_n(&e->busy, __ATOMIC_ACQUIRE)) {
        OSAddAtomic64(1, &gCntHyAsyncDrop);
        return true;
    }
    if (!e->call) e->call = thread_call_allocate(nvAccelHybridAsyncRun, e);
    if (!e->call) return false;
    ((OSObject *)s)->retain();
    e->pipe = pipe; e->fb = fb; e->s = s;
    __atomic_store_n(&e->busy, 1, __ATOMIC_RELEASE);
    thread_call_enter(e->call);
    return true;
}

static unsigned nvVaAllocLogged;

static unsigned long long nvAccelGpuVaAlloc(IOAccelMemoryMap *map,
                                            unsigned long long len, unsigned long long align)
{
    NVMemoryMap *mm = OSDynamicCast(NVMemoryMap, map);
    if (!mm || !len) return 0;
    if (mm->fGpuVa) return mm->fGpuVa;

    struct NVRMRmHandles h;
    if (!nvAccelRmHandles(mm->fAccel, &h)) return 0;

    struct NVRMGpuVaRequest g;
    nvAccelZero(&g, sizeof g);
    g.version = NVRM_GPUVA_ABI_VERSION;
    g.kapiDevice = h.kapiDevice;
    g.size = len; g.align = align;
    if (nvAccelGpuVaCall(mm->fAccel, NVRM_GPUVA_FN_ALLOC, &g) != kIOReturnSuccess || !g.gpuva) {
        if (nvVaAllocLogged < 8) { nvVaAllocLogged++;
            ALOG("gpuVaAlloc: RM refused %llu bytes (align %llu) -> status 0x%x", len, align, g.status); }
        return 0;
    }
    mm->fHVirt = g.hVirt; mm->fGpuVa = g.gpuva; mm->fVaLen = len;
    if (nvVaAllocLogged < 8) { nvVaAllocLogged++;
        ALOG("gpuVaAlloc: %llu bytes -> gpuVA 0x%llx (hVirt 0x%x)", len, g.gpuva, g.hVirt); }
    return g.gpuva;
}

static void nvAccelGpuVaFree(IOAccelMemoryMap *map)
{
    NVMemoryMap *mm = OSDynamicCast(NVMemoryMap, map);
    if (!mm || !mm->fHVirt) return;
    struct NVRMRmHandles h;
    if (!nvAccelRmHandles(mm->fAccel, &h)) return;
    struct NVRMGpuVaRequest g;
    nvAccelZero(&g, sizeof g);
    g.version = NVRM_GPUVA_ABI_VERSION;
    g.kapiDevice = h.kapiDevice;
    g.hVirt = mm->fHVirt; g.hMemory = mm->fMapped ? mm->fHRmMemory : 0; g.size = mm->fVaLen;
    g.gpuva = mm->fGpuVa;
    nvAccelGpuVaCall(mm->fAccel, NVRM_GPUVA_FN_FREE, &g);
    OSAddAtomic64(1, &gCntMapFree);
    mm->fHVirt = 0; mm->fGpuVa = 0; mm->fVaLen = 0; mm->fMapped = false;
}

bool NVMemoryMap::commitIntoGPUPageTable()
{
    if (fMapped) return true;
    NVVidMemory *vm = OSDynamicCast(NVVidMemory, fMem);
    void *kapiMem = vm ? vm->fRmHandle : nullptr;
    unsigned long long len = fVaLen ? fVaLen : getLength();
    if (!fHVirt || !kapiMem || !len) {
        if (fCommits < 8) { fCommits++;
            ALOG("MM commit: NOT MAPPED -- hVirt 0x%x kapiMem %p len %llu (mem %p%s)",
                 fHVirt, kapiMem, len, fMem, vm ? "" : ", not an NVVidMemory"); }
        return false;
    }
    struct NVRMRmHandles h;
    if (!nvAccelRmHandles(fAccel, &h)) return false;
    struct NVRMGpuVaRequest g;
    nvAccelZero(&g, sizeof g);
    g.version = NVRM_GPUVA_ABI_VERSION;
    g.kapiDevice = h.kapiDevice; g.kapiMemory = kapiMem;
    g.hVirt = fHVirt; g.size = len;
    g.isVidmem = 1;
    if (nvAccelGpuVaCall(fAccel, NVRM_GPUVA_FN_MAP, &g) != kIOReturnSuccess) {
        if (fCommits < 8) { fCommits++;
            ALOG("MM commit: MAP_MEMORY_DMA refused gpuVA 0x%llx len %llu -> status 0x%x",
                 fGpuVa, len, g.status); }
        return false;
    }
    fHRmMemory = g.hMemory; fMapped = true;
    OSAddAtomic64(1, &gCntMapCommit);
    if (g.gpuva) fGpuVa = g.gpuva;
    if (fCommits < 8) { fCommits++;
        ALOG("MM commit: MAPPED gpuVA 0x%llx len %llu <- hMem 0x%x  *** the GPU can reach these bytes ***",
             fGpuVa, len, g.hMemory); }
    return true;
}

void NVMemoryMap::releaseFromGPUPageTable()
{
    if (!fMapped || !fHVirt) return;
    struct NVRMRmHandles h;
    if (!nvAccelRmHandles(fAccel, &h)) return;
    struct NVRMGpuVaRequest g;
    nvAccelZero(&g, sizeof g);
    g.version = NVRM_GPUVA_ABI_VERSION;
    g.kapiDevice = h.kapiDevice;
    g.hVirt = fHVirt; g.hMemory = fHRmMemory; g.size = fVaLen;
    g.gpuva = fGpuVa;
    g.flags = NVRM_GPUVA_FLAG_UNMAP_ONLY;
    nvAccelGpuVaCall(fAccel, NVRM_GPUVA_FN_FREE, &g);
    fMapped = false;
    OSAddAtomic64(1, &gCntMapRelease);
}

static void nvAccelWriteStamp(int index, unsigned int value)
{
    NVAccel *a = NVAccel::forDisplay();
    if (!a || !a->fStamps || index < 0 || index >= 4096) return;
    volatile unsigned int *base = (volatile unsigned int *)a->fStamps->getBytesNoCopy();
    if (!base) return;
    base[index] = value;
}

static unsigned nvFrontSamples, nvFrontFlips;
static unsigned nvFrontLastSum;
static void nvAccelSampleFront(NVVidMemory *vm, unsigned w, unsigned h, unsigned pitch)
{
    if (!vm || !vm->fKva || !pitch || !w || !h) return;
#define NVFRONT_EVERY 10u
    if (++nvFrontFlips % NVFRONT_EVERY) return;
    if (nvFrontSamples >= 40) return;
    nvFrontSamples++;
    const volatile unsigned int *px = (const volatile unsigned int *)vm->fKva;
    const unsigned ppr = pitch / 4;
    unsigned n = 0, nonzero = 0, sum = 0;
    for (unsigned y = 0; y < h; y += 8)
        for (unsigned x = 0; x < w; x += 8) {
            unsigned v = px[y * ppr + x];
            sum = sum * 33u + v; if (v) nonzero++; n++;
        }
    const unsigned p1 = (w > 100  && h > 100)  ? px[100  * ppr + 100]  : 0u;
    const unsigned p2 = (w > 960  && h > 540)  ? px[540  * ppr + 960]  : 0u;
    const unsigned p3 = (w > 1800 && h > 1000) ? px[1000 * ppr + 1800] : 0u;
    const bool moved = (nvFrontSamples > 1) && (sum != nvFrontLastSum);
    ALOG("FRONT SURFACE sample %u: sum 0x%08x %s nonzero %u/%u "
         "px(100,100)=0x%08x px(960,540)=0x%08x px(1800,1000)=0x%08x %ux%u pitch %u",
         nvFrontSamples, sum,
         moved ? "*** MOVED -- A LIVE WRITER IS PAINTING THE SCANNED-OUT SURFACE ***"
               : (nvFrontSamples > 1 ? "(UNCHANGED since last sample -- frozen, not proof of a picture)"
                                     : "(first sample -- motion is the proof, wait for the next)"),
         nonzero, n, p1, p2, p3, w, h, pitch);
    nvFrontLastSum = sum;
}

static unsigned nvSwapProbes;
static void nvAccelResStats(IOAccelResource2 *res, const char *tag)
{
    if (!res) { ALOG("  swap %s: (null)", tag); return; }
    NVVidMemory *vm = nvres_vidmem(res);
    const unsigned char *r = (const unsigned char *)res;
    const unsigned w     = *(const volatile unsigned short *)(r + kNvResWidth);
    const unsigned h     = *(const volatile unsigned short *)(r + kNvResHeight);
    const unsigned pitch = *(const volatile unsigned int   *)(r + 0xb8);
    if (!vm || !vm->fKva || !pitch || !w || !h) {
        ALOG("  swap %s: %ux%u pitch %u vm %p kva %p scanout %d -- NOT SAMPLEABLE",
             tag, w, h, pitch, vm, vm ? vm->fKva : nullptr, vm ? (int)vm->fScanout : -1);
        return;
    }
    const volatile unsigned int *px = (const volatile unsigned int *)vm->fKva;
    const unsigned ppr = pitch / 4;
    unsigned n = 0, nonzero = 0, sum = 0;
    for (unsigned y = 0; y < h; y += 8)
        for (unsigned x = 0; x < w; x += 8) {
            unsigned v = px[y * ppr + x];
            sum = sum * 33u + v; if (v) nonzero++; n++;
        }
    ALOG("  swap %s: %ux%u pitch %u scanout %d  sum 0x%08x  nonzero %u/%u  %s",
         tag, w, h, pitch, (int)vm->fScanout, sum, nonzero, n,
         nonzero ? "*** HAS CONTENT -- THIS IS THE SOURCE ***" : "(empty)");
}
bool nvAccelResHasContent(IOAccelResource2 *res)
{
    if (!res) return false;
    NVVidMemory *vm = nvres_vidmem(res);
    if (!vm || !vm->fKva) return false;
    const unsigned char *r = (const unsigned char *)res;
    const unsigned w     = *(const volatile unsigned short *)(r + kNvResWidth);
    const unsigned h     = *(const volatile unsigned short *)(r + kNvResHeight);
    const unsigned pitch = *(const volatile unsigned int   *)(r + 0xb8);
    if (!w || !h || pitch < 4) return false;
    const volatile unsigned int *px = (const volatile unsigned int *)vm->fKva;
    const unsigned ppr = pitch / 4;
    for (unsigned iy = 1; iy <= 4; iy++)
        for (unsigned ix = 1; ix <= 4; ix++) {
            const unsigned x = (w * ix) / 5, y = (h * iy) / 5;
            if (x < w && y < h && px[y * ppr + x]) return true;
        }
    return false;
}

void nvAccelSwapProbe(IOAccelResource2 *a1, IOAccelResource2 *a2)
{
    if (nvSwapProbes >= 6) return;
    nvSwapProbes++;
    ALOG("SWAP PROBE %u -- which argument holds the composited frame?", nvSwapProbes);
    nvAccelResStats(a1, "a1");
    nvAccelResStats(a2, "a2");
}

static unsigned nvFlipWhy = 0;
#define NVFLIPWHY(...) do { if (nvFlipWhy < 20) { nvFlipWhy++; ALOG(__VA_ARGS__); } } while (0)

#define NVSCANOUT_COPY_MAX 120
static unsigned nvScanoutCopies = 0;
static bool nvAccelCopyToScanout(IOAccelResource2 *res)
{
    if (nvScanoutCopies >= NVSCANOUT_COPY_MAX) return false;
    if (!res) return false;
    NVAccel *a = NVAccel::forDisplay();
    if (!a || !a->fFB) { NVFLIPWHY("copyToScanout: no accelerator/framebuffer"); return false; }
    if (gNvHeadsPiped & (gNvHeadsPiped - 1)) { NVFLIPWHY("copyToScanout: refused -- heads piped 0x%x, no way to tell whose frame this is", gNvHeadsPiped); return false; }
    NVVidMemory *vm = nvres_vidmem(res);
    if (!vm || !vm->fKva) { NVFLIPWHY("copyToScanout: source has no kva"); return false; }

    const unsigned char *rr = (const unsigned char *)res;
    const unsigned w     = *(const volatile unsigned short *)(rr + 0xb0);
    const unsigned h     = *(const volatile unsigned short *)(rr + 0xb2);
    const unsigned pitch = *(const volatile unsigned int   *)(rr + 0xb8);
    if (!w || !h || pitch < 4) { NVFLIPWHY("copyToScanout: source geometry %ux%u pitch %u", w, h, pitch); return false; }

    struct NVRMVramRequest q;
    for (unsigned i = 0; i < sizeof q; i++) ((volatile unsigned char *)&q)[i] = 0;
    q.version = NVRM_VRAM_ABI_VERSION;
    IOReturn ret = a->askFramebufferForScanout(&q);
    if (ret != kIOReturnSuccess || !q.kva || !q.pitch) {
        NVFLIPWHY("copyToScanout: framebuffer would not describe its scanout (0x%x kva %p pitch %u)",
                  (unsigned)ret, q.kva, q.pitch);
        return false;
    }

    const unsigned rows = (h < q.height) ? h : q.height;
    const unsigned rowb = ((pitch < q.pitch) ? pitch : q.pitch) & ~3u;
    const unsigned words = rowb / 4;
    const unsigned spr = pitch / 4, dpr = q.pitch / 4;
    const volatile unsigned int *s = (const volatile unsigned int *)vm->fKva;
    volatile unsigned int *d = (volatile unsigned int *)q.kva;
    for (unsigned y = 0; y < rows; y++) {
        const volatile unsigned int *sp = s + (unsigned long)y * spr;
        volatile unsigned int *dp = d + (unsigned long)y * dpr;
        for (unsigned x = 0; x < words; x++) dp[x] = sp[x];
    }
    nvScanoutCopies++;
    if (nvScanoutCopies <= 3 || nvScanoutCopies == NVSCANOUT_COPY_MAX)
        ALOG("*** COPIED THE COMPOSITED FRAME ONTO THE PANEL *** #%u: %ux%u, %u rows x %u bytes, "
             "src kva %p pitch %u -> scanout kva %p phys 0x%llx pitch %u%s",
             nvScanoutCopies, w, h, rows, rowb, vm->fKva, pitch, q.kva,
             (unsigned long long)q.phys, q.pitch,
             nvScanoutCopies == NVSCANOUT_COPY_MAX ? "  [CAP REACHED -- stopping, panel keeps this frame]" : "");
    return true;
}

static bool nvAccelFlipTo(IOAccelResource2 *res)
{
    if (!res) { NVFLIPWHY("nvAccelFlipTo: no resource"); return false; }
    NVAccel *a = NVAccel::forDisplay();
    if (!a || !a->fFB) { NVFLIPWHY("nvAccelFlipTo: accel %p fFB %p", a, a ? a->fFB : nullptr); return false; }
    if (gNvHeadsPiped & (gNvHeadsPiped - 1)) { NVFLIPWHY("nvAccelFlipTo: refused -- heads piped 0x%x, no way to tell whose surface this is", gNvHeadsPiped); return false; }
    NVVidMemory *vm = nvres_vidmem(res);
    if (!vm || !vm->fRmHandle) {
        NVFLIPWHY("nvAccelFlipTo: vm %p fRmHandle %p -- the composited surface has no RM memory to flip to",
                  vm, vm ? vm->fRmHandle : nullptr);
        return false;
    }
    if (vm->fScanout) { NVFLIPWHY("nvAccelFlipTo: already the scanout"); return false; }

    const unsigned char *r = (const unsigned char *)res;
    const unsigned w     = *(const volatile unsigned short *)(r + kNvResWidth);
    const unsigned h     = *(const volatile unsigned short *)(r + kNvResHeight);
    const unsigned pitch = *(const volatile unsigned int   *)(r + 0xb8);
    if (!w || !h || !pitch) { NVFLIPWHY("nvAccelFlipTo: geometry %ux%u pitch %u", w, h, pitch); return false; }

    struct NVRMFlipRequest f;
    volatile unsigned char *z = (volatile unsigned char *)&f;
    for (unsigned i = 0; i < sizeof f; i++) z[i] = 0;
    f.version = NVRM_FLIP_ABI_VERSION;
    f.kapiMemory = vm->fRmHandle; f.allocationCookie = vm->fAllocationCookie;
    f.width = w; f.height = h; f.pitch = pitch;

    const OSSymbol *sym = OSSymbol::withCStringNoCopy(NVRM_FLIP_FN);
    if (!sym) { NVFLIPWHY("nvAccelFlipTo: OSSymbol allocation failed"); return false; }
    IOReturn rr = a->fFB->callPlatformFunction(sym, false, &f, nullptr, nullptr, nullptr);
    sym->release();
    if (rr != kIOReturnSuccess) {
        NVFLIPWHY("nvAccelFlipTo: framebuffer refused the flip (0x%x, flipResult %d) for %ux%u pitch %u kapiMemory %p",
                  (unsigned)rr, f.flipResult, w, h, pitch, vm->fRmHandle);
        return false;
    }
    NVFLIPWHY("nvAccelFlipTo: *** FLIPPED *** to %ux%u pitch %u kapiMemory %p (flipResult %d)",
              w, h, pitch, vm->fRmHandle, f.flipResult);
    nvAccelSampleFront(vm, w, h, pitch);
    return true;
}

IOReturn NVAccel::callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4)
{
    if (fn && p1 && fn->isEqualTo(NVACCEL_SS_FN))
        return nvAccelSurfVram(this, (struct NVRMSurfShareEsc *)p1, (task_t)p2, (unsigned)(uintptr_t)p3);
    return IOService::callPlatformFunction(fn, wait, p1, p2, p3, p4);
}

NM_TAHOE_FWD_DEFS
