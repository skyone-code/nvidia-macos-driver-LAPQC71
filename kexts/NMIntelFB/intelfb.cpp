// NMIntelFB: framebuffer for the built-in panel of laptops whose panel is wired to an Intel GPU macOS has no driver for
// (display versions 12-20: Tiger Lake, Rocket Lake, Alder Lake, Raptor Lake, Meteor Lake, Arrow Lake, Lunar Lake).
//
// Phase 1 takes over the mode the firmware already lit: it finds the pipe whose primary plane is scanning out, checks
// that the plane is linear 32-bit XRGB, and publishes that surface (through the graphics aperture, BAR2 + the plane's GGTT
// offset) as an IOFramebuffer with the panel's real size and refresh. Nothing is written to the display engine, so a
// laptop it does not understand keeps exactly the screen it had: start() fails, every reason is logged, and the firmware
// framebuffer (IONDRVFramebuffer) takes the device as before.
//
// Register layout: Linux i915/xe display headers (MIT). Plane 1 of pipe P: PLANE_CTL 0x70180 + P*0x1000, STRIDE +0x08,
// SIZE +0x10, SURF +0x1C. Transcoder T timings at 0x60000 + T*0x1000, TRANSCONF at 0x70008 + P*0x1000, PIPESRC 0x6001C.

#include <IOKit/IOLib.h>
// IOPCIDevice (with its setBusMasterEnable) is marked deprecated in favour of PCIDriverKit, which runs in user space and
// cannot replace a kernel extension's PCI access; that deprecation is ignored from here on in this kext's sources.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>
#include <libkern/OSAtomic.h>
#include "nvrm_vram_abi.h"
#include "nm_hybrid.h"
#include "nm_hybrid_gen9.h"
#include "nm_hybrid_abi.h"
#include "nm_hybrid_resume.h"
#include "nm_hybrid_resume14.h"
#include "nm_hybrid_tc.h"
#include "nm_hybrid_extmode.h"
#include "nm_hybrid_heads.h"
#include "nm_hybrid_vbt.h"
#include "nm_hybrid_dmc.h"
#include "nvrm_off.h"
#include <IOKit/IODeviceTreeSupport.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOWorkLoop.h>
#include <kern/thread_call.h>
#include <sys/sysctl.h>
#include <libkern/version.h>

#define IFBLOG(fmt, ...) IOLog("NMIntelFB: " fmt "\n", ##__VA_ARGS__)

// kmutil places a kext in a kernel collection only with a _kmod_info symbol (Xcode generates it; this build does not)
#include <mach/kmod.h>
extern "C" kern_return_t _start(kmod_info_t *ki, void *d); extern "C" kern_return_t _stop(kmod_info_t *ki, void *d);
#ifdef NMINTELFB_VIRTUAL
extern "C" { KMOD_EXPLICIT_DECL(com.nullmoth.NMIntelFBVirtual, "0.1", _start, _stop) }
#else
extern "C" { KMOD_EXPLICIT_DECL(com.nullmoth.NMIntelFB, "0.1", _start, _stop) }
#endif
extern "C" kern_return_t _start(kmod_info_t *ki, void *d) { return KERN_SUCCESS; }
extern "C" kern_return_t _stop(kmod_info_t *ki, void *d)  { return KERN_SUCCESS; }

// last step reached (see ifbStep in the namespace below)
char gIfbStepStr[48] = "none";
SYSCTL_STRING(_debug, OID_AUTO, nmintelfb_step, CTLFLAG_RD | CTLFLAG_LOCKED, gIfbStepStr, sizeof gIfbStepStr,
              "last step the Intel panel driver reached (nmhybrid)");
static unsigned long long gVblIrqCount, gVblTimerCount;
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_vbl_irq, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gVblIrqCount,
            "VBL interrupts delivered by the Intel display pipe");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_vbl_timer, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gVblTimerCount,
            "VBL callbacks delivered by the software timer fallback");
static unsigned long long gPresCount, gPresPending, gPresLate, gVblToPresLastUs, gVblToPresMaxUs, gVblToPresTotalUs;
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_count, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gPresCount,
            "presented frames through the panel-owned buffers");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_pending, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gPresPending,
            "presents that replaced a still-pending flip (frame arrived before the previous one was scanned out)");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_late, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gPresLate,
            "presents that arrived 6.9 ms or more after the last VBL");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_us, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gVblToPresLastUs,
            "time from the last VBL callback to the latest present, in us");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gVblToPresMaxUs,
            "longest time from a VBL callback to a present, in us");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_pres_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gVblToPresTotalUs,
            "sum of VBL-to-present times, in us");
static unsigned long long gGuardCalls, gGuardSlow, gGuardNearQueries, gGuardNearTrue;
static unsigned long long gGuardIters, gGuardDelays, gGuardTotalUs, gGuardMaxUs;
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_calls, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardCalls,
            "SURFLIVE guard loops run after arming a surface");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_slow, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardSlow,
            "guard loops that took the 20-iteration near-vblank path");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_near_q, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardNearQueries,
            "near-vblank checks performed for a still-pending surface replacement");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_near_true, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardNearTrue,
            "near-vblank checks that matched");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_iters, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardIters,
            "total SURFLIVE reads performed by guard loops");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_delays, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardDelays,
            "10 us IODelay calls spent inside slow guard loops");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_total_us, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardTotalUs,
            "sum of slow guard-loop durations, in us");
SYSCTL_QUAD(_debug, OID_AUTO, nmintelfb_guard_max_us, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&gGuardMaxUs,
            "longest slow guard-loop duration, in us");
static bool gVblSysctlRegistered = false;
static void vblRegisterSysctl() {
    if (gVblSysctlRegistered) return;
    gVblSysctlRegistered = true;
    sysctl_register_oid(&sysctl__debug_nmintelfb_vbl_irq);
    sysctl_register_oid(&sysctl__debug_nmintelfb_vbl_timer);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_count);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_pending);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_late);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_us);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_max_us);
    sysctl_register_oid(&sysctl__debug_nmintelfb_pres_total_us);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_calls);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_slow);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_near_q);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_near_true);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_iters);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_delays);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_total_us);
    sysctl_register_oid(&sysctl__debug_nmintelfb_guard_max_us);
}

// display firmware hand-over: a root helper writes the verified file here (package/nm_dmc_push); debug.nmintelfb_dmc_want names the
// file this GPU needs
class NMIntelFB;
static NMIntelFB *gDmcTarget = nullptr;
// Serialises the firmware upload (sysctl, any thread), the reload after a resume (thread call) and stop: all three touch
// gDmcTarget and the target's fDmcBlob. Allocated once on first start and kept for the life of the kext, so no path can
// race its free.
static IOLock *gDmcLock = nullptr;
static int nmintelfb_dmc_write SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nmintelfb_dmc, CTLTYPE_OPAQUE | CTLFLAG_WR | CTLFLAG_LOCKED, nullptr, 0, nmintelfb_dmc_write, "-",
            "Intel display firmware for the panel driver (root only; parsed and checked before use)");
static int nmintelfb_dmc_want_read SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, nmintelfb_dmc_want, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, nmintelfb_dmc_want_read, "A",
            "name of the Intel display firmware file this GPU needs, or none");

namespace {
// display version by PCI device ID, from Linux include/drm/intel/pciids.h (MIT); 0 = not ours
struct Id { uint16_t id; uint8_t ver; };
const Id kIds[] = {
#include "display_ids.inc"
};

uint8_t displayVersion(uint16_t dev)
{
    for (const Id &e : kIds) if (e.id == dev) return e.ver;
    return 0;
}

constexpr uint32_t PLANE_CTL(int p)    { return 0x70180u + (uint32_t)p * 0x1000u; }
constexpr uint32_t PLANE_STRIDE(int p) { return 0x70188u + (uint32_t)p * 0x1000u; }
constexpr uint32_t PLANE_POS(int p)    { return 0x7018Cu + (uint32_t)p * 0x1000u; }
constexpr uint32_t PLANE_SIZE(int p)   { return 0x70190u + (uint32_t)p * 0x1000u; }
constexpr uint32_t PLANE_SURF(int p)   { return 0x7019Cu + (uint32_t)p * 0x1000u; }
constexpr uint32_t TRANSCONF(int p)    { return 0x70008u + (uint32_t)p * 0x1000u; }
constexpr uint32_t HTOTAL(int t)       { return 0x60000u + (uint32_t)t * 0x1000u; }
constexpr uint32_t VTOTAL(int t)       { return 0x6000Cu + (uint32_t)t * 0x1000u; }
constexpr uint32_t HBLANK(int t)       { return 0x60004u + (uint32_t)t * 0x1000u; }
constexpr uint32_t HSYNC(int t)        { return 0x60008u + (uint32_t)t * 0x1000u; }
constexpr uint32_t VBLANK(int t)       { return 0x60010u + (uint32_t)t * 0x1000u; }
constexpr uint32_t VSYNC(int t)        { return 0x60014u + (uint32_t)t * 0x1000u; }
// one count per vblank (Linux PIPE_FRMCOUNT_G4X, 0x70040 + pipe): counting it is how the real refresh is known without
// reading the PLL and M/N values back
constexpr uint32_t FRMCOUNT(int p)     { return 0x70040u + (uint32_t)p * 0x1000u; }
// the surface the plane is scanning out right now (Linux PLANE_SURFLIVE, display 9+); PLANE_SURF is the one being armed
constexpr uint32_t PLANE_SURFLIVE(int p) { return 0x701ACu + (uint32_t)p * 0x1000u; }
// Skylake/Coffee Lake pipe scaler 1 (Linux SKL_PS_*): PS_1A base 0x68180, PS_1B base 0x68980 (0x800 per pipe)
constexpr uint32_t PS_CTRL(int p)    { return 0x68180u + (uint32_t)p * 0x800u; }
constexpr uint32_t PS_PWR_GATE(int p){ return 0x68160u + (uint32_t)p * 0x800u; }
constexpr uint32_t PS_WIN_POS(int p) { return 0x68170u + (uint32_t)p * 0x800u; }
constexpr uint32_t PS_WIN_SZ(int p)  { return 0x68174u + (uint32_t)p * 0x800u; }
constexpr uint32_t PS_VPHASE(int p)  { return 0x68188u + (uint32_t)p * 0x800u; }
constexpr uint32_t PS_HPHASE(int p)  { return 0x68194u + (uint32_t)p * 0x800u; }
constexpr uint32_t kPsScalerEn = 1u << 31;
constexpr uint32_t kPsBindingPlane1 = 1u << 25;   // binding value 1 = primary plane (plane 1)
constexpr uint32_t kPsScalerModeHq = 1u << 28;    // SKL/KBL single-scaler HQ mode (DYN needs programmed coefficients)
// System Settings offers the native mode plus scaled desktop sizes; every mode keeps the panel's native 1920x1080
// raster and refresh timing, with the Intel pipe scaler mapping the smaller source surface to the native raster.
// Widths stay 16:9 and pitches are multiples of 64 bytes so the hybrid DMA path accepts them.
struct NMPanelMode { uint16_t w, h; };
const NMPanelMode kPanelModes[] = {
    { 1920, 1080 },   // firmware's own mode (no scaler)
    { 1600, 900 },
    { 1440, 810 },
    { 1280, 720 },
    { 1024, 576 },
};
constexpr unsigned kPanelModeCount = sizeof(kPanelModes) / sizeof(kPanelModes[0]);
// Refresh rates offered for every source size. Entry 0 is the panel's native timing as the firmware left it; the
// others are the Gen9 eDP timings in nmg9_1080p_refresh(), keeping the native 2080-wide raster and sync placement.
struct NMPanelRefresh { uint16_t hz; uint32_t pclk_khz; uint16_t htotal, vtotal, hss, hse, vss, vse; };
const NMPanelRefresh kPanelRefreshes[] = {
    { 0,   0,      0,    0,    0,    0,    0,    0 },       // native, measured from the pipe
    { 120, 277056, 2080, 1110, 2028, 2076, 1090, 1100 },
    { 60,  138528, 2080, 1110, 2028, 2076, 1090, 1100 },
};
constexpr unsigned kPanelRefreshCount = sizeof(kPanelRefreshes) / sizeof(kPanelRefreshes[0]);
constexpr unsigned kPanelDisplayModeCount = kPanelModeCount * kPanelRefreshCount;
static inline unsigned nmModeRes(IODisplayModeID mode) { return ((unsigned)mode - 1u) / kPanelRefreshCount; }
static inline unsigned nmModeRef(IODisplayModeID mode) { return ((unsigned)mode - 1u) % kPanelRefreshCount; }
static inline IODisplayModeID nmModeId(unsigned res, unsigned ref) { return (IODisplayModeID)(res * kPanelRefreshCount + ref + 1u); }
static inline uint16_t nmScalerPhase(uint32_t src, uint32_t dst)
{
    // Linux skl_scaler_calc_phase(1, hscale, false): fixed-point 16.16 scale = src/dst
    const int32_t scale = (int32_t)(((uint64_t)src << 16) / dst);
    int32_t phase = -0x8000 + scale / 2;
    uint16_t trip = 0;
    if (phase < 0) phase = 0x10000 + phase;
    else trip = 1;   // PS_PHASE_TRIP
    return (uint16_t)((((uint32_t)phase >> 2) & (0x7fffu << 1)) | trip);
}
// graphics translation table invalidate after entries change (Linux GFX_FLSH_CNTL_GEN6, enable bit 0)
[[maybe_unused]] constexpr uint32_t kGfxFlshCntl = 0x101008u;
uint64_t ggttRead(void *ctx, uint64_t idx) { return ((volatile uint64_t *)ctx)[idx]; }

// Where the panel driver got to, for a boot that froze: a sysctl and a registry property, and the NVRAM variable
// nullmoth-ifb-step where the platform lets a kext write it at that point (read it with: nvram nullmoth-ifb-step).
int gIfbStep = NMH_STEP_NONE;
bool gIfbStepRegistered = false;
void ifbStep(int step)
{
    gIfbStep = step;
    snprintf(gIfbStepStr, sizeof gIfbStepStr, "%d %s", step, nmh_step_name(step));
    if (!gIfbStepRegistered) { gIfbStepRegistered = true; sysctl_register_oid(&sysctl__debug_nmintelfb_step); sysctl_register_oid(&sysctl__debug_nmintelfb_dmc); sysctl_register_oid(&sysctl__debug_nmintelfb_dmc_want); }
    IOLog("NMIntelFB: hybrid: step %s\n", gIfbStepStr);
    if (IORegistryEntry *opt = IORegistryEntry::fromPath("/options", gIODTPlane)) {
        if (OSData *d = OSData::withBytes(gIfbStepStr, (unsigned)strlen(gIfbStepStr))) { opt->setProperty("nullmoth-ifb-step", d); d->release(); }
        opt->release();
    }
}
// the boot guard's verdict, read the way NVRM does (nvrm_off.h)
int ifbStandDownWhy()
{
    char arg[8];
    const int nvoff = PE_parse_boot_argn("-nvoff", arg, sizeof arg) ? 1 : 0;
    int remove = 0; unsigned starts = 0;
    if (IORegistryEntry *opt = IORegistryEntry::fromPath("/options", gIODTPlane)) {
        if (OSObject *f = opt->copyProperty("nullmoth-remove")) { remove = 1; f->release(); }
        starts = nvrm_guard_starts(opt);
        opt->release();
    }
    return nmh_stand_down_why(nvoff, remove, starts, NVRM_GUARD_LIMIT);
}

// PLANE_CTL: enable bit 31, tiling bits 12:10 (0 = linear).
// Format: display 11+ uses bits 27:23 (8 = XRGB 8:8:8:8, Linux PLANE_CTL_FORMAT_XRGB_8888 on ICL+);
// Skylake/Coffee Lake/Comet Lake (display 9) use bits 27:24 (4 = XRGB 8:8:8:8, Linux PLANE_CTL_FORMAT_XRGB_8888_SKL).
constexpr uint32_t kEnable = 1u << 31;
// the two power states NVRMFB registers: off, and on + usable
IOPMPowerState kPowerStates[2] = {
    { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { kIOPMPowerStateVersion1, kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0 },
};
constexpr uint32_t fmtOf(uint32_t ctl)  { return (ctl >> 23) & 0x1F; }
constexpr uint32_t fmtOfVer(uint32_t ctl, uint8_t ver) { return ver <= 10 ? ((ctl >> 24) & 0xF) : fmtOf(ctl); }
constexpr uint32_t fmtXrgb(uint8_t ver) { return ver <= 10 ? 4u : 8u; }
constexpr uint32_t tileOf(uint32_t ctl) { return (ctl >> 10) & 0x7; }
}

// Panel brightness through the south display PWM (PCH display versions 9-20: CNP, ICP, TGP, ADP, MTP).
// Registers from Linux intel_backlight_regs.h (MIT): BXT_BLC_PWM_CTL 0xC8250 (bit 31 enable, bit 29 polarity),
// BXT_BLC_PWM_FREQ 0xC8254 (period in raw-clock ticks), BXT_BLC_PWM_DUTY 0xC8258. The method (keep the period and
// polarity the firmware programmed, scale only the duty, 64-bit product so long periods do not overflow, read the
// duty back) follows WhateverXe's XELP::PanelPWM, BSD-3-Clause (WhateverXe by b00t0x, derived from WhateverGreen, Copyright (c) 2018 vit9696); see NOTICE. Only a PWM the
// firmware already enabled is used: the period is never invented, so a panel lit another way keeps its brightness
// and gets no slider.
static const uint32_t kBlcPwmCtl = 0xC8250, kBlcPwmFreq = 0xC8254, kBlcPwmDuty = 0xC8258;
static const uint32_t kBlcPwmEnable = 1u << 31;
static const SInt32 kIntelMinBacklight = 0;   // zero duty turns the backlight off at the lowest slider position
static const SInt32 kIntelBacklightMax = 0xFFFF;   // same normalized range as the NVRM handler AppleBacklightDisplay is tested with
class NMIntelFB;
class NMIntelBacklight : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(NMIntelBacklight)
    NMIntelFB *fFB = nullptr;
    thread_call_t fApply = nullptr;
    OSDictionary *fParameters = nullptr;
    volatile SInt32 fPending = -1;
    SInt32 fLevel = kIntelBacklightMax;
    uint32_t fSetCount = 0;
    static const OSSymbol *sBrightnessProbe, *sLinearBrightnessProbe;
    static void applyFire(thread_call_param_t me, thread_call_param_t);
public:
    static NMIntelBacklight *withFB(NMIntelFB *fb, SInt32 level);
    bool setDisplay(IODisplay *display) override;
    bool doIntegerSet(OSDictionary *params, const OSSymbol *paramName, UInt32 value) override;
    bool doDataSet(const OSSymbol *, OSData *) override { return false; }
    bool doUpdate() override { return true; }
    void free() override;
};

class NMIntelFB : public IOFramebuffer {
    OSDeclareDefaultStructors(NMIntelFB)
    IOPCIDevice *fPCI = nullptr;
    IOMemoryMap *fMMIO = nullptr;
    IOMemoryMap *fSurfMap = nullptr;   // write-combined CPU view of the scan-out surface (NVIDIA frames land here)
    // WindowServer paces an accelerated display on its VBL interrupt: the NVIDIA display pipe completes each frame on it.
    // Without one the first frame never completed and WindowServer stalled every display (in testing, the
    // virtual panel froze the Mac). A 60 Hz timer is the VBL, as NVRMFB's fallback is.
    struct Irq { IOFBInterruptProc proc = nullptr; OSObject *target = nullptr; void *ref = nullptr; };
    Irq fVbl, fConnect;
    thread_call_t fVblTimer = nullptr;
    IOFilterInterruptEventSource *fVblSrc = nullptr;
    bool fVblHw = false;
    uint64_t fVblNext = 0, fVblCalls = 0, fLastVblAbs = 0;
    volatile bool fStopping = false;
    static void vblFire(thread_call_param_t p0, thread_call_param_t) {
        NMIntelFB *me = (NMIntelFB *)p0;
        if (me->fStopping) return;
        me->fLastVblAbs = mach_absolute_time();
        if (me->fVbl.proc) { me->fVbl.proc(me->fVbl.target, me->fVbl.ref); me->fVblCalls++; }
        gVblTimerCount++;
        uint64_t period; nanoseconds_to_absolutetime(me->fFrameNs, &period);
        uint64_t now = mach_absolute_time();
        me->fVblNext = (me->fVblNext && me->fVblNext + period > now) ? me->fVblNext + period : now + period;
        thread_call_enter_delayed(me->fVblTimer, me->fVblNext);
    }
    void armVbl() {
        fVblTimer = thread_call_allocate(vblFire, this);
        if (fVblTimer) { uint64_t d; clock_interval_to_deadline((uint32_t)(fFrameNs / 1000), kMicrosecondScale, &d); fVblNext = d; thread_call_enter_delayed(fVblTimer, d); }
        IFBLOG("vbl timer %s (%llu Hz)", fVblTimer ? "armed" : "ALLOCATE FAILED",
               (unsigned long long)(fFrameNs ? 1000000000ull / fFrameNs : 0));
    }
    // Real VBL from the Intel display pipe (Gen8/Gen9 register layout, display version <= 10). The software timer
    // above drifts against the panel's own vblank; a late tick makes WindowServer miss a whole refresh.
    bool vblIrqFilter(IOFilterInterruptEventSource *) {
        if (!fRegs || fPipe < 0 || fPipe > 2) return false;
        const uint32_t master = rd(0x44200u) & ~0x80000000u;
        if (!(master & (1u << (16 + fPipe)))) return false;
        wr(0x44200u, 0);                                  // Linux's gen8_master_intr_disable: guarantees re-arm edge
        const uint32_t base = 0x44400u + 0x10u * (uint32_t)fPipe;
        uint32_t iir = rd(base + 8u);
        if (iir) wr(base + 8u, iir);
        if (master & (1u << 20)) { uint32_t v = rd(0x44448u); if (v) wr(0x44448u, v); }
        if (master & (1u << 22)) { uint32_t v = rd(0x44468u); if (v) wr(0x44468u, v); }
        wr(0x44200u, 0x80000000u);
        (void)rd(0x44200u);
        if (!(iir & 1u)) return false;
        gVblIrqCount++;
        return true;
    }
    void vblIrqAction(IOInterruptEventSource *, int) {
        if (fStopping) return;
        // One callback per work-loop pass: coalesced interrupts mean several vblanks passed and WindowServer should
        // see the latest one, not a burst of back-to-back VBLs.
        fLastVblAbs = mach_absolute_time();
        if (fVbl.proc) { fVbl.proc(fVbl.target, fVbl.ref); fVblCalls++; }
    }
    bool vblHwStart() {
        if (fVer > 10 || fPipe < 0 || fPipe > 2 || !fPCI || !fRegs) return false;
        int idx = -1, type = 0;
        for (int i = 0; i < 8; i++) {
            int t = 0;
            if (fPCI->getInterruptType(i, &t) != kIOReturnSuccess) break;
            if (idx < 0) { idx = i; type = t; }
            if (t & kIOInterruptTypePCIMessaged) { idx = i; type = t; break; }
        }
        if (idx < 0) { IFBLOG("vbl irq: the Intel device reports no interrupt source"); return false; }
        IOWorkLoop *wl = getWorkLoop();
        if (!wl) { IFBLOG("vbl irq: no work loop"); return false; }
        fVblSrc = IOFilterInterruptEventSource::filterInterruptEventSource(this,
            OSMemberFunctionCast(IOInterruptEventAction, this, &NMIntelFB::vblIrqAction),
            OSMemberFunctionCast(IOFilterInterruptAction, this, &NMIntelFB::vblIrqFilter), fPCI, idx);
        if (!fVblSrc || wl->addEventSource(fVblSrc) != kIOReturnSuccess) {
            IFBLOG("vbl irq: could not attach interrupt source %d", idx);
            if (fVblSrc) { fVblSrc->release(); fVblSrc = nullptr; }
            return false;
        }
        fPCI->setMemoryEnable(true);
        wr(0x44200u, 0);                                  // master off while programming
        wr(0x44444u, 0xffffffffu); wr(0x44448u, 0xffffffffu); wr(0x4444cu, 0);   // port: masked
        wr(0x44464u, 0xffffffffu); wr(0x44468u, 0xffffffffu); wr(0x4446cu, 0);   // misc: masked
        wr(0x444e4u, 0xffffffffu); wr(0x444e8u, 0xffffffffu); wr(0x444ecu, 0);   // PCU: masked
        const uint32_t base = 0x44400u + 0x10u * (uint32_t)fPipe;
        wr(base + 4u, ~1u);                               // IMR: mask everything except VBLANK
        wr(base + 8u, 0xffffffffu);                       // clear stale status
        (void)rd(base + 8u);
        wr(base + 12u, 1u);                               // IER: VBLANK only
        (void)rd(base + 12u);
        wr(0x44200u, 0x80000000u);                        // GEN8_MASTER_IRQ_CONTROL
        (void)rd(0x44200u);
        fVblSrc->enable();
        fVblHw = true;
        vblRegisterSysctl();
        IFBLOG("vbl irq armed (source %d %s, pipe %c)", idx, (type & kIOInterruptTypePCIMessaged) ? "MSI" : "level", 'A' + fPipe);
        return true;
    }
    void vblHwStop() {
        if (fRegs && fPipe >= 0 && fPipe <= 2) {
            wr(0x44200u, 0);
            const uint32_t base = 0x44400u + 0x10u * (uint32_t)fPipe;
            wr(base + 12u, 0); wr(base + 8u, 0xffffffffu);
            (void)rd(0x44200u);
        }
        if (fVblSrc) {
            fVblSrc->disable();
            if (IOWorkLoop *wl = getWorkLoop()) wl->removeEventSource(fVblSrc);
            fVblSrc->release(); fVblSrc = nullptr;
        }
        fVblHw = false;
    }
    void startVbl() {
        vblRegisterSysctl();
        if (vblHwStart()) return;
        armVbl();
    }
#ifdef NMINTELFB_VIRTUAL
    IOBufferMemoryDescriptor *fVBuf = nullptr;
    IOTimerEventSource *fTimer = nullptr;
    unsigned fSamples = 0;
    // 64 pixels across the buffer: how many are non-black and how many differ from the first, published in the registry
public:
    // 64 pixels across the buffer, read on demand through sysctl debug.nmintelfb_sample (the registry property the
    // timer set never showed up)
    void sampleInto(char *b, size_t n) {
        if (!fSurfMap) { snprintf(b, n, "no surface"); return; }
        const volatile uint32_t *px = (const volatile uint32_t *)fSurfMap->getVirtualAddress();
        unsigned nz = 0, varied = 0; uint32_t first = px[0] & 0xFFFFFF;
        for (unsigned i = 0; i < 8; i++) for (unsigned j = 0; j < 8; j++) {
            uint32_t v = px[(fHeight * (2 * i + 1) / 16) * (fRowBytes / 4) + fWidth * (2 * j + 1) / 16] & 0xFFFFFF;
            if (v) nz++; if (v != first) varied++; }
        snprintf(b, n, "sample %u: nonzero %u/64 varied %u/64 first 0x%06x", ++fSamples, nz, varied, first);
    }
    void sample() { char b[96]; sampleInto(b, sizeof b); setProperty("NMIntelFBSample", b); }
private:
#endif   // write-combined CPU view of the scan-out surface (NVIDIA frames land here)
    volatile uint8_t *fRegs = nullptr;
    IOPhysicalAddress fApertureBase = 0;
    IOPhysicalLength fApertureLen = 0;
    uint32_t fWidth = 0, fHeight = 0, fRowBytes = 0, fSurf = 0, fRefresh16 = 60 << 16;   // native panel raster/surface
    uint32_t fModeW = 0, fModeH = 0, fModeRowBytes = 0;   // selected desktop surface (<= native; scaled by the pipe scaler)
    unsigned fCurMode = 1;                                // 1-based display mode id (size and refresh, see nmModeRes/nmModeRef)
    uint64_t fFrameNs = 16666667ull;   // vblank period; measured from the pipe's frame counter on real hardware
    // transcoder timing (active, total, sync start/end) for getTimingInfoForDisplayMode
    uint32_t fHT = 0, fVT = 0, fHSS = 0, fHSE = 0, fVSS = 0, fVSE = 0;
    uint64_t fPclk = 0;
    nmg9_timing fNativeTiming = {};     // firmware timing, the reference for native-refresh modes
    uint32_t fNativeRefresh16 = 60 << 16;
    uint64_t fNativeFrameNs = 16666667ull, fNativePclk = 0;
    uint32_t fTimeBase = 0;             // 0x6F000 for the eDP transcoder on Gen9, 0 if not identified
    bool gen9CanSetTiming() const { return fRegs && fVer == 9 && fPipe >= 0 && fPipe <= 2 && fTimeBase == 0x6F000u; }
    bool gen9ModeTiming(IODisplayModeID mode, nmg9_timing *t) const;
    bool gen9TimingFeasible(const nmg9_timing &t, nmg9_mn *mn) const;
    bool gen9SetEdpTiming(const nmg9_timing &t);
    int fPipe = -1;
    uint8_t fVer = 0;
    uint32_t fStrideReg = 0;                     // PLANE_STRIDE as the firmware left it, restored when going back to the boot surface
    uint8_t fEdid[128] = {}; uint16_t fEdidSize = 0;   // panel EDID read over eDP AUX; what makes macOS offer scaled resolutions and physical size
    int8_t fAuxPort = -1;                               // eDP DDI that answered the panel
    bool fAuxBlSupported = false, fAuxBl16 = false;     // panel advertises standard eDP AUX brightness control
    void readPanelEdid();
    void applyEdidNativeTiming();

    // hybrid path, level 2 (nm_hybrid.h): the composited surface's pages are mapped into unused graphics-table entries and
    // the plane is flipped to them. Level 1 needs nothing here: NVAccel copies into fSurfMap.
    int fHyLevel = 0;
    bool fHyReady = false, fHyBad = false;
    bool fHyImportMapped = false;   // the four import slots are mapped in the table (level 2, or 3/4 when room allowed)
    bool fHyImportBad = false;      // a flip through an import slot got stuck; keep owned/DMA paths alive at levels 3/4
    volatile uint64_t *fGsm = nullptr;
    uint64_t fGsmEntries = 0;
    struct nmh_ring fRing;
    uint32_t fHyPitch = 0, fHyHeight = 0;
    uint32_t fBootModeW = 0, fBootModeH = 0;   // geometry the boot surface was last programmed for
    uint32_t fHyPlaneW = 0, fHyPlaneH = 0, fHyPlaneStride = 0;   // primary-plane geometry last programmed (owned frames only change PLANE_SURF)
    unsigned fScalerLogs = 0;
    uint64_t fImportPendingAbs = 0;  // first arm of the current import pending streak; 0 = nothing waiting
    [[maybe_unused]] uint32_t fHyFlips = 0;
    bool hybridSetup(uint32_t pitch, uint32_t height);
    bool hybridWaitLive(int slot);
    void retireOwnedFlip();
    void hybridWriteSurf(uint32_t surf, uint32_t strideReg);
    void hybridScaler(bool on, uint32_t srcW, uint32_t srcH);
    void hybridProgramBootSurface();
    bool hybridResetForMode();
    void hybridModeProperties();
    void hybridHome();
    IOReturn hybridImport(NMHybridReq *q);
    bool hybridNearVblank();
    void hybridGuardFlip(int oldP, uint32_t oldSurf, uint32_t newSurf, bool preferNew, int *oldLatched, int *newLatched);
    // level 3: buffers this driver owns (nm_hybrid.h, struct nmh_own)
    struct nmh_own fOwn;
    IOBufferMemoryDescriptor *fOwnMd[NMH_OWN_BUFS] = {};
    unsigned long long *fOwnPages[NMH_OWN_BUFS] = {};    // bus address of each page, kept for the copy engine (level 4)
    uint32_t fOwnPageCount = 0;
    bool fOwnReady = false;
    uint32_t fOwnWarmup = 0;   // 1 = guard the first takeover (hold the firmware surface until an owned frame has content); 2 = holding
    bool fSurfCleared = false; // stale firmware boot surface zeroed once the owned path is live (home/mode changes show black, not an old progress bar)
    bool ownSetup();
    void ownRelease();
    bool ownedFrameHasContent(int slot);
    void hybridReleaseImports();
    void hybridClearMapped();
    // sleep and wake (nm_hybrid_resume.h): boot-arg nmhybridresume=1
    bool fResumeOn = false, fSlept = false;
    struct nmr_snap *fSnap = nullptr;
    uint64_t *fFwPte = nullptr; uint64_t fFwPteFirst = 0, fFwPteCount = 0;
    thread_call_t fResumeCall = nullptr;
    bool ggttMap();
    bool readVbt(struct nmr_edp *out, uint8_t **keep, uint32_t *keepLen);
    // Intel display firmware (nm_hybrid_dmc.h), handed over by a root helper through debug.nmintelfb_dmc; boot-arg nmhybriddmc=1
    // loads it (with every event handler left disabled). The kext cannot read a file, and never trusts the bytes: they are parsed
    // and range-checked here before anything is kept or written.
    uint8_t *fDmcBlob = nullptr; uint32_t fDmcLen = 0; bool fDmcOn = false;
    struct nmd_step dmcStep() const;
public:
    int dmcAccept(const uint8_t *buf, uint32_t len);
    char fDmcWant[40] = "none";
private:
    void dmcApply();          // takes gDmcLock
    void dmcApplyLocked();    // caller holds gDmcLock
    void resumeCapture();
    void resumeRun();
    static void resumeFire(thread_call_param_t p0, thread_call_param_t) { ((NMIntelFB *)p0)->resumeRun(); }
    // Type-C ports (nm_hybrid_tc.h), observe only: boot-arg nmhybridtc=1 logs the live status of the four Type-C ports as cables come and
    // go (display versions 12 and 13). It never takes a PHY, so a dock keeps its USB lanes.
    thread_call_t fTcTimer = nullptr; struct nmt_port fTcPort[4]; uint32_t fTcLast[4] = {0, 0, 0, 0}; unsigned fTcN = 0;
    void tcStart();
    static void tcFire(thread_call_param_t p0, thread_call_param_t);
    // External test heads (boot-arg nmhybridext=1, display versions 12 and 13): when a cable arrives on a Type-C port the whole bring-up of
    // nm_hybrid_extmode.h runs on a second pipe with a colour-bar buffer mapped into the graphics table, and unplug takes it down. The
    // framebuffer for the window system is not published (heads.h has the lifecycle; the accelerator has no pipe for it yet).
    struct ExtObj;
    bool fExtOn = false; struct nmhd fHeads; struct nmhd_ops fHeadOps; ExtObj *fExtObj[NMHD_MAX] = {}; uint64_t fExtScratch = 0; uint32_t fExtPipes = 0;
    static int extDevOpen(void *c); static void extDevClose(void *c);
    static void *extCreate(void *c, unsigned slot, unsigned port); static int extBringUp(void *c, void *o, unsigned port);
    static int extPublish(void *c, void *o, unsigned slot); static void extUnpublish(void *c, void *o);
    static void extTakeDown(void *c, void *o, unsigned port); static void extRelease(void *c, void *o);

    uint32_t rd(uint32_t off) const { return *(volatile uint32_t *)(fRegs + off); }
    void wr(uint32_t off, uint32_t v) const { *(volatile uint32_t *)(fRegs + off) = v; }
    bool adoptFirmwareMode();
    uint32_t fPwmPeriod = 0;                     // firmware's PWM period; 0 = no brightness control
    NMIntelBacklight *fBacklight = nullptr;
    void publishBacklight();
public:
    bool setPanelPercent(uint32_t percent);      // from NMIntelBacklight's thread call; false if the write did not stick
private:

public:
    IOService *probe(IOService *provider, SInt32 *score) override;
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    void systemWillShutdown(IOOptionBits specifier) override;
    void startUnwind();   // undo everything start() published; shared by a failed start and stop()

    IOReturn enableController() override { return kIOReturnSuccess; }
    bool isConsoleDevice() override { return true; }
    IODeviceMemory *getApertureRange(IOPixelAperture aperture) override;
    const char *getPixelFormats() override { return IO32BitDirectPixels "\0"; }
    IOItemCount getDisplayModeCount() override { return kPanelDisplayModeCount; }
    IOReturn getDisplayModes(IODisplayModeID *modes) override {
        if (!modes) return kIOReturnBadArgument;
        for (unsigned i = 0; i < kPanelDisplayModeCount; i++) modes[i] = (IODisplayModeID)(i + 1);
        return kIOReturnSuccess;
    }
    IOReturn getInformationForDisplayMode(IODisplayModeID mode, IODisplayModeInformation *info) override;
    UInt64 getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex) override { return 0; }
    IOReturn getPixelInformation(IODisplayModeID mode, IOIndex depth, IOPixelAperture aperture, IOPixelInformation *pi) override;
    IOReturn getDDCBlock(IOIndex connectIndex, UInt32 blockNumber, IOSelect blockType, IOOptionBits options, UInt8 *data, IOByteCount *length) override;
    IOReturn getCurrentDisplayMode(IODisplayModeID *mode, IOIndex *depth) override {
        if (mode) *mode = (IODisplayModeID)fCurMode;
        if (depth) *depth = 0;
        return kIOReturnSuccess;
    }
    IOReturn getStartupDisplayMode(IODisplayModeID *mode, IOIndex *depth) override { return getCurrentDisplayMode(mode, depth); }
    // WindowServer showed the panel at 0.00 Hz without this (virtual panel)
    IOReturn getTimingInfoForDisplayMode(IODisplayModeID mode, IOTimingInformation *info) override {
        if (mode < 1 || (unsigned)mode > kPanelDisplayModeCount || !info) return kIOReturnUnsupportedMode;
        bzero(info, sizeof(*info));
        info->appleTimingID = kIOTimingIDInvalid;
        nmg9_timing t;
        if (!gen9ModeTiming(mode, &t) || !nmg9_timing_valid(&t)) return kIOReturnSuccess;
        IODetailedTimingInformationV2 &d = info->detailedInfo.v2;
        const uint64_t pclk = (nmModeRef(mode) == 0 && fNativePclk) ? fNativePclk : (uint64_t)t.pclk_khz * 1000ull;
        d.pixelClock = d.minPixelClock = d.maxPixelClock = pclk;
        d.horizontalActive = t.hactive; d.horizontalBlanking = t.htotal - t.hactive;
        d.horizontalSyncOffset = t.hss > t.hactive ? t.hss - t.hactive : 0; d.horizontalSyncPulseWidth = t.hse > t.hss ? t.hse - t.hss : 0;
        d.verticalActive = t.vactive; d.verticalBlanking = t.vtotal - t.vactive;
        d.verticalSyncOffset = t.vss > t.vactive ? t.vss - t.vactive : 0; d.verticalSyncPulseWidth = t.vse > t.vss ? t.vse - t.vss : 0;
        // scaled resolutions keep the selected refresh's native raster; only the desktop surface shrinks
        const unsigned res = nmModeRes(mode);
        if (res > 0) {
            d.horizontalScaled = kPanelModes[res].w;
            d.verticalScaled = kPanelModes[res].h;
        }
        info->flags = kIODetailedTimingValid;
        return kIOReturnSuccess;
    }
    IOReturn setDisplayMode(IODisplayModeID mode, IOIndex depth) override {
        if (mode < 1 || (unsigned)mode > kPanelDisplayModeCount || depth != 0) return kIOReturnUnsupported;
        if ((unsigned)mode == fCurMode) return kIOReturnSuccess;
        const unsigned res = nmModeRes(mode);
        const NMPanelMode &m = kPanelModes[res];
        nmg9_timing t;
        if (!gen9ModeTiming(mode, &t)) return kIOReturnUnsupported;
        const uint32_t curPclkKHz = (uint32_t)((fPclk + 500ull) / 1000ull);
        const bool sameTiming = t.htotal == fHT && t.vtotal == fVT && t.hss == fHSS && t.hse == fHSE &&
                                 t.vss == fVSS && t.vse == fVSE && t.pclk_khz == curPclkKHz;
        if (!sameTiming) {
            nmg9_mn mn;
            if (!gen9TimingFeasible(t, &mn)) return kIOReturnUnsupported;   // never take the panel down for a mode we cannot clock
        }
        if (fOwnReady) {
            // WindowServer normally leaves one frame queued for the next vblank; retire it instead of treating
            // the steady state as busy. Only a live writer or a quarantined buffer really blocks a mode change.
            retireOwnedFlip();
            for (int i = 0; fOwn.queued >= 0 && i < 40; i++) { IODelay(500); retireOwnedFlip(); }
            for (unsigned i = 0; i < NMH_OWN_BUFS; i++)
                if (fOwn.st[i] == NMH_OB_WRITER || fOwn.st[i] == NMH_OB_QUARANTINE) {
                    IFBLOG("hybrid: mode switch deferred: an owned buffer is still being written or quarantined");
                    return kIOReturnBusy;
                }
        }
        if (!hybridResetForMode()) return kIOReturnBusy;   // home the plane and drop import/owned state before the timing change
        if (!sameTiming && !gen9SetEdpTiming(t)) return kIOReturnUnsupported;
        if (!sameTiming) {
            if (nmModeRef(mode) == 0) {
                fPclk = fNativePclk; fRefresh16 = fNativeRefresh16; fFrameNs = fNativeFrameNs;
            } else {
                fPclk = (uint64_t)t.pclk_khz * 1000ull;
                fRefresh16 = nmg9_refresh16(t.pclk_khz, t.htotal, t.vtotal);
                fFrameNs = nmg9_frame_ns(t.pclk_khz, t.htotal, t.vtotal);
            }
            fHT = t.htotal; fVT = t.vtotal; fHSS = t.hss; fHSE = t.hse; fVSS = t.vss; fVSE = t.vse;
        }
        fCurMode = (unsigned)mode;
        fModeW = m.w; fModeH = m.h; fModeRowBytes = (uint32_t)m.w * 4;
        IFBLOG("display mode %u: %ux%u @ %u.%02u Hz (panel raster %ux%u, pipe scaler %s)", (unsigned)mode, fModeW, fModeH,
               fRefresh16 >> 16, ((fRefresh16 & 0xFFFFu) * 100u) >> 16, fWidth, fHeight, fModeW == fWidth ? "off" : "on");
        hybridModeProperties();
        hybridProgramBootSurface();
        return kIOReturnSuccess;
    }
    IOItemCount getConnectionCount() override { return 1; }
    IOReturn callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4) override;
    IOReturn registerForInterruptType(IOSelect type, IOFBInterruptProc proc, OSObject *target, void *ref, void **iref) override {
        if (type == kIOFBVBLInterruptType) { fVbl = { proc, target, ref }; if (iref) *iref = &fVbl; return kIOReturnSuccess; }
        if (type == kIOFBConnectInterruptType) { fConnect = { proc, target, ref }; if (iref) *iref = &fConnect; return kIOReturnSuccess; }
        return kIOReturnUnsupported;
    }
    IOReturn unregisterInterrupt(void *) override { return kIOReturnSuccess; }
    IOReturn setInterruptState(void *, UInt32) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *, bool) override { return kIOReturnSuccess; }
    IOReturn setCLUTWithEntries(IOColorEntry *, UInt32, UInt32, IOOptionBits) override { return kIOReturnSuccess; }
    IOReturn setApertureEnable(IOPixelAperture, IOOptionBits) override { return kIOReturnSuccess; }
    IOReturn setStartupDisplayMode(IODisplayModeID, IOIndex) override { return kIOReturnSuccess; }
    // Power and connection handling copied from NVRMFB, which shares this controller (same IOFBDependentID). Left to
    // IOFramebuffer's base class, a power change queues on the shared controller thread and waits for an acknowledge
    // (IOFramebuffer::setPowerState returns a 45 s timeout, checkPowerWork -> setAttribute(kIOPowerStateAttribute));
    // NVRMFB acknowledges at once and answers the power attributes itself. With NMIntelFB under NVRM the
    // first WindowServer restart froze every display.
    IOReturn setPowerState(unsigned long ordinal, IOService *) override {
        handleEvent(ordinal ? kIOFBNotifyDidPowerOn : kIOFBNotifyWillPowerOff);
        if (fResumeOn) {
            if (!ordinal) { fSlept = true; ifbStep(NMH_STEP_SUSPEND); }
            else if (fSlept) { fSlept = false; thread_call_enter(fResumeCall); }   // off this thread: the replay waits on hardware
        }
        return kIOPMAckImplied;
    }
    IOReturn setAttribute(IOSelect attribute, uintptr_t value) override {
        if (attribute == kIOWindowServerActiveAttribute) return kIOReturnSuccess;
        if (attribute == kIOPowerAttribute) {
            if (value) { IOReturn r = IOFramebuffer::setAttribute(attribute, value); handleEvent(kIOFBNotifyDidPowerOn);
                         return r == kIOReturnUnsupported ? kIOReturnSuccess : r; }
            handleEvent(kIOFBNotifyWillPowerOff);
            IOReturn r = IOFramebuffer::setAttribute(attribute, value);
            return r == kIOReturnUnsupported ? kIOReturnSuccess : r;
        }
        return IOFramebuffer::setAttribute(attribute, value);
    }
    IOReturn setAttributeForConnection(IOIndex idx, IOSelect attribute, uintptr_t value) override {
        switch (attribute) {
        case kConnectionPower: case kConnectionColorModesSupported: case kConnectionColorDepthsSupported:
        case kConnectionControllerColorDepth: case kConnectionControllerDepthsSupported: case kConnectionColorMode:
        case kConnectionDisplayFlags: case kConnectionFlags:
            return kIOReturnSuccess;
        default: return IOFramebuffer::setAttributeForConnection(idx, attribute, value);
        }
    }
    IOReturn connectFlags(IOIndex, IODisplayModeID mode, IOOptionBits *flags) override {
        if (flags) *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (mode == 1 ? kDisplayModeDefaultFlag : 0);
        return kIOReturnSuccess;
    }
    IODeviceMemory *getVRAMRange() override { return getApertureRange(kIOFBSystemAperture); }
    IOReturn getAttribute(IOSelect attribute, uintptr_t *value) override {
        if (attribute == kIOWindowServerActiveAttribute) { if (value) *value = 1; return kIOReturnSuccess; }
        return IOFramebuffer::getAttribute(attribute, value);
    }
    IOReturn getAttributeForConnection(IOIndex idx, IOSelect attr, uintptr_t *value) override;
    IOReturn getAppleSense(IOIndex connectIndex, UInt32 *senseType, UInt32 *primary, UInt32 *extended, UInt32 *displayType) override;
};

OSDefineMetaClassAndStructors(NMIntelFB, IOFramebuffer)
static int nmintelfb_dmc_write SYSCTL_HANDLER_ARGS
{
    if (!req->newptr) return 0;
    if (req->newlen < 1024 || req->newlen > 160 * 1024) return EINVAL;
    uint8_t *buf = (uint8_t *)IOMalloc(req->newlen);
    if (!buf) return ENOMEM;
    int err = SYSCTL_IN(req, buf, req->newlen);
    if (!err) {
        if (!gDmcLock) err = ENXIO;
        else {
            IOLockLock(gDmcLock);
            err = gDmcTarget ? gDmcTarget->dmcAccept(buf, (uint32_t)req->newlen) : ENXIO;
            IOLockUnlock(gDmcLock);
        }
    }
    IOFree(buf, req->newlen);
    return err;
}
static int nmintelfb_dmc_want_read SYSCTL_HANDLER_ARGS
{
    char b[40] = "none";
    if (gDmcLock) { IOLockLock(gDmcLock); if (gDmcTarget) snprintf(b, sizeof b, "%s", gDmcTarget->fDmcWant); IOLockUnlock(gDmcLock); }
    return sysctl_handle_string(oidp, b, sizeof b, req);
}
#ifdef NMINTELFB_VIRTUAL
static NMIntelFB *gVirt;
static int nmintelfb_sample_sysctl SYSCTL_HANDLER_ARGS
{
    char b[128] = "no panel";
    if (gVirt) gVirt->sampleInto(b, sizeof b);
    return sysctl_handle_string(oidp, b, sizeof b, req);
}
SYSCTL_PROC(_debug, OID_AUTO, nmintelfb_sample, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0,
            nmintelfb_sample_sysctl, "A", "64 pixels of the virtual panel: non-black and varied counts");
#endif

#ifndef NMINTELFB_VIRTUAL
// In hybrid mode the real panel lives under NVRMDisplay, so GFX0 has no IOFramebuffer of its own. AppleGPUWrangler
// still creates a GPU record for the Intel PCI device, and WindowServer's GPUWranglerWaitForPublish blocks 60 s waiting
// for that record to be published. This stub is a real IOFramebuffer on GFX0 with no connections and no modes: it keeps
// the native Intel driver off and gives GPUWrangler a framebuffer to attach to the Intel record, without registering a
// second display with WindowServer.
class NMIntelFBGuard : public IOFramebuffer {
    OSDeclareDefaultStructors(NMIntelFBGuard)
public:
    IOService *probe(IOService *provider, SInt32 *score) override;
    bool start(IOService *provider) override;
    IOReturn enableController() override { return kIOReturnSuccess; }
    bool isConsoleDevice() override { return false; }
    IODeviceMemory *getApertureRange(IOPixelAperture) override { return nullptr; }
    const char *getPixelFormats() override { return IO32BitDirectPixels "\0"; }
    IOItemCount getDisplayModeCount() override { return 0; }
    IOReturn getDisplayModes(IODisplayModeID *) override { return kIOReturnSuccess; }
    IOReturn getInformationForDisplayMode(IODisplayModeID, IODisplayModeInformation *) override { return kIOReturnUnsupportedMode; }
    UInt64 getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex) override { return 0; }
    IOReturn getPixelInformation(IODisplayModeID, IOIndex, IOPixelAperture, IOPixelInformation *) override { return kIOReturnUnsupportedMode; }
    IOReturn getCurrentDisplayMode(IODisplayModeID *mode, IOIndex *depth) override {
        if (mode) *mode = 0; if (depth) *depth = 0; return kIOReturnSuccess;
    }
    IOReturn getStartupDisplayMode(IODisplayModeID *mode, IOIndex *depth) override { return getCurrentDisplayMode(mode, depth); }
    IOReturn getTimingInfoForDisplayMode(IODisplayModeID, IOTimingInformation *) override { return kIOReturnUnsupportedMode; }
    IOReturn setDisplayMode(IODisplayModeID, IOIndex) override { return kIOReturnUnsupported; }
    IOReturn getDDCBlock(IOIndex, UInt32, IOSelect, IOOptionBits, UInt8 *, IOByteCount *) override { return kIOReturnUnsupported; }
    IOItemCount getConnectionCount() override { return 0; }
    IOReturn getAttribute(IOSelect attribute, uintptr_t *value) override {
        if (attribute == kIOWindowServerActiveAttribute) { if (value) *value = 0; return kIOReturnSuccess; }
        return IOFramebuffer::getAttribute(attribute, value);
    }
    IOReturn setAttribute(IOSelect attribute, uintptr_t value) override {
        if (attribute == kIOWindowServerActiveAttribute) return kIOReturnSuccess;
        return IOFramebuffer::setAttribute(attribute, value);
    }
    IOReturn getAttributeForConnection(IOIndex, IOSelect attribute, uintptr_t *value) override {
        if (!value) return kIOReturnBadArgument;
        switch (attribute) {
        case kConnectionEnable: case kConnectionCheckEnable: case kConnectionFlags: *value = 0; return kIOReturnSuccess;
        case kConnectionSupportsHLDDCSense: case kConnectionSupportsAppleSense: *value = 0; return kIOReturnSuccess;
        case kConnectionDisplayParameterCount: *value = 0; return kIOReturnSuccess;
        default: return kIOReturnUnsupported;
        }
    }
    IOReturn setAttributeForConnection(IOIndex, IOSelect, uintptr_t) override { return kIOReturnSuccess; }
    IOReturn registerForInterruptType(IOSelect, IOFBInterruptProc, OSObject *, void *, void **) override { return kIOReturnUnsupported; }
    IOReturn unregisterInterrupt(void *) override { return kIOReturnSuccess; }
    IOReturn setInterruptState(void *, UInt32) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *, bool) override { return kIOReturnSuccess; }
    IOReturn setCLUTWithEntries(IOColorEntry *, UInt32, UInt32, IOOptionBits) override { return kIOReturnSuccess; }
    IOReturn setApertureEnable(IOPixelAperture, IOOptionBits) override { return kIOReturnSuccess; }
};
OSDefineMetaClassAndStructors(NMIntelFBGuard, IOFramebuffer)

IOService *NMIntelFBGuard::probe(IOService *provider, SInt32 *score)
{
    if (version_major != 24 && version_major != 25) return nullptr;
    UInt32 hy = 0;
    if (!PE_parse_boot_argn("nmhybrid", &hy, sizeof hy) || !hy) return nullptr;
    if (PE_parse_boot_argn("-nmintelfboff", nullptr, 0)) return nullptr;
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci || pci->configRead16(0x00) != 0x8086) return nullptr;
    uint16_t dev = pci->configRead16(kIOPCIConfigDeviceID);
    if (!displayVersion(dev)) return nullptr;
    IFBLOG("hybrid guard: claiming 8086:%04x to keep the native Intel driver off", dev);
    return this;
}

bool NMIntelFBGuard::start(IOService *provider)
{
    if (!IOFramebuffer::start(provider)) return false;
    setProperty("NMIntelFBGuardStub", kOSBooleanTrue);
    IFBLOG("hybrid guard: IGPU held with a headless IOFramebuffer stub (0 connections); the panel publishes through the NVRMDisplay nub");
    return true;
}
#endif

static IOPCIDevice *nmIntelFindIGPU()
{
    OSDictionary *m = IOService::serviceMatching("IOPCIDevice");
    OSIterator *it = m ? IOService::getMatchingServices(m) : nullptr;
    OSSafeReleaseNULL(m);
    if (!it) return nullptr;
    IOPCIDevice *found = nullptr;
    while (IOService *o = OSDynamicCast(IOService, it->getNextObject())) {
        IOPCIDevice *p = OSDynamicCast(IOPCIDevice, o); if (!p) continue;
        if (p->configRead16(0x00) != 0x8086) continue;
        if ((p->configRead32(0x08) >> 24) != 0x03) continue;   // PCI class 0x03: display controller
        if (!displayVersion(p->configRead16(kIOPCIConfigDeviceID))) continue;
        found = p; break;
    }
    it->release();
    return found;
}

IOService *NMIntelFB::probe(IOService *provider, SInt32 *score)
{
    if (version_major != 24 && version_major != 25) return nullptr;   /* the 2.x line supports macOS 15 (Darwin 24) and macOS 26 (Darwin 25) only */
#ifdef NMINTELFB_VIRTUAL
    if (!provider->getProperty("nm-intel-panel")) return nullptr;   // only the nub the loader published
    // test build: a virtual 1920x1080 "panel" in system memory, so the NVIDIA -> Intel frame path can be proven on a
    // machine with no Intel GPU (frames composited on the NVIDIA card must arrive in this buffer)
    fVer = 0xFF; return IOFramebuffer::probe(provider, score);
#endif
    IOPCIDevice *pci = nullptr;
    if (provider->getProperty("nm-intel-panel")) {
        // Hybrid mode: the real panel lives under the spare NVRMDisplay nub on GFX0 so GPUWrangler and WindowServer
        // keep its display pipe on the NVIDIA accelerator; the Intel PCI device is only the MMIO owner.
        pci = nmIntelFindIGPU();
        if (!pci) { IFBLOG("hybrid nub: Intel GPU not found"); return nullptr; }
    } else {
        pci = OSDynamicCast(IOPCIDevice, provider);
        if (!pci) return nullptr;
        UInt32 hy = 0;
        if (PE_parse_boot_argn("nmhybrid", &hy, sizeof hy) && hy) {
            IFBLOG("hybrid: declining IGPU attachment; the NVRMDisplay nub carries the panel");
            return nullptr;
        }
    }
    if (PE_parse_boot_argn("-nmintelfboff", nullptr, 0)) { IFBLOG("off by boot-arg"); return nullptr; }
    // One switch, default off: this framebuffer takes a laptop's panel from the firmware only when nmhybrid is 1 or 2
    { int lv = 0; const int present = PE_parse_boot_argn("nmhybrid", &lv, sizeof lv);
      fHyLevel = nmh_level_parse(present, lv);
      if (!fHyLevel) return nullptr; }
    ifbStep(NMH_STEP_PROBE);
    // The NVIDIA driver is off (removed from the boot picker, or the boot guard tripped): nothing will composite for this
    // panel, so the firmware framebuffer keeps it.
    { const int why = ifbStandDownWhy();
      if (why) { ifbStep(NMH_STEP_STOOD_DOWN); IFBLOG("hybrid: standing down, the firmware framebuffer keeps the panel: %s", nmh_stay_name(why)); return nullptr; } }
    uint16_t dev = pci->configRead16(kIOPCIConfigDeviceID);
    fVer = displayVersion(dev);
    if (!fVer) return nullptr;   // an Intel GPU this driver does not know (older ones have Apple's own driver)
    IFBLOG("8086:%04x display version %u", dev, fVer);
    return IOFramebuffer::probe(provider, score);
}

// The panel's EDID over eDP AUX (DDC2 over I2C-over-AUX on DDI A). Without it AppleBacklightDisplay publishes vendor "unkn"
// and no physical size, so Display settings lists only the one firmware mode and no scaled resolutions. Gen9 (SKL/KBL) AUX
// control words have the same bit layout nmr_aux_raw already speaks for TGL/ADLP (CNL+ SKL sync lengths); read only.
void NMIntelFB::readPanelEdid()
{
    if (fVer > 10) return;
    struct nmr_ops ops = { this,
        [](void *c, uint32_t o) { return ((NMIntelFB *)c)->rd(o); },
        [](void *c, uint32_t o, uint32_t x) { ((NMIntelFB *)c)->wr(o, x); },
        [](void *, unsigned us) { IODelay(us); },
        nullptr, nullptr, 0, nullptr };
    auto chunk = [&](unsigned port, unsigned off, uint8_t *dst, unsigned n) -> bool {
        uint8_t ptr = (uint8_t)off;
        if (nmr_aux_raw(&ops, port, 4, 0x50, &ptr, 1) != 1) return false;   // I2C write, middle of transaction, bus kept
        return nmr_aux_raw(&ops, port, 1, 0x50, dst, n) == (int)n;         // I2C read, bus released
    };
    uint8_t edid[128]; int gotPort = -1;
    for (unsigned port = 0; port < 3 && gotPort < 0; port++) {
        bool ok = true;
        for (unsigned i = 0; i < 8 && ok; i++) ok = chunk(port, i * 16, edid + i * 16, 16);
        if (!ok) continue;
        const uint8_t hdr[8] = {0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00};
        if (memcmp(edid, hdr, sizeof hdr) != 0) continue;
        uint8_t sum = 0; for (unsigned i = 0; i < 128; i++) sum = (uint8_t)(sum + edid[i]);
        if (sum) continue;
        gotPort = (int)port;
    }
    if (gotPort < 0) { IFBLOG("hybrid: panel EDID: no valid answer on eDP AUX (DDI A/B/C)"); return; }
    memcpy(fEdid, edid, sizeof fEdid); fEdidSize = sizeof fEdid;
    setProperty("IODisplayEDID", fEdid, fEdidSize);
    fAuxPort = (int8_t)gotPort;
    uint8_t dp[5] = {};
    if (nmr_dpcd_rd(&ops, (unsigned)gotPort, 0x700, dp, 5) == 5) {
        fAuxBlSupported = (dp[2] & 0x02) != 0;   // DP_EDP_BACKLIGHT_BRIGHTNESS_AUX_SET_CAP (0x702 bit 1)
        fAuxBl16 = (dp[2] & 0x04) != 0;          // DP_EDP_BACKLIGHT_BRIGHTNESS_BYTE_COUNT (0x702 bit 2)
        IFBLOG("backlight: eDP DPCD 0x700 %02x %02x %02x %02x %02x (AUX brightness %s%s)", dp[0], dp[1], dp[2], dp[3], dp[4],
               fAuxBlSupported ? "supported" : "not advertised", fAuxBlSupported ? (fAuxBl16 ? ", 16-bit" : ", 8-bit") : "");
        setProperty("NMIntelFBAuxBacklight", (unsigned long long)(fAuxBlSupported ? (fAuxBl16 ? 2 : 1) : 0), 32);
        // Force the panel's backlight source back to the PWM pin: while DPCD 0x721 mode is DPCD/AUX (2), writes to the
        // PCH PWM duty register change nothing on the physical backlight. Apple's/our brightness path drives PWM.
        uint8_t ctl = 0, mode = 0;
        bool pwmForced = false;
        if (nmr_dpcd_rd(&ops, (unsigned)gotPort, 0x721, &mode, 1) == 1) {
            const uint8_t pm = (uint8_t)(mode & ~0x03u);   // 00 = PWM control mode
            if (pm != mode) {
                if (nmr_dpcd_wr1(&ops, (unsigned)gotPort, 0x721, pm) == 1) {
                    uint8_t back = 0;
                    if (nmr_dpcd_rd(&ops, (unsigned)gotPort, 0x721, &back, 1) == 1 && back == pm) pwmForced = true;
                    IFBLOG("backlight: DPCD 0x721 0x%02x -> 0x%02x (PWM mode, readback 0x%02x)", mode, pm, back);
                }
            } else { pwmForced = true; }
        }
        if (nmr_dpcd_rd(&ops, (unsigned)gotPort, 0x720, &ctl, 1) == 1) {
            if (!(ctl & 0x01)) (void)nmr_dpcd_wr1(&ops, (unsigned)gotPort, 0x720, (uint8_t)(ctl | 0x01));
            IFBLOG("backlight: DPCD 0x720 display control 0x%02x (backlight enable %s)", ctl, (ctl & 1) ? "on" : "was off, set on");
        }
        uint8_t hdr = 0;
        if (nmr_dpcd_rd(&ops, (unsigned)gotPort, 0x344, &hdr, 1) == 1 && (hdr & 0x10u)) {
            (void)nmr_dpcd_wr1(&ops, (unsigned)gotPort, 0x344, (uint8_t)(hdr & ~0x10u));   // Intel HDR TCON AUX brightness off
            IFBLOG("backlight: Intel TCON 0x344 0x%02x -> 0x%02x (AUX brightness off)", hdr, (uint8_t)(hdr & ~0x10u));
        }
        setProperty("NMIntelFBPwmForced", (unsigned long long)(pwmForced ? 1 : 0), 32);
    }
    const unsigned v = ((unsigned)edid[8] << 8) | edid[9];
    const unsigned prod = ((unsigned)edid[11] << 8) | edid[10];
    IFBLOG("hybrid: panel EDID read on DDI %c: vendor %u product 0x%04x, %ux%u mm, EDID %u.%u", 'A' + gotPort, v, prod,
           edid[21] * 10, edid[22] * 10, edid[18], edid[19]);
}

// EDID detailed timing descriptors carry the panel's pixel clock in 10 kHz units. Match the active timing against the
// raster the firmware handed over and replace the 250 ms vblank estimate with the panel's real clock: 342.05 MHz over
// 2080x1142 is 144 Hz, while the coarse vblank count reads 143 or 147 Hz depending on whether it catches 36 or 37 frames.
void NMIntelFB::applyEdidNativeTiming()
{
    if (fEdidSize < 128 || !fWidth || !fHeight || !fHT || !fVT) return;
    uint32_t pclkKHz = 0;
    for (unsigned i = 0; i < 4; i++) {
        const uint8_t *d = fEdid + 54 + i * 18;
        const uint32_t pclk = ((uint32_t)d[1] << 8 | d[0]) * 10u;
        if (!pclk) continue;
        const unsigned ha = d[2] | ((unsigned)(d[4] & 0xF0) << 4);
        const unsigned hb = d[3] | ((unsigned)(d[4] & 0x0F) << 8);
        const unsigned va = d[5] | ((unsigned)(d[7] & 0xF0) << 4);
        const unsigned vb = d[6] | ((unsigned)(d[7] & 0x0F) << 8);
        if (ha == fWidth && ha + hb == fHT && va == fHeight && va + vb == fVT) { pclkKHz = pclk; break; }
    }
    if (!pclkKHz) return;
    const uint64_t hz16 = ((uint64_t)pclkKHz * 1000ull * 65536ull) / ((uint64_t)fHT * fVT);
    if (hz16 < (10ull << 16) || hz16 > (480ull << 16)) return;
    if (fRefresh16 && (hz16 < (uint64_t)fRefresh16 * 9 / 10 || hz16 > (uint64_t)fRefresh16 * 11 / 10)) return;
    const unsigned hz = (unsigned)((hz16 + 0x8000ull) >> 16);   // EDID clocks are rounded to 10 kHz; report the nominal Hz
    fPclk = (uint64_t)pclkKHz * 1000ull;
    fRefresh16 = hz << 16;
    fFrameNs = ((uint64_t)fHT * fVT * 1000000000ull) / fPclk;
    fNativePclk = fPclk; fNativeRefresh16 = fRefresh16; fNativeFrameNs = fFrameNs;
    fNativeTiming.pclk_khz = pclkKHz;
    IFBLOG("EDID preferred timing matches %ux%u totals %ux%u: pclk %u kHz -> %u.%03u Hz, using %u Hz",
           fWidth, fHeight, fHT, fVT, pclkKHz, (unsigned)(hz16 >> 16), (unsigned)(((hz16 & 0xFFFFu) * 1000u) >> 16), hz);
}

IOReturn NMIntelFB::getDDCBlock(IOIndex, UInt32 blockNumber, IOSelect blockType, IOOptionBits, UInt8 *data, IOByteCount *length)
{
    static uint32_t calls;
    if (calls < 4) { calls++; IFBLOG("hybrid: getDDCBlock call %u: block %u type 0x%x len %llu (have %u)", calls, (unsigned)blockNumber, (unsigned)blockType, (unsigned long long)(length ? *length : 0), (unsigned)fEdidSize); }
    if (blockType != kIODDCBlockTypeEDID || blockNumber != 1 || fEdidSize < 128 || !data || !length || *length < 128)
        return kIOReturnUnsupported;
    memcpy(data, fEdid, 128); *length = 128;
    return kIOReturnSuccess;
}

bool NMIntelFB::adoptFirmwareMode()
{
    // Coffee Lake firmware hands off with plane 1 programmed and the pipe disabled (the last frame holds for the ~30 ms
    // before Apple's driver starts). Re-enable that pipe while the eDP transcoder and power wells are still up, then adopt it.
    int edpPipe = -1;
    const uint32_t tdredp = rd(0x6F400u);
    if (fVer <= 10 && (tdredp & kEnable)) {
        const uint32_t sel = (tdredp >> 12) & 7;
        if (sel <= 4) edpPipe = 0; else if (sel <= 7) edpPipe = (int)sel - 4;
    }
    // the panel is on whichever pipe the firmware used; take the first pipe whose transcoder and plane 1 are both on
    for (int p = 0; p < 4; p++) {
        uint32_t conf = rd(TRANSCONF(p)), ctl = rd(PLANE_CTL(p));
        // a pipe this display does not have reads as all ones on some parts; it is not scanning anything out
        if (conf == ~0u || ctl == ~0u) continue;
        if (!(ctl & kEnable)) continue;
        if (!(conf & kEnable)) {
            if (fVer > 10) continue;
            IFBLOG("pipe %c: firmware left the pipe off with plane 1 on - re-enabling it", 'A' + p);
            wr(TRANSCONF(p), conf | kEnable);
            (void)rd(TRANSCONF(p));
            IOSleep(60);
            const uint32_t r0 = rd(FRMCOUNT(p));
            IOSleep(120);
            const uint32_t r1 = rd(FRMCOUNT(p));
            conf = rd(TRANSCONF(p));
            if (!(conf & kEnable) || r1 == r0) {
                IFBLOG("pipe %c: re-enable failed (conf 0x%08x, frames %u -> %u)", 'A' + p, conf, r0, r1);
                continue;
            }
        }
        if (fmtOfVer(ctl, fVer) != fmtXrgb(fVer)) { IFBLOG("pipe %c: plane format %u is not XRGB8888 - leaving the firmware screen", 'A' + p, fmtOfVer(ctl, fVer)); return false; }
        if (tileOf(ctl) != 0) { IFBLOG("pipe %c: plane is tiled (%u) - leaving the firmware screen", 'A' + p, tileOf(ctl)); return false; }
        uint32_t size = rd(PLANE_SIZE(p)), stride = rd(PLANE_STRIDE(p)) & 0x7FF;
        fStrideReg = rd(PLANE_STRIDE(p));
        fWidth = (size & 0xFFFF) + 1; fHeight = ((size >> 16) & 0xFFFF) + 1;
        fRowBytes = stride * 64;                     // linear planes count the stride in 64-byte units
        fSurf = rd(PLANE_SURF(p)) & ~0xFFFu;         // GGTT offset of the surface, 4 KiB aligned
        if (fWidth < 320 || fHeight < 200 || fRowBytes < fWidth * 4) {
            IFBLOG("pipe %c: plane %ux%u stride %u is not a usable surface", 'A' + p, fWidth, fHeight, fRowBytes); return false;
        }
        if ((uint64_t)fSurf + (uint64_t)fRowBytes * fHeight > fApertureLen) {
            IFBLOG("pipe %c: surface at 0x%x is past the %llu MiB aperture", 'A' + p, fSurf, (unsigned long long)(fApertureLen >> 20)); return false;
        }
        // Letting the pipe scan a wrong surface would black the panel: require real pixels in the firmware's buffer.
        {
            IODeviceMemory *pm = IODeviceMemory::withRange(fApertureBase + fSurf, (IOPhysicalLength)fRowBytes * fHeight);
            IOMemoryMap *map = pm ? pm->map(kIOMapWriteCombineCache) : nullptr;
            if (pm) pm->release();
            bool lit = false; uint32_t sample = 0; uint64_t off = 0;
            if (map) {
                volatile uint32_t *q = (volatile uint32_t *)map->getVirtualAddress();
                const IOByteCount words = map->getLength() / 4;
                for (IOByteCount i = 0; i < words; i++) {
                    const uint32_t v = q[i];
                    if (v & 0x00FFFFFFu) { lit = true; sample = v; off = (uint64_t)i * 4; break; }
                }
                map->release();
            }
            if (!lit) {
                IFBLOG("pipe %c: surface at 0x%x has no non-black pixels (sample 0x%08x at %llu) - refusing it", 'A' + p, fSurf, sample, off);
                return false;
            }
            IFBLOG("pipe %c: surface preview 0x%08x at byte %llu", 'A' + p, sample, off);
        }
        // eDP on SKL/CFL uses the EDP transcoder's timing block (0x6F000), not transcoder A (0x60000).
        const uint32_t tbase = (p == edpPipe) ? 0x6F000u : 0x60000u + (uint32_t)p * 0x1000u;
        fHT = (rd(tbase) >> 16) + 1; fVT = (rd(tbase + 0x0C) >> 16) + 1;
        fHSS = (rd(tbase + 0x08) & 0xFFFF) + 1; fHSE = (rd(tbase + 0x08) >> 16) + 1;
        fVSS = (rd(tbase + 0x14) & 0xFFFF) + 1; fVSE = (rd(tbase + 0x14) >> 16) + 1;
        // refresh: count vblanks for 250 ms (a 30-240 Hz panel gives 7-60 counts); readPanelEdid() then refines this
        // from the panel's preferred detailed timing, because one frame more or less in 250 ms reads as 143/147 Hz.
        uint32_t f0 = rd(FRMCOUNT(p)); uint64_t t0 = mach_absolute_time();
        IOSleep(250);
        uint32_t f1 = rd(FRMCOUNT(p)); uint64_t t1 = mach_absolute_time(), ns = 0;
        absolutetime_to_nanoseconds(t1 - t0, &ns);
        uint32_t frames = f1 - f0;
        if (frames >= 5 && frames <= 100 && ns) {
            fFrameNs = ns / frames;
            uint64_t mhz = (uint64_t)frames * 1000000000000ull / ns;   // refresh in milli-Hz
            fRefresh16 = (uint32_t)((mhz << 16) / 1000);
            fPclk = (uint64_t)fHT * fVT * mhz / 1000;
        } else {
            fPclk = (uint64_t)fHT * fVT * 60;
            fRefresh16 = 60u << 16;
        }
        fTimeBase = tbase;
        fNativeTiming.pclk_khz = (uint32_t)((fPclk + 500ull) / 1000ull);
        fNativeTiming.hactive = (uint16_t)fWidth; fNativeTiming.htotal = (uint16_t)fHT;
        fNativeTiming.hss = (uint16_t)fHSS; fNativeTiming.hse = (uint16_t)fHSE;
        fNativeTiming.vactive = (uint16_t)fHeight; fNativeTiming.vtotal = (uint16_t)fVT;
        fNativeTiming.vss = (uint16_t)fVSS; fNativeTiming.vse = (uint16_t)fVSE;
        fNativeRefresh16 = fRefresh16; fNativeFrameNs = fFrameNs; fNativePclk = fPclk;
        fPipe = p;
        fModeW = fWidth; fModeH = fHeight; fModeRowBytes = fRowBytes; fCurMode = 1;
        IFBLOG("pipe %c: %ux%u stride %u surface 0x%x totals %ux%u (%s timing), %u vblanks in %llu ms -> %u.%02u Hz, pclk %llu (vbl estimate)",
               'A' + p, fWidth, fHeight, fRowBytes, fSurf, fHT, fVT, p == edpPipe ? "eDP" : "pipe", frames,
               (unsigned long long)(ns / 1000000), fRefresh16 >> 16, ((fRefresh16 & 0xFFFF) * 100) >> 16,
               (unsigned long long)fPclk);
        return true;
    }
    IFBLOG("no pipe is scanning out - the firmware left the panel off; leaving it to the firmware framebuffer (pci cmd 0x%04x)", fPCI ? fPCI->configRead16(kIOPCIConfigCommand) : 0);
    for (int p = 0; p < 4; p++)
        IFBLOG("pipe %c raw: pipeconf 0x%08x plane_ctl 0x%08x stride 0x%08x size 0x%08x surf 0x%08x live 0x%08x", 'A' + p,
               rd(TRANSCONF(p)), rd(PLANE_CTL(p)), rd(PLANE_STRIDE(p)), rd(PLANE_SIZE(p)), rd(PLANE_SURF(p)), rd(PLANE_SURFLIVE(p)));
    return false;
}

// The alternate refresh timings are built for the LAPQC71's 1920x1080 eDP raster (2080-wide). Horizontal timing and
// vertical sync placement come from the firmware's native timing, so the 120/60 Hz modes only shorten vertical blanking.
bool NMIntelFB::gen9ModeTiming(IODisplayModeID mode, nmg9_timing *t) const
{
    if (!t || mode < 1 || (unsigned)mode > kPanelDisplayModeCount) return false;
    const unsigned ref = nmModeRef(mode);
    if (ref == 0) { *t = fNativeTiming; return nmg9_timing_valid(t); }
    if (fNativeTiming.hactive != 1920 || fNativeTiming.vactive != 1080 || fNativeTiming.htotal != 2080 ||
        !nmg9_timing_valid(&fNativeTiming)) return false;
    const NMPanelRefresh &r = kPanelRefreshes[ref];
    if (!r.hz || !r.vtotal || fNativeTiming.vse > r.vtotal) return false;
    t->pclk_khz = r.pclk_khz; t->hactive = 1920; t->htotal = r.htotal;
    t->hss = fNativeTiming.hss; t->hse = fNativeTiming.hse;
    t->vactive = 1080; t->vtotal = r.vtotal;
    t->vss = fNativeTiming.vss; t->vse = fNativeTiming.vse;
    return nmg9_timing_valid(t);
}

// Check this mode against the clock tree the firmware left running: the eDP port's selected DPLL link rate and CDCLK
// do not change here, so the link must already carry the pixel clock and CDCLK must be at least the pixel rate.
bool NMIntelFB::gen9TimingFeasible(const nmg9_timing &t, nmg9_mn *mn) const
{
    if (!gen9CanSetTiming() || !nmg9_timing_valid(&t)) { IFBLOG("Gen9 timing: no eDP timing block to program"); return false; }
    const uint32_t dpll = rd(0x6C058u);
    const uint32_t dpll2 = rd(0x6C05Cu);
    unsigned pll = 0, code = 0;
    const uint32_t link_khz = nmg9_edp_link_khz(dpll, dpll2, &pll, &code);
    const uint32_t edpctl = rd(0x6F400u);
    const unsigned lanes = ((edpctl >> 1) & 7u) + 1u;
    const uint32_t cdclk = nmg9_cdclk_khz(rd(0x46000u), dpll);
    if (!link_khz || !cdclk || lanes > 4) { IFBLOG("Gen9 timing: link/clock state unknown (ctrl1 0x%08x ctrl2 0x%08x pll %u code %u link %u kHz, cdclk %u kHz, %u lanes)", dpll, dpll2, pll, code, link_khz, cdclk, lanes); return false; }
    if (t.pclk_khz > cdclk) { IFBLOG("Gen9 timing: pixel clock %u kHz exceeds CDCLK %u kHz", t.pclk_khz, cdclk); return false; }
    nmg9_mn local;
    if (nmg9_edp_mn(t.pclk_khz, lanes, link_khz, mn ? mn : &local)) {
        IFBLOG("Gen9 timing: pixel clock %u kHz does not fit link %u kHz x %u lanes (ctrl1 0x%08x ctrl2 0x%08x pll %u code %u)", t.pclk_khz, link_khz, lanes, dpll, dpll2, pll, code); return false; }
    return true;
}

// Reprogram the eDP transcoder timing and link M/N for a new refresh while keeping the link rate and CDCLK. The pipe is
// stopped first (Linux intel_disable_transcoder), the timing block and M/N are written (LINK_N last, which arms the
// double-buffered M/N update), then the pipe is enabled again and its frame counter is checked.
bool NMIntelFB::gen9SetEdpTiming(const nmg9_timing &t)
{
    nmg9_mn mn;
    if (!gen9TimingFeasible(t, &mn)) return false;
    const uint32_t dpll = rd(0x6C058u);
    const uint32_t link_khz = nmg9_edp_link_khz(dpll, rd(0x6C05Cu), nullptr, nullptr);
    const unsigned lanes = ((rd(0x6F400u) >> 1) & 7u) + 1u;
    const uint32_t cdclk = nmg9_cdclk_khz(rd(0x46000u), dpll);
    const uint32_t conf = rd(TRANSCONF(fPipe));
    if (conf & kEnable) {
        wr(TRANSCONF(fPipe), conf & ~kEnable);
        (void)rd(TRANSCONF(fPipe));
        uint32_t last = rd(FRMCOUNT(fPipe));
        for (int i = 0; i < 50; i++) { IODelay(1000); const uint32_t now = rd(FRMCOUNT(fPipe)); if (now == last) break; last = now; }
    }
    wr(fTimeBase + 0x00u, nmg9_htotal_reg(&t));
    wr(fTimeBase + 0x04u, nmg9_hblank_reg(&t));
    wr(fTimeBase + 0x08u, nmg9_hsync_reg(&t));
    wr(fTimeBase + 0x0Cu, nmg9_vtotal_reg(&t));
    wr(fTimeBase + 0x10u, nmg9_vblank_reg(&t));
    wr(fTimeBase + 0x14u, nmg9_vsync_reg(&t));
    wr(fTimeBase + 0x30u, nmg9_data_m1_reg(&mn));
    wr(fTimeBase + 0x34u, mn.data_n);
    wr(fTimeBase + 0x40u, mn.link_m);
    wr(fTimeBase + 0x44u, mn.link_n);
    (void)rd(fTimeBase + 0x44u);
    wr(TRANSCONF(fPipe), conf | kEnable);
    (void)rd(TRANSCONF(fPipe));
    IOSleep(20);
    const uint32_t f0 = rd(FRMCOUNT(fPipe));
    IOSleep(40);
    const uint32_t f1 = rd(FRMCOUNT(fPipe));
    if (f1 == f0) {
        IFBLOG("Gen9 timing: pipe %c did not restart at %ux%u", 'A' + fPipe, t.hactive, t.vactive);
        return false;
    }
    const uint32_t hz16 = nmg9_refresh16(t.pclk_khz, t.htotal, t.vtotal);
    IFBLOG("Gen9 eDP timing %ux%u: %u.%02u Hz, htotal %u vtotal %u, pclk %u kHz, link %u kHz %u lanes, cdclk %u kHz",
           t.hactive, t.vactive, hz16 >> 16, ((hz16 & 0xFFFFu) * 100u) >> 16, t.htotal, t.vtotal,
           t.pclk_khz, link_khz, lanes, cdclk);
    return true;
}

bool NMIntelFB::start(IOService *provider)
{
#ifdef NMINTELFB_VIRTUAL
    fWidth = 1920; fHeight = 1080; fRowBytes = 7680; fSurf = 0; fPipe = 0;
    fModeW = 1920; fModeH = 1080; fModeRowBytes = 7680; fCurMode = 1;
    fHT = 2200; fVT = 1125; fHSS = 2008; fHSE = 2052; fVSS = 1084; fVSE = 1089; fPclk = 148500000ull;   // CEA 1080p60
    fNativeTiming.pclk_khz = 148500; fNativeTiming.hactive = 1920; fNativeTiming.htotal = 2200;
    fNativeTiming.hss = 2008; fNativeTiming.hse = 2052; fNativeTiming.vactive = 1080; fNativeTiming.vtotal = 1125;
    fNativeTiming.vss = 1084; fNativeTiming.vse = 1089;
    fNativeRefresh16 = fRefresh16; fNativeFrameNs = fFrameNs; fNativePclk = fPclk;
    fVBuf = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous,
                                                             (mach_vm_size_t)fRowBytes * fHeight, 0xFFFFFFFFFFFFF000ull);
    if (!fVBuf || fVBuf->prepare() != kIOReturnSuccess) { IFBLOG("virtual: no contiguous buffer"); OSSafeReleaseNULL(fVBuf); return false; }
    bzero(fVBuf->getBytesNoCopy(), fVBuf->getLength());
    fApertureBase = fVBuf->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone); fApertureLen = fVBuf->getLength();
    fSurfMap = fVBuf->map();
    // Before IOFramebuffer::start, so start() attaches the shared controller (see the panel path below).
    setProperty("IOFBDependentID", 0x4E56524D00000001ull, 64);
    setProperty("IOFBDependentIndex", 4ull, 32);
    if (!IOFramebuffer::start(provider)) { OSSafeReleaseNULL(fSurfMap); fVBuf->complete(); OSSafeReleaseNULL(fVBuf); return false; }
    if (IOWorkLoop *wl = getWorkLoop()) {
        fTimer = IOTimerEventSource::timerEventSource(this, [](OSObject *o, IOTimerEventSource *t) {
            ((NMIntelFB *)o)->sample(); t->setTimeoutMS(2000); });
        if (fTimer && wl->addEventSource(fTimer) == kIOReturnSuccess) fTimer->setTimeoutMS(2000);
    }
    armVbl();
    registerPowerDriver(this, kPowerStates, 2);
    gVirt = this; sysctl_register_oid(&sysctl__debug_nmintelfb_sample);
    IFBLOG("virtual panel published (1920x1080 at phys 0x%llx)", (unsigned long long)fApertureBase);
    return true;
#endif
    fPCI = OSDynamicCast(IOPCIDevice, provider);
    if (!fPCI && provider->getProperty("nm-intel-panel")) fPCI = nmIntelFindIGPU();
    if (!fPCI) return false;
    // nmhybriddelay=<s>: wait before taking the panel (some machines froze without it). Bounded at 120 s; the guard's
    // verdict is read again afterwards, because a long wait is exactly when it can change.
    { long long dv = 0; int dl = 0; const int present = PE_parse_boot_argn("nmhybriddelay", &dl, sizeof dl); dv = dl;
      const unsigned secs = nmh_delay_parse(present, dv);
      if (secs) {
          ifbStep(NMH_STEP_DELAY);
          IFBLOG("hybrid: waiting %u s before taking the panel (boot-arg nmhybriddelay)", secs);
          for (unsigned i = 0; i < secs; i++) IOSleep(1000);
          const int why = ifbStandDownWhy();
          if (why) { ifbStep(NMH_STEP_STOOD_DOWN); IFBLOG("hybrid: standing down after the wait: %s", nmh_stay_name(why)); return false; }
      } }
    fPCI->setMemoryEnable(true);
    fMMIO = fPCI->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
    IODeviceMemory *ap = fPCI->getDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2);
    if (!fMMIO || !ap) { IFBLOG("BAR0 or BAR2 is not mapped - leaving the firmware screen"); OSSafeReleaseNULL(fMMIO); return false; }
    fRegs = (volatile uint8_t *)fMMIO->getVirtualAddress();
    fApertureBase = ap->getPhysicalAddress(); fApertureLen = ap->getLength();
    ifbStep(NMH_STEP_MMIO);
    if (!adoptFirmwareMode()) { OSSafeReleaseNULL(fMMIO); fRegs = nullptr; return false; }
    readPanelEdid();
    applyEdidNativeTiming();
    ifbStep(NMH_STEP_ADOPT);
    // Head 4 of the NVIDIA accelerator (NVAccel): WindowServer composites this panel on the NVIDIA card and the
    // display pipe copies each frame into fSurfMap.
    // The dependent ID and index must exist before IOFramebuffer::start. start() attaches the framebuffer to its
    // shared controller only when it finds a dependent ID; set later, the controller stays unset until open(), and the
    // power change queued by registerPowerDriver() below takes the controller's lock through a null pointer (page fault
    // in IOFramebuffer::powerStateWillChangeTo at boot). NVRMFB sets them before start for the same reason.
    // The mapping is made here, before resumeCapture, tcStart and the DMC target publish anything another thread can
    // reach, so a failure to map needs nothing undone but the register mapping.
    if (IODeviceMemory *sm = IODeviceMemory::withRange(fApertureBase + fSurf, (IOPhysicalLength)fRowBytes * fHeight)) {
        fSurfMap = sm->map(kIOMapWriteCombineCache); sm->release();
    }
    if (!fSurfMap) {
        // Without the mapping there is no head 4 and no dependent ID, so no controller either: starting would hit the
        // same null controller on the first power change. Leave the panel to the firmware framebuffer.
        IFBLOG("the surface would not map write-combined: leaving the panel to the firmware framebuffer");
        OSSafeReleaseNULL(fMMIO); fRegs = nullptr; return false;
    }
    setProperty("IOFBDependentID", 0x4E56524D00000001ull, 64);
    setProperty("IOFBDependentIndex", 4ull, 32);
    if (fPclk && fWidth <= fHSS && fHSS < fHSE && fHSE <= fHT && fHeight <= fVSS && fVSS < fVSE && fVSE <= fVT) {
        UInt32 k5[13] = { 0x4b350001u, (UInt32)fPclk, fWidth, fHSS, fHSE, fHT, fHeight, fVSS, fVSE, fVT,
                          fRefresh16 >> 16, 1, 1 };
        if (OSData *d = OSData::withBytes(k5, sizeof k5)) { setProperty("NVRMTiming", d); d->release(); }
    }
    resumeCapture();
    tcStart();
    { int a = 0; fDmcOn = PE_parse_boot_argn("nmhybriddmc", &a, sizeof a) && a == 1;
      const char *want = nmd_file_for(fVer, fPCI->configRead16(kIOPCIConfigDeviceID));
      snprintf(fDmcWant, sizeof fDmcWant, "%s", want ? want : "none");
      if (!gDmcLock) { IOLock *l = IOLockAlloc(); if (l && !OSCompareAndSwapPtr(nullptr, l, (void * volatile *)&gDmcLock)) IOLockFree(l); }
      if (gDmcLock) { IOLockLock(gDmcLock); gDmcTarget = this; IOLockUnlock(gDmcLock); } }
    publishBacklight();   // before IOFramebuffer::start: IOFramebuffer::open looks for a service named "backlight"
    if (!IOFramebuffer::start(provider)) {
        // resumeCapture, tcStart and the DMC target already published state other threads reach: undo all of it.
        startUnwind();
        return false;
    }
    ifbStep(NMH_STEP_FB_START);
    ifbStep(NMH_STEP_PUBLISHED);
    IFBLOG("hybrid: provider NMIntelFB %ux%u pitch %u display version %u level %d (CPU-mapped scanout, no VRAM)",
           fWidth, fHeight, fRowBytes, fVer, fHyLevel);
    setProperty("NMIntelFBHybridLevel", (unsigned long long)fHyLevel, 32);
    setProperty("NMIntelFBPipe", (unsigned long long)fPipe, 32);
    setProperty("NMIntelFBDisplayVersion", fVer, 32);
    hybridModeProperties();
    setProperty("built-in", kOSBooleanTrue);   // the panel is the laptop's own (kConnectionFlags says so too)
    startVbl();
    registerPowerDriver(this, kPowerStates, 2);
    IFBLOG("built-in panel published (%ux%u)", fWidth, fHeight);
    return true;
}

// Undoes what start() published before IOFramebuffer::start: the DMC target and its blob, the Type-C timer and any
// external heads, the resume capture, the backlight service, and the mappings. Used by a failed start and by stop(),
// so the two cannot drift apart.
void NMIntelFB::startUnwind()
{
    fStopping = true;
    fResumeOn = false;
    if (gDmcLock) IOLockLock(gDmcLock);
    if (gDmcTarget == this) gDmcTarget = nullptr;
    if (fDmcBlob) { IOFree(fDmcBlob, fDmcLen); fDmcBlob = nullptr; }
    if (gDmcLock) IOLockUnlock(gDmcLock);
    if (fTcTimer) { thread_call_cancel(fTcTimer); while (!thread_call_free(fTcTimer)) { thread_call_cancel(fTcTimer); IOSleep(5); } fTcTimer = nullptr; }
    if (fExtOn) { nmhd_stop(&fHeads, &fHeadOps); fExtOn = false; }
    if (fResumeCall) { thread_call_cancel(fResumeCall); while (!thread_call_free(fResumeCall)) { thread_call_cancel(fResumeCall); IOSleep(5); } fResumeCall = nullptr; }
    if (fSnap) { IOFree(fSnap, sizeof *fSnap); fSnap = nullptr; }
    if (fFwPte) { IOFree(fFwPte, (size_t)(fFwPteCount * sizeof(uint64_t))); fFwPte = nullptr; }
#ifdef NMINTELFB_VIRTUAL
    if (gVirt == this) { sysctl_unregister_oid(&sysctl__debug_nmintelfb_sample); gVirt = nullptr; }
#endif
    // thread_call_cancel_wait is not exported to kexts: cancel and retry the free until the callback is out (as NVRMFB)
    vblHwStop();
    if (fVblTimer) { thread_call_cancel(fVblTimer); while (!thread_call_free(fVblTimer)) { thread_call_cancel(fVblTimer); IOSleep(5); } fVblTimer = nullptr; }
    if (fBacklight) { fBacklight->terminate(kIOServiceSynchronous); fBacklight->detach(this); OSSafeReleaseNULL(fBacklight); }
    fPwmPeriod = 0;
    OSSafeReleaseNULL(fSurfMap); OSSafeReleaseNULL(fMMIO); fRegs = nullptr;
}

// Clear the PTEs of the import slots mapped at the current ring base. Called both when the driver stops and before
// a mode switch reuses the table, so the old ring never leaves fragments that block the next setup.
void NMIntelFB::hybridReleaseImports()
{
    if (!fGsm || !fHyImportMapped) return;
    const uint64_t pages = fRing.slot_bytes / NMH_PAGE;
    const uint64_t at = fRing.base / NMH_PAGE;
    for (unsigned sl = 0; sl < NMH_SLOTS; sl++)
        for (uint64_t p = 0; p < pages; p++) fGsm[at + (uint64_t)sl * pages + p] = 0;
    wr(kGfxFlshCntl, 1);
    fHyImportMapped = false;
}

// Bring the plane home and clear every graphics-table entry this driver mapped, so a warm reboot does not inherit
// stale PTEs and gradually exhaust the uniform free runs that hybridSetup looks for.
void NMIntelFB::hybridClearMapped()
{
    if (!fGsm || !fHyReady) return;
    if (fRegs && (fRing.live != -1 || fRing.pending != NMH_NONE)) hybridHome();
    if (fOwnReady) {
        if (!nmh_own_may_free(&fOwn)) return;
        ownRelease();
    }
    hybridReleaseImports();
    nmh_ring_init(&fRing, 0, 0);
    fImportPendingAbs = 0;
    fHyReady = false;
}

void NMIntelFB::stop(IOService *provider)
{
    fStopping = true;
    hybridClearMapped();
    startUnwind();
    IOFramebuffer::stop(provider);
}

void NMIntelFB::systemWillShutdown(IOOptionBits specifier)
{
    hybridClearMapped();
    IOService::systemWillShutdown(specifier);
}

IODeviceMemory *NMIntelFB::getApertureRange(IOPixelAperture aperture)
{
    if (aperture != kIOFBSystemAperture) return nullptr;
    // the boot surface mapped by fSurfMap is always the native panel raster, even while a smaller desktop is selected
    return IODeviceMemory::withRange(fApertureBase + fSurf, (IOPhysicalLength)fRowBytes * fHeight);
}

IOReturn NMIntelFB::getInformationForDisplayMode(IODisplayModeID mode, IODisplayModeInformation *info)
{
    if (mode < 1 || (unsigned)mode > kPanelDisplayModeCount || !info) return kIOReturnBadArgument;
    const unsigned res = nmModeRes(mode), ref = nmModeRef(mode);
    const NMPanelMode &m = kPanelModes[res];
    bzero(info, sizeof(*info));
    info->maxDepthIndex = 0; info->nominalWidth = m.w; info->nominalHeight = m.h;
    if (ref == 0) info->refreshRate = fNativeRefresh16;
    else {
        const NMPanelRefresh &r = kPanelRefreshes[ref];
        info->refreshRate = nmg9_refresh16(r.pclk_khz, r.htotal, r.vtotal);
    }
    info->flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (mode == 1 ? kDisplayModeDefaultFlag : 0);
    return kIOReturnSuccess;
}

IOReturn NMIntelFB::getPixelInformation(IODisplayModeID mode, IOIndex depth, IOPixelAperture aperture, IOPixelInformation *pi)
{
    if (mode < 1 || (unsigned)mode > kPanelDisplayModeCount || depth != 0 || aperture != kIOFBSystemAperture || !pi) return kIOReturnUnsupportedMode;
    const NMPanelMode &m = kPanelModes[nmModeRes(mode)];
    bzero(pi, sizeof(*pi));
    pi->bytesPerRow = (uint32_t)m.w * 4; pi->bytesPerPlane = 0; pi->bitsPerPixel = 32; pi->pixelType = kIORGBDirectPixels;
    pi->componentCount = 3; pi->bitsPerComponent = 8;
    pi->componentMasks[0] = 0x00FF0000; pi->componentMasks[1] = 0x0000FF00; pi->componentMasks[2] = 0x000000FF;
    strlcpy(pi->pixelFormat, IO32BitDirectPixels, sizeof(pi->pixelFormat));
    pi->activeWidth = m.w; pi->activeHeight = m.h;
    return kIOReturnSuccess;
}

OSDefineMetaClassAndStructors(NMIntelBacklight, IODisplayParameterHandler)
const OSSymbol *NMIntelBacklight::sBrightnessProbe = nullptr;
const OSSymbol *NMIntelBacklight::sLinearBrightnessProbe = nullptr;

NMIntelBacklight *NMIntelBacklight::withFB(NMIntelFB *fb, SInt32 level)
{
    NMIntelBacklight *h = OSTypeAlloc(NMIntelBacklight);
    if (!h || !h->init()) { OSSafeReleaseNULL(h); return nullptr; }
    h->fFB = fb;   // not retained: the framebuffer owns this handler and terminates it in stop()
    h->fApply = thread_call_allocate(applyFire, h);
    h->fLevel = level < 0 ? 0 : level > kIntelBacklightMax ? kIntelBacklightMax : level;
    if (!sBrightnessProbe) sBrightnessProbe = OSSymbol::withCStringNoCopy("brightness-probe");
    if (!sLinearBrightnessProbe) sLinearBrightnessProbe = OSSymbol::withCStringNoCopy("linear-brightness-probe");
    if (!h->fApply) { h->release(); return nullptr; }
    return h;
}

void NMIntelBacklight::free()
{
    if (fApply) { thread_call_cancel(fApply); while (!thread_call_free(fApply)) { thread_call_cancel(fApply); IOSleep(1); } fApply = nullptr; }
    OSSafeReleaseNULL(fParameters);
    IODisplayParameterHandler::free();
}

// The display may have no IODisplayParameters yet; IODisplay::setProperties() only accepts parameters listed there.
// CoreDisplay converts between user and linear brightness by writing one probe and reading the other; without the
// probes CoreBrightness finds no usable backlight device (NVRMBacklightHandler does the same).
bool NMIntelBacklight::setDisplay(IODisplay *display)
{
    if (!display) return false;
    OSObject *old = display->copyProperty(gIODisplayParametersKey);
    OSDictionary *cur = OSDynamicCast(OSDictionary, old);
    OSDictionary *params = cur ? OSDictionary::withDictionary(cur) : OSDictionary::withCapacity(4);
    OSSafeReleaseNULL(old);
    if (!params) return false;
    IODisplay::addParameter(params, gIODisplayBrightnessKey, 0, kIntelBacklightMax);
    IODisplay::setParameter(params, gIODisplayBrightnessKey, fLevel);
    IODisplay::addParameter(params, gIODisplayLinearBrightnessKey, 0, kIntelBacklightMax);
    IODisplay::setParameter(params, gIODisplayLinearBrightnessKey, fLevel);
    IODisplay::addParameter(params, sBrightnessProbe, 0, kIntelBacklightMax);
    IODisplay::setParameter(params, sBrightnessProbe, fLevel);
    IODisplay::addParameter(params, sLinearBrightnessProbe, 0, kIntelBacklightMax);
    IODisplay::setParameter(params, sLinearBrightnessProbe, fLevel);
    display->setProperty(gIODisplayParametersKey, params);
    if (OSData *ed = OSDynamicCast(OSData, fFB->getProperty("IODisplayEDID"))) {
        if (ed->getLength() >= 128) {
            const uint8_t *e = (const uint8_t *)ed->getBytesNoCopy();
            const UInt32 vendor = ((UInt32)e[8] << 8) | e[9];
            const UInt32 product = ((UInt32)e[11] << 8) | e[10];
            display->setProperty("IODisplayEDID", (OSObject *)ed);
            display->setProperty("DisplayVendorID", (unsigned long long)vendor, 32);
            display->setProperty("DisplayProductID", (unsigned long long)product, 32);
            display->setProperty("DisplaySerialNumber", (unsigned long long)0, 32);
            IFBLOG("backlight: EDID attached to %s: vendor 0x%04x product 0x%04x", display->getName(), (unsigned)vendor, (unsigned)product);
        }
    }
    OSDictionary *replaced = fParameters;
    fParameters = params;   // params arrives retained; kept for syncing the other parameters
    OSSafeReleaseNULL(replaced);
    IFBLOG("backlight: brightness parameters on %s, level %d/%d", display->getName(), (int)fLevel, (int)kIntelBacklightMax);
    return true;
}

// IODisplay calls this with the framebuffer lock held, so the register write runs from a thread call.
bool NMIntelBacklight::doIntegerSet(OSDictionary *, const OSSymbol *paramName, UInt32 value)
{
    const bool probe = paramName == sBrightnessProbe || paramName == sLinearBrightnessProbe;
    if (!probe && paramName != gIODisplayBrightnessKey && paramName != gIODisplayLinearBrightnessKey) return false;
    const SInt32 level = value > (UInt32)kIntelBacklightMax ? kIntelBacklightMax : (SInt32)value;
    if (probe) {
        // No transfer function is reported by the panel; preserve the normalized request without applying it.
        return fParameters && IODisplay::setParameter(fParameters,
            paramName == sBrightnessProbe ? sLinearBrightnessProbe : sBrightnessProbe, level);
    }
    if (fSetCount < 8) IFBLOG("backlight: request %s=%d/%d (was %d)", paramName->getCStringNoCopy(), (int)level, (int)kIntelBacklightMax, (int)fLevel);
    fSetCount++;
    if (fParameters) IODisplay::setParameter(fParameters,
        paramName == gIODisplayBrightnessKey ? gIODisplayLinearBrightnessKey : gIODisplayBrightnessKey, level);
    fPending = level;
    thread_call_enter(fApply);
    return true;
}

void NMIntelBacklight::applyFire(thread_call_param_t p, thread_call_param_t)
{
    NMIntelBacklight *me = (NMIntelBacklight *)p;
    SInt32 v;
    do { v = me->fPending; } while (!OSCompareAndSwap((UInt32)v, (UInt32)-1, (volatile UInt32 *)&me->fPending));
    if (v < 0) return;
    SInt32 percent = (SInt32)(((uint64_t)v * 100 + kIntelBacklightMax / 2) / kIntelBacklightMax);
    if (percent < kIntelMinBacklight) percent = kIntelMinBacklight;
    if (me->fFB->setPanelPercent((uint32_t)percent)) {
        me->fLevel = v;
        if (me->fSetCount <= 40) IFBLOG("backlight: applied %d%% (PWM duty register)", percent);
    } else IFBLOG("backlight: setting %d%% did not stick", percent);
}

bool NMIntelFB::setPanelPercent(uint32_t percent)
{
    if (!fRegs || fStopping) return false;
    bool pwmOk = false;
    if (fPwmPeriod) {
        uint32_t duty = (uint32_t)((uint64_t)fPwmPeriod * percent / 100);
        wr(kBlcPwmDuty, duty);
        pwmOk = rd(kBlcPwmDuty) == duty;
    }
    if (!pwmOk) IFBLOG("backlight: %u%% PWM %s", percent, fPwmPeriod ? "readback mismatch" : "no period");
    return pwmOk;
}

// Brightness only when the firmware enabled the PWM with a usable period; otherwise the panel keeps the level it has.
void NMIntelFB::publishBacklight()
{
    uint32_t ctl = rd(kBlcPwmCtl), period = rd(kBlcPwmFreq), duty = rd(kBlcPwmDuty);
    const bool pwmOk = !(ctl == ~0u || period == ~0u || !(ctl & kBlcPwmEnable) || !period || duty > period);
    if (!pwmOk) {
        IFBLOG("backlight: PWM ctl 0x%08x period %u duty %u - not enabled by the firmware, no brightness control", ctl, period, duty);
        return;
    }
    fPwmPeriod = period;
    SInt32 level = (SInt32)((uint64_t)duty * kIntelBacklightMax / period);
    fBacklight = NMIntelBacklight::withFB(this, level);
    if (!fBacklight) { fPwmPeriod = 0; IFBLOG("backlight: handler allocation failed"); return; }
    fBacklight->setName("backlight");
    if (!fBacklight->attach(this)) { OSSafeReleaseNULL(fBacklight); fPwmPeriod = 0; IFBLOG("backlight: handler attach failed"); return; }
    fBacklight->registerService(kIOServiceSynchronous);
    setProperty("NMIntelFBPwmPeriod", period, 32);
    IFBLOG("backlight: PWM %s period %u, panel at %d/%d (was %u%%), AUX %s - brightness keys and slider through AppleBacklightDisplay",
           pwmOk ? "on" : "off", period, (int)level, (int)kIntelBacklightMax, (unsigned)((uint64_t)duty * 100 / (period ? period : 1)),
           fAuxBlSupported ? (fAuxBl16 ? "16-bit" : "8-bit") : "unsupported");
}

// AppleBacklightDisplay::probe takes only an LCD connection; without a backlight handler the panel stays a plain display.
IOReturn NMIntelFB::getAppleSense(IOIndex connectIndex, UInt32 *senseType, UInt32 *primary, UInt32 *extended, UInt32 *displayType)
{
    if (connectIndex != 0 || !fBacklight) return kIOReturnUnsupported;
    if (senseType) *senseType = 0;
    if (primary) *primary = 0;
    if (extended) *extended = 0;
    if (displayType) *displayType = kGenericLCD;
    return kIOReturnSuccess;
}

IOReturn NMIntelFB::getAttributeForConnection(IOIndex idx, IOSelect attr, uintptr_t *value)
{
    if (idx != 0 || !value) return kIOReturnBadArgument;
    switch (attr) {
    case kConnectionEnable: *value = 1; return kIOReturnSuccess;
    case kConnectionCheckEnable: *value = 1; return kIOReturnSuccess;
    case kConnectionFlags: *value = kIOConnectionBuiltIn; return kIOReturnSuccess;
    // the colour answers NVRMFB gives (RGB, 8 bits per component), which WindowServer asks before compositing
    case kConnectionColorModesSupported: case kConnectionColorMode: *value = 0x00000001; return kIOReturnSuccess;
    case kConnectionColorDepthsSupported: case kConnectionControllerColorDepth: case kConnectionControllerDepthsSupported:
        *value = 0x00000002; return kIOReturnSuccess;
    default: return IOFramebuffer::getAttributeForConnection(idx, attr, value);
    }
}


// ---- hybrid level 2: scan out the composited surface in place ----------------------------------------------------------
// Layout and registers from the Linux i915 driver (MIT): display versions 12 and 13 keep the graphics table in the upper
// half of BAR0 (one 64-bit entry per 4 KiB page, bit 0 present, bits 45:12 the page address), its size in GMCH_CTRL
// (config 0x50, bits 7:6, in MiB as a power of two). Entries are written only inside a range that already reads as one
// repeated value (the unused scratch or zero entries); the firmware's own surface and every other mapping are left alone.
// the graphics translation table: upper half of BAR0, size from GMCH_CTRL (display versions 12 and 13)
bool NMIntelFB::ggttMap()
{
    if (fGsm) return true;
    if (!nmh_gen_owned_ok(fVer)) return false;
    const uint64_t len = fMMIO ? fMMIO->getLength() : 0;
    if (len < (16ull << 20)) { IFBLOG("hybrid: BAR0 is %llu MiB, the table is expected in the upper half of 16 MiB", (unsigned long long)(len >> 20)); return false; }
    const unsigned ggms = (fPCI->configRead16(0x50) >> 6) & 3;
    const uint64_t gsmBytes = ggms ? ((uint64_t)1 << ggms) << 20 : 0;
    if (!gsmBytes || gsmBytes > len / 2) { IFBLOG("hybrid: graphics table size field %u does not fit BAR0", ggms); return false; }
    fGsm = (volatile uint64_t *)(fRegs + len / 2);
    fGsmEntries = gsmBytes / 8;
    IFBLOG("hybrid: graphics table %llu MiB at BAR0+0x%llx (display version %u)", (unsigned long long)(gsmBytes >> 20),
           (unsigned long long)(len / 2), fVer);
    return true;
}

bool NMIntelFB::hybridSetup(uint32_t pitch, uint32_t height)
{
    if (fHyReady) return fHyPitch == pitch && fHyHeight == height;
    if (fHyBad) return false;
#define HYFAIL(...) do { fHyBad = true; IFBLOG("hybrid: import unavailable: " __VA_ARGS__); return false; } while (0)
    if (!nmh_gen_owned_ok(fVer)) HYFAIL("display version %u", fVer);
    if (!ggttMap()) HYFAIL("the graphics table is not reachable");
    // The firmware's own plane surface must be a present PTE in the table we are about to add entries to. If the
    // BAR0 offset or GGTT size were wrong this read is zero/garbage, and refusing here is what keeps the table intact.
    const uint64_t fwIdx = (uint64_t)fSurf >> 12;
    if (fwIdx >= fGsmEntries || (fGsm[fwIdx] & 1ull) == 0 || (fGsm[fwIdx] >> 12) == 0)
        HYFAIL("the firmware surface PTE at entry %llu is 0x%llx (table has %llu entries) - wrong table layout",
               (unsigned long long)fwIdx, (unsigned long long)(fwIdx < fGsmEntries ? fGsm[fwIdx] : 0ull),
               (unsigned long long)fGsmEntries);
    const uint64_t slotPages = nmh_pages_for(pitch, height);
    const uint64_t top = fGsmEntries > 512 ? fGsmEntries - 512 : 0;      // keep clear of the top 2 MiB
    const uint64_t fwLo = fSurf >> 12, fwHi = (((uint64_t)fSurf + (uint64_t)fRowBytes * fHeight) - 1) >> 12;
    // A warm reboot can leave the PTEs of a previous boot's owned buffers behind (a physical run of 4 KiB pages
    // shows up as consecutive present entries whose addresses step by 4096). Reclaim those orphaned slots first so
    // repeated reboots do not exhaust the free runs in the table; the active firmware surface is left alone.
    uint64_t reclaimed = 0;
    for (uint64_t i = 0; i + slotPages <= top; ) {
        if (i + slotPages - 1 >= fwLo && i <= fwHi) { i = fwHi + 1; continue; }
        const uint64_t v0 = fGsm[i];
        if ((v0 & 1ull) == 0 || (v0 >> 46)) { i++; continue; }
        uint64_t prev = v0 & ~0xFFFull, j = 1;
        while (j < slotPages) {
            const uint64_t idx = i + j;
            if (idx >= top || (idx >= fwLo && idx <= fwHi)) break;
            const uint64_t v = fGsm[idx];
            if ((v & 1ull) == 0 || (v >> 46) || (v & ~0xFFFull) != prev + NMH_PAGE) break;
            prev += NMH_PAGE; j++;
        }
        if (j == slotPages) {
            for (uint64_t k = 0; k < slotPages; k++) fGsm[i + k] = 0;
            reclaimed += slotPages;
            i += slotPages;
        } else {
            i++;
        }
    }
    if (reclaimed) {
        wr(kGfxFlshCntl, 1);
        IFBLOG("hybrid: reclaimed %llu stale graphics-table entries from an earlier boot", (unsigned long long)reclaimed);
    }
    // Scan the whole table (minus the reserved tail and the firmware surface) for an all-equal free run. Only such
    // uniform runs count as unused, so a live mapping is never taken.
    // Levels 3/4 keep the import slots in front of the owned buffers so system-memory frames can still be scanned
    // out zero-copy; when no run fits all seven slots, fall back to the three owned slots only.
    bool importMapped = true;
    uint64_t need = slotPages * (fHyLevel >= NMH_OWNED ? NMH_SLOTS + NMH_OWN_BUFS : NMH_SLOTS);
    int64_t firstS = nmh_find_free_run(ggttRead, (void *)fGsm, top, top, need, fwLo, fwHi);
    if (firstS < 0 && fHyLevel >= NMH_OWNED) {
        IFBLOG("hybrid: no %llu-entry free run for import + owned slots, mapping owned buffers only",
               (unsigned long long)need);
        need = slotPages * NMH_OWN_BUFS;
        firstS = nmh_find_free_run(ggttRead, (void *)fGsm, top, top, need, fwLo, fwHi);
    }
    if (firstS < 0) HYFAIL("no run of %llu unused entries in %llu entries (%ux%u)", (unsigned long long)need,
                          (unsigned long long)fGsmEntries, pitch, height);
    const uint64_t first = (uint64_t)firstS;
    if ((first + need) * NMH_PAGE > (1ull << 32)) HYFAIL("range ends past the 32-bit plane address");
    uint64_t base = first * NMH_PAGE;
    unsigned nslots = (unsigned)(need / slotPages);
    if (fHyLevel >= NMH_OWNED && !importMapped) {
        // legacy layout: only three slots mapped, logical base moved back so owned slot NMH_SLOTS + i lands on first + i
        const uint64_t lead = (uint64_t)NMH_SLOTS * slotPages;
        if (first < lead) HYFAIL("free run at entry %llu is too low for a %llu-entry logical base", (unsigned long long)first,
                                 (unsigned long long)lead);
        base = (first - lead) * NMH_PAGE;
    }
    nmh_ring_init(&fRing, base, slotPages * NMH_PAGE);
    fHyImportMapped = importMapped;
    ifbStep(NMH_STEP_RING);
    fHyPitch = pitch; fHyHeight = height; fHyReady = true;
    IFBLOG("hybrid: ring %u slots (%s) x %llu KiB (%ux%u) mapped at entries %lld..%lld of %llu (base 0x%llx)",
           nslots, importMapped ? "import + owned" : (fHyLevel >= NMH_OWNED ? "owned only" : "import"),
           (unsigned long long)(slotPages * 4), pitch, height, (long long)first,
           (long long)(first + need - 1), (unsigned long long)fGsmEntries, (unsigned long long)fRing.base);
    return true;
#undef HYFAIL
}

// Skylake/Coffee Lake pipe scaler 1 bound to the primary plane: maps a smaller desktop surface to the native
// eDP raster while the pipe timing stays untouched. Register fields/bits from Linux i915 skl_scaler.c / i915_reg.h.
void NMIntelFB::hybridScaler(bool on, uint32_t srcW, uint32_t srcH)
{
    if (!fRegs || fPipe < 0 || fPipe > 2) return;
    if (!on) {
        wr(PS_CTRL(fPipe), 0);
        (void)rd(PS_CTRL(fPipe));
        return;
    }
    const uint16_t hphase = nmScalerPhase(srcW, fWidth);
    const uint16_t vphase = nmScalerPhase(srcH, fHeight);
    wr(PS_CTRL(fPipe), kPsScalerEn | kPsBindingPlane1 | kPsScalerModeHq);   // HQ mode, medium filter, primary plane
    wr(PS_VPHASE(fPipe), (uint32_t)vphase);                      // low 16 = RGB/UV phase, high 16 (Y) = 0
    wr(PS_HPHASE(fPipe), (uint32_t)hphase);
    wr(PS_WIN_POS(fPipe), 0);                                    // destination x = 0, y = 0
    wr(PS_WIN_SZ(fPipe), (fWidth << 16) | fHeight);              // destination = native raster
}

void NMIntelFB::hybridModeProperties()
{
    const unsigned hz = fRefresh16 >> 16;
    char b[64];
    snprintf(b, sizeof b, "%ux%u@%uHz%s", fModeW, fModeH, hz, fModeW == fWidth && fModeH == fHeight ? " native" : " iGPU-scaled");
    setProperty("NMIntelFBCurrentMode", b);
    setProperty("NMIntelFBIgpuRole", "scanout-only");
    // One refresh plus a quarter: how long WindowServer may wait for the previous async transaction before the next
    // frame replaces it. NVAccel reads this instead of falling back to its 50 ms default when the panel is a hybrid one.
    const uint64_t waitUs = fFrameNs ? (fFrameNs / 1000ull) + (fFrameNs / 4000ull) : 8500ull;
    setProperty("NVRMFlipWaitUs", (unsigned long long)waitUs, 64);
}

void NMIntelFB::hybridProgramBootSurface()
{
    if (!fRegs || fPipe < 0 || fPipe > 2 || !fModeW || !fModeH) return;
    if (fBootModeW == fModeW && fBootModeH == fModeH) return;
    const bool scaled = fModeW != fWidth || fModeH != fHeight;
    hybridScaler(scaled, fModeW, fModeH);
    wr(PLANE_POS(fPipe), 0);
    wr(PLANE_SIZE(fPipe), ((fModeW - 1) & 0xFFFFu) | (((fModeH - 1) & 0xFFFFu) << 16));
    const uint32_t strideReg = (fStrideReg & ~0x7FFu) | ((fModeRowBytes / 64) & 0x7FFu);
    wr(PLANE_STRIDE(fPipe), strideReg);
    wr(PLANE_SURF(fPipe), fSurf);
    (void)rd(PLANE_SURF(fPipe));
    fBootModeW = fModeW; fBootModeH = fModeH;
    fHyPlaneW = fModeW; fHyPlaneH = fModeH; fHyPlaneStride = strideReg;
    IFBLOG("hybrid: boot surface %ux%u stride 0x%08x (scaler %s)", fModeW, fModeH, strideReg, scaled ? "on" : "off");
    if (fScalerLogs < 12) {
        fScalerLogs++;
        IFBLOG("hybrid: regs PS_CTRL 0x%08x PS_WIN_POS 0x%08x PS_WIN_SZ 0x%08x PS_HPHASE 0x%08x PS_VPHASE 0x%08x | "
               "PLANE_CTL 0x%08x POS 0x%08x SIZE 0x%08x STRIDE 0x%08x SURF 0x%08x LIVE 0x%08x",
               rd(PS_CTRL(fPipe)), rd(PS_WIN_POS(fPipe)), rd(PS_WIN_SZ(fPipe)), rd(PS_HPHASE(fPipe)), rd(PS_VPHASE(fPipe)),
               rd(PLANE_CTL(fPipe)), rd(PLANE_POS(fPipe)), rd(PLANE_SIZE(fPipe)), rd(PLANE_STRIDE(fPipe)),
               rd(PLANE_SURF(fPipe)), rd(PLANE_SURFLIVE(fPipe)));
    }
}

bool NMIntelFB::hybridResetForMode()
{
    if (!fRegs || fPipe < 0 || fPipe > 2) { fHyReady = false; fHyBad = false; fHyImportMapped = false; fHyImportBad = false; fHyPitch = fHyHeight = 0; fBootModeW = fBootModeH = 0; fHyPlaneW = fHyPlaneH = fHyPlaneStride = 0; return true; }
    if (fHyReady && (fOwnReady || fRing.live != -1 || fRing.pending != NMH_NONE)) hybridHome();
    if (fOwnReady) {
        if (!nmh_own_may_free(&fOwn)) {
            IFBLOG("hybrid: mode switch deferred: an owned buffer is still in use");
            return false;
        }
        ownRelease();
    }
    hybridReleaseImports();
    nmh_ring_init(&fRing, 0, 0);
    fImportPendingAbs = 0;
    fHyReady = false; fHyBad = false; fHyImportMapped = false; fHyImportBad = false; fHyPitch = fHyHeight = 0; fBootModeW = fBootModeH = 0; fHyPlaneW = fHyPlaneH = fHyPlaneStride = 0;
    return true;
}

void NMIntelFB::hybridWriteSurf(uint32_t surf, uint32_t strideReg)
{
    const bool boot = (surf == fSurf);
    const uint32_t wantW = boot ? fWidth : fModeW;
    const uint32_t wantH = boot ? fHeight : fModeH;
    // Owned/DMA frames all share one geometry: only PLANE_SURF changes per frame. Reprogram the scaler, size and
    // stride only when the geometry actually changes, instead of rewriting nine MMIO registers on every present.
    if (fHyPlaneW != wantW || fHyPlaneH != wantH || fHyPlaneStride != strideReg) {
        if (boot) {
            // the boot surface is always the native panel raster: restore plane size and disable the pipe scaler
            hybridScaler(false, 0, 0);
        } else {
            const bool scaled = fModeW != fWidth || fModeH != fHeight;
            hybridScaler(scaled, fModeW, fModeH);
        }
        wr(PLANE_POS(fPipe), 0);
        wr(PLANE_SIZE(fPipe), ((wantW - 1) & 0xFFFFu) | (((wantH - 1) & 0xFFFFu) << 16));
        wr(PLANE_STRIDE(fPipe), strideReg);
        fHyPlaneW = wantW; fHyPlaneH = wantH; fHyPlaneStride = strideReg;
    }
    if (boot) { fBootModeW = fWidth; fBootModeH = fHeight; }
    else      { fBootModeW = fBootModeH = 0; }
    wr(PLANE_SURF(fPipe), surf);        // writing the surface register arms the update for the next vertical blank
    (void)rd(PLANE_SURF(fPipe));
    if (fScalerLogs < 12) {
        fScalerLogs++;
        IFBLOG("hybrid: regs PS_CTRL 0x%08x PS_WIN_POS 0x%08x PS_WIN_SZ 0x%08x PS_HPHASE 0x%08x PS_VPHASE 0x%08x | "
               "PLANE_CTL 0x%08x POS 0x%08x SIZE 0x%08x STRIDE 0x%08x SURF 0x%08x LIVE 0x%08x",
               rd(PS_CTRL(fPipe)), rd(PS_WIN_POS(fPipe)), rd(PS_WIN_SZ(fPipe)), rd(PS_HPHASE(fPipe)), rd(PS_VPHASE(fPipe)),
               rd(PLANE_CTL(fPipe)), rd(PLANE_POS(fPipe)), rd(PLANE_SIZE(fPipe)), rd(PLANE_STRIDE(fPipe)),
               rd(PLANE_SURF(fPipe)), rd(PLANE_SURFLIVE(fPipe)));
    }
}

// Retire a flip that has already reached the plane without blocking: the next owned buffer can then reuse
// the buffer that was on screen before it. The presentation itself does not wait for the vblank -- WindowServer
// is paced by its own vblank callback and waiting here made every frame lose one refresh period.
void NMIntelFB::retireOwnedFlip()
{
    if (fRing.pending == NMH_NONE) return;
    const int rc = nmh_flip_poll(&fRing, rd(PLANE_SURFLIVE(fPipe)), fSurf, 1);
    if (rc == 1 && fOwn.queued >= 0) nmh_own_landed(&fOwn);
}

// polls the live register for up to 40 ms (about two frames at 60 Hz); the flip lands at the next vertical blank
bool NMIntelFB::hybridWaitLive(int slot)
{
    for (int i = 0; i < 160; i++) {
        const int rc = nmh_flip_poll(&fRing, rd(PLANE_SURFLIVE(fPipe)), fSurf, 160);
        if (rc == 1) { fImportPendingAbs = 0; return true; }
        if (rc < 0) break;
        IODelay(250);
    }
    IFBLOG("hybrid: flip to %s did not reach the screen in 40 ms", slot < 0 ? "the boot surface" : "an import slot");
    nmh_flip_abandon(&fRing);
    fImportPendingAbs = 0;
    return false;
}

void NMIntelFB::hybridHome()
{
    if (!nmh_need_home(&fRing)) return;
    if (fRing.pending != NMH_NONE) nmh_flip_abandon(&fRing);
    fRing.pending = NMH_NONE; fImportPendingAbs = 0;
    if (nmh_flip_begin(&fRing, -1) != NMH_OK) return;
    hybridWriteSurf(fSurf, fStrideReg);
    if (hybridWaitLive(-1)) IFBLOG("hybrid: plane back on the boot surface");
    if (fOwnReady) nmh_own_home(&fOwn);
}

// Three buffers of ordinary cached memory, mapped into the graphics table after the import slots, same size as the
// firmware's surface so the plane's stride never changes. The CPU writes them (fast, no write-combined stores) and the
// panel driver flushes a buffer from the CPU caches before the plane is flipped to it.
bool NMIntelFB::ownSetup()
{
    if (fOwnReady) return true;
    if (fHyLevel < NMH_OWNED) return false;
    // Size the ring for the selected desktop mode, not the native raster: a 1280x720 mode needs 900 pages per
    // buffer instead of 2025, so the three owned buffers fit even when the GGTT is fragmented.
    if (fHyReady && (fHyPitch != fModeRowBytes || fHyHeight != fModeH))
        hybridResetForMode();
    if (!hybridSetup(fModeRowBytes, fModeH)) return false;
    if (nmh_pages_for(fModeRowBytes, fModeH) * NMH_PAGE != fRing.slot_bytes) {
        IFBLOG("hybrid: owned buffers unavailable: ring slots were sized for another mode"); return false;
    }
    const uint64_t pages = fRing.slot_bytes / NMH_PAGE;
    for (int i = 0; i < NMH_OWN_BUFS; i++) {
        // Prefer physically contiguous 8 MiB buffers: the CE then copies one burst instead of walking a 500-run SG
        // list, which was taking 3-4 ms per frame. Fall back to ordinary pages when no contiguous block is available.
        IOBufferMemoryDescriptor *b = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous, (mach_vm_size_t)fRing.slot_bytes, 0xFFFFFFFFFFFFF000ull);
        if (b && b->prepare() != kIOReturnSuccess) { b->release(); b = nullptr; }
        if (!b) b = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut, (mach_vm_size_t)fRing.slot_bytes, 0xFFFFFFFFFFFFF000ull);
        if (!b || b->prepare() != kIOReturnSuccess) { OSSafeReleaseNULL(b); ownRelease(); IFBLOG("hybrid: owned buffers unavailable: allocation failed"); return false; }
        bzero(b->getBytesNoCopy(), b->getLength());
        // The CPU never writes these pages again; write the zeroing back once so no dirty cache line can ever land
        // over a copy-engine frame. Per-frame flushes in ACQUIRE were redundant after this.
        b->performOperation(kIOMemoryIncoherentIOFlush, 0, (IOByteCount)fRing.slot_bytes);
        fOwnMd[i] = b;
        fOwnPages[i] = (unsigned long long *)IOMalloc((size_t)(pages * sizeof(unsigned long long)));
        if (!fOwnPages[i]) { ownRelease(); IFBLOG("hybrid: owned buffers unavailable: no memory for the page list"); return false; }
        fOwnPageCount = (uint32_t)pages;
        const uint64_t at = fRing.base / NMH_PAGE + (uint64_t)(NMH_SLOTS + i) * pages;
        for (uint64_t p = 0; p < pages; p++) {
            addr64_t a = b->getPhysicalSegment((IOByteCount)(p * NMH_PAGE), nullptr, kIOMemoryMapperNone);
            if (!nmh_ggtt_pte(a)) { ownRelease(); IFBLOG("hybrid: owned buffers unavailable: a page is out of the table's reach"); return false; }
            fGsm[at + p] = nmh_ggtt_pte(a);
            fOwnPages[i][p] = a;
        }
    }
    (void)fGsm[fRing.base / NMH_PAGE];
    wr(kGfxFlshCntl, 1);
    nmh_own_init(&fOwn);
    fOwnReady = true;
    // Only the first takeover after boot can receive WindowServer's blank pre-UI frames. Re-arm the drop after a
    // later mode change would discard a good desktop frame for no reason.
    fOwnWarmup = fSurfCleared ? 0 : 1;
    IFBLOG("hybrid: %d owned buffers x %llu KiB mapped after the import slots", NMH_OWN_BUFS, (unsigned long long)(fRing.slot_bytes / 1024));
    return true;
}
bool NMIntelFB::ownedFrameHasContent(int slot)
{
    if (slot < 0 || slot >= NMH_OWN_BUFS) return true;
    IOBufferMemoryDescriptor *md = fOwnMd[slot];
    if (!md || !fModeW || !fModeH) return true;
    const size_t rowBytes = fModeRowBytes;
    if (rowBytes < (size_t)fModeW * 4 || md->getLength() < rowBytes * fModeH) return true;
    const uint8_t *base = (const uint8_t *)md->getBytesNoCopy();
    if (!base) return true;
    // WindowServer hands over blank black frames for the first few refreshes after takeover (the progress window is
    // not on screen yet). Skip the top eighth (the cursor corner) and sample the centre every 4 rows / 16 pixels:
    // any non-zero RGB means the boot UI has actually been drawn into this frame.
    const uint32_t y0 = fModeH / 8;
    unsigned nz = 0;
    for (uint32_t y = y0; y < fModeH; y += 4) {
        const uint32_t *p = (const uint32_t *)(base + (size_t)y * rowBytes);
        for (uint32_t x = 0; x < fModeW; x += 16)
            if ((p[x] & 0x00FFFFFFu) != 0 && ++nz >= 32) return true;
    }
    return false;
}

void NMIntelFB::ownRelease()
{
    const uint64_t pages = fRing.slot_bytes / NMH_PAGE;
    for (int i = 0; i < NMH_OWN_BUFS; i++) {
        if (fGsm && fHyReady && fOwnPages[i] && pages) {
            const uint64_t at = fRing.base / NMH_PAGE + (uint64_t)(NMH_SLOTS + i) * pages;
            for (uint64_t p = 0; p < pages; p++) fGsm[at + p] = 0;
        }
        if (fOwnMd[i]) { fOwnMd[i]->complete(); fOwnMd[i]->release(); fOwnMd[i] = nullptr; }
        if (fOwnPages[i]) { IOFree(fOwnPages[i], (size_t)(fOwnPageCount * sizeof(unsigned long long))); fOwnPages[i] = nullptr; }
    }
    if (fGsm) wr(kGfxFlshCntl, 1);
    nmh_own_init(&fOwn);
    fOwnReady = false;
}

// ---- sleep and wake ----------------------------------------------------------------------------------------------------

// The video BIOS tables through the OpRegion (PCI config 0xFC holds its physical address): the panel type, and from it whether
// this panel uses the low-swing or reduced-power drive table. Nothing is guessed: any failure leaves the DisplayPort tables.
bool NMIntelFB::readVbt(struct nmr_edp *out, uint8_t **keep, uint32_t *keepLen)
{
    *keep = nullptr; *keepLen = 0;
    const uint32_t asls = fPCI->configRead32(0xFC);
    if (!asls) return false;
    IOMemoryDescriptor *od = IOMemoryDescriptor::withPhysicalAddress(asls, NMV_OPREGION_SIZE, kIODirectionIn);
    IOMemoryMap *om = od ? od->map() : nullptr;
    bool ok = false;
    if (om) {
        const uint8_t *op = (const uint8_t *)om->getVirtualAddress();
        uint32_t io = 0, is = 0; struct nmv_loc loc; struct nmv_edp e;
        if (nmv_locate(op, asls, &io, &is, &loc)) {
            if (loc.kind == 1) {
                ok = nmv_edp(op + io, is, nullptr, &e);
                if (!ok && is <= 65536 && (*keep = (uint8_t *)IOMalloc(is))) { memcpy(*keep, op + io, is); *keepLen = is; }
            }
            else if (loc.kind == 2) {
                IOMemoryDescriptor *vd = IOMemoryDescriptor::withPhysicalAddress((IOPhysicalAddress)loc.phys, loc.size, kIODirectionIn);
                IOMemoryMap *vm = vd ? vd->map() : nullptr;
                if (vm) {
                    const uint8_t *vb = (const uint8_t *)vm->getVirtualAddress();
                    ok = nmv_edp(vb, loc.size, nullptr, &e);
                    if (!ok && loc.size <= 65536 && (*keep = (uint8_t *)IOMalloc(loc.size))) { memcpy(*keep, vb, loc.size); *keepLen = loc.size; }
                }
                if (vm) vm->release();
                if (vd) vd->release();
            }
        }
        if (ok) { out->known = 1; out->low_vswing = (uint8_t)e.low_vswing; out->hobl = (uint8_t)e.hobl;
                  IFBLOG("hybrid: video BIOS: panel type %u, low-swing table %s, reduced-power table %s (VBT %u, BDB %u)", e.panel_type,
                         e.low_vswing ? "yes" : "no", e.hobl ? "yes" : "no", e.vbt_version, e.bdb_version); }
        else IFBLOG("hybrid: video BIOS: no panel type named; trying the panel's identifier");
        om->release();
    }
    if (od) od->release();
    return ok;
}

// ---- display firmware
int NMIntelFB::dmcAccept(const uint8_t *buf, uint32_t len)
{
    struct nmd_fw fw;
    if (!fRegs || fVer < 12 || fVer > 14) return ENXIO;
    const struct nmd_step stp = dmcStep();
    const int rc = nmd_parse(buf, len, stp.st, stp.sub, nmd_max_words(fVer), &fw);
    if (rc != NMD_OK) { IFBLOG("hybrid: display firmware refused: %s", nmd_err(rc)); return EINVAL; }
    uint8_t *copy = (uint8_t *)IOMalloc(len);
    if (!copy) return ENOMEM;
    memcpy(copy, buf, len);
    if (fDmcBlob) IOFree(fDmcBlob, fDmcLen);
    fDmcBlob = copy; fDmcLen = len;
    IFBLOG("hybrid: display firmware accepted for stepping %c%c: %u words for the main program, version %u.%u%s", stp.st, stp.sub, fw.part[0].words, fw.version >> 16, fw.version & 0xFFFF,
           fDmcOn ? "" : " (not loaded: boot-arg nmhybriddmc is not 1)");
    if (fDmcOn) dmcApplyLocked();
    return 0;
}
// the display stepping that picks the package entry (Linux intel_step.c): the PCI revision id through the sub-platform's table,
// or the display step register on version 14
struct nmd_step NMIntelFB::dmcStep() const
{
    const uint32_t gmd = fVer == 14 ? rd(0x510A0u) : 0;
    return nmd_stepping(fVer, fPCI->configRead16(kIOPCIConfigDeviceID), fPCI->configRead8(kIOPCIConfigRevisionID), gmd);
}
void NMIntelFB::dmcApply()
{
    if (!gDmcLock) return;
    IOLockLock(gDmcLock);
    if (!fStopping) dmcApplyLocked();
    IOLockUnlock(gDmcLock);
}
void NMIntelFB::dmcApplyLocked()
{
    struct nmd_fw fw;
    const struct nmd_step stp = dmcStep();
    if (!fDmcBlob || nmd_parse(fDmcBlob, fDmcLen, stp.st, stp.sub, nmd_max_words(fVer), &fw) != NMD_OK) return;
    const uint32_t cap = 1u << 15;
    struct nmd_write *w = (struct nmd_write *)IOMalloc(cap * sizeof *w);
    if (!w) return;
    const uint32_t n = nmd_load_plan(&fw, fVer, w, cap);
    if (n) { for (uint32_t i = 0; i < n; i++) wr(w[i].reg, w[i].val); IFBLOG("hybrid: display firmware loaded: %u register writes, every event handler left disabled", n); }
    else IFBLOG("hybrid: display firmware not loaded: the load plan did not fit");
    IOFree(w, cap * sizeof *w);
}

void NMIntelFB::resumeCapture()
{
    long long v = 0; int a = 0; const int present = PE_parse_boot_argn("nmhybridresume", &a, sizeof a); v = a;
    if (!nmr_enabled(present, v)) return;
    // Lunar Lake and Panther Lake (display 20 and 30, nm_hybrid_resume14.h, the C20 PHY): ported from Linux's xe display code, never run on
    // hardware, so they stay behind their own boot-arg.
    const bool xe2 = fVer == 20 || fVer >= 30;
    if (xe2) {
        int a20 = 0;
        if (!PE_parse_boot_argn("nmhybrid20", &a20, sizeof a20) || a20 != 1) { IFBLOG("hybrid: resume unavailable: display version %u needs the boot-arg nmhybrid20=1 (not yet run on hardware)", fVer); return; }
    }
    if (!((fVer >= 12 && fVer <= 14) || xe2) || fPipe < 0 || fPipe > 3) { IFBLOG("hybrid: resume unavailable: display version %u pipe %d (versions 12 to 14, 20 and 30, pipes A to D)", fVer, fPipe); return; }
    if (fVer <= 13 && !ggttMap()) return;
    fSnap = (struct nmr_snap *)IOMalloc(sizeof *fSnap);
    if (!fSnap) return;
    bzero(fSnap, sizeof *fSnap);
    struct nmr_ops ops = { this,
        [](void *c, uint32_t o) { return ((NMIntelFB *)c)->rd(o); },
        [](void *c, uint32_t o, uint32_t x) { ((NMIntelFB *)c)->wr(o, x); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *st) { IFBLOG("hybrid: resume step: %s", st); },
        nullptr };
    struct nmr_edp edp = {};
    uint8_t *vbtKeep = nullptr; uint32_t vbtKeepLen = 0;
    readVbt(&edp, &vbtKeep, &vbtKeepLen);
    const int rc = fVer >= 14 ? nmr20_snapshot(&ops, fSnap, (unsigned)fPipe, &edp, fVer) : nmr_snapshot(&ops, fSnap, (unsigned)fPipe, fVer, &edp);
    if (rc != NMR_OK) { IFBLOG("hybrid: resume unavailable: %s", nmr_result_name(rc)); IOFree(fSnap, sizeof *fSnap); fSnap = nullptr; if (vbtKeep) IOFree(vbtKeep, vbtKeepLen); return; }
    if (vbtKeep) {
        // the video BIOS named no panel type: the panel's own identifier picks the entry (Linux pnpid_get_panel_type)
        uint8_t id[10]; struct nmv_edp e; struct nmr_ops o2 = ops; bool got;
        if (fVer >= 14) { o2.aux_ctl_or = NMX_AUX_POWER_REQ; nmx_aux_power(&ops, fSnap->topo.port, 1); }
        got = nmr_edid_id(&o2, fSnap->topo.port, id) == 0;
        if (fVer >= 14) nmx_aux_power(&ops, fSnap->topo.port, 0);
        if (got && nmv_edp(vbtKeep, vbtKeepLen, id, &e)) {
            fSnap->edp.known = 1; fSnap->edp.low_vswing = (uint8_t)e.low_vswing; fSnap->edp.hobl = (uint8_t)e.hobl;
            IFBLOG("hybrid: video BIOS: panel type %u by the panel's identifier, low-swing table %s, reduced-power table %s", e.panel_type, e.low_vswing ? "yes" : "no", e.hobl ? "yes" : "no");
        } else IFBLOG("hybrid: video BIOS: the panel's identifier matched no entry; the DisplayPort drive tables are used");
        IOFree(vbtKeep, vbtKeepLen);
    }
    // the firmware surface's entries in the graphics table: restored first on wake (versions 12 and 13; on version 14 the table
    // sits in system memory and is not touched)
    fFwPteFirst = fSurf >> 12; fFwPteCount = (((uint64_t)fRowBytes * fHeight) + 4095) / 4096;
    if (fVer <= 13 && fFwPteFirst + fFwPteCount <= fGsmEntries) {
        fFwPte = (uint64_t *)IOMalloc((size_t)(fFwPteCount * sizeof(uint64_t)));
        if (fFwPte) for (uint64_t i = 0; i < fFwPteCount; i++) fFwPte[i] = fGsm[fFwPteFirst + i];
    }
    fResumeCall = thread_call_allocate(resumeFire, this);
    fResumeOn = fResumeCall != nullptr;
    IFBLOG("hybrid: resume armed: panel state captured (pipe %c, DDI %c, sink link 0x%02x x%u, %s)", 'A' + fSnap->topo.pipe, 'A' + fSnap->topo.port, fSnap->dpcd[0], fSnap->dpcd[1] & 0x1F,
           fSnap->no_handshake ? "no AUX handshake" : "AUX link training");
}

struct NMIntelFB::ExtObj { IOBufferMemoryDescriptor *md = nullptr; uint64_t first = 0, count = 0; struct nmo m; unsigned pipe = 0; };
int NMIntelFB::extDevOpen(void *c) { NMIntelFB *me = (NMIntelFB *)c; return me->fRegs && me->fGsm ? 0 : -1; }
void NMIntelFB::extDevClose(void *) {}
void *NMIntelFB::extCreate(void *c, unsigned slot, unsigned)
{
    NMIntelFB *me = (NMIntelFB *)c;
    if (slot >= NMHD_MAX) return nullptr;
    ExtObj *x = (ExtObj *)IOMalloc(sizeof(ExtObj));
    if (!x) return nullptr;
    bzero(x, sizeof *x);
    const size_t bytes = (size_t)1920 * 1080 * 4;
    x->md = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut, bytes, 4096);
    if (!x->md || x->md->prepare() != kIOReturnSuccess) { OSSafeReleaseNULL(x->md); IOFree(x, sizeof *x); return nullptr; }
    bzero(x->md->getBytesNoCopy(), bytes);
    me->fExtObj[slot] = x;
    return x;
}
int NMIntelFB::extBringUp(void *c, void *o, unsigned port)
{
    NMIntelFB *me = (NMIntelFB *)c; ExtObj *x = (ExtObj *)o;
    const size_t bytes = (size_t)x->md->getLength();
    const uint64_t pages = (bytes + 4095) / 4096;
    // a pipe other than the panel's and the other external heads'
    unsigned pipe = 4;
    for (unsigned p = 0; p < 4; p++) if ((int)p != me->fPipe && !(me->fExtPipes & (1u << p))) { pipe = p; break; }
    if (pipe == 4) return -1;
    // a run of unused graphics-table entries below the import ring, clear of the firmware surface
    const uint64_t top0 = me->fGsmEntries > 512 ? me->fGsmEntries - 512 : 0;
    const uint64_t top = (me->fHyReady && me->fRing.base / NMH_PAGE < top0) ? me->fRing.base / NMH_PAGE : top0;
    const uint64_t fwLo = me->fSurf >> 12, fwHi = (((uint64_t)me->fSurf + (uint64_t)me->fRowBytes * me->fHeight) - 1) >> 12;
    const int64_t first = nmh_find_free_run(ggttRead, (void *)me->fGsm, top, 65536, pages, fwLo, fwHi);
    if (first < 0 || ((uint64_t)first + pages) * NMH_PAGE > (1ull << 32)) { IFBLOG("hybrid: external head: no free run of %llu graphics-table entries", (unsigned long long)pages); return -1; }
    for (uint64_t i = 0; i < pages; i++) {
        IOByteCount seg = 0;
        const addr64_t a = x->md->getPhysicalSegment((IOByteCount)i * 4096, &seg, kIOMemoryMapperNone);
        const uint64_t pte = (a && seg >= 4096) ? nmh_ggtt_pte(a) : 0;
        if (!pte) { for (uint64_t k = 0; k < i; k++) me->fGsm[(uint64_t)first + k] = me->fExtScratch; return -1; }
        me->fGsm[(uint64_t)first + i] = pte;
    }
    (void)me->fGsm[(uint64_t)first + pages - 1];
    me->wr(kGfxFlshCntl, 1);
    x->first = (uint64_t)first; x->count = pages; x->pipe = pipe;
    struct nmr_ops ops = { me,
        [](void *cc, uint32_t off) { return ((NMIntelFB *)cc)->rd(off); },
        [](void *cc, uint32_t off, uint32_t v) { ((NMIntelFB *)cc)->wr(off, v); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *st) { IFBLOG("hybrid: %s", st); },
        nullptr };
    const uint32_t ref = (me->rd(NMR_DSSM) >> 29) & 7u;
    const unsigned refclk = ref == 0 ? 24000u : (ref == 1 ? 19200u : 38400u);
    unsigned ds = 0, de = 0;
    { const uint32_t pc = me->rd(0x7027Cu + 0x1000u * (unsigned)me->fPipe); ds = pc & 0xFFFu; de = ((pc >> 16) & 0xFFFu) + 1u; }
    unsigned fs, fe; nmw_free_run(nmw_dbuf_total(me->fVer), ds, de, &fs, &fe);
    if (nmo_init(&ops, &x->m, me->fVer, port, pipe, refclk)) return -1;
    const int rc = nmo_enable(&ops, &x->m, (uint32_t)(x->first * NMH_PAGE), (uint32_t)bytes, fs, fe);
    if (rc) { IFBLOG("hybrid: external head on Type-C port %u failed: %s", port + 1, nmo_err_name(rc)); for (uint64_t k = 0; k < pages; k++) me->fGsm[(uint64_t)first + k] = me->fExtScratch; me->wr(kGfxFlshCntl, 1); return -1; }
    // colour bars in the buffer, then out of the CPU caches for the display engine
    { uint32_t *px = (uint32_t *)x->md->getBytesNoCopy(); static const uint32_t bars[8] = { 0xFFFFFF, 0xFFFF00, 0x00FFFF, 0x00FF00, 0xFF00FF, 0xFF0000, 0x0000FF, 0x000000 };
      const unsigned w = x->m.t.hactive, h = x->m.t.vactive, pitch = x->m.pitch / 4;
      for (unsigned yy = 0; yy < h; yy++) for (unsigned xx = 0; xx < w; xx++) px[(size_t)yy * pitch + xx] = bars[xx * 8 / w];
      x->md->performOperation(kIOMemoryIncoherentIOFlush, 0, (IOByteCount)bytes); }
    me->fExtPipes |= 1u << pipe;
    IFBLOG("hybrid: external head on Type-C port %u is up: %ux%u, %u lanes at %u Gb/s per lane x100, pipe %c", port + 1, x->m.t.hactive, x->m.t.vactive, x->m.lanes, x->m.rate / 10000u, 'A' + pipe);
    return 0;
}
int NMIntelFB::extPublish(void *, void *, unsigned slot) { IFBLOG("hybrid: external head %u shows colour bars (it is not published to the window system)", slot); return 0; }
void NMIntelFB::extUnpublish(void *, void *) {}
void NMIntelFB::extTakeDown(void *c, void *o, unsigned)
{
    NMIntelFB *me = (NMIntelFB *)c; ExtObj *x = (ExtObj *)o;
    struct nmr_ops ops = { me,
        [](void *cc, uint32_t off) { return ((NMIntelFB *)cc)->rd(off); },
        [](void *cc, uint32_t off, uint32_t v) { ((NMIntelFB *)cc)->wr(off, v); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *st) { IFBLOG("hybrid: %s", st); },
        nullptr };
    nmo_teardown(&ops, &x->m);
    if (x->count) { for (uint64_t k = 0; k < x->count; k++) me->fGsm[x->first + k] = me->fExtScratch; me->wr(kGfxFlshCntl, 1); x->count = 0; }
    me->fExtPipes &= ~(1u << x->pipe);
}
void NMIntelFB::extRelease(void *c, void *o)
{
    NMIntelFB *me = (NMIntelFB *)c; ExtObj *x = (ExtObj *)o;
    for (unsigned i = 0; i < NMHD_MAX; i++) if (me->fExtObj[i] == x) me->fExtObj[i] = nullptr;
    if (x->md) { x->md->complete(); OSSafeReleaseNULL(x->md); }
    IOFree(x, sizeof *x);
}

static const char *tcModeName(unsigned m) { return m == NMT_DPALT ? "DisplayPort-alt" : m == NMT_TBT ? "Thunderbolt-alt" : m == NMT_LEGACY ? "legacy" : "disconnected"; }
void NMIntelFB::tcFire(thread_call_param_t p0, thread_call_param_t)
{
    NMIntelFB *me = (NMIntelFB *)p0;
    if (me->fStopping) return;
    struct nmr_ops ops = { me,
        [](void *c, uint32_t o) { return ((NMIntelFB *)c)->rd(o); },
        [](void *c, uint32_t o, uint32_t x) { ((NMIntelFB *)c)->wr(o, x); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *) {},
        nullptr };
    for (unsigned i = 0; i < me->fTcN; i++) {
        const int ev = nmt_poll(&ops, &me->fTcPort[i], &me->fTcLast[i]);
        if (ev) IFBLOG("hybrid: Type-C port %u: %s, live mode %s", i + 1, ev == 1 ? "cable plugged" : ev == 2 ? "cable unplugged" : "cable changed",
                       tcModeName(nmt_mask_to_mode(me->fTcLast[i])));
        if (me->fExtOn && !me->fStopping) {
            if (ev == 1) { const int r = nmhd_plug(&me->fHeads, &me->fHeadOps, i); IFBLOG("hybrid: external head on Type-C port %u: %s", i + 1, r == 0 ? "up" : r == 1 ? "waiting for a teardown" : "not brought up"); }
            else if (ev == 2) nmhd_unplug(&me->fHeads, &me->fHeadOps, i);
            else if (ev == 3) { nmhd_unplug(&me->fHeads, &me->fHeadOps, i); if (me->fTcLast[i]) nmhd_plug(&me->fHeads, &me->fHeadOps, i); }
        }
    }
    uint64_t d; clock_interval_to_deadline(2000, kMillisecondScale, &d);
    if (!me->fStopping) thread_call_enter_delayed(me->fTcTimer, d);
}
void NMIntelFB::tcStart()
{
    int a = 0;
    int e = 0;
    const bool ext = PE_parse_boot_argn("nmhybridext", &e, sizeof e) && e == 1;
    if (!ext && (!PE_parse_boot_argn("nmhybridtc", &a, sizeof a) || a != 1)) return;
    if (fVer != 12 && fVer != 13) { IFBLOG("hybrid: Type-C monitor: display version %u is not supported (versions 12 and 13)", fVer); return; }
    struct nmr_ops ops = { this,
        [](void *c, uint32_t o) { return ((NMIntelFB *)c)->rd(o); },
        [](void *c, uint32_t o, uint32_t x) { ((NMIntelFB *)c)->wr(o, x); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *) {},
        nullptr };
    for (unsigned i = 0; i < 4; i++) {
        if (nmt_init(&ops, &fTcPort[fTcN], fVer, i, 0) == 0) { fTcLast[fTcN] = 0; fTcN++; }
        else IFBLOG("hybrid: Type-C monitor: port %u unavailable (PHY in TC-cold or the platform controller did not answer)", i + 1);
    }
    if (!fTcN) return;
    if (ext) {
        if (fPipe < 0 || fPipe > 3 || !fRegs || !ggttMap()) { IFBLOG("hybrid: external heads unavailable (pipe %d, graphics table %s)", fPipe, fGsm ? "ok" : "not reachable"); }
        else {
            nmhd_init(&fHeads);
            fHeadOps = (struct nmhd_ops){ this, extDevOpen, extDevClose, extCreate, extBringUp, extPublish, extUnpublish, extTakeDown, extRelease };
            fExtScratch = fGsm[fGsmEntries - 1];
            if (nmhd_panel_up(&fHeads, &fHeadOps) == 0) fExtOn = true;
        }
    }
    fTcTimer = thread_call_allocate(tcFire, this);
    if (!fTcTimer) { fExtOn = false; return; }
    IFBLOG("hybrid: Type-C monitor armed for %u ports (%s)", fTcN, fExtOn ? "external heads on: colour bars on a second pipe, not published to the window system" : "observe only");
    thread_call_enter(fTcTimer);
}

void NMIntelFB::resumeRun()
{
    if (!fResumeOn || !fSnap || fStopping) return;
    ifbStep(NMH_STEP_RESUME_BEGIN);
    if (fDmcOn) dmcApply();     // first, as Linux does: before any power well or display clock is brought back
    if (fFwPte) { for (uint64_t i = 0; i < fFwPteCount; i++) fGsm[fFwPteFirst + i] = fFwPte[i]; wr(kGfxFlshCntl, 1); }
    struct nmr_ops ops = { this,
        [](void *c, uint32_t o) { return ((NMIntelFB *)c)->rd(o); },
        [](void *c, uint32_t o, uint32_t x) { ((NMIntelFB *)c)->wr(o, x); },
        [](void *, unsigned us) { IODelay(us); },
        [](void *, const char *st) { IFBLOG("hybrid: resume step: %s", st); },
        nullptr };      // swing and pre-emphasis levels are programmed by nmr_drive_apply (nm_hybrid_resume.h)
    const int rc = fVer >= 14 ? nmr20_resume(&ops, fSnap) : nmr_resume(&ops, fSnap, fVer);
    IFBLOG("hybrid: resume: %s", nmr_result_name(rc));
    ifbStep(rc == NMR_OK || rc == NMR_ALREADY_LIT ? NMH_STEP_RESUME_DONE : NMH_STEP_RESUME_FAILED);
    if (rc == NMR_OK || rc == NMR_ALREADY_LIT) {
        // the plane is on the firmware surface again; import slots and owned buffers must be mapped anew
        fHyPlaneW = fHyPlaneH = fHyPlaneStride = 0;   // registers may have been reset while asleep
        if (fHyReady) { nmh_ring_init(&fRing, fRing.base, fRing.slot_bytes); fImportPendingAbs = 0; }
        if (fOwnReady) { nmh_own_home(&fOwn); }
    }
}

// A SURF write can only race a latch when a vertical blank is about to happen; inside the frame the armed surface
// cannot change until the next blank, so the present path skips the SURFLIVE guard unless the next blank falls
// within the guard's own ~210 us lookahead (or the frame timing is not known yet). The old 1 ms window waited 190 us
// even when the blank was 0.9 ms away and no latch could possibly be observed.
bool NMIntelFB::hybridNearVblank()
{
    gGuardNearQueries++;
    if (!fLastVblAbs || !fFrameNs) { gGuardNearTrue++; return true; }
    uint64_t since = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - fLastVblAbs, &since);
    const uint64_t period = (uint64_t)fFrameNs;
    const bool near = since < 250000ull || since >= period || period - since <= 250000ull;
    if (near) gGuardNearTrue++;
    return near;
}

// If the old armed surface latched just before the new SURF write it is live now and must stay reserved; if the
// write replaced it, it will never be scanned and can go back to the free list. A blank racing the write is caught
// by reading SURFLIVE for a short moment. The two callers disagree only on which surface they test first.
void NMIntelFB::hybridGuardFlip(int oldP, uint32_t oldSurf, uint32_t newSurf, bool preferNew, int *oldLatched, int *newLatched)
{
    const bool slow = oldP != NMH_NONE && hybridNearVblank();
    const int guard = slow ? 20 : 1;
    gGuardCalls++;
    if (slow) gGuardSlow++;
    uint64_t t0 = 0;
    if (slow) t0 = mach_absolute_time();
    int iters = 0;
    for (int i = 0; i < guard; i++) {
        iters++;
        const uint32_t live = rd(PLANE_SURFLIVE(fPipe)) & ~0xFFFu;
        if (preferNew) {
            if (live == newSurf) { *newLatched = 1; break; }
            if (oldP != NMH_NONE && live == oldSurf) { *oldLatched = 1; break; }
        } else {
            if (oldP != NMH_NONE && live == oldSurf) { *oldLatched = 1; break; }
            if (live == newSurf) { *newLatched = 1; break; }
        }
        if (i + 1 < guard) { IODelay(10); gGuardDelays++; }
    }
    gGuardIters += (unsigned long long)iters;
    if (slow) {
        uint64_t dt = 0;
        absolutetime_to_nanoseconds(mach_absolute_time() - t0, &dt);
        const uint64_t us = dt / 1000ull;
        gGuardTotalUs += us;
        if (us > gGuardMaxUs) gGuardMaxUs = us;
    }
}

IOReturn NMIntelFB::hybridImport(NMHybridReq *q)
{
    q->result = NMH_OK;
#ifdef NMINTELFB_VIRTUAL
    q->result = NMH_E_PROVIDER; return kIOReturnUnsupported;
#else
    if (q->op == NMH_OP_HOME) {       // always honoured: after a stuck flip the plane must still be brought back
        if (fHyReady && fRegs) hybridHome();
        return kIOReturnSuccess;
    }
    if (fHyLevel < NMH_IMPORT || !fRegs || fPipe < 0) { q->result = fHyLevel < NMH_IMPORT ? NMH_E_LEVEL : NMH_E_PROVIDER; return kIOReturnUnsupported; }
    if (q->op == NMH_OP_QUERY) {
        q->result = nmh_import_check(fHyLevel, fVer, q->format, q->width, q->height, q->pitch, fModeW, fModeH);
        if (q->result != NMH_OK) return kIOReturnUnsupported;
        if (fHyImportBad) { q->result = NMH_E_STUCK; return kIOReturnTimeout; }
        if (!hybridSetup(fModeRowBytes, fModeH)) { q->result = NMH_E_NOSPACE; return kIOReturnUnsupported; }
        if (!fHyImportMapped) { q->result = NMH_E_NOSPACE; return kIOReturnUnsupported; }
        if (nmh_pages_for(q->pitch, q->height) * NMH_PAGE > fRing.slot_bytes) { q->result = NMH_E_SIZE; return kIOReturnUnsupported; }
        int need = 0; uint32_t ev = 0;
        q->slot = nmh_ring_acquire(&fRing, q->surfaceId, &need, &ev);
        if (q->slot < 0) { q->result = NMH_E_BUSY; return kIOReturnBusy; }
        q->needMap = (unsigned)need; q->evictedId = ev;
        return kIOReturnSuccess;
    }
    if (q->op == NMH_OP_ACQUIRE || q->op == NMH_OP_PRESENT || q->op == NMH_OP_ABORT || q->op == NMH_OP_QUARANTINE) {
        if (fHyLevel < NMH_OWNED || !ownSetup()) {
            // No owned ring: NVAccel falls back to copying into the boot surface. Put the plane/scaler into the
            // selected mode's geometry too, so that fallback scans 1280-wide rows with a 1280-wide stride.
            hybridProgramBootSurface();
            q->result = NMH_E_NOSPACE; return kIOReturnUnsupported;
        }
        if (q->op == NMH_OP_ACQUIRE) {
            retireOwnedFlip();
            const int b = nmh_own_acquire(&fOwn);
            if (b < 0) { q->result = NMH_E_BUSY; return kIOReturnBusy; }
            q->slot = b; q->kva = fOwnMd[b]->getBytesNoCopy(); q->pitch = fModeRowBytes;
            if (q->flags & NMH_REQ_DEVICE_WRITES) {
                // flushed once at allocation (ownSetup): the CPU never dirties these pages again
                q->pages = fOwnPages[b]; q->npages = fOwnPageCount;
            }
            return kIOReturnSuccess;
        }
        if (q->slot < 0 || q->slot >= NMH_OWN_BUFS) { q->result = NMH_E_BUSY; return kIOReturnBadArgument; }
        if (q->op == NMH_OP_ABORT) { nmh_own_abort(&fOwn, q->slot); return kIOReturnSuccess; }
        if (q->op == NMH_OP_QUARANTINE) { nmh_own_quarantine(&fOwn, q->slot); IFBLOG("hybrid: owned buffer %d quarantined (a copy timed out; it is not used again)", q->slot); return kIOReturnSuccess; }
        // PRESENT: flush, arm the plane for the next vertical blank and return. The hardware has one pending
        // surface: a second write before the blank replaces the first, which is what a compositor wants (the
        // latest frame wins). Waiting for the previous flip to land first made a frame that arrived before the
        // blank miss it too, so it stayed on screen for two refreshes and a moving window jumped.
        retireOwnedFlip();
        if (fOwn.st[q->slot] != NMH_OB_WRITER) { q->result = NMH_E_BUSY; return kIOReturnBadArgument; }
        if (fOwnWarmup && fRing.live < 0) {
            // After the first takeover WindowServer presents blank frames before the progress UI window is on screen.
            // Arming the plane with one of those turns the old boot image into a black flash, so keep scanning the
            // firmware surface until a frame actually has pixels, then switch and let the boot surface be cleared.
            if (!fSurfCleared && !ownedFrameHasContent(q->slot)) {
                const uint32_t live = rd(PLANE_SURFLIVE(fPipe));
                nmh_own_abort(&fOwn, q->slot);
                if (fOwnWarmup != 2) {
                    fOwnWarmup = 2;
                    IFBLOG("hybrid: holding boot surface on blank owned frame (slot %d, SURFLIVE 0x%x, fSurf 0x%x)", q->slot, live, fSurf);
                }
                return kIOReturnSuccess;
            }
            fOwnWarmup = 0;
            IFBLOG("hybrid: first owned frame has content (slot %d) - taking the plane", q->slot);
        }
        if (!fSurfCleared && fSurfMap && ((rd(PLANE_SURFLIVE(fPipe)) & ~0xFFFu) != fSurf)) {
            // The plane has moved to an owned frame: wipe the frozen firmware boot image so a later home/mode
            // change cannot flash the old progress bar back. New CPU-fallback frames overwrite it normally.
            fSurfCleared = true;
            bzero((void *)fSurfMap->getVirtualAddress(), (size_t)fSurfMap->getLength());
            __sync_synchronize();
            IFBLOG("hybrid: cleared stale firmware boot surface");
        }
        // Timing probe: how long after the last VBL does WindowServer get the frame to the plane? > 6.9 ms misses a refresh.
        if (fLastVblAbs) {
            uint64_t dt = 0; absolutetime_to_nanoseconds(mach_absolute_time() - fLastVblAbs, &dt);
            const unsigned long long us = dt / 1000ull;
            gVblToPresLastUs = us; gVblToPresTotalUs += us;
            if (us > gVblToPresMaxUs) gVblToPresMaxUs = us;
            if (us >= 6900ull) gPresLate++;
        }
        gPresCount++;
        const int oldQ = fOwn.queued, oldP = fRing.pending;
        if (oldP != NMH_NONE) gPresPending++;
        const uint32_t oldSurf = oldP != NMH_NONE ? (uint32_t)nmh_slot_surf(&fRing, oldP) : 0;
        // CPU-written slots must have their dirty lines written back before the plane reads them. A slot filled by the
        // copy engine was already flushed at ACQUIRE (before the DMA) and the CPU never dirtied it since; flushing 8 MiB
        // again here only costs time before the vblank.
        if (!(q->flags & NMH_REQ_DEVICE_WRITES))
            fOwnMd[q->slot]->performOperation(kIOMemoryIncoherentIOFlush, 0, (IOByteCount)fRing.slot_bytes);
        fOwn.st[q->slot] = NMH_OB_QUEUED; fOwn.queued = q->slot;
        const int rs = NMH_SLOTS + q->slot;
        fRing.pending = rs; fRing.polls = 0;
        const uint32_t newSurf = (uint32_t)nmh_slot_surf(&fRing, rs);
        const uint32_t modeStrideReg = (fStrideReg & ~0x7FFu) | ((fModeRowBytes / 64) & 0x7FFu);
        hybridWriteSurf(newSurf, modeStrideReg);
        // If the old armed surface latched just before this write it is live now and must stay reserved; if the
        // write replaced it, it will never be scanned and can go back to the free list. A blank that races the
        // write is caught by reading SURFLIVE for a short moment.
        int oldLatched = 0, newLatched = 0;
        hybridGuardFlip(oldP, oldSurf, newSurf, false, &oldLatched, &newLatched);
        if (oldLatched && oldQ >= 0) {
            if (fOwn.live >= 0 && fOwn.live != oldQ) fOwn.st[fOwn.live] = NMH_OB_FREE;
            fOwn.st[oldQ] = NMH_OB_LIVE; fOwn.live = oldQ; fRing.live = oldP;
        } else if (oldP != NMH_NONE && oldQ >= 0 && fOwn.st[oldQ] == NMH_OB_QUEUED) {
            fOwn.st[oldQ] = NMH_OB_FREE;
        }
        if (newLatched) {
            if (fOwn.live >= 0 && fOwn.live != q->slot) fOwn.st[fOwn.live] = NMH_OB_FREE;
            fOwn.st[q->slot] = NMH_OB_LIVE; fOwn.live = q->slot; fOwn.queued = -1;
            fRing.live = rs; fRing.pending = NMH_NONE; fRing.polls = 0;
        }
        return kIOReturnSuccess;
    }
    if (!fHyReady || q->slot < 0 || q->slot >= NMH_SLOTS) { q->result = NMH_E_BUSY; return kIOReturnBadArgument; }
    if (q->op == NMH_OP_MAP) {
        const uint64_t want = fRing.slot_bytes / NMH_PAGE;
        if (!q->pages || q->npages != want) { q->result = NMH_E_PAGES; nmh_ring_forget(&fRing, q->slot); return kIOReturnBadArgument; }
        const uint64_t at = fRing.base / NMH_PAGE + (uint64_t)q->slot * want;
        for (uint32_t i = 0; i < q->npages; i++)
            if (!nmh_ggtt_pte(q->pages[i])) { q->result = NMH_E_RANGE; nmh_ring_forget(&fRing, q->slot); return kIOReturnBadArgument; }
        for (uint32_t i = 0; i < q->npages; i++) fGsm[at + i] = nmh_ggtt_pte(q->pages[i]);
        (void)fGsm[at + q->npages - 1];                  // the last write has landed before the table is invalidated
        wr(kGfxFlshCntl, 1);
        nmh_ring_mapped(&fRing, q->slot);
        return kIOReturnSuccess;
    }
    if (q->op == NMH_OP_FLIP) {
        if (!fRing.s[q->slot].mapped) { q->result = NMH_E_PAGES; return kIOReturnNotReady; }
        // Levels 3/4 can have an owned buffer armed from a frame import could not take (10-bit login window, odd pitch).
        // Let that flip land before touching the shared surface register, so a brief overlap does not turn into a copy.
        if (fOwnReady && fOwn.queued >= 0) {
            retireOwnedFlip();
            for (int i = 0; fOwn.queued >= 0 && i < 8; i++) { IODelay(250); retireOwnedFlip(); }
            if (fOwn.queued >= 0) { q->result = NMH_E_BUSY; return kIOReturnBusy; }
        }
        // Retire a previous import flip without waiting for a vblank. If the plane is still showing an older surface,
        // a new frame may replace the pending one (latest wins, exactly like the owned path).
        if (nmh_flip_observe(&fRing, rd(PLANE_SURFLIVE(fPipe)), fSurf)) fImportPendingAbs = 0;
        if (fRing.pending != NMH_NONE && fImportPendingAbs) {
            uint64_t dt = 0;
            const uint64_t now = mach_absolute_time();
            if (now >= fImportPendingAbs) absolutetime_to_nanoseconds(now - fImportPendingAbs, &dt);
            if (dt / 1000ull >= 40000ull) {
                // A pending chain that never landed means the plane is not taking our surface register writes.
                IFBLOG("hybrid: flip to an import slot did not reach the screen in 40 ms");
                nmh_flip_abandon(&fRing);
                fImportPendingAbs = 0;
                // import is over for this boot; levels 3/4 keep their owned/DMA path, level 2 falls back to CPU copy
                if (fHyLevel >= NMH_OWNED) {
                    fHyImportBad = true;
                    q->result = NMH_E_STUCK;
                    IFBLOG("hybrid: import stopped: %s; owned/DMA presents stay active", nmh_why_name(NMH_E_STUCK));
                    return kIOReturnTimeout;
                }
                fHyLevel = NMH_COPY;
                hybridWriteSurf(fSurf, fStrideReg);
                q->result = NMH_E_STUCK;
                IFBLOG("hybrid: fallback to copy: %s", nmh_why_name(NMH_E_STUCK));
                return kIOReturnTimeout;
            }
        }
        if (fRing.pending == NMH_NONE && q->slot == fRing.live) return kIOReturnSuccess;  // already on screen
        const int oldP = fRing.pending;
        const uint32_t oldSurf = oldP != NMH_NONE ? (uint32_t)nmh_slot_surf(&fRing, oldP) : 0;
        nmh_flip_replace(&fRing, q->slot);
        const uint32_t newSurf = (uint32_t)nmh_slot_surf(&fRing, q->slot);
        hybridWriteSurf(newSurf, (fStrideReg & ~0x7FFu) | (q->pitch / 64));
        // If the old armed surface latched just before this write it is live now and must stay reserved; if the new
        // one latched, the flip is already done. A blank racing the write is caught by reading SURFLIVE for a moment.
        int oldLatched = 0, newLatched = 0;
        hybridGuardFlip(oldP, oldSurf, newSurf, true, &oldLatched, &newLatched);
        if (oldLatched) fRing.live = oldP;
        if (newLatched) {
            fRing.live = q->slot; fRing.pending = NMH_NONE; fRing.polls = 0; fImportPendingAbs = 0;
        } else if (oldLatched || fImportPendingAbs == 0) {
            fImportPendingAbs = mach_absolute_time();
        }
        if (fHyFlips == 0) ifbStep(NMH_STEP_FLIP);
        if (++fHyFlips == 1) IFBLOG("hybrid: zero-copy flip #1 surface 0x%x slot %d armed", q->surfaceId, q->slot);
        return kIOReturnSuccess;
    }
    q->result = NMH_E_PROVIDER;
    return kIOReturnBadArgument;
#endif
}

// NVAccel's display pipe asks every head for its scan-out (NVRM_VRAM_FN_SCANOUT). This head answers with a CPU mapping and
// no VRAM address: phys 0 keeps NVAccel from treating Intel memory as NVIDIA VRAM (it is not in the NVIDIA card's BAR1),
// so frames reach the panel only through the copy into kva.
IOReturn NMIntelFB::callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4)
{
    if (fn && fn->isEqualTo(NMH_FN_IMPORT)) {
        NMHybridReq *q = (NMHybridReq *)p1;
        if (!q || q->version != NMH_ABI_VERSION) return kIOReturnBadArgument;
        return hybridImport(q);
    }
    if (fn && fn->isEqualTo(NVRM_VRAM_FN_SCANOUT)) {
        NVRMVramRequest *r = (NVRMVramRequest *)p1;
        if (!r || r->version != NVRM_VRAM_ABI_VERSION) return kIOReturnBadArgument;
        if (!fSurfMap) return kIOReturnNotReady;
        r->kva = (void *)fSurfMap->getVirtualAddress();
        r->phys = 0; r->actualSize = 0;
        r->width = fModeW; r->height = fModeH; r->pitch = fModeRowBytes;
        return kIOReturnSuccess;
    }
    return IOFramebuffer::callPlatformFunction(fn, wait, p1, p2, p3, p4);
}

#ifdef NMINTELFB_VIRTUAL
// Test loader: attaches a virtual panel under the NVIDIA PCI device on demand, the way the real driver will place the
// Intel panel so WindowServer composites it on the NVIDIA accelerator.
class NMIntelFBLoader : public IOService {
    OSDeclareDefaultStructors(NMIntelFBLoader)
public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
};
OSDefineMetaClassAndStructors(NMIntelFBLoader, IOService)
static int gAttach = 0;
static int nmintelfb_attach_sysctl SYSCTL_HANDLER_ARGS
{
    int v = gAttach, err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || !req->newptr || v != 1 || gAttach == 1) return err;
    // A spare NVRMDisplay nub under NVRM (NVRM's own class), marked as the Intel panel: NMIntelFB claims it ahead of
    // NVRMFB, so the panel sits where NVRMFB does (GPU -> NVRM -> NVRMDisplay -> framebuffer). Starting a framebuffer
    // directly on the NVIDIA PCI device hung the kernel.
    IOService *nub0 = nullptr, *nvrm = nullptr;
    if (OSDictionary *m = IOService::serviceMatching("NVRMDisplay")) {
        if (OSIterator *it = IOService::getMatchingServices(m)) {
            while (OSObject *o = it->getNextObject()) {
                IOService *n = OSDynamicCast(IOService, o);
                OSNumber *fi = n ? OSDynamicCast(OSNumber, n->getProperty("fb-index")) : nullptr;
                if (fi && fi->unsigned32BitValue() == 0) { nub0 = n; nub0->retain(); break; }
            }
            it->release();
        }
        m->release();
    }
    if (nub0) { nvrm = nub0->getProvider(); if (nvrm) nvrm->retain(); }
    if (!nub0 || !nvrm) { OSSafeReleaseNULL(nub0); OSSafeReleaseNULL(nvrm); IFBLOG("attach: no NVRMDisplay 0 / NVRM"); return ENODEV; }
    IOService *nub = OSDynamicCast(IOService, OSMetaClass::allocClassWithName("NVRMDisplay"));
    if (!nub || !nub->init()) { OSSafeReleaseNULL(nub); nub0->release(); nvrm->release(); return ENOMEM; }
    static const char *const kCopy[] = {"gpu-id"};
    for (const char *k : kCopy) if (OSObject *pv = nub0->getProperty(k)) nub->setProperty(k, pv);
    nub->setProperty("fb-index", 4ull, 32);
    nub->setProperty("nm-intel-panel", kOSBooleanTrue);
    nub0->release();
    if (!nub->attach(nvrm)) { nub->release(); nvrm->release(); return EIO; }
    nvrm->release();
    nub->registerService();
    nub->release();
    gAttach = 1;
    IFBLOG("attach: Intel-panel NVRMDisplay nub published under NVRM");
    return 0;
}
SYSCTL_PROC(_debug, OID_AUTO, nmintelfb_attach, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED | CTLFLAG_KERN, nullptr, 0,
            nmintelfb_attach_sysctl, "I", "1 = attach the virtual panel under the NVIDIA display device (test build)");
bool NMIntelFBLoader::start(IOService *provider)
{
    if (version_major != 24 && version_major != 25) return false;   /* the 2.x line supports macOS 15 (Darwin 24) and macOS 26 (Darwin 25) only */
    if (!IOService::start(provider)) return false;
    sysctl_register_oid(&sysctl__debug_nmintelfb_attach);
    IFBLOG("loader idle until debug.nmintelfb_attach=1");
    return true;
}
void NMIntelFBLoader::stop(IOService *provider)
{
    sysctl_unregister_oid(&sysctl__debug_nmintelfb_attach);
    IOService::stop(provider);
}
#endif

#ifndef NMINTELFB_VIRTUAL
static int gHybridNubCreated = 0;
class NMIntelFBHybridLoader : public IOService {
    OSDeclareDefaultStructors(NMIntelFBHybridLoader)
    thread_call_t fTimer = nullptr;
    unsigned fTries = 0;
    bool publishNub();
    static void tick(thread_call_param_t p0, thread_call_param_t);
public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
};
OSDefineMetaClassAndStructors(NMIntelFBHybridLoader, IOService)

bool NMIntelFBHybridLoader::publishNub()
{
    if (gHybridNubCreated) return true;
    if (!nmIntelFindIGPU()) return false;
    IOService *nub0 = nullptr, *nvrm = nullptr;
    if (OSDictionary *m = IOService::serviceMatching("NVRMDisplay")) {
        if (OSIterator *it = IOService::getMatchingServices(m)) {
            while (IOService *n = OSDynamicCast(IOService, it->getNextObject())) {
                OSNumber *fi = OSDynamicCast(OSNumber, n->getProperty("fb-index"));
                if (fi && fi->unsigned32BitValue() == 0) { nub0 = n; nub0->retain(); break; }
            }
            it->release();
        }
        m->release();
    }
    if (nub0) { nvrm = nub0->getProvider(); if (nvrm) nvrm->retain(); }
    if (!nub0 || !nvrm) { OSSafeReleaseNULL(nub0); OSSafeReleaseNULL(nvrm); return false; }
    IOService *nub = OSDynamicCast(IOService, OSMetaClass::allocClassWithName("NVRMDisplay"));
    if (!nub || !nub->init()) { if (nub) nub->release(); nub0->release(); nvrm->release(); return false; }
    if (OSObject *pv = nub0->getProperty("gpu-id")) nub->setProperty("gpu-id", pv);
    nub->setProperty("fb-index", 4ull, 32);
    nub->setProperty("nm-intel-panel", kOSBooleanTrue);
    nub0->release();
    if (!nub->attach(nvrm)) { nub->release(); nvrm->release(); return false; }
    nvrm->release();
    nub->registerService();
    nub->release();
    gHybridNubCreated = 1;
    IFBLOG("hybrid: Intel-panel NVRMDisplay nub published under NVRM");
    return true;
}

void NMIntelFBHybridLoader::tick(thread_call_param_t p0, thread_call_param_t)
{
    NMIntelFBHybridLoader *me = (NMIntelFBHybridLoader *)p0;
    if (!me || !me->fTimer) return;
    me->fTries++;
    if (me->publishNub()) return;
    if (me->fTries >= 600) { IFBLOG("hybrid loader: gave up waiting for NVRMDisplay under NVRM"); return; }
    uint64_t d = 0;
    clock_interval_to_deadline(250000, kMicrosecondScale, &d);
    thread_call_enter_delayed(me->fTimer, d);
}

bool NMIntelFBHybridLoader::start(IOService *provider)
{
    if (version_major != 24 && version_major != 25) return false;
    if (!IOService::start(provider)) return false;
    UInt32 hy = 0;
    if (!PE_parse_boot_argn("nmhybrid", &hy, sizeof hy) || !hy) return true;
    if (gHybridNubCreated) return true;
    fTimer = thread_call_allocate(tick, this);
    if (!fTimer) { IFBLOG("hybrid loader: no thread call"); return false; }
    uint64_t d = 0;
    clock_interval_to_deadline(100000, kMicrosecondScale, &d);
    thread_call_enter_delayed(fTimer, d);
    IFBLOG("hybrid loader: waiting for NVRM to publish its display device");
    return true;
}

void NMIntelFBHybridLoader::stop(IOService *provider)
{
    if (fTimer) {
        thread_call_cancel(fTimer);
        while (!thread_call_free(fTimer)) { thread_call_cancel(fTimer); IOSleep(5); }
        fTimer = nullptr;
    }
    IOService::stop(provider);
}
#endif
