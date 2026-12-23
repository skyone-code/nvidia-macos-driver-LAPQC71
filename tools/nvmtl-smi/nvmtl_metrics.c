/*
 * nvmtl_metrics: reads the telemetry NVAccel publishes from the RUSD block.
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */
#include "nvmtl_metrics.h"

#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include <sys/sysctl.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

struct ps_reader {
    CFDictionaryRef dict;
    uint64_t got;
};

static int ps_num(CFDictionaryRef d, const char *key, long long *out)
{
    if (!d || !key) return 0;
    CFStringRef k = CFStringCreateWithCString(kCFAllocatorDefault, key, kCFStringEncodingUTF8);
    if (!k) return 0;
    CFTypeRef v = CFDictionaryGetValue(d, k);
    CFRelease(k);
    if (!v || CFGetTypeID(v) != CFNumberGetTypeID()) return 0;
    return CFNumberGetValue((CFNumberRef)v, kCFNumberLongLongType, out) ? 1 : 0;
}

static void set_str(char *dst, size_t cap, CFStringRef s)
{
    if (!dst || !cap || !s) return;
    if (!CFStringGetCString(s, dst, (CFIndex)cap, kCFStringEncodingUTF8)) dst[0] = '\0';
}

static void copy_cf_string(char *dst, size_t cap, CFTypeRef v)
{
    if (!dst || !cap || !v) return;
    if (CFGetTypeID(v) == CFStringGetTypeID()) {
        set_str(dst, cap, (CFStringRef)v);
    } else if (CFGetTypeID(v) == CFDataGetTypeID()) {
        CFDataRef data = (CFDataRef)v;
        CFIndex n = CFDataGetLength(data);
        if (n > 0) {
            if ((size_t)n >= cap) n = (CFIndex)(cap - 1);
            memcpy(dst, CFDataGetBytePtr(data), (size_t)n);
            dst[n] = '\0';
        }
    }
}

static uint32_t data_u32(CFTypeRef v)
{
    if (!v) return 0;
    if (CFGetTypeID(v) == CFNumberGetTypeID()) {
        long long n = 0;
        return CFNumberGetValue((CFNumberRef)v, kCFNumberLongLongType, &n) ? (uint32_t)n : 0;
    }
    if (CFGetTypeID(v) != CFDataGetTypeID()) return 0;
    CFDataRef d = (CFDataRef)v;
    CFIndex n = CFDataGetLength(d);
    const uint8_t *p = CFDataGetBytePtr(d);
    if (!p || n <= 0) return 0;
    uint32_t out = 0;
    for (CFIndex i = 0; i < n && i < 4; i++) out |= (uint32_t)p[i] << (8 * i);
    return out;
}

static CFTypeRef search_prop(io_registry_entry_t svc, CFStringRef key)
{
    return IORegistryEntrySearchCFProperty(svc, kIOServicePlane, key, kCFAllocatorDefault,
                                           kIORegistryIterateRecursively | kIORegistryIterateParents);
}

static int plist_version(const char *path, char *dst, size_t cap)
{
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(kCFAllocatorDefault, (const UInt8 *)path,
                                                           (CFIndex)strlen(path), false);
    if (!url) return 0;
    CFReadStreamRef stream = CFReadStreamCreateWithFile(kCFAllocatorDefault, url);
    CFRelease(url);
    if (!stream) return 0;
    int ok = 0;
    if (CFReadStreamOpen(stream)) {
        CFPropertyListRef pl = CFPropertyListCreateWithStream(kCFAllocatorDefault, stream, 0,
                                                               kCFPropertyListImmutable, NULL, NULL);
        if (pl && CFGetTypeID(pl) == CFDictionaryGetTypeID()) {
            CFStringRef v = CFDictionaryGetValue((CFDictionaryRef)pl, CFSTR("CFBundleShortVersionString"));
            if (v && CFGetTypeID(v) == CFStringGetTypeID()) { set_str(dst, cap, v); ok = dst[0] != '\0'; }
            if (!ok) {
                v = CFDictionaryGetValue((CFDictionaryRef)pl, CFSTR("CFBundleVersion"));
                if (v && CFGetTypeID(v) == CFStringGetTypeID()) { set_str(dst, cap, v); ok = dst[0] != '\0'; }
            }
        }
        if (pl) CFRelease(pl);
        CFReadStreamClose(stream);
    }
    CFRelease(stream);
    return ok;
}

static int sysctl_num(const char *name, int *out)
{
    int v = 0;
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, NULL, 0) != 0 || len != sizeof v) return 0;
    if (v == -1) return 0;              /* the driver's "card does not report it" */
    *out = v;
    return 1;
}

static uint64_t fnv1a(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* A stable-looking NVML UUID for a GPU that has no flashed UUID exposed here. Derived
 * from the PCI identity and the registry entry, so an app can key a cache on it within
 * a boot without inventing a serial number. */
static void make_uuid(const nvmtl_snapshot_t *s, uint64_t entry_id, char out[NVMTL_MAX_UUID])
{
    uint64_t h = 1469598103934665603ull;
    h = fnv1a(h, &s->vendor_id, sizeof s->vendor_id);
    h = fnv1a(h, &s->device_id, sizeof s->device_id);
    h = fnv1a(h, &s->subsystem_vendor_id, sizeof s->subsystem_vendor_id);
    h = fnv1a(h, &s->subsystem_device_id, sizeof s->subsystem_device_id);
    h = fnv1a(h, &entry_id, sizeof entry_id);
    uint64_t h2 = h * 6364136223846793005ull + 1442695040888963407ull;
    snprintf(out, NVMTL_MAX_UUID, "GPU-%08x-%04x-%04x-%04x-%012llx",
             (unsigned)(h >> 32), (unsigned)((h >> 16) & 0xffff), (unsigned)(h & 0xffff),
             (unsigned)((h2 >> 48) & 0xffff), (unsigned long long)(h2 & 0xffffffffffffull));
}

static int find_service(const char *class_name, const char *want_bundle, io_registry_entry_t *out)
{
    CFMutableDictionaryRef match = IOServiceMatching(class_name);
    if (!match) return 0;
    io_iterator_t it = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != KERN_SUCCESS) return 0;
    io_object_t obj;
    int found = 0;
    while ((obj = IOIteratorNext(it)) != IO_OBJECT_NULL) {
        if (!want_bundle) {
            *out = (io_registry_entry_t)obj;
            found = 1;
            break;
        }
        CFTypeRef id = IORegistryEntryCreateCFProperty((io_registry_entry_t)obj,
                                                       CFSTR("CFBundleIdentifierKernel"),
                                                       kCFAllocatorDefault, 0);
        if (!id) id = IORegistryEntryCreateCFProperty((io_registry_entry_t)obj,
                                                      CFSTR("CFBundleIdentifier"),
                                                      kCFAllocatorDefault, 0);
        char bid[128] = "";
        copy_cf_string(bid, sizeof bid, id);
        if (id) CFRelease(id);
        if (strcmp(bid, want_bundle) == 0) {
            *out = (io_registry_entry_t)obj;
            found = 1;
            break;
        }
        IOObjectRelease(obj);
    }
    IOObjectRelease(it);
    return found;
}

int nvmtl_snapshot_read(nvmtl_snapshot_t *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof *out);

    io_registry_entry_t svc = 0;
    if (!find_service("NVAccel", "com.nullmoth.NVAccel", &svc)) {
        if (!find_service("NVAccel", NULL, &svc)) return -1;
    }

    out->valid |= NVMTL_V_PRESENT;
    snprintf(out->source, sizeof out->source, "NVAccel registry");

    uint64_t entry_id = 0;
    IORegistryEntryGetRegistryEntryID(svc, &entry_id);

    CFTypeRef model = search_prop(svc, CFSTR("model"));
    if (model) {
        copy_cf_string(out->name, sizeof out->name, model);
        CFRelease(model);
        if (out->name[0]) out->valid |= NVMTL_V_NAME;
    }
    CFTypeRef v = search_prop(svc, CFSTR("vendor-id"));
    out->vendor_id = data_u32(v);
    if (v) CFRelease(v);
    v = search_prop(svc, CFSTR("device-id"));
    out->device_id = data_u32(v);
    if (v) CFRelease(v);
    v = search_prop(svc, CFSTR("subsystem-vendor-id"));
    out->subsystem_vendor_id = data_u32(v);
    if (v) CFRelease(v);
    v = search_prop(svc, CFSTR("subsystem-device-id"));
    out->subsystem_device_id = data_u32(v);
    if (v) CFRelease(v);

    if (out->vendor_id || out->device_id) {
        make_uuid(out, entry_id, out->uuid);
        out->valid |= NVMTL_V_UUID;
    }

    /* GPU profile dictionary the kext publishes on its IOPCIDevice ancestor. */
    CFTypeRef prof = search_prop(svc, CFSTR("nvrm-gpu-profile"));
    if (prof && CFGetTypeID(prof) == CFDictionaryGetTypeID()) {
        CFTypeRef g = CFDictionaryGetValue((CFDictionaryRef)prof, CFSTR("generation"));
        CFTypeRef c = CFDictionaryGetValue((CFDictionaryRef)prof, CFSTR("chip"));
        if (g) copy_cf_string(out->gpu_generation, sizeof out->gpu_generation, g);
        if (c) copy_cf_string(out->gpu_chip, sizeof out->gpu_chip, c);
    }
    if (prof) CFRelease(prof);

    /* PCI bus/device/function from the ACPI path (PEG0@10000 means bus 1, dev 0,
     * fn 0 on this platform); fall back to the usual single-GPU bus 1 address. */
    out->pci_domain = 0; out->pci_bus = 1; out->pci_device = 0; out->pci_function = 0;
    CFTypeRef acpi = search_prop(svc, CFSTR("acpi-path"));
    if (acpi && CFGetTypeID(acpi) == CFStringGetTypeID()) {
        char path[256] = "";
        set_str(path, sizeof path, (CFStringRef)acpi);
        char *p = path;
        while ((p = strchr(p, '@')) != NULL) {
            p++;
            char *end = NULL;
            unsigned long v = strtoul(p, &end, 16);
            if (end && end > p && v >= 0x10000) {
                out->pci_bus = (uint32_t)((v >> 16) & 0xff);
                out->pci_device = (uint32_t)((v >> 8) & 0x1f);
                out->pci_function = (uint32_t)(v & 7);
                break;
            }
            p = end ? end : p;
        }
    }
    if (acpi) CFRelease(acpi);

    CFTypeRef accel_ver = IORegistryEntryCreateCFProperty(svc, CFSTR("CFBundleVersion"), kCFAllocatorDefault, 0);
    if (accel_ver) {
        copy_cf_string(out->accel_version, sizeof out->accel_version, accel_ver);
        CFRelease(accel_ver);
    }
    if (!out->accel_version[0]) plist_version("/Library/Extensions/NVAccel.kext/Contents/Info.plist",
                                              out->accel_version, sizeof out->accel_version);

    /* Driver version: NVRM publishes it in the registry; the plist is the fallback for
     * a build where the property has not appeared yet. */
    io_registry_entry_t nvrm = 0;
    if (find_service("NVRM", NULL, &nvrm)) {
        CFTypeRef dv = IORegistryEntryCreateCFProperty(nvrm, CFSTR("nvrm-kext-version"), kCFAllocatorDefault, 0);
        if (dv) {
            copy_cf_string(out->driver_version, sizeof out->driver_version, dv);
            CFRelease(dv);
        }
        IOObjectRelease(nvrm);
    }
    if (!out->driver_version[0]) plist_version("/Library/Extensions/NVRM.kext/Contents/Info.plist",
                                               out->driver_version, sizeof out->driver_version);
    if (out->driver_version[0]) out->valid |= NVMTL_V_DRIVER;

    CFTypeRef ps_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    CFDictionaryRef ps = (ps_ref && CFGetTypeID(ps_ref) == CFDictionaryGetTypeID()) ? (CFDictionaryRef)ps_ref : NULL;
    long long n = 0;

    if (ps_num(ps, "GPU VRAM Used(Bytes)", &n) || ps_num(ps, "vramUsedBytes", &n)) {
        out->vram_used_bytes = n < 0 ? 0 : (uint64_t)n;
        if (ps_num(ps, "GPU VRAM Total(Bytes)", &n) && n > 0) {
            out->vram_total_bytes = (uint64_t)n;
            out->valid |= NVMTL_V_VRAM;
        }
    }

    if (ps_num(ps, "Temperature(C)", &n) || ps_num(ps, "GPU Core Temperature(C)", &n)) {
        out->temp_c = (int)n;
        out->valid |= NVMTL_V_TEMP;
    }
    if (sysctl_num("debug.nvgpu_temp_c", &out->temp_c)) out->valid |= NVMTL_V_TEMP;
    if (ps_num(ps, "GPU Core Temperature(C)", &n)) {
        out->core_temp_c = (int)n;
        out->valid |= NVMTL_V_CORE_TEMP;
    }
    if (ps_num(ps, "Temperature(C)", &n)) {
        out->edge_temp_c = (int)n;
        out->valid |= NVMTL_V_EDGE_TEMP;
    }
    if (ps_num(ps, "GPU Memory Temperature(C)", &n)) {
        out->mem_temp_c = (int)n;
        out->valid |= NVMTL_V_MEM_TEMP;
    }

    int sv = 0;
    if (sysctl_num("debug.nvgpu_power_mw", &sv)) {
        out->power_mw = sv;
        out->valid |= NVMTL_V_POWER;
    } else if (ps_num(ps, "GPU Power Instant(W)", &n)) {
        out->power_mw = (int)(n * 1000);
        out->valid |= NVMTL_V_POWER;
    }
    if (sysctl_num("debug.nvgpu_power_avg_mw", &sv)) {
        out->power_avg_mw = sv;
        out->valid |= NVMTL_V_POWER_AVG;
    } else if (ps_num(ps, "GPU Power Avg(W)", &n) || ps_num(ps, "Total Power(W)", &n)) {
        out->power_avg_mw = (int)(n * 1000);
        out->valid |= NVMTL_V_POWER_AVG;
    }
    if (sysctl_num("debug.nvgpu_power_limit_mw", &sv)) {
        out->power_limit_mw = sv;
        out->valid |= NVMTL_V_POWER_LIMIT;
    } else if (ps_num(ps, "GPU Power Limit(W)", &n)) {
        out->power_limit_mw = (int)(n * 1000);
        out->valid |= NVMTL_V_POWER_LIMIT;
    }

    if (sysctl_num("debug.nvgpu_clock_mhz", &sv)) {
        out->clock_graphics_mhz = sv;
        out->valid |= NVMTL_V_CLOCK_GFX;
    } else if (ps_num(ps, "GPU Core Clock(MHz)", &n) || ps_num(ps, "Core Clock(MHz)", &n)) {
        out->clock_graphics_mhz = (int)n;
        out->valid |= NVMTL_V_CLOCK_GFX;
    }
    if (sysctl_num("debug.nvgpu_mem_clock_mhz", &sv)) {
        out->clock_memory_mhz = sv;
        out->valid |= NVMTL_V_CLOCK_MEM;
    } else if (ps_num(ps, "GPU Memory Clock(MHz)", &n) || ps_num(ps, "Memory Clock(MHz)", &n)) {
        out->clock_memory_mhz = (int)n;
        out->valid |= NVMTL_V_CLOCK_MEM;
    }
    if (ps_num(ps, "GPU SM Clock(MHz)", &n)) { out->clock_sm_mhz = (int)n; out->valid |= NVMTL_V_CLOCK_SM; }
    if (ps_num(ps, "GPU Video Clock(MHz)", &n)) { out->clock_video_mhz = (int)n; out->valid |= NVMTL_V_CLOCK_VIDEO; }
    if (ps_num(ps, "GPU Core Clock Max(MHz)", &n)) out->clock_graphics_max_mhz = (int)n;
    if (ps_num(ps, "GPU Memory Clock Max(MHz)", &n)) out->clock_memory_max_mhz = (int)n;

    if (sysctl_num("debug.nvgpu_pstate", &sv)) {
        out->pstate = sv;
        out->valid |= NVMTL_V_PSTATE;
    } else if (ps_num(ps, "GPU PState", &n)) {
        out->pstate = (int)n;
        out->valid |= NVMTL_V_PSTATE;
    }

    int got_util = 0;
    if (ps_num(ps, "Device Utilization %", &n) || ps_num(ps, "GPU Core Utilization %", &n)) {
        out->util_gpu_pct = n > 0 ? (unsigned)n : 0; got_util = 1;
    }
    if (ps_num(ps, "GPU Memory Utilization %", &n)) {
        out->util_memory_pct = n > 0 ? (unsigned)n : 0; got_util = 1;
    }
    static const char *eng[4] = {
        "GPU NVENC Utilization %", "GPU NVDEC Utilization %",
        "GPU NVJPG Utilization %", "GPU NVOFA Utilization %"
    };
    for (int i = 0; i < 4; i++) {
        if (ps_num(ps, eng[i], &n)) { out->util_video_pct[i] = n > 0 ? (unsigned)n : 0; got_util = 1; }
    }
    if (ps_num(ps, "GPU Memory Controller Utilization %", &n)) {
        out->util_mem_ctrl_pct = n > 0 ? (unsigned)n : 0;
        out->valid |= NVMTL_V_MEM_CTRL;
    }
    if (got_util) out->valid |= NVMTL_V_UTIL;

    if (ps_num(ps, "GPU Throttle Mask", &n)) {
        out->throttle_mask = (unsigned int)n;
        out->valid |= NVMTL_V_THROTTLE;
    }

    if (ps_num(ps, "GPU Fan RPM", &n) || ps_num(ps, "Fan Speed(RPM)", &n)) {
        out->fan_rpm = n > 0 ? (unsigned)n : 0;
        out->valid |= NVMTL_V_FAN;
    }
    if (ps_num(ps, "GPU Fan Count", &n) && n > 0) out->fan_count = (unsigned)n;
    else if (out->valid & NVMTL_V_FAN) out->fan_count = 1;

    int got_pcie = 0, got_max = 0, got_perr = 0;
    if (ps_num(ps, "GPU PCIe Generation", &n) && n > 0) { out->pcie_gen = (unsigned)n; got_pcie = 1; }
    if (ps_num(ps, "GPU PCIe Width", &n) && n > 0) { out->pcie_width = (unsigned)n; got_pcie = 1; }
    if (ps_num(ps, "GPU PCIe Max Generation", &n) && n > 0) { out->pcie_max_gen = (unsigned)n; got_max = 1; }
    if (ps_num(ps, "GPU PCIe Max Width", &n) && n > 0) { out->pcie_max_width = (unsigned)n; got_max = 1; }
    static const char *perr[NVMTL_PCIE_ERR_COUNT] = {
        "GPU PCIe Line Code Errors", "GPU PCIe CRC Errors", "GPU PCIe NAKs", "GPU PCIe L0s Exits",
        "GPU PCIe Correctable Errors", "GPU PCIe Nonfatal Errors", "GPU PCIe Fatal Errors",
        "GPU PCIe Unsupported Requests"
    };
    for (int i = 0; i < NVMTL_PCIE_ERR_COUNT; i++) {
        if (ps_num(ps, perr[i], &n)) {
            out->pcie_errors[i] = n > 0 ? (unsigned)n : 0;
            got_perr = 1;
        }
    }
    if (got_pcie) out->valid |= NVMTL_V_PCIE;
    if (got_max) out->valid |= NVMTL_V_PCIE_MAX;
    if (got_perr) out->valid |= NVMTL_V_PCIE_ERRORS;

    if (out->valid & NVMTL_V_POWER) snprintf(out->source, sizeof out->source, "NVAccel registry + sysctl");

    if (ps_ref) CFRelease(ps_ref);
    IOObjectRelease(svc);
    return 0;
}

int nvmtl_gpu_count(void)
{
    nvmtl_snapshot_t s;
    return nvmtl_snapshot_read(&s) == 0 ? 1 : 0;
}

int nvmtl_pstate_index(int pstate)
{
    if (pstate <= 0) return -1;
    /* RM/RUSD publish a bitmask: 1 = P0, 2 = P1, ... 0x100 = P8. */
    if ((pstate & (pstate - 1)) == 0) {
        int idx = 0;
        while (pstate > 1 && idx <= 15) { pstate >>= 1; idx++; }
        return idx <= 15 ? idx : -1;
    }
    /* Be forgiving of an already-normalised Pn value from an older source. */
    return pstate <= 15 ? pstate : -1;
}

const char *nvmtl_pstate_string(int pstate, char buf[8])
{
    int idx = nvmtl_pstate_index(pstate);
    if (idx >= 0) snprintf(buf, 8, "P%d", idx);
    else snprintf(buf, 8, "P?");
    return buf;
}

static void json_escape(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        switch (*s) {
            case '"': fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", (unsigned char)*s);
                else fputc(*s, f);
        }
    }
    fputc('"', f);
}

int nvmtl_snapshot_json(char *buf, size_t cap)
{
    if (!buf || cap == 0) return -1;
    nvmtl_snapshot_t s;
    if (nvmtl_snapshot_read(&s) != 0) return -1;
    char *mem = NULL;
    size_t len = 0;
    FILE *f = open_memstream(&mem, &len);
    if (!f) return -2;
    char ps[8], thr[64];
    nvmtl_pstate_string(s.pstate, ps);
    nvmtl_throttle_string(s.throttle_mask, thr);
    fputs("{\"valid\":", f);
    fprintf(f, "%llu", (unsigned long long)s.valid);
    fputs(",\"name\":", f); json_escape(f, s.name);
    fputs(",\"driver_version\":", f); json_escape(f, s.driver_version);
    fputs(",\"accel_version\":", f); json_escape(f, s.accel_version);
    fputs(",\"uuid\":", f); json_escape(f, s.uuid);
    fputs(",\"source\":", f); json_escape(f, s.source);
    fprintf(f, ",\"vram_used_bytes\":%llu,\"vram_total_bytes\":%llu",
            (unsigned long long)s.vram_used_bytes, (unsigned long long)s.vram_total_bytes);
    fprintf(f, ",\"temperature_c\":%d,\"mem_temp_c\":%d,\"core_temp_c\":%d,\"edge_temp_c\":%d",
            s.temp_c, s.mem_temp_c, s.core_temp_c, s.edge_temp_c);
    fprintf(f, ",\"power_mw\":%d,\"power_avg_mw\":%d,\"power_limit_mw\":%d",
            s.power_mw, s.power_avg_mw, s.power_limit_mw);
    fprintf(f, ",\"clock_graphics_mhz\":%d,\"clock_memory_mhz\":%d,\"clock_sm_mhz\":%d,\"clock_video_mhz\":%d",
            s.clock_graphics_mhz, s.clock_memory_mhz, s.clock_sm_mhz, s.clock_video_mhz);
    fprintf(f, ",\"clock_graphics_max_mhz\":%d,\"clock_memory_max_mhz\":%d",
            s.clock_graphics_max_mhz, s.clock_memory_max_mhz);
    fputs(",\"pstate\":", f); json_escape(f, ps);
    fprintf(f, ",\"pstate_mask\":%d,\"pstate_index\":%d", s.pstate, nvmtl_pstate_index(s.pstate));
    fprintf(f, ",\"util_gpu_pct\":%u,\"util_memory_pct\":%u,\"util_mem_ctrl_pct\":%u"
               ",\"util_nvenc_pct\":%u,\"util_nvdec_pct\":%u,\"util_nvjpg_pct\":%u,\"util_nvofa_pct\":%u",
            s.util_gpu_pct, s.util_memory_pct, s.util_mem_ctrl_pct,
            s.util_video_pct[0], s.util_video_pct[1], s.util_video_pct[2], s.util_video_pct[3]);
    fprintf(f, ",\"throttle_reasons\":%u,\"fan_rpm\":%u,\"fan_count\":%u",
            s.throttle_mask, s.fan_rpm, s.fan_count);
    fprintf(f, ",\"pcie_gen\":%u,\"pcie_width\":%u,\"pcie_max_gen\":%u,\"pcie_max_width\":%u",
            s.pcie_gen, s.pcie_width, s.pcie_max_gen, s.pcie_max_width);
    fputs(",\"pcie_errors\":[", f);
    for (int i = 0; i < NVMTL_PCIE_ERR_COUNT; i++) fprintf(f, "%s%u", i ? "," : "", s.pcie_errors[i]);
    fputs("]}", f);
    fclose(f);
    if (len + 1 > cap) {
        free(mem);
        return (int)len;
    }
    memcpy(buf, mem, len + 1);
    free(mem);
    return (int)len;
}

const char *nvmtl_throttle_string(unsigned int mask, char buf[64])
{
    if (!mask) { snprintf(buf, 64, "0x0"); return buf; }
    struct { unsigned bit; const char *name; } names[] = {
        { 0x1, "gpu-idle" }, { 0x2, "app-clocks" }, { 0x4, "sw-power-cap" },
        { 0x8, "hw-slowdown" }, { 0x10, "sync-boost" }, { 0x20, "sw-thermal" },
        { 0x40, "hw-thermal" }, { 0x80, "hw-power-brake" }, { 0x100, "sw-power-brake" },
    };
    size_t used = (size_t)snprintf(buf, 64, "0x%x", mask);
    for (size_t i = 0; i < sizeof names / sizeof names[0] && used < 60; i++) {
        if (mask & names[i].bit) {
            int w = snprintf(buf + used, 64 - used, "%s%s", used > 0 ? "," : "", names[i].name);
            if (w < 0) break;
            used += (size_t)w;
        }
    }
    return buf;
}