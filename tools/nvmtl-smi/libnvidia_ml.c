/*
 * libnvidia-ml.dylib: read-only NVML compatibility subset for NullMoth's driver.
 *
 * Every function reads the same NVAccel RUSD sample through nvmtl_metrics; nothing
 * allocates GPU memory or changes device state. A capability the driver does not
 * publish returns NVML_ERROR_NOT_SUPPORTED rather than a made-up zero.
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */
#include "nvml.h"
#include "nvmtl_metrics.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int g_initialized = 0;

struct nvmlDevice_st { int index; };
static struct nvmlDevice_st g_device = { 0 };

static int valid_device(nvmlDevice_t d) { return g_initialized && d == &g_device; }

static nvmlReturn_t snap(nvmtl_snapshot_t *s)
{
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    if (nvmtl_snapshot_read(s) != 0) return NVML_ERROR_DRIVER_NOT_LOADED;
    return NVML_SUCCESS;
}

static nvmlReturn_t copy_out(char *dst, unsigned int length, const char *src)
{
    if (!dst) return NVML_ERROR_INVALID_ARGUMENT;
    if (!length) return NVML_ERROR_INVALID_ARGUMENT;
    size_t need = strlen(src) + 1;
    if (need > length) return NVML_ERROR_INSUFFICIENT_SIZE;
    memcpy(dst, src, need);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlInit(void)
{
    if (g_initialized) return NVML_SUCCESS;
    if (nvmtl_gpu_count() == 0) return NVML_ERROR_DRIVER_NOT_LOADED;
    g_initialized = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlInit_v2(void) { return nvmlInit(); }

nvmlReturn_t nvmlInitWithFlags(unsigned int flags)
{
    if (flags != 0) return NVML_ERROR_INVALID_ARGUMENT;
    return nvmlInit();
}

nvmlReturn_t nvmlShutdown(void)
{
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    g_initialized = 0;
    return NVML_SUCCESS;
}

const char *nvmlErrorString(nvmlReturn_t r)
{
    switch (r) {
        case NVML_SUCCESS: return "Success";
        case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
        case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
        case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
        case NVML_ERROR_NO_PERMISSION: return "Insufficient Permissions";
        case NVML_ERROR_ALREADY_INITIALIZED: return "Already Initialized";
        case NVML_ERROR_NOT_FOUND: return "Not Found";
        case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
        case NVML_ERROR_INSUFFICIENT_POWER: return "Insufficient power";
        case NVML_ERROR_DRIVER_NOT_LOADED: return "Driver Not Loaded";
        case NVML_ERROR_TIMEOUT: return "Timeout";
        case NVML_ERROR_IRQ_ISSUE: return "Interrupt issue";
        case NVML_ERROR_LIBRARY_NOT_FOUND: return "Library not found";
        case NVML_ERROR_FUNCTION_NOT_FOUND: return "Function not found";
        case NVML_ERROR_CORRUPTED_INFOROM: return "Corrupted infoROM";
        case NVML_ERROR_GPU_IS_LOST: return "GPU is lost";
        case NVML_ERROR_RESET_REQUIRED: return "GPU requires reset";
        case NVML_ERROR_OPERATING_SYSTEM: return "Operating System";
        case NVML_ERROR_LIB_RM_VERSION_MISMATCH: return "RM version mismatch";
        case NVML_ERROR_IN_USE: return "In Use";
        case NVML_ERROR_MEMORY: return "Memory";
        case NVML_ERROR_NO_DATA: return "No Data";
        case NVML_ERROR_UNKNOWN: return "Unknown Error";
        default: return "Unrecognized Error";
    }
}

nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length)
{
    if (!version || !length) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    nvmtl_snapshot_t s;
    if (nvmtl_snapshot_read(&s) != 0) return NVML_ERROR_DRIVER_NOT_LOADED;
    return copy_out(version, length, (s.valid & NVMTL_V_DRIVER) ? s.driver_version : "unknown");
}

nvmlReturn_t nvmlSystemGetNVMLVersion(char *version, unsigned int length)
{
    if (!version || !length) return NVML_ERROR_INVALID_ARGUMENT;
    return copy_out(version, length, "1.0.0");
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion(int *cudaDriverVersion)
{
    if (!cudaDriverVersion) return NVML_ERROR_INVALID_ARGUMENT;
    return NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int *cudaDriverVersion)
{
    return nvmlSystemGetCudaDriverVersion(cudaDriverVersion);
}

nvmlReturn_t nvmlDeviceGetCount(unsigned int *deviceCount)
{
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    *deviceCount = (unsigned int)nvmtl_gpu_count();
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) { return nvmlDeviceGetCount(deviceCount); }

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device)
{
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    if (index != 0 || nvmtl_gpu_count() == 0) return NVML_ERROR_INVALID_ARGUMENT;
    *device = &g_device;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device)
{
    return nvmlDeviceGetHandleByIndex(index, device);
}

static int parse_bus_id(const char *s, unsigned *domain, unsigned *bus, unsigned *dev, unsigned *fn)
{
    if (!s) return 0;
    unsigned d = 0, b = 0, dv = 0, f = 0;
    if (sscanf(s, "%x:%x:%x.%x", &d, &b, &dv, &f) == 4) {
        *domain = d; *bus = b; *dev = dv; *fn = f; return 1;
    }
    return 0;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId(const char *pciBusId, nvmlDevice_t *device)
{
    if (!pciBusId || !device) return NVML_ERROR_INVALID_ARGUMENT;
    if (!g_initialized) return NVML_ERROR_UNINITIALIZED;
    nvmtl_snapshot_t s;
    if (nvmtl_snapshot_read(&s) != 0) return NVML_ERROR_DRIVER_NOT_LOADED;
    unsigned d, b, dv, f;
    if (!parse_bus_id(pciBusId, &d, &b, &dv, &f) || d != s.pci_domain || b != s.pci_bus ||
        dv != s.pci_device || f != s.pci_function)
        return NVML_ERROR_NOT_FOUND;
    *device = &g_device;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId, nvmlDevice_t *device)
{
    return nvmlDeviceGetHandleByPciBusId(pciBusId, device);
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length)
{
    if (!valid_device(device)) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_NAME)) return NVML_ERROR_NOT_SUPPORTED;
    return copy_out(name, length, s.name);
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length)
{
    if (!valid_device(device)) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_UUID)) return NVML_ERROR_NOT_SUPPORTED;
    return copy_out(uuid, length, s.uuid);
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory)
{
    if (!valid_device(device) || !memory) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_VRAM)) return NVML_ERROR_NOT_SUPPORTED;
    memory->total = s.vram_total_bytes;
    memory->used = s.vram_used_bytes;
    memory->free = memory->total > memory->used ? memory->total - memory->used : 0;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory)
{
    if (!valid_device(device) || !memory) return NVML_ERROR_INVALID_ARGUMENT;
    /* NVML_STRUCT_VERSION(Memory, 2): sizeof = 40 (0x28), version = 2. Accept either
     * the macro value or a caller that set only the version bits. */
    if ((memory->version >> 24) != 2) return NVML_ERROR_INVALID_ARGUMENT;
    nvmlMemory_t m;
    nvmlReturn_t r = nvmlDeviceGetMemoryInfo(device, &m);
    if (r != NVML_SUCCESS) return r;
    memory->total = m.total;
    memory->reserved = 0;
    memory->free = m.free;
    memory->used = m.used;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *utilization)
{
    if (!valid_device(device) || !utilization) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_UTIL)) return NVML_ERROR_NOT_SUPPORTED;
    utilization->gpu = s.util_gpu_pct;
    utilization->memory = s.util_memory_pct;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, nvmlTemperatureSensors_t sensorType,
                                      unsigned int *temp)
{
    if (!valid_device(device) || !temp) return NVML_ERROR_INVALID_ARGUMENT;
    if (sensorType != NVML_TEMPERATURE_GPU) return NVML_ERROR_NOT_SUPPORTED;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_TEMP)) return NVML_ERROR_NOT_SUPPORTED;
    *temp = (unsigned int)(s.temp_c < 0 ? 0 : s.temp_c);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int *power)
{
    if (!valid_device(device) || !power) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_POWER)) return NVML_ERROR_NOT_SUPPORTED;
    *power = (unsigned int)(s.power_mw < 0 ? 0 : s.power_mw);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t device, unsigned int *limit)
{
    if (!valid_device(device) || !limit) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_POWER_LIMIT)) return NVML_ERROR_NOT_SUPPORTED;
    *limit = (unsigned int)(s.power_limit_mw < 0 ? 0 : s.power_limit_mw);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice_t device, unsigned int *limit)
{
    return nvmlDeviceGetPowerManagementLimit(device, limit);
}

nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int *limit)
{
    return nvmlDeviceGetPowerManagementLimit(device, limit);
}

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int *clock)
{
    if (!valid_device(device) || !clock) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    int v = 0;
    switch (type) {
        case NVML_CLOCK_GRAPHICS: v = s.clock_graphics_mhz; break;
        case NVML_CLOCK_SM:       v = s.clock_sm_mhz; break;
        case NVML_CLOCK_MEM:      v = s.clock_memory_mhz; break;
        case NVML_CLOCK_VIDEO:    v = s.clock_video_mhz; break;
        default: return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (v <= 0) return NVML_ERROR_NOT_SUPPORTED;
    *clock = (unsigned int)v;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMaxClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int *clock)
{
    if (!valid_device(device) || !clock) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    int v = 0;
    switch (type) {
        case NVML_CLOCK_GRAPHICS: v = s.clock_graphics_max_mhz; break;
        case NVML_CLOCK_MEM:      v = s.clock_memory_max_mhz; break;
        default: return NVML_ERROR_NOT_SUPPORTED;
    }
    if (v <= 0) return NVML_ERROR_NOT_SUPPORTED;
    *clock = (unsigned int)v;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, nvmlPstates_t *pState)
{
    if (!valid_device(device) || !pState) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_PSTATE)) return NVML_ERROR_NOT_SUPPORTED;
    int idx = nvmtl_pstate_index(s.pstate);
    *pState = idx >= 0 ? (nvmlPstates_t)idx : NVML_PSTATE_UNKNOWN;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPstate(nvmlDevice_t device, nvmlPstates_t *pState)
{
    return nvmlDeviceGetPerformanceState(device, pState);
}

nvmlReturn_t nvmlDeviceGetFanSpeed(nvmlDevice_t device, unsigned int *speed)
{
    if (!valid_device(device) || !speed) return NVML_ERROR_INVALID_ARGUMENT;
    /* The driver exposes fan RPM, not a percentage, and the fan's maximum RPM is not
     * published; returning a guessed percentage would be worse than saying no. */
    return NVML_ERROR_NOT_SUPPORTED;
}

static void fill_pci(const nvmtl_snapshot_t *s, nvmlPciInfo_t *pci)
{
    memset(pci, 0, sizeof *pci);
    pci->domain = s->pci_domain;
    pci->bus = s->pci_bus;
    pci->device = s->pci_device;
    pci->pciDeviceId = ((unsigned)s->device_id << 16) | (unsigned)(s->vendor_id & 0xffff);
    pci->pciSubSystemId = ((unsigned)s->subsystem_device_id << 16) | (unsigned)(s->subsystem_vendor_id & 0xffff);
    snprintf(pci->busIdLegacy, sizeof pci->busIdLegacy, "%04X:%02X:%02X.%X",
             s->pci_domain, s->pci_bus, s->pci_device, s->pci_function);
    snprintf(pci->busId, sizeof pci->busId, "%08X:%02X:%02X.%X",
             s->pci_domain, s->pci_bus, s->pci_device, s->pci_function);
}

nvmlReturn_t nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    if (!valid_device(device) || !pci) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    fill_pci(&s, pci);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    return nvmlDeviceGetPciInfo(device, pci);
}

nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    return nvmlDeviceGetPciInfo(device, pci);
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t device, unsigned int *gen)
{
    if (!valid_device(device) || !gen) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_PCIE)) return NVML_ERROR_NOT_SUPPORTED;
    *gen = s.pcie_gen;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t device, unsigned int *gen)
{
    if (!valid_device(device) || !gen) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_PCIE_MAX)) return NVML_ERROR_NOT_SUPPORTED;
    *gen = s.pcie_max_gen;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t device, unsigned int *width)
{
    if (!valid_device(device) || !width) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_PCIE)) return NVML_ERROR_NOT_SUPPORTED;
    *width = s.pcie_width;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t device, unsigned int *width)
{
    if (!valid_device(device) || !width) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!(s.valid & NVMTL_V_PCIE_MAX)) return NVML_ERROR_NOT_SUPPORTED;
    *width = s.pcie_max_width;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetArchitecture(nvmlDevice_t device, nvmlDeviceArchitecture_t *arch)
{
    if (!valid_device(device) || !arch) return NVML_ERROR_INVALID_ARGUMENT;
    nvmtl_snapshot_t s;
    nvmlReturn_t r = snap(&s);
    if (r != NVML_SUCCESS) return r;
    if (!s.gpu_generation[0]) return NVML_ERROR_NOT_SUPPORTED;
    if (strcasecmp(s.gpu_generation, "Kepler") == 0) *arch = NVML_DEVICE_ARCH_KEPLER;
    else if (strcasecmp(s.gpu_generation, "Maxwell") == 0) *arch = NVML_DEVICE_ARCH_MAXWELL;
    else if (strcasecmp(s.gpu_generation, "Pascal") == 0) *arch = NVML_DEVICE_ARCH_PASCAL;
    else if (strcasecmp(s.gpu_generation, "Volta") == 0) *arch = NVML_DEVICE_ARCH_VOLTA;
    else if (strcasecmp(s.gpu_generation, "Turing") == 0) *arch = NVML_DEVICE_ARCH_TURING;
    else if (strcasecmp(s.gpu_generation, "Ampere") == 0) *arch = NVML_DEVICE_ARCH_AMPERE;
    else if (strcasecmp(s.gpu_generation, "Ada") == 0) *arch = NVML_DEVICE_ARCH_ADA;
    else if (strcasecmp(s.gpu_generation, "Hopper") == 0) *arch = NVML_DEVICE_ARCH_HOPPER;
    else if (strcasecmp(s.gpu_generation, "Blackwell") == 0) *arch = NVML_DEVICE_ARCH_BLACKWELL;
    else *arch = NVML_DEVICE_ARCH_UNKNOWN;
    return NVML_SUCCESS;
}