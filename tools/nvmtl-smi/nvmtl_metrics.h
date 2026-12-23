/*
 * nvmtl_metrics: read-only user-space view of the NullMoth NVIDIA driver's telemetry.
 *
 * The driver already polls RUSD and RM on the GPU's behalf and publishes one sample
 * in NVAccel's PerformanceStatistics dictionary (plus a few debug.nvgpu_* sysctls for
 * the values that have milliwatt precision). Reading those costs no RM calls and needs
 * no privileges, so nvmtl-smi, nvidia-smi, libnvidia-ml and the HUD all share one path.
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */
#ifndef NVMTL_METRICS_H
#define NVMTL_METRICS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVMTL_MAX_NAME      128
#define NVMTL_MAX_VERSION   64
#define NVMTL_MAX_UUID      64
#define NVMTL_PCIE_ERR_COUNT 8

/* Which parts of a snapshot came back with a real reading. A missing bit means "not
 * available", never zero. */
#define NVMTL_V_PRESENT        (1ull << 0)
#define NVMTL_V_NAME           (1ull << 1)
#define NVMTL_V_DRIVER         (1ull << 2)
#define NVMTL_V_UUID           (1ull << 3)
#define NVMTL_V_VRAM           (1ull << 4)
#define NVMTL_V_TEMP           (1ull << 5)
#define NVMTL_V_POWER          (1ull << 6)
#define NVMTL_V_POWER_AVG      (1ull << 7)
#define NVMTL_V_POWER_LIMIT    (1ull << 8)
#define NVMTL_V_CLOCK_GFX      (1ull << 9)
#define NVMTL_V_CLOCK_MEM      (1ull << 10)
#define NVMTL_V_CLOCK_SM       (1ull << 11)
#define NVMTL_V_CLOCK_VIDEO    (1ull << 12)
#define NVMTL_V_PSTATE         (1ull << 13)
#define NVMTL_V_UTIL           (1ull << 14)
#define NVMTL_V_THROTTLE       (1ull << 15)
#define NVMTL_V_FAN            (1ull << 16)
#define NVMTL_V_PCIE           (1ull << 17)
#define NVMTL_V_PCIE_MAX       (1ull << 18)
#define NVMTL_V_PCIE_ERRORS    (1ull << 19)
#define NVMTL_V_MEM_TEMP       (1ull << 20)
#define NVMTL_V_MEM_CTRL       (1ull << 21)
#define NVMTL_V_CORE_TEMP      (1ull << 22)
#define NVMTL_V_EDGE_TEMP      (1ull << 23)

typedef struct nvmtl_snapshot {
    uint64_t valid;

    char name[NVMTL_MAX_NAME];
    char driver_version[NVMTL_MAX_VERSION];
    char accel_version[NVMTL_MAX_VERSION];
    char uuid[NVMTL_MAX_UUID];

    uint32_t vendor_id, device_id;
    uint32_t subsystem_vendor_id, subsystem_device_id;
    uint32_t pci_domain, pci_bus, pci_device, pci_function;
    char     gpu_generation[32];   /* e.g. "Turing", from the driver's GPU profile */
    char     gpu_chip[32];         /* e.g. "TU104" */

    uint64_t vram_used_bytes, vram_total_bytes;
    int      temp_c, core_temp_c, edge_temp_c;
    int      power_mw, power_avg_mw, power_limit_mw;
    int      clock_graphics_mhz, clock_memory_mhz, clock_sm_mhz, clock_video_mhz;
    int      clock_graphics_max_mhz, clock_memory_max_mhz;
    int      pstate;

    unsigned int util_gpu_pct, util_memory_pct, util_mem_ctrl_pct;
    unsigned int util_video_pct[4];   /* NVENC, NVDEC, NVJPG, NVOFA */
    int          mem_temp_c;

    unsigned int throttle_mask;
    unsigned int fan_rpm, fan_count;

    unsigned int pcie_gen, pcie_width, pcie_max_gen, pcie_max_width;
    unsigned int pcie_errors[NVMTL_PCIE_ERR_COUNT];

    /* How the snapshot was obtained: "NVAccel registry", "NVAccel registry + sysctl". */
    char source[64];
} nvmtl_snapshot_t;

/* Fill *out from the running driver. Returns 0 when an NVAccel service was found,
 * -1 when the NVIDIA driver is not loaded. Fields the driver did not publish stay
 * unset in out->valid. */
int nvmtl_snapshot_read(nvmtl_snapshot_t *out);

/* Number of NVIDIA GPUs this user-space view exposes (0 or 1 for now). */
int nvmtl_gpu_count(void);

/* Convert the driver's RM pstate bitmask (1 = P0, 256 = P8) to a 0..15
 * index; returns -1 when unknown. */
int nvmtl_pstate_index(int pstate);

/* Same text every front end shows for a pstate: "P0".."P15", "P?" when unknown. */
const char *nvmtl_pstate_string(int pstate, char buf[8]);

/* Serialize one telemetry sample as a JSON object into buf (NUL-terminated).
 * Returns the number of bytes written excluding NUL; if cap is too small,
 * returns the required length excluding NUL; returns -1 when the driver is
 * not loaded and -2 on allocation failure. */
int nvmtl_snapshot_json(char *buf, size_t cap);

/* Human-readable throttle mask, e.g. "0x0" or "0x4 (sw-power-cap)". Never NULL.
 * Returns buf. */
const char *nvmtl_throttle_string(unsigned int mask, char buf[64]);

#ifdef __cplusplus
}
#endif

#endif