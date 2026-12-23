/*
 * nvidia-smi: a small NVIDIA-SMI-compatible front end over nvmtl_metrics.
 *
 * Supports the everyday read-only forms:
 *   nvidia-smi
 *   nvidia-smi -L
 *   nvidia-smi -q
 *   nvidia-smi --query-gpu=name,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include "nvmtl_metrics.h"

#define MAX_QUERY_FIELDS 64
#define MAX_FIELD_LEN    64

static char query_fields[MAX_QUERY_FIELDS][MAX_FIELD_LEN];
static int query_field_count = 0;

static void usage(FILE *f)
{
    fputs("usage: nvidia-smi [options]\n"
          "  -L, --list-gpus              list GPUs as \"GPU 0: <name> (UUID: ...)\"\n"
          "  -q, --query                  detailed per-GPU report\n"
          "  --query-gpu=<fields>         comma-separated fields (e.g. name,memory.used,temperature.gpu)\n"
          "  --format=csv[,noheader,nounits]\n"
          "  -i, --id=<index>             select GPU (only 0 is exposed)\n"
          "  -h, --help                   show this help\n", f);
}

static int starts_with(const char *s, const char *p) { return strncmp(s, p, strlen(p)) == 0; }

static void add_query_fields(const char *list)
{
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", list);
    char *save = NULL;
    for (char *p = strtok_r(tmp, ",", &save); p && query_field_count < MAX_QUERY_FIELDS;
         p = strtok_r(NULL, ",", &save)) {
        while (*p == ' ' || *p == '\t') p++;
        char *e = p + strlen(p);
        while (e > p && (e[-1] == ' ' || e[-1] == '\t')) *--e = '\0';
        if (*p) snprintf(query_fields[query_field_count++], MAX_FIELD_LEN, "%s", p);
    }
}

static int field_is(const char *f, const char *a, const char *b, const char *c)
{
    return !strcmp(f, a) || (b && !strcmp(f, b)) || (c && !strcmp(f, c));
}

static const char *unknown = "[N/A]";

/* Returns the value as text and the unit (possibly empty). Caller owns nothing. */
static const char *query_value(const nvmtl_snapshot_t *s, const char *field, char buf[128],
                               const char **unit)
{
    char ps[8], thr[64];
    nvmtl_pstate_string(s->pstate, ps);
    nvmtl_throttle_string(s->throttle_mask, thr);
    *unit = "";
    if (field_is(field, "index", NULL, NULL)) { snprintf(buf, 128, "0"); return buf; }
    if (field_is(field, "name", "gpu_name", NULL)) {
        if (!(s->valid & NVMTL_V_NAME)) return unknown;
        snprintf(buf, 128, "%s", s->name); return buf;
    }
    if (field_is(field, "uuid", "gpu_uuid", NULL)) {
        if (!(s->valid & NVMTL_V_UUID)) return unknown;
        snprintf(buf, 128, "%s", s->uuid); return buf;
    }
    if (field_is(field, "driver_version", NULL, NULL)) {
        if (!(s->valid & NVMTL_V_DRIVER)) return unknown;
        snprintf(buf, 128, "%s", s->driver_version); return buf;
    }
    if (field_is(field, "serial", NULL, NULL)) return unknown;
    if (field_is(field, "pstate", "performance_state", NULL)) {
        if (!(s->valid & NVMTL_V_PSTATE)) return unknown;
        snprintf(buf, 128, "%s", ps); return buf;
    }
    if (field_is(field, "temperature.gpu", "temperature", NULL)) {
        if (!(s->valid & NVMTL_V_TEMP)) return unknown;
        snprintf(buf, 128, "%d", s->temp_c); *unit = "C"; return buf;
    }
    if (field_is(field, "utilization.gpu", "util.gpu", NULL)) {
        if (!(s->valid & NVMTL_V_UTIL)) return unknown;
        snprintf(buf, 128, "%u", s->util_gpu_pct); *unit = "%"; return buf;
    }
    if (field_is(field, "utilization.memory", "util.memory", NULL)) {
        if (!(s->valid & NVMTL_V_UTIL)) return unknown;
        snprintf(buf, 128, "%u", s->util_memory_pct); *unit = "%"; return buf;
    }
    if (field_is(field, "utilization.encoder", "util.encoder", NULL)) {
        if (!(s->valid & NVMTL_V_UTIL)) return unknown;
        snprintf(buf, 128, "%u", s->util_video_pct[0]); *unit = "%"; return buf;
    }
    if (field_is(field, "utilization.decoder", "util.decoder", NULL)) {
        if (!(s->valid & NVMTL_V_UTIL)) return unknown;
        snprintf(buf, 128, "%u", s->util_video_pct[1]); *unit = "%"; return buf;
    }
    if (field_is(field, "memory.total", "vram.total", NULL)) {
        if (!(s->valid & NVMTL_V_VRAM)) return unknown;
        snprintf(buf, 128, "%.0f", s->vram_total_bytes / 1048576.0); *unit = "MiB"; return buf;
    }
    if (field_is(field, "memory.used", "vram.used", NULL)) {
        if (!(s->valid & NVMTL_V_VRAM)) return unknown;
        snprintf(buf, 128, "%.0f", s->vram_used_bytes / 1048576.0); *unit = "MiB"; return buf;
    }
    if (field_is(field, "memory.free", "vram.free", NULL)) {
        if (!(s->valid & NVMTL_V_VRAM)) return unknown;
        unsigned long long freeb = s->vram_total_bytes > s->vram_used_bytes ?
                                   s->vram_total_bytes - s->vram_used_bytes : 0;
        snprintf(buf, 128, "%.0f", freeb / 1048576.0); *unit = "MiB"; return buf;
    }
    if (field_is(field, "power.draw", "power.draw.instant", NULL)) {
        if (!(s->valid & NVMTL_V_POWER)) return unknown;
        snprintf(buf, 128, "%.2f", s->power_mw / 1000.0); *unit = "W"; return buf;
    }
    if (field_is(field, "power.draw.average", "power.avg", NULL)) {
        if (!(s->valid & NVMTL_V_POWER_AVG)) return unknown;
        snprintf(buf, 128, "%.2f", s->power_avg_mw / 1000.0); *unit = "W"; return buf;
    }
    if (field_is(field, "power.limit", "enforced.power.limit", NULL)) {
        if (!(s->valid & NVMTL_V_POWER_LIMIT)) return unknown;
        snprintf(buf, 128, "%.2f", s->power_limit_mw / 1000.0); *unit = "W"; return buf;
    }
    if (field_is(field, "clocks.current.graphics", "clocks.gr", NULL)) {
        if (!(s->valid & NVMTL_V_CLOCK_GFX)) return unknown;
        snprintf(buf, 128, "%d", s->clock_graphics_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "clocks.current.memory", "clocks.mem", NULL)) {
        if (!(s->valid & NVMTL_V_CLOCK_MEM)) return unknown;
        snprintf(buf, 128, "%d", s->clock_memory_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "clocks.current.sm", "clocks.sm", NULL)) {
        if (!(s->valid & NVMTL_V_CLOCK_SM)) return unknown;
        snprintf(buf, 128, "%d", s->clock_sm_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "clocks.current.video", "clocks.video", NULL)) {
        if (!(s->valid & NVMTL_V_CLOCK_VIDEO)) return unknown;
        snprintf(buf, 128, "%d", s->clock_video_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "clocks.max.graphics", NULL, NULL)) {
        if (!s->clock_graphics_max_mhz) return unknown;
        snprintf(buf, 128, "%d", s->clock_graphics_max_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "clocks.max.memory", NULL, NULL)) {
        if (!s->clock_memory_max_mhz) return unknown;
        snprintf(buf, 128, "%d", s->clock_memory_max_mhz); *unit = "MHz"; return buf;
    }
    if (field_is(field, "fan.rpm", "fan_rpm", NULL)) {
        if (!(s->valid & NVMTL_V_FAN)) return unknown;
        snprintf(buf, 128, "%u", s->fan_rpm); *unit = "RPM"; return buf;
    }
    if (field_is(field, "fan.speed", NULL, NULL)) return unknown;
    if (field_is(field, "pcie.link.gen.current", "pcie.link.gen.gpucurrent", NULL)) {
        if (!(s->valid & NVMTL_V_PCIE)) return unknown;
        snprintf(buf, 128, "%u", s->pcie_gen); return buf;
    }
    if (field_is(field, "pcie.link.gen.max", "pcie.link.gen.maximum", NULL)) {
        if (!(s->valid & NVMTL_V_PCIE_MAX)) return unknown;
        snprintf(buf, 128, "%u", s->pcie_max_gen); return buf;
    }
    if (field_is(field, "pcie.link.gen.gpumax", NULL, NULL)) {
        if (!(s->valid & NVMTL_V_PCIE_MAX)) return unknown;
        snprintf(buf, 128, "%u", s->pcie_max_gen); return buf;
    }
    if (field_is(field, "pcie.link.width.current", "pcie.link.width.gpucurrent", NULL)) {
        if (!(s->valid & NVMTL_V_PCIE)) return unknown;
        snprintf(buf, 128, "%u", s->pcie_width); return buf;
    }
    if (field_is(field, "pcie.link.width.max", "pcie.link.width.maximum", NULL)) {
        if (!(s->valid & NVMTL_V_PCIE_MAX)) return unknown;
        snprintf(buf, 128, "%u", s->pcie_max_width); return buf;
    }
    if (field_is(field, "clocks_throttle_reasons.active", "throttle_reasons", NULL)) {
        if (!(s->valid & NVMTL_V_THROTTLE)) return unknown;
        snprintf(buf, 128, "0x%x", s->throttle_mask); return buf;
    }
    if (field_is(field, "compute_mode", NULL, NULL)) { snprintf(buf, 128, "Default"); return buf; }
    if (field_is(field, "persistence_mode", NULL, NULL)) { snprintf(buf, 128, "Disabled"); return buf; }
    if (field_is(field, "display_active", NULL, NULL)) { snprintf(buf, 128, "Enabled"); return buf; }
    return unknown;
}

static void print_list(const nvmtl_snapshot_t *s)
{
    printf("GPU 0: %s (UUID: %s)\n",
           (s->valid & NVMTL_V_NAME) ? s->name : unknown,
           (s->valid & NVMTL_V_UUID) ? s->uuid : unknown);
}

static void print_query(const nvmtl_snapshot_t *s, int header, int nounits)
{
    for (int i = 0; i < query_field_count; i++) {
        if (i) fputs(", ", stdout);
        if (header) fputs(query_fields[i], stdout);
        else {
            char buf[128]; const char *unit = "";
            const char *v = query_value(s, query_fields[i], buf, &unit);
            fputs(v, stdout);
            if (!nounits && v != unknown && unit[0]) {
                printf(" %s", unit);
            }
        }
    }
    fputc('\n', stdout);
}

static void detail_line(const char *label, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    printf("    %-28s : ", label);
    vprintf(fmt, ap);
    fputc('\n', stdout);
    va_end(ap);
}

static void print_detail(const nvmtl_snapshot_t *s)
{
    char ps[8], thr[64];
    nvmtl_pstate_string(s->pstate, ps);
    nvmtl_throttle_string(s->throttle_mask, thr);
    puts("==============NVSMI LOG==============");
    printf("Driver Version                            : %s\n", (s->valid & NVMTL_V_DRIVER) ? s->driver_version : "N/A");
    printf("NVML Version                              : 1.0.0 (NullMoth compatibility subset)\n");
    printf("CUDA Driver Version                       : N/A\n");
    printf("Attached GPUs                             : 1\n");
    printf("GPU 00000000:01:00.0\n");
    detail_line("Product Name", "%s", (s->valid & NVMTL_V_NAME) ? s->name : "N/A");
    detail_line("GPU UUID", "%s", (s->valid & NVMTL_V_UUID) ? s->uuid : "N/A");
    detail_line("Driver Version", "%s", (s->valid & NVMTL_V_DRIVER) ? s->driver_version : "N/A");
    detail_line("Persistence Mode", "Disabled");
    detail_line("Compute Mode", "Default");
    if (s->valid & NVMTL_V_TEMP) detail_line("Temperature", "%d C", s->temp_c);
    if (s->valid & NVMTL_V_PSTATE) detail_line("Performance State", "%s", ps);
    puts("    Power Readings:");
    if (s->valid & NVMTL_V_POWER) printf("        %-24s : %.2f W\n", "Power Draw", s->power_mw / 1000.0);
    if (s->valid & NVMTL_V_POWER_AVG) printf("        %-24s : %.2f W\n", "Power Draw Average", s->power_avg_mw / 1000.0);
    if (s->valid & NVMTL_V_POWER_LIMIT) printf("        %-24s : %.2f W\n", "Power Management Limit", s->power_limit_mw / 1000.0);
    puts("    Utilization:");
    if (s->valid & NVMTL_V_UTIL) {
        printf("        %-24s : %u %%\n", "Gpu", s->util_gpu_pct);
        printf("        %-24s : %u %%\n", "Memory", s->util_memory_pct);
        printf("        %-24s : %u %%\n", "Encoder", s->util_video_pct[0]);
        printf("        %-24s : %u %%\n", "Decoder", s->util_video_pct[1]);
        printf("        %-24s : %u %%\n", "JPEG", s->util_video_pct[2]);
        printf("        %-24s : %u %%\n", "Optical Flow", s->util_video_pct[3]);
    }
    puts("    Clocks:");
    if (s->valid & NVMTL_V_CLOCK_GFX) printf("        %-24s : %d MHz\n", "Graphics", s->clock_graphics_mhz);
    if (s->valid & NVMTL_V_CLOCK_SM) printf("        %-24s : %d MHz\n", "SM", s->clock_sm_mhz);
    if (s->valid & NVMTL_V_CLOCK_MEM) printf("        %-24s : %d MHz\n", "Memory", s->clock_memory_mhz);
    if (s->valid & NVMTL_V_CLOCK_VIDEO) printf("        %-24s : %d MHz\n", "Video", s->clock_video_mhz);
    if (s->clock_graphics_max_mhz) printf("        %-24s : %d MHz\n", "Max Graphics", s->clock_graphics_max_mhz);
    if (s->clock_memory_max_mhz) printf("        %-24s : %d MHz\n", "Max Memory", s->clock_memory_max_mhz);
    if (s->valid & NVMTL_V_FAN) printf("    %-28s : %u RPM\n", "Fan Speed", s->fan_rpm);
    puts("    FB Memory Usage:");
    if (s->valid & NVMTL_V_VRAM) {
        unsigned long long freeb = s->vram_total_bytes > s->vram_used_bytes ?
                                   s->vram_total_bytes - s->vram_used_bytes : 0;
        printf("        %-24s : %.0f MiB\n", "Total", s->vram_total_bytes / 1048576.0);
        printf("        %-24s : %.0f MiB\n", "Used", s->vram_used_bytes / 1048576.0);
        printf("        %-24s : %.0f MiB\n", "Free", freeb / 1048576.0);
    }
    puts("    PCI:");
    if (s->valid & NVMTL_V_PCIE) {
        printf("        %-24s : %u\n", "Current Generation", s->pcie_gen);
        printf("        %-24s : %u\n", "Current Width", s->pcie_width);
    }
    if (s->valid & NVMTL_V_PCIE_MAX) {
        printf("        %-24s : %u\n", "Max Generation", s->pcie_max_gen);
        printf("        %-24s : %u\n", "Max Width", s->pcie_max_width);
    }
    if (s->valid & NVMTL_V_THROTTLE) printf("    %-28s : 0x%x (%s)\n", "Throttle Reasons", s->throttle_mask, thr);
    if (s->pcie_errors[0] || s->pcie_errors[1] || s->pcie_errors[2] || s->pcie_errors[3] ||
        s->pcie_errors[4] || s->pcie_errors[5] || s->pcie_errors[6] || s->pcie_errors[7]) {
        puts("    PCIe Errors:");
        printf("        %-24s : %u\n", "Line Code", s->pcie_errors[0]);
        printf("        %-24s : %u\n", "CRC", s->pcie_errors[1]);
        printf("        %-24s : %u\n", "NAKs", s->pcie_errors[2]);
        printf("        %-24s : %u\n", "L0s Exits", s->pcie_errors[3]);
        printf("        %-24s : %u\n", "Correctable", s->pcie_errors[4]);
        printf("        %-24s : %u\n", "Nonfatal", s->pcie_errors[5]);
        printf("        %-24s : %u\n", "Fatal", s->pcie_errors[6]);
        printf("        %-24s : %u\n", "Unsupported", s->pcie_errors[7]);
    }
}

static void print_table(const nvmtl_snapshot_t *s)
{
    char ps[8]; nvmtl_pstate_string(s->pstate, ps);
    const char *name = (s->valid & NVMTL_V_NAME) ? s->name : "NVIDIA GPU";
    printf("NVIDIA-SMI %s  Driver Version: %s  Accel: %s\n",
           (s->valid & NVMTL_V_DRIVER) ? s->driver_version : "N/A",
           (s->valid & NVMTL_V_DRIVER) ? s->driver_version : "N/A",
           s->accel_version[0] ? s->accel_version : "N/A");
    puts("+-----------------------------------------------------------------------------------------+");
    if (s->valid & NVMTL_V_VRAM) {
        printf("| GPU  Name                                      VRAM Used / Total    Temp   Power      |\n");
        printf("|   0  %-41.41s %6.0f / %-6.0f MiB  %3d C  %5.1f W      |\n", name,
               s->vram_used_bytes / 1048576.0, s->vram_total_bytes / 1048576.0,
               s->temp_c, s->power_mw / 1000.0);
    } else {
        printf("| GPU  Name                                      Temp   Power                        |\n");
        printf("|   0  %-44.44s %3d C  %5.1f W                              |\n", name,
               s->temp_c, s->power_mw / 1000.0);
    }
    puts("+-----------------------------------------------------------------------------------------+");
    puts("| GPU  Util%  MemUtil%  PState  Core MHz  Mem MHz  Fan RPM  PCIe                         |");
    printf("|   0  %4u%%  %7u%%  %6s  %8d  %7d  %7u  Gen%u x%-2u                       |\n",
           s->util_gpu_pct, s->util_memory_pct, (s->valid & NVMTL_V_PSTATE) ? ps : "P?",
           s->clock_graphics_mhz, s->clock_memory_mhz, s->fan_rpm,
           s->pcie_gen, s->pcie_width);
    puts("+-----------------------------------------------------------------------------------------+");
}

int main(int argc, char **argv)
{
    int list = 0, detail = 0, help = 0;
    int header = 1, nounits = 0, format_given = 0;
    unsigned want = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) help = 1;
        else if (!strcmp(a, "-L") || !strcmp(a, "--list-gpus")) list = 1;
        else if (!strcmp(a, "-q") || !strcmp(a, "--query")) detail = 1;
        else if (starts_with(a, "--query-gpu=")) add_query_fields(a + strlen("--query-gpu="));
        else if (!strcmp(a, "--query-gpu") && i + 1 < argc) add_query_fields(argv[++i]);
        else if (starts_with(a, "--format=") || starts_with(a, "-f=")) {
            const char *fmt = strchr(a, '=') + 1;
            format_given = 1;
            if (strstr(fmt, "noheader")) header = 0;
            if (strstr(fmt, "nounits")) nounits = 1;
        } else if (!strcmp(a, "--format") && i + 1 < argc) {
            const char *fmt = argv[++i];
            format_given = 1;
            if (strstr(fmt, "noheader")) header = 0;
            if (strstr(fmt, "nounits")) nounits = 1;
        } else if ((!strcmp(a, "-i") || !strcmp(a, "--id")) && i + 1 < argc) {
            want = (unsigned)atoi(argv[++i]);
        } else if (starts_with(a, "-i=")) {
            want = (unsigned)atoi(a + 3);
        } else if (starts_with(a, "--id=")) {
            want = (unsigned)atoi(a + 5);
        } else if (!strcmp(a, "--version")) {
            puts("nvidia-smi 1.0.0 (NullMoth compatibility subset)");
            return 0;
        } else {
            fprintf(stderr, "nvidia-smi: unknown option %s\n", a);
            usage(stderr);
            return 2;
        }
    }
    (void)format_given;
    if (help) { usage(stdout); return 0; }
    if (want != 0) { fprintf(stderr, "nvidia-smi: GPU %u not found (only GPU 0 is exposed)\n", want); return 2; }

    nvmtl_snapshot_t s;
    if (nvmtl_snapshot_read(&s) != 0) {
        fprintf(stderr, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. "
                        "Make sure that the latest NVIDIA driver is installed and running.\n");
        return 9;
    }
    if (list) print_list(&s);
    else if (query_field_count) {
        if (header) print_query(&s, 1, nounits);
        print_query(&s, 0, nounits);
    } else if (detail) print_detail(&s);
    else print_table(&s);
    return 0;
}