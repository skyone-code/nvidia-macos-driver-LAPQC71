/*
 * nvmtl-smi: read-only GPU telemetry for NullMoth's macOS NVIDIA driver.
 *
 * The data is the sample NVAccel publishes from the GPU's RUSD shared-data block
 * (plus debug.nvgpu_* sysctls for milliwatt values). It needs no RM client and no
 * privileges, so it works from any shell and is safe to poll from a HUD.
 *
 * Usage: nvmtl-smi [--json | --csv | --watch SEC] [gpu-index]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/sysctl.h>
#include "nvmtl_metrics.h"
#include "tgp_format.h"

static void tgp_read(struct tgp_view *tv)
{
    memset(tv, 0, sizeof *tv);
    size_t len = sizeof tv->state;
    tv->present = sysctlbyname("debug.nvrm_tgp_state", &tv->state, &len, NULL, 0) == 0;
    if (!tv->present) return;
    len = sizeof tv->enable;      sysctlbyname("debug.nvrm_tgp_enable", &tv->enable, &len, NULL, 0);
    len = sizeof tv->ac;          sysctlbyname("debug.nvrm_tgp_ac", &tv->ac, &len, NULL, 0);
    len = sizeof tv->last_status; sysctlbyname("debug.nvrm_tgp_last_status", &tv->last_status, &len, NULL, 0);
    len = sizeof tv->applies;     sysctlbyname("debug.nvrm_tgp_applies", &tv->applies, &len, NULL, 0);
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

static void print_json(const nvmtl_snapshot_t *s, const struct tgp_view *tv)
{
    char ps[8], thr[64];
    nvmtl_pstate_string(s->pstate, ps);
    nvmtl_throttle_string(s->throttle_mask, thr);
    fputs("{\"gpu_index\":0,\"valid\":", stdout);
    printf("%llu,\"name\":", (unsigned long long)s->valid);
    json_escape(stdout, (s->valid & NVMTL_V_NAME) ? s->name : "");
    fputs(",\"driver_version\":", stdout);
    json_escape(stdout, (s->valid & NVMTL_V_DRIVER) ? s->driver_version : "");
    fputs(",\"accel_version\":", stdout);
    json_escape(stdout, s->accel_version);
    fputs(",\"uuid\":", stdout);
    json_escape(stdout, (s->valid & NVMTL_V_UUID) ? s->uuid : "");
    fputs(",\"source\":", stdout);
    json_escape(stdout, s->source);
    printf(",\"vram_used_bytes\":%llu,\"vram_total_bytes\":%llu",
           (unsigned long long)s->vram_used_bytes, (unsigned long long)s->vram_total_bytes);
    printf(",\"temperature_c\":%d", s->temp_c);
    printf(",\"power_mw\":%d,\"power_avg_mw\":%d,\"power_limit_mw\":%d",
           s->power_mw, s->power_avg_mw, s->power_limit_mw);
    printf(",\"clock_graphics_mhz\":%d,\"clock_memory_mhz\":%d,\"clock_sm_mhz\":%d,\"clock_video_mhz\":%d",
           s->clock_graphics_mhz, s->clock_memory_mhz, s->clock_sm_mhz, s->clock_video_mhz);
    printf(",\"clock_graphics_max_mhz\":%d,\"clock_memory_max_mhz\":%d",
           s->clock_graphics_max_mhz, s->clock_memory_max_mhz);
    fputs(",\"pstate\":", stdout);
    json_escape(stdout, ps);
    printf(",\"util_gpu_pct\":%u,\"util_memory_pct\":%u,\"util_nvenc_pct\":%u,\"util_nvdec_pct\":%u"
           ",\"util_nvjpg_pct\":%u,\"util_nvofa_pct\":%u",
           s->util_gpu_pct, s->util_memory_pct, s->util_video_pct[0], s->util_video_pct[1],
           s->util_video_pct[2], s->util_video_pct[3]);
    printf(",\"throttle_reasons\":%u,\"fan_rpm\":%u,\"fan_count\":%u",
           s->throttle_mask, s->fan_rpm, s->fan_count);
    printf(",\"pcie_gen\":%u,\"pcie_width\":%u,\"pcie_max_gen\":%u,\"pcie_max_width\":%u",
           s->pcie_gen, s->pcie_width, s->pcie_max_gen, s->pcie_max_width);
    fputs(",\"pcie_errors\":[", stdout);
    for (int i = 0; i < NVMTL_PCIE_ERR_COUNT; i++) printf("%s%u", i ? "," : "", s->pcie_errors[i]);
    fputs("]", stdout);
    printf(",\"tgp_present\":%s,\"tgp_mode\":%d,\"tgp_enable\":%d,\"tgp_ac\":%d,\"tgp_last_status\":%d,\"tgp_controls_sent\":%d",
           tv->present ? "true" : "false", tv->state, tv->enable, tv->ac, tv->last_status, tv->applies);
    fputs("}\n", stdout);
}

static void print_text(const nvmtl_snapshot_t *s, const struct tgp_view *tv)
{
    char ps[8], thr[64];
    nvmtl_pstate_string(s->pstate, ps);
    nvmtl_throttle_string(s->throttle_mask, thr);
    printf("gpu_index 0\n");
    if (s->valid & NVMTL_V_NAME) printf("name %s\n", s->name);
    if (s->valid & NVMTL_V_DRIVER) printf("driver_version %s\n", s->driver_version);
    if (s->accel_version[0]) printf("accel_version %s\n", s->accel_version);
    if (s->valid & NVMTL_V_UUID) printf("uuid %s\n", s->uuid);
    printf("source %s\n", s->source);
    if (s->valid & NVMTL_V_VRAM) {
        printf("vram_used_bytes %llu\nvram_total_bytes %llu\n", (unsigned long long)s->vram_used_bytes,
               (unsigned long long)s->vram_total_bytes);
        printf("vram_used_mib %.0f\nvram_total_mib %.0f\n",
               s->vram_used_bytes / 1048576.0, s->vram_total_bytes / 1048576.0);
    } else {
        printf("vram_used_bytes n/a\nvram_total_bytes n/a\n");
    }
    if (s->valid & NVMTL_V_TEMP) printf("temperature_c %d\n", s->temp_c); else printf("temperature_c n/a\n");
    if (s->valid & NVMTL_V_POWER) printf("power_w %.3f\n", s->power_mw / 1000.0); else printf("power_w n/a\n");
    if (s->valid & NVMTL_V_POWER_AVG) printf("power_avg_w %.3f\n", s->power_avg_mw / 1000.0);
    if (s->valid & NVMTL_V_POWER_LIMIT) printf("power_limit_w enforced %.1f\n", s->power_limit_mw / 1000.0);
    else printf("power_limit_w n/a\n");
    static const char *dom[] = { "graphics", "memory", "video", "sm" };
    int clk[4] = { s->clock_graphics_mhz, s->clock_memory_mhz, s->clock_video_mhz, s->clock_sm_mhz };
    for (int i = 0; i < 4; i++) {
        if (clk[i] > 0) printf("clock_mhz_%s %d\n", dom[i], clk[i]);
        else printf("clock_mhz_%s n/a\n", dom[i]);
    }
    if (s->valid & NVMTL_V_PSTATE) printf("pstate %s\n", ps); else printf("pstate n/a\n");
    if (s->valid & NVMTL_V_UTIL) {
        printf("util_gpu_pct %u\nutil_memory_pct %u\n", s->util_gpu_pct, s->util_memory_pct);
        printf("util_nvenc_pct %u\nutil_nvdec_pct %u\n", s->util_video_pct[0], s->util_video_pct[1]);
        printf("util_nvjpg_pct %u\nutil_nvofa_pct %u\n", s->util_video_pct[2], s->util_video_pct[3]);
    } else printf("util n/a\n");
    if (s->valid & NVMTL_V_THROTTLE) printf("throttle_reasons 0x%x%s%s\n", s->throttle_mask,
                                            strcmp(thr, "0x0") ? " " : "", strcmp(thr, "0x0") ? thr : "");
    else printf("throttle_reasons n/a\n");
    if (s->valid & NVMTL_V_FAN) printf("fan_rpm %u\nfan_count %u\n", s->fan_rpm, s->fan_count);
    else printf("fan_rpm n/a\n");
    if (s->valid & NVMTL_V_PCIE) {
        printf("pcie_gen %u\npcie_width %u\n", s->pcie_gen, s->pcie_width);
        if (s->valid & NVMTL_V_PCIE_MAX) printf("pcie_max_gen %u\npcie_max_width %u\n", s->pcie_max_gen, s->pcie_max_width);
    } else printf("pcie n/a\n");
    if (s->valid & NVMTL_V_PCIE_ERRORS) {
        printf("pcie_linecode_errors %u\npcie_crc_errors %u\npcie_naks %u\npcie_l0s_exits %u\n"
               "pcie_correctable_errors %u\npcie_nonfatal_errors %u\npcie_fatal_errors %u\npcie_unsupported_requests %u\n",
               s->pcie_errors[0], s->pcie_errors[1], s->pcie_errors[2], s->pcie_errors[3],
               s->pcie_errors[4], s->pcie_errors[5], s->pcie_errors[6], s->pcie_errors[7]);
    }
    tgp_format(tv, stdout);
}

static void print_csv_header(void)
{
    puts("gpu_index,name,driver_version,accel_version,temperature_c,power_w,power_avg_w,power_limit_w,"
         "util_gpu_pct,util_memory_pct,vram_used_mib,vram_total_mib,clock_graphics_mhz,clock_memory_mhz,"
         "pstate,fan_rpm,pcie_gen,pcie_width");
}

static void print_csv(const nvmtl_snapshot_t *s)
{
    char ps[8]; nvmtl_pstate_string(s->pstate, ps);
    printf("0,\"%s\",%s,%s,%d,%.3f,%.3f,%.3f,%u,%u,%.0f,%.0f,%d,%d,%s,%u,%u,%u\n",
           s->name, s->driver_version, s->accel_version, s->temp_c, s->power_mw / 1000.0,
           s->power_avg_mw / 1000.0, s->power_limit_mw / 1000.0, s->util_gpu_pct, s->util_memory_pct,
           s->vram_used_bytes / 1048576.0, s->vram_total_bytes / 1048576.0,
           s->clock_graphics_mhz, s->clock_memory_mhz, ps, s->fan_rpm, s->pcie_gen, s->pcie_width);
}

static void usage(FILE *f)
{
    fputs("usage: nvmtl-smi [--json | --csv] [--watch SEC] [gpu-index]\n"
          "  Reads the telemetry sample NVAccel publishes from the GPU's RUSD block.\n"
          "  --json        one machine-readable object per sample\n"
          "  --csv         header plus one comma-separated row per sample\n"
          "  --watch SEC   keep printing a fresh sample every SEC seconds (default 1)\n", f);
}

int main(int argc, char **argv)
{
    int json = 0, csv = 0, watch = 0, watch_sec = 1;
    unsigned want = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--csv")) csv = 1;
        else if (!strcmp(argv[i], "--watch")) { watch = 1; if (i + 1 < argc && argv[i + 1][0] != '-') watch_sec = atoi(argv[++i]); }
        else if (!strncmp(argv[i], "--watch=", 8)) { watch = 1; watch_sec = atoi(argv[i] + 8); }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(stdout); return 0; }
        else if (argv[i][0] == '-') { fprintf(stderr, "nvmtl-smi: unknown option %s\n", argv[i]); usage(stderr); return 2; }
        else want = (unsigned)atoi(argv[i]);
    }
    if (want != 0) { fprintf(stderr, "nvmtl-smi: gpu %u not found (only GPU 0 is exposed)\n", want); return 2; }
    if (watch_sec < 1) watch_sec = 1;
    if (json && csv) { fprintf(stderr, "nvmtl-smi: choose --json or --csv, not both\n"); return 2; }
    if (csv && !watch) print_csv_header();

    for (;;) {
        nvmtl_snapshot_t s;
        if (nvmtl_snapshot_read(&s) != 0) {
            fprintf(stderr, "nvmtl-smi: NVIDIA driver not loaded (no NVAccel service)\n");
            return 2;
        }
        struct tgp_view tv; tgp_read(&tv);
        if (json) print_json(&s, &tv);
        else if (csv) print_csv(&s);
        else print_text(&s, &tv);
        if (!watch) break;
        fflush(stdout);
        sleep((unsigned)watch_sec);
    }
    return 0;
}