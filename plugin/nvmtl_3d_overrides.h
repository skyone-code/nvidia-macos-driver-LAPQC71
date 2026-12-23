/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

/* Control-panel 3D overrides (nvrm610.conf user block or NVMTL_PROCESS_ENV=1).
   The values are parsed in one place so the plugin and its host test agree on what "app", "off" and invalid text mean. */
#ifndef NVMTL_3D_OVERRIDES_H
#define NVMTL_3D_OVERRIDES_H
#include <stddef.h>
#include <stdlib.h>
#include <strings.h>

/* NVMTL_ANISOTROPY: -1 = the application's value, 0 = disabled, 2/4/8/16 = forced level. */
static inline int nvmtl_aniso_override(const char *v)
{
    if (!v || !*v) return -1;
    if (!strcasecmp(v, "app") || !strcasecmp(v, "auto") || !strcasecmp(v, "default")) return -1;
    if (!strcasecmp(v, "off") || !strcmp(v, "0") || !strcmp(v, "1") || !strcasecmp(v, "1x") || !strcasecmp(v, "offx")) return 0;
    if (!strcasecmp(v, "2x") || !strcmp(v, "2")) return 2;
    if (!strcasecmp(v, "4x") || !strcmp(v, "4")) return 4;
    if (!strcasecmp(v, "8x") || !strcmp(v, "8")) return 8;
    if (!strcasecmp(v, "16x") || !strcmp(v, "16")) return 16;
    return -1;
}

/* NVMTL_TEXTURE_FILTER: 0 = application, 1 = nearest, 2 = bilinear, 3 = trilinear. */
enum { NVMTL_FILTER_APP = 0, NVMTL_FILTER_NEAREST = 1, NVMTL_FILTER_BILINEAR = 2, NVMTL_FILTER_TRILINEAR = 3 };
static inline int nvmtl_filter_override(const char *v)
{
    if (!v || !*v) return NVMTL_FILTER_APP;
    if (!strcasecmp(v, "app") || !strcasecmp(v, "auto") || !strcasecmp(v, "default")) return NVMTL_FILTER_APP;
    if (!strcasecmp(v, "nearest") || !strcasecmp(v, "point") || !strcmp(v, "0")) return NVMTL_FILTER_NEAREST;
    if (!strcasecmp(v, "bilinear") || !strcasecmp(v, "linear")) return NVMTL_FILTER_BILINEAR;
    if (!strcasecmp(v, "trilinear")) return NVMTL_FILTER_TRILINEAR;
    return NVMTL_FILTER_APP;
}

/* NVMTL_VSYNC: -1 = application, 0 = off, 1 = on. */
static inline int nvmtl_vsync_override(const char *v)
{
    if (!v || !*v) return -1;
    if (!strcasecmp(v, "app") || !strcasecmp(v, "auto") || !strcasecmp(v, "default")) return -1;
    if (!strcasecmp(v, "on") || !strcasecmp(v, "yes") || !strcasecmp(v, "true") || !strcmp(v, "1")) return 1;
    if (!strcasecmp(v, "off") || !strcasecmp(v, "no") || !strcasecmp(v, "false") || !strcmp(v, "0")) return 0;
    return -1;
}

/* NVMTL_AA: 0 = application's MSAA, 1 = MSAA off (textures and pipelines are reduced to one sample,
   and a resolve attachment is filled by a copy after the pass). */
static inline int nvmtl_aa_override(const char *v)
{
    if (!v || !*v) return 0;
    if (!strcasecmp(v, "off") || !strcasecmp(v, "0") || !strcasecmp(v, "disable") || !strcasecmp(v, "disabled")) return 1;
    return 0;
}

static inline int nvmtl_aa_off_env(void)
{
    static int off = -1;
    if (off < 0) off = nvmtl_aa_override(getenv("NVMTL_AA"));
    return off;
}
#endif
