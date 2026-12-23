/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * ACPI paths for the opt-in D3cold power resource (kv_rtd3.cpp): the resource is named by the GPU's _PR3 package, or
 * found as the PowerResource sibling of the GPU's ACPI node when the package references cannot be read. Pure C so a
 * host test compiles the same conversions the kext uses (tools/test_nv_rtd3_acpi.py).
 */
#pragma once
#include <stddef.h>
#include <string.h>

static inline char nv_rtd3_acpi_upper(char c)
{
    return (c >= 'a' && c <= 'z') ? (char)(c - 'a' + 'A') : c;
}

static inline int nv_rtd3_acpi_name_char(char c)
{
    c = nv_rtd3_acpi_upper(c);
    return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

/* "IOACPIPlane:/_SB/PCI0@0/PEG1@0/PG01@0" -> "\_SB.PCI0.PEG1.PG01". Address suffixes after '@' are dropped. */
static inline int nv_rtd3_acpi_path_from_ioreg(const char *reg, char *out, size_t cap)
{
    static const char prefix[] = "IOACPIPlane:/";
    if (!reg || !out || cap < 2 || strncmp(reg, prefix, sizeof prefix - 1) != 0) return 0;
    const char *p = reg + sizeof prefix - 1;
    size_t n = 0;
    out[n++] = '\\';
    unsigned parts = 0;
    while (*p) {
        const char *seg = p;
        while (*p && *p != '/') p++;
        const char *at = seg;
        while (at < p && *at != '@') at++;
        const size_t idlen = (size_t)(at - seg);
        if (idlen < 1 || idlen > 4) return 0;
        for (size_t i = 0; i < idlen; i++) if (!nv_rtd3_acpi_name_char(seg[i])) return 0;
        if (parts++) {
            if (n + 1 >= cap) return 0;
            out[n++] = '.';
        }
        if (n + idlen >= cap) return 0;
        for (size_t i = 0; i < idlen; i++) out[n++] = nv_rtd3_acpi_upper(seg[i]);
        if (*p == '/') {
            p++;
            if (!*p) return 0;
        }
    }
    if (!parts) return 0;
    out[n] = 0;
    return 1;
}

/* A dotted ACPI path with a leading backslash, or an IORegistry ACPI path. Uppercases and validates every name. */
static inline int nv_rtd3_acpi_path_normalize(const char *in, char *out, size_t cap)
{
    if (!in || !out || cap < 2) return 0;
    if (strncmp(in, "IOACPIPlane:", 12) == 0) return nv_rtd3_acpi_path_from_ioreg(in, out, cap);
    if (in[0] != '\\' || !in[1]) return 0;
    const char *p = in + 1;
    size_t n = 0;
    out[n++] = '\\';
    unsigned parts = 0;
    while (*p) {
        const char *seg = p;
        while (*p && *p != '.') p++;
        const size_t len = (size_t)(p - seg);
        if (len < 1 || len > 4) return 0;
        for (size_t i = 0; i < len; i++) if (!nv_rtd3_acpi_name_char(seg[i])) return 0;
        if (parts++) {
            if (n + 1 >= cap) return 0;
            out[n++] = '.';
        }
        if (n + len >= cap) return 0;
        for (size_t i = 0; i < len; i++) out[n++] = nv_rtd3_acpi_upper(seg[i]);
        if (*p == '.') {
            p++;
            if (!*p) return 0;
        }
    }
    if (!parts) return 0;
    out[n] = 0;
    return 1;
}

static inline const char *nv_rtd3_acpi_last_dot(const char *s)
{
    const char *last = 0;
    for (; *s; s++) if (*s == '.') last = s;
    return last;
}

/* Parent scope of a normalized ACPI path ("\_SB.PCI0.PEG0.PG00" -> "\_SB.PCI0.PEG0"); false at the root. */
static inline int nv_rtd3_acpi_path_parent(const char *path, char *out, size_t cap)
{
    char norm[80];
    if (!nv_rtd3_acpi_path_normalize(path, norm, sizeof norm) || !out || cap < 2) return 0;
    const char *dot = nv_rtd3_acpi_last_dot(norm);
    if (!dot) return 0;
    const size_t n = (size_t)(dot - norm);
    if (n < 1 || n >= cap) return 0;
    for (size_t i = 0; i < n; i++) out[i] = norm[i];
    out[n] = 0;
    return 1;
}

static inline const char *nv_rtd3_acpi_leaf(const char *norm)
{
    const char *dot = nv_rtd3_acpi_last_dot(norm);
    return dot ? dot + 1 : norm;
}

/* Pick the power resource that belongs to this GPU from a list of PowerResource paths:
 * 1. a same-parent name starting with PG, 2. any same-parent PowerResource, 3. a PG name in the grandparent scope.
 * Anything else is not taken: switching off an unrelated resource could drop another device. */
static inline int nv_rtd3_acpi_pick_sibling(const char *gpu_path, const char *const *cand, unsigned n, char *out, size_t cap)
{
    char gpu[80], gp[80], ggp[80];
    if (!nv_rtd3_acpi_path_normalize(gpu_path, gpu, sizeof gpu)) return 0;
    if (!nv_rtd3_acpi_path_parent(gpu, gp, sizeof gp)) return 0;
    const int have_ggp = nv_rtd3_acpi_path_parent(gp, ggp, sizeof ggp);
    int best = -1, best_score = 0;
    for (unsigned i = 0; i < n; i++) {
        char c[80], cp[80];
        if (!nv_rtd3_acpi_path_normalize(cand[i], c, sizeof c) || !nv_rtd3_acpi_path_parent(c, cp, sizeof cp)) continue;
        const char *leaf = nv_rtd3_acpi_leaf(c);
        const int pg = leaf[0] == 'P' && leaf[1] == 'G';
        int score = 0;
        if (strcmp(cp, gp) == 0) score = pg ? 3 : 2;
        else if (have_ggp && strcmp(cp, ggp) == 0 && pg) score = 1;
        if (score > best_score) { best = (int)i; best_score = score; }
    }
    return best >= 0 && nv_rtd3_acpi_path_normalize(cand[best], out, cap);
}
