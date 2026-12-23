/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

/*
 * Gen9 (Skylake / Coffee Lake) eDP refresh-rate programming used by NMIntelFB when the internal panel is driven by the
 * hybrid display path. Register fields and the M/N formulas are Linux's i915 (intel_ddi.c, intel_display.c
 * intel_link_compute_m_n, intel_cdclk.c skl_get_cdclk, i915_reg.h; MIT). Plain C: tools/test_hybrid_gen9.c.
 *
 * The panel's link rate and CDCLK are left exactly as the firmware programmed them. A lower refresh keeps the same
 * horizontal timing and vertical sync placement, and changes only the pixel clock through the eDP link M/N ratio;
 * the existing link rate and CDCLK are checked to be fast enough before anything is written.
 */
#ifndef NM_HYBRID_GEN9_H
#define NM_HYBRID_GEN9_H

#include <stdint.h>

struct nmg9_timing {
    uint32_t pclk_khz;
    uint16_t hactive, htotal, hss, hse;
    uint16_t vactive, vtotal, vss, vse;
};

struct nmg9_mn {
    uint32_t tu, data_m, data_n, link_m, link_n;
};

static inline uint32_t nmg9_pow2_up(uint32_t v)
{
    uint32_t p = 1;
    while (p < v && p < 0x8000000u) p <<= 1;
    return p;
}

static inline void nmg9_compute_mn(uint32_t *ret_m, uint32_t *ret_n, uint32_t m, uint32_t n, uint32_t constant_n)
{
    uint32_t rn = constant_n ? constant_n : nmg9_pow2_up(n);
    uint32_t rm = (uint32_t)(((uint64_t)m * rn) / n);
    while (rm > 0xFFFFFFu || rn > 0xFFFFFFu) { rm >>= 1; rn >>= 1; }
    if (!rm) rm = 1;
    if (!rn) rn = 1;
    *ret_m = rm; *ret_n = rn;
}

/* DPLL_CTRL1 link-rate code -> port clock in kHz (skl_ddi_lcpll_get_freq: link clock x 2). 0 = not a Gen9 link rate. */
static inline uint32_t nmg9_link_rate_khz(unsigned code)
{
    switch (code & 7u) {
    case 0: return 540000;   /* 2700 */
    case 1: return 270000;   /* 1350 */
    case 2: return 162000;   /* 810  */
    case 3: return 324000;   /* 1620 */
    case 4: return 216000;   /* 1080 */
    case 5: return 432000;   /* 2160 */
    default: return 0;
    }
}

/* Port clock of the DPLL currently driving DDI port A (eDP), decoded from DPLL_CTRL1 and the DPLL_CTRL2 port select.
 * DPLL0's link-rate field is not necessarily the eDP PLL on firmware left running, so never assume DPLL0. */
static inline uint32_t nmg9_edp_link_khz(uint32_t dpll_ctrl1, uint32_t dpll_ctrl2, unsigned *pll_out, unsigned *code_out)
{
    const unsigned id = (dpll_ctrl2 & 1u) ? ((dpll_ctrl2 >> 1) & 3u) : 0u;
    const unsigned code = (dpll_ctrl1 >> (id * 6u + 1u)) & 7u;
    if (pll_out) *pll_out = id;
    if (code_out) *code_out = code;
    return nmg9_link_rate_khz(code);
}

/* Current CDCLK in kHz from CDCLK_CTL and DPLL_CTRL1 (skl_get_cdclk: the DPLL0 VCO selects whether sel 0/2 are
 * 450/337.5 MHz or the eDP 1.4 432/308.571 MHz pair). 0 when the select is unknown. */
static inline uint32_t nmg9_cdclk_khz(uint32_t cdclk_ctl, uint32_t dpll_ctrl1)
{
    const unsigned link = (dpll_ctrl1 >> 1) & 7u;
    const int vco8640 = (link == 4 || link == 5);
    switch ((cdclk_ctl >> 26) & 3u) {
    case 0: return vco8640 ? 432000u : 450000u;
    case 1: return 540000u;
    case 2: return vco8640 ? 308571u : 337500u;
    case 3: return vco8640 ? 617143u : 675000u;
    default: return 0;
    }
}

/* The eDP link M/N words for a pixel clock against the link rate already running: 8 bits per component (24 bpp).
 * Returns 0 on success, -1 when the link is not fast enough or an input is zero. */
static inline int nmg9_edp_mn(uint32_t pclk_khz, unsigned lanes, uint32_t link_khz, struct nmg9_mn *mn)
{
    if (!mn || !pclk_khz || !link_khz || !lanes || lanes > 4) return -1;
    if ((uint64_t)pclk_khz * 24ull > (uint64_t)link_khz * lanes * 8ull) return -1;
    mn->tu = 64;
    nmg9_compute_mn(&mn->data_m, &mn->data_n, pclk_khz * 24u, link_khz * lanes * 8u, 0x8000000u);
    nmg9_compute_mn(&mn->link_m, &mn->link_n, pclk_khz, link_khz, 0x80000u);
    return 0;
}

/* 1920x1080 at 60 Hz and 120 Hz using the panel's horizontal total (2080) and sync placement, with a compact vertical
 * blanking of 30 lines (10-line front porch, 10-line sync, 10-line back porch); the pixel clock is derived from those
 * totals so the refresh is exact. */
static inline int nmg9_1080p_refresh(unsigned hz, struct nmg9_timing *t)
{
    if (!t || (hz != 60 && hz != 120)) return -1;
    t->hactive = 1920; t->htotal = 2080; t->hss = 2028; t->hse = 2076;
    t->vactive = 1080; t->vtotal = 1110; t->vss = 1090; t->vse = 1100;
    t->pclk_khz = (uint32_t)(((uint64_t)t->htotal * t->vtotal * hz + 999u) / 1000u);
    return 0;
}

/* Refresh in 16.16 Hz from the exact timing totals and pixel clock. */
static inline uint32_t nmg9_refresh16(uint32_t pclk_khz, uint32_t htotal, uint32_t vtotal)
{
    const uint64_t den = (uint64_t)htotal * vtotal;
    if (!den) return 0;
    return (uint32_t)(((uint64_t)pclk_khz * 1000ull * 65536ull) / den);
}

static inline uint64_t nmg9_frame_ns(uint32_t pclk_khz, uint32_t htotal, uint32_t vtotal)
{
    const uint64_t den = (uint64_t)pclk_khz * 1000ull;
    if (!den) return 0;
    return ((uint64_t)htotal * vtotal * 1000000000ull) / den;
}

static inline int nmg9_timing_valid(const struct nmg9_timing *t)
{
    return t && t->pclk_khz && t->hactive && t->vactive &&
           t->hactive <= t->hss && t->hss < t->hse && t->hse <= t->htotal &&
           t->vactive <= t->vss && t->vss < t->vse && t->vse <= t->vtotal;
}

static inline uint32_t nmg9_htotal_reg(const struct nmg9_timing *t) { return ((uint32_t)(t->htotal - 1u) << 16) | (t->hactive - 1u); }
static inline uint32_t nmg9_hblank_reg(const struct nmg9_timing *t) { return nmg9_htotal_reg(t); }
static inline uint32_t nmg9_hsync_reg(const struct nmg9_timing *t)  { return ((uint32_t)(t->hse - 1u) << 16) | (t->hss - 1u); }
static inline uint32_t nmg9_vtotal_reg(const struct nmg9_timing *t) { return ((uint32_t)(t->vtotal - 1u) << 16) | (t->vactive - 1u); }
static inline uint32_t nmg9_vblank_reg(const struct nmg9_timing *t) { return nmg9_vtotal_reg(t); }
static inline uint32_t nmg9_vsync_reg(const struct nmg9_timing *t)  { return ((uint32_t)(t->vse - 1u) << 16) | (t->vss - 1u); }
static inline uint32_t nmg9_data_m1_reg(const struct nmg9_mn *mn)   { return ((mn->tu - 1u) << 25) | mn->data_m; }

#endif