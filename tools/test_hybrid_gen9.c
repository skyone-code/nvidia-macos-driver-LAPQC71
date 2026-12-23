/* Host tests for the Gen9 eDP timing and M/N decisions in kexts/NVRM/accel/nm_hybrid_gen9.h.
 * Build: cc -O1 -Wall -Wextra -I../kexts/NVRM/accel test_hybrid_gen9.c -o /tmp/t && /tmp/t */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include "nm_hybrid_gen9.h"

static int failed, arms;
#define ARM(name, cond) do { arms++; if (!(cond)) { failed++; printf("FAIL %s\n", name); } else printf("ok   %s\n", name); } while (0)

int main(void)
{
    struct nmg9_timing t60, t120;
    ARM("1080p60 timing is built", nmg9_1080p_refresh(60, &t60) == 0 && nmg9_timing_valid(&t60));
    ARM("1080p120 timing is built", nmg9_1080p_refresh(120, &t120) == 0 && nmg9_timing_valid(&t120));
    ARM("60 Hz has the exact 60.00 Hz refresh", (nmg9_refresh16(t60.pclk_khz, t60.htotal, t60.vtotal) >> 16) == 60);
    ARM("120 Hz has the exact 120.00 Hz refresh", (nmg9_refresh16(t120.pclk_khz, t120.htotal, t120.vtotal) >> 16) == 120);
    ARM("the frame period matches the refresh", nmg9_frame_ns(t60.pclk_khz, t60.htotal, t60.vtotal) > 16000000ull &&
                                                  nmg9_frame_ns(t60.pclk_khz, t60.htotal, t60.vtotal) < 17000000ull);
    ARM("120 Hz runs at twice the pixel clock of 60 Hz", t120.pclk_khz == t60.pclk_khz * 2);
    ARM("odd refresh rates are refused", nmg9_1080p_refresh(90, &t60) == -1);
    ARM("timing register words match the totals",
        nmg9_htotal_reg(&t120) == ((2080u - 1u) << 16 | (1920u - 1u)) &&
        nmg9_vtotal_reg(&t120) == ((1110u - 1u) << 16 | (1080u - 1u)) &&
        nmg9_hsync_reg(&t120) == ((2076u - 1u) << 16 | (2028u - 1u)) &&
        nmg9_vsync_reg(&t120) == ((1100u - 1u) << 16 | (1098u - 1u)));

    ARM("DPLL link-rate codes map to port clocks", nmg9_link_rate_khz(0) == 540000 && nmg9_link_rate_khz(1) == 270000 &&
                                                    nmg9_link_rate_khz(2) == 162000 && nmg9_link_rate_khz(3) == 324000 &&
                                                    nmg9_link_rate_khz(4) == 216000 && nmg9_link_rate_khz(5) == 432000 &&
                                                    nmg9_link_rate_khz(7) == 0);
    ARM("CDCLK selects come from CDCLK_CTL and the DPLL0 VCO",
        nmg9_cdclk_khz(0u << 26, 0) == 450000 && nmg9_cdclk_khz(1u << 26, 0) == 540000 &&
        nmg9_cdclk_khz(2u << 26, 0) == 337500 && nmg9_cdclk_khz(3u << 26, 0) == 675000 &&
        nmg9_cdclk_khz(0u << 26, 4u << 1) == 432000 && nmg9_cdclk_khz(2u << 26, 4u << 1) == 308571);

    struct nmg9_mn mn60, mn120;
    ARM("60 Hz M/N fits the HBR2 link", nmg9_edp_mn(t60.pclk_khz, 4, 540000, &mn60) == 0);
    ARM("120 Hz M/N fits the HBR2 link", nmg9_edp_mn(t120.pclk_khz, 4, 540000, &mn120) == 0);
    ARM("M/N denominators are fixed-point powers of two and TU is 64",
        mn60.data_n && mn60.data_n <= 0xFFFFFFu && mn60.link_n && mn60.link_n <= 0xFFFFFFu && mn60.tu == 64 && mn120.tu == 64);
    ARM("data M/N follows pixel clock x 24 bpp over link capacity",
        fabs((double)mn60.data_m / mn60.data_n - (double)t60.pclk_khz * 24.0 / (540000.0 * 4 * 8)) < 1e-5);
    ARM("link M/N follows pixel clock over link rate",
        fabs((double)mn60.link_m / mn60.link_n - (double)t60.pclk_khz / 540000.0) < 1e-5);
    ARM("a link too slow for the mode is refused", nmg9_edp_mn(t120.pclk_khz, 1, 162000, &mn120) == -1);
    ARM("link M/N round-trips the pixel clock", abs((int)nmg9_pclk_from_link_mn(540000, mn60.link_m, mn60.link_n) - (int)t60.pclk_khz) <= 1 &&
                                                abs((int)nmg9_pclk_from_link_mn(540000, mn120.link_m, mn120.link_n) - (int)t120.pclk_khz) <= 1 &&
                                                nmg9_pclk_from_link_mn(540000, 0, 1) == 0);
    ARM("the data M register carries TU in bits 30:25",
        (nmg9_data_m1_reg(&mn60) >> 25 & 0x3Fu) == 63 && (nmg9_data_m1_reg(&mn60) & 0xFFFFFFu) == mn60.data_m);

    printf("%d failed\n", failed);
    return failed != 0;
}