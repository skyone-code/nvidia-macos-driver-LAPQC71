/* test_3d_overrides.c - control-panel 3D overrides: setting text and the sampler state they produce.
   cc -I plugin -I <vulkan headers> tools/test_3d_overrides.c -o /tmp/test_3d_overrides && /tmp/test_3d_overrides
   Exit status 0 when every arm holds. */
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nvmtl_3d_overrides.h"
#include "nvmtl_sampler_state.h"
static int fails;
static void arm(const char *what, int ok) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); if (!ok) fails++; }
static nvmtl_sampler_desc desc(uint32_t aniso)
{
    nvmtl_sampler_desc d = {0};
    d.min_filter = 1; d.mag_filter = 1; d.mip_filter = 2;
    d.address_s = d.address_t = d.address_r = 2; d.max_anisotropy = aniso;
    d.lod_min = 0; d.lod_max = 16;
    return d;
}
int main(void)
{
    arm("anisotropy accepts app, off and 2x..16x, and ignores unknown text",
        nvmtl_aniso_override(NULL) == -1 && nvmtl_aniso_override("app") == -1 && nvmtl_aniso_override("off") == 0
        && nvmtl_aniso_override("2x") == 2 && nvmtl_aniso_override("4") == 4 && nvmtl_aniso_override("8X") == 8
        && nvmtl_aniso_override("16") == 16 && nvmtl_aniso_override("32x") == -1 && nvmtl_aniso_override("") == -1);
    arm("texture filter accepts app, nearest, bilinear and trilinear",
        nvmtl_filter_override("app") == NVMTL_FILTER_APP && nvmtl_filter_override("nearest") == NVMTL_FILTER_NEAREST
        && nvmtl_filter_override("bilinear") == NVMTL_FILTER_BILINEAR && nvmtl_filter_override("Trilinear") == NVMTL_FILTER_TRILINEAR
        && nvmtl_filter_override("bogus") == NVMTL_FILTER_APP);
    arm("vsync takes app/on/off only; AA takes off only", nvmtl_vsync_override("on") == 1 && nvmtl_vsync_override("off") == 0
        && nvmtl_vsync_override("app") == -1 && nvmtl_vsync_override("bogus") == -1
        && nvmtl_aa_override("off") == 1 && nvmtl_aa_override("app") == 0 && nvmtl_aa_override("bogus") == 0);

    nvmtl_sampler_caps base = { 1, 1, 16.0f, -1, NVMTL_FILTER_APP };
    VkSamplerCreateInfo s; nvmtl_sampler_desc d = desc(8);
    arm("with app overrides the sampler keeps the application's 8x anisotropy",
        nvmtl_sampler_info(&d, &base, &s) == 0 && s.anisotropyEnable && s.maxAnisotropy == 8.0f
        && s.minFilter == VK_FILTER_LINEAR && s.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR);
    nvmtl_sampler_caps off = { 1, 1, 16.0f, 0, NVMTL_FILTER_APP };
    arm("anisotropy off clears it even when the application asked for 8x",
        nvmtl_sampler_info(&d, &off, &s) == 0 && !s.anisotropyEnable && s.maxAnisotropy == 1.0f);
    nvmtl_sampler_caps force = { 1, 1, 8.0f, 16, NVMTL_FILTER_APP };
    arm("a forced 16x is clamped to the device maximum 8x",
        nvmtl_sampler_info(&d, &force, &s) == 0 && s.anisotropyEnable && s.maxAnisotropy == 8.0f);
    nvmtl_sampler_caps nocap = { 0, 1, 1.0f, 16, NVMTL_FILTER_APP };
    arm("a forced anisotropy on a device without the feature is dropped, not refused",
        nvmtl_sampler_info(&d, &nocap, &s) == 0 && !s.anisotropyEnable);
    nvmtl_sampler_caps nearest = { 1, 1, 16.0f, -1, NVMTL_FILTER_NEAREST };
    arm("nearest filtering overrides min/mag/mip and turns the application's anisotropy off",
        nvmtl_sampler_info(&d, &nearest, &s) == 0 && s.minFilter == VK_FILTER_NEAREST && s.magFilter == VK_FILTER_NEAREST
        && s.mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST && !s.anisotropyEnable);
    nvmtl_sampler_caps bilin = { 1, 1, 16.0f, -1, NVMTL_FILTER_BILINEAR };
    arm("bilinear filtering forces linear min/mag without linear mip filtering",
        nvmtl_sampler_info(&d, &bilin, &s) == 0 && s.minFilter == VK_FILTER_LINEAR && s.magFilter == VK_FILTER_LINEAR
        && s.mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST && s.maxLod <= 0.25f);
    nvmtl_sampler_caps tri = { 1, 1, 16.0f, -1, NVMTL_FILTER_TRILINEAR };
    arm("trilinear filtering forces linear mip filtering",
        nvmtl_sampler_info(&d, &tri, &s) == 0 && s.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR && s.maxLod == 16.0f);
    nvmtl_sampler_caps forced_nearest = { 1, 1, 16.0f, 8, NVMTL_FILTER_NEAREST };
    arm("nearest filtering wins over a forced anisotropy level",
        nvmtl_sampler_info(&d, &forced_nearest, &s) == 0 && !s.anisotropyEnable && s.minFilter == VK_FILTER_NEAREST);
    nvmtl_sampler_desc bad = desc(17);
    arm("an invalid application anisotropy (17x) is still refused", nvmtl_sampler_info(&bad, &force, &s) != 0);
    printf(fails ? "FAILED %d\n" : "PASS all arms\n", fails);
    return fails != 0;
}
