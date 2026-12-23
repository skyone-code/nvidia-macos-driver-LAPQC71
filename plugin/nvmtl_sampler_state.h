/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#ifndef NVMTL_SAMPLER_STATE_H
#define NVMTL_SAMPLER_STATE_H
#include <math.h>
#include <string.h>
#include "nvmtl_sampler_desc.h"
/* anisotropy_override: -1 = application's value, 0 = off, 2/4/8/16 = forced level.
   filter_override: 0 = application, 1 = nearest, 2 = bilinear, 3 = trilinear (nvmtl_3d_overrides.h). */
typedef struct { int anisotropy, mirror_clamp; float max_anisotropy; int anisotropy_override, filter_override; } nvmtl_sampler_caps;
static inline int nvmtl_sampler_address(uint32_t mode, int mirror, VkSamplerAddressMode *out)
{
    switch (mode) {
    case 0: *out = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; break;
    case 1: if (!mirror) return -1; *out = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE; break;
    case 2: *out = VK_SAMPLER_ADDRESS_MODE_REPEAT; break;
    case 3: *out = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; break;
    case 4: case 5: *out = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; break;
    default: return -1;
    }
    return 0;
}
static inline int nvmtl_sampler_info(const nvmtl_sampler_desc *d,
                                    const nvmtl_sampler_caps *caps, VkSamplerCreateInfo *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof *out);
    if (!d || !caps || d->min_filter > 1 || d->mag_filter > 1 || d->mip_filter > 2 ||
        d->compare_function > 7 || d->border_color > 2 || d->max_anisotropy < 1 ||
        d->max_anisotropy > 16 || !isfinite(d->lod_min) || !isfinite(d->lod_max) ||
        d->lod_max < d->lod_min) return -1;
    VkSamplerCreateInfo s = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    uint32_t minf = d->min_filter, magf = d->mag_filter, mipf = d->mip_filter;
    if (caps->filter_override == 1) { minf = magf = 0; mipf = 0; }
    else if (caps->filter_override == 2) { minf = magf = 1; mipf = 0; }
    else if (caps->filter_override == 3) { minf = magf = 1; mipf = 2; }
    s.minFilter = minf ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    s.magFilter = magf ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    s.mipmapMode = mipf == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (nvmtl_sampler_address(d->address_s, caps->mirror_clamp, &s.addressModeU) ||
        nvmtl_sampler_address(d->address_t, caps->mirror_clamp, &s.addressModeV) ||
        nvmtl_sampler_address(d->address_r, caps->mirror_clamp, &s.addressModeW)) return -1;
    int zero = d->address_s == 4 || d->address_t == 4 || d->address_r == 4;
    int border = d->address_s == 5 || d->address_t == 5 || d->address_r == 5;

    if (zero && border && d->border_color != 0) return -1;
    s.borderColor = zero || d->border_color == 0 ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK :
                    d->border_color == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    /* Metal takes any lodMinClamp; a negative one means "no lower clamp" (Blender 4.2 sets -1000 on every sampler).
       WAS refused - every Blender sampler failed and the UI drew without them. LOD 0 is the same floor in Vulkan. */
    s.minLod = d->lod_min < 0 ? 0.0f : d->lod_min; s.maxLod = d->lod_max < s.minLod ? s.minLod : d->lod_max;
    if (mipf == 0) {
        s.minLod = 0; s.maxLod = minf == magf ? 0 : 0.25f;
    }
    s.compareEnable = d->compare_function != 0;

    s.compareOp = (VkCompareOp)d->compare_function;
    s.maxAnisotropy = 1.0f;
    const int ao = caps->anisotropy_override;
    if (ao >= 0) {
        /* Nearest filtering overrides anisotropy; otherwise an explicit level is clamped to what the device offers. */
        if (ao <= 1 || caps->filter_override == 1 || !caps->anisotropy || !isfinite(caps->max_anisotropy) || caps->max_anisotropy < 2.0f) {
            s.anisotropyEnable = VK_FALSE; s.maxAnisotropy = 1.0f;
        } else {
            float want = (float)ao; if (want > 16.0f) want = 16.0f; if (want > caps->max_anisotropy) want = caps->max_anisotropy;
            s.anisotropyEnable = VK_TRUE; s.maxAnisotropy = want;
        }
    } else if (d->max_anisotropy > 1) {
        if (!caps->anisotropy || !isfinite(caps->max_anisotropy) ||
            caps->max_anisotropy < (float)d->max_anisotropy) return -1;
        s.anisotropyEnable = VK_TRUE; s.maxAnisotropy = (float)d->max_anisotropy;
        if (caps->filter_override == 1) { s.anisotropyEnable = VK_FALSE; s.maxAnisotropy = 1.0f; }
    }
    s.unnormalizedCoordinates = VK_FALSE;
    *out = s; return 0;
}
#endif
