#ifndef NVK_CUDNN_CONV_IGEMM_ABI_H
#define NVK_CUDNN_CONV_IGEMM_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Compact NCHW parameters shared by the fused implicit-GEMM kernels added for
 * f16/bf16 and grouped inference.  One struct is used by 1D and 2D kernels;
 * 1D callers set h/fh/out_h to 1 and stride_h/pad_h to 0/1 as appropriate. */
typedef struct nvk_conv_igemm_fwd_params {
    uint64_t x;
    uint64_t w;
    uint64_t y;
    int32_t n;
    int32_t c;
    int32_t h;
    int32_t width;
    int32_t k;
    int32_t fh;
    int32_t fw;
    int32_t out_h;
    int32_t out_w;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t dilation_h;
    int32_t dilation_w;
    float alpha;
    float beta;
} nvk_conv_igemm_fwd_params;

typedef struct nvk_conv_igemm_dx_params {
    uint64_t dy;
    uint64_t w;
    uint64_t dx;
    int32_t n;
    int32_t dy_c;
    int32_t dx_c;
    int32_t dy_h;
    int32_t dy_w;
    int32_t dx_h;
    int32_t dx_w;
    int32_t fh;
    int32_t fw;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t dilation_h;
    int32_t dilation_w;
    float alpha;
    float beta;
} nvk_conv_igemm_dx_params;

typedef struct nvk_conv_dw_params {
    uint64_t x;
    uint64_t w;
    uint64_t y;
    int32_t n;
    int32_t c;
    int32_t h;
    int32_t width;
    int32_t k;
    int32_t fh;
    int32_t fw;
    int32_t out_h;
    int32_t out_w;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t dilation_h;
    int32_t dilation_w;
    int32_t groups;
    float alpha;
    float beta;
} nvk_conv_dw_params;

typedef struct nvk_conv_igemm_bwd_params {
    uint64_t x;      /* forward input activation */
    uint64_t dy;     /* output gradient */
    uint64_t dw;     /* filter gradient output */
    int32_t n;
    int32_t c;
    int32_t h;
    int32_t width;
    int32_t k;
    int32_t fh;
    int32_t fw;
    int32_t out_h;
    int32_t out_w;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t dilation_h;
    int32_t dilation_w;
    int32_t groups;
    float alpha;
    float beta;
} nvk_conv_igemm_bwd_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_conv_igemm_fwd_params) == 96, "igemm fwd ABI");
static_assert(sizeof(nvk_conv_igemm_dx_params) == 96, "igemm dx ABI");
static_assert(sizeof(nvk_conv_dw_params) == 96, "grouped conv ABI");
static_assert(sizeof(nvk_conv_igemm_bwd_params) == 96, "igemm bwd ABI");
#else
_Static_assert(sizeof(nvk_conv_igemm_fwd_params) == 96, "igemm fwd ABI");
_Static_assert(sizeof(nvk_conv_igemm_dx_params) == 96, "igemm dx ABI");
_Static_assert(sizeof(nvk_conv_dw_params) == 96, "grouped conv ABI");
_Static_assert(sizeof(nvk_conv_igemm_bwd_params) == 96, "igemm bwd ABI");
#endif

#endif