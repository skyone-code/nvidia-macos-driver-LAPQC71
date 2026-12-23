/* Single-Mac HEVC 4:4:4 round trip through the installed libnvencvt and Apple's decoder.
 *
 * Encodes deterministic 4:4:4 test frames (8-bit Main 4:4:4 and 10-bit Main 4:4:4 10) with
 * NVEncVT registered in-process, parses the SPS to check chroma_format_idc/bit depth, then
 * decodes the produced sample buffers locally and compares the decoded Y/Cb/Cr planes with
 * the source. No second Mac or Screen Sharing peer is involved.
 *
 * usage: vt_hevc444_probe [--enable-444] [--off-check] [--size WxH] [libnvencvt.dylib]
 *   --enable-444  exports NVMTL_NVENC_HEVC_444=1 (the library defaults to on)
 *   --off-check   exports NVMTL_NVENC_HEVC_444=0 and checks that the 4:4:4 profile is refused
 */
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_FRAMES 12
static int gW = 640, gH = 360;
static int gFrames = 6;

typedef struct {
    int nsamples, errors;
    CMSampleBufferRef samples[MAX_FRAMES];
} EncCtx;

typedef struct {
    int got, errors;
    CVPixelBufferRef frames[MAX_FRAMES];
    CMTime pts[MAX_FRAMES];
} DecCtx;

typedef struct {
    int ok;
    int profile_idc, tier, level_idc;
    uint32_t compat;
    int chroma_format_idc, separate_colour_plane;
    int width, height, coded_width, coded_height;
    int crop_left, crop_right, crop_top, crop_bottom;
    int bit_depth_luma_minus8, bit_depth_chroma_minus8;
} SpsInfo;

static void fcc(OSType pf, char out[5])
{
    OSType be = CFSwapInt32HostToBig(pf);
    memcpy(out, &be, 4);
    out[4] = 0;
}

static void enc_cb(void *refCon, void *src, OSStatus st, VTEncodeInfoFlags info, CMSampleBufferRef sb)
{
    EncCtx *c = (EncCtx *)refCon;
    (void)src;
    (void)info;
    if (st || !sb) {
        c->errors++;
        return;
    }
    if (c->nsamples < MAX_FRAMES) c->samples[c->nsamples++] = (CMSampleBufferRef)CFRetain(sb);
}

static void dec_cb(void *refCon, void *src, OSStatus st, VTDecodeInfoFlags info, CVImageBufferRef img,
                   CMTime pts, CMTime dur)
{
    DecCtx *d = (DecCtx *)refCon;
    (void)src;
    (void)info;
    (void)pts;
    (void)dur;
    if (st || !img) {
        d->errors++;
        return;
    }
    if (d->got < MAX_FRAMES) {
        d->pts[d->got] = pts;
        d->frames[d->got++] = CVPixelBufferRetain((CVPixelBufferRef)img);
    }
}

static uint32_t mix(uint32_t x, uint32_t y, uint32_t f)
{
    uint32_t a = x * 0x9e3779b1u ^ y * 0x85ebca6bu ^ f * 0xc2b2ae35u;
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    return a;
}

static CVPixelBufferRef make_frame(int ten, int w, int h, int idx)
{
    OSType pf = ten ? kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange
                    : kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange;
    NSDictionary *attrs = @{ (__bridge id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, w, h, pf, (__bridge CFDictionaryRef)attrs, &pb);
    if (r != kCVReturnSuccess || !pb) {
        printf("CVPixelBufferCreate failed (%d)\n", (int)r);
        return NULL;
    }
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *yp = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    uint8_t *uvp = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    size_t uvs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t a = mix((uint32_t)x, (uint32_t)y, (uint32_t)idx);
            if (!ten) {
                uint8_t Y = (uint8_t)(16 + (a % 220));                              /* 16..235 */
                uint8_t Cb = (uint8_t)(16 + (((a >> 8) + ((x & 1) ? 127 : 0)) % 225)); /* 16..240 */
                uint8_t Cr = (uint8_t)(16 + (((a >> 16) + ((y & 1) ? 127 : 0)) % 225));
                yp[(size_t)y * ys + (size_t)x] = Y;
                uint8_t *p = uvp + (size_t)y * uvs + (size_t)x * 2;
                p[0] = Cb;
                p[1] = Cr;
            } else {
                uint16_t Y = (uint16_t)((64 + (a % 877)) << 6);                    /* 64..940 in 10 bits */
                uint16_t Cb = (uint16_t)((64 + (((a >> 8) + ((x & 1) ? 511 : 0)) % 897)) << 6);
                uint16_t Cr = (uint16_t)((64 + (((a >> 16) + ((y & 1) ? 511 : 0)) % 897)) << 6);
                ((uint16_t *)(yp + (size_t)y * ys))[x] = Y;
                uint16_t *p = (uint16_t *)(uvp + (size_t)y * uvs + (size_t)x * 4);
                p[0] = Cb;
                p[1] = Cr;
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static void print_profile(VTSessionRef sess)
{
    CFTypeRef v = NULL;
    OSStatus st = VTSessionCopyProperty(sess, kVTCompressionPropertyKey_ProfileLevel, kCFAllocatorDefault, &v);
    char buf[128] = "?";
    if (st == noErr && v && CFGetTypeID(v) == CFStringGetTypeID())
        CFStringGetCString((CFStringRef)v, buf, sizeof buf, kCFStringEncodingUTF8);
    printf("  ProfileLevel readback: %s (status %d)\n", buf, (int)st);
    if (v) CFRelease(v);
}

typedef struct { const uint8_t *p; size_t nbits, pos; } BR;

static int br_bit(BR *b)
{
    if (b->pos >= b->nbits) return 0;
    int v = (b->p[b->pos >> 3] >> (7 - (b->pos & 7))) & 1;
    b->pos++;
    return v;
}

static uint32_t br_u(BR *b, int n)
{
    uint32_t v = 0;
    for (int i = 0; i < n; i++) v = (v << 1) | (uint32_t)br_bit(b);
    return v;
}

static uint32_t br_ue(BR *b)
{
    int zeros = 0;
    while (b->pos < b->nbits && !br_bit(b) && zeros < 32) zeros++;
    if (zeros == 0) return 0;
    return ((1u << zeros) - 1u) + br_u(b, zeros);
}

static uint8_t *strip_epb(const uint8_t *src, size_t n, size_t *outn)
{
    uint8_t *out = malloc(n);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < n; i++) {
        if (i + 2 < n && src[i] == 0 && src[i + 1] == 0 && src[i + 2] == 3) {
            out[j++] = 0;
            out[j++] = 0;
            i += 2; /* skip the 0x03 byte; the loop advances past it */
        } else {
            out[j++] = src[i];
        }
    }
    *outn = j;
    return out;
}

static SpsInfo parse_sps(const uint8_t *nal, size_t n)
{
    SpsInfo s;
    memset(&s, 0, sizeof s);
    size_t rn = 0;
    uint8_t *rbsp = strip_epb(nal, n, &rn);
    if (!rbsp || rn < 4 + 2) {
        if (rbsp) free(rbsp);
        return s;
    }
    /* 2-byte NAL header, then the SPS RBSP */
    BR b = { .p = rbsp + 2, .nbits = (rn - 2) * 8, .pos = 0 };
    (void)br_u(&b, 4);                      /* sps_video_parameter_set_id */
    int max_sub_minus1 = (int)br_u(&b, 3);  /* sps_max_sub_layers_minus1 */
    (void)br_u(&b, 1);                      /* sps_temporal_id_nesting_flag */
    (void)br_u(&b, 2);                      /* general_profile_space */
    s.tier = (int)br_u(&b, 1);
    s.profile_idc = (int)br_u(&b, 5);
    s.compat = br_u(&b, 32);
    for (int i = 0; i < 6; i++) (void)br_u(&b, 8); /* general constraint flags */
    s.level_idc = (int)br_u(&b, 8);
    int sub_prof[8] = {0}, sub_lev[8] = {0};
    for (int i = 0; i < max_sub_minus1; i++) {
        sub_prof[i] = (int)br_u(&b, 1);
        sub_lev[i] = (int)br_u(&b, 1);
    }
    if (max_sub_minus1 > 0)
        for (int i = max_sub_minus1; i < 8; i++) (void)br_u(&b, 2);
    for (int i = 0; i < max_sub_minus1; i++) {
        if (sub_prof[i]) for (int k = 0; k < 88; k++) (void)br_u(&b, 1);
        if (sub_lev[i]) (void)br_u(&b, 8);
    }
    (void)br_ue(&b);                        /* sps_seq_parameter_set_id */
    s.chroma_format_idc = (int)br_ue(&b);
    if (s.chroma_format_idc == 3) s.separate_colour_plane = (int)br_u(&b, 1);
    s.coded_width = s.width = (int)br_ue(&b);
    s.coded_height = s.height = (int)br_ue(&b);
    int conf = (int)br_u(&b, 1);
    if (conf) {
        s.crop_left = (int)br_ue(&b);
        s.crop_right = (int)br_ue(&b);
        s.crop_top = (int)br_ue(&b);
        s.crop_bottom = (int)br_ue(&b);
        int sw = (s.chroma_format_idc == 1 || s.chroma_format_idc == 2) ? 2 : 1;
        int sh = (s.chroma_format_idc == 1) ? 2 : 1;
        s.width = s.coded_width - (s.crop_left + s.crop_right) * sw;
        s.height = s.coded_height - (s.crop_top + s.crop_bottom) * sh;
    }
    s.bit_depth_luma_minus8 = (int)br_ue(&b);
    s.bit_depth_chroma_minus8 = (int)br_ue(&b);
    s.ok = b.pos <= b.nbits;
    free(rbsp);
    return s;
}

static int inspect_format(CMVideoFormatDescriptionRef fmt, int ten)
{
    size_t count = 0;
    CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, 0, NULL, NULL, &count, NULL);
    printf("  format description: %zu parameter sets, %dx%d\n", count,
           (int)CMVideoFormatDescriptionGetDimensions(fmt).width,
           (int)CMVideoFormatDescriptionGetDimensions(fmt).height);
    CFDictionaryRef ext = CMFormatDescriptionGetExtensions(fmt);
    if (ext) {
        CFStringRef ds = CFCopyDescription(ext);
        char buf[1024] = "";
        if (ds) {
            CFStringGetCString(ds, buf, sizeof buf, kCFStringEncodingUTF8);
            CFRelease(ds);
        }
        printf("  format extensions: %.700s\n", buf);
    }
    SpsInfo sps;
    memset(&sps, 0, sizeof sps);
    int found = 0;
    for (size_t i = 0; i < count; i++) {
        const uint8_t *ptr = NULL;
        size_t len = 0;
        size_t c2 = 0;
        int nalHdrLen = 0;
        if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, i, &ptr, &len, &c2, &nalHdrLen) != noErr || !ptr || len < 2) continue;
        uint32_t nalType = (ptr[0] >> 1) & 0x3f;
        if (nalType == 33) {
            sps = parse_sps(ptr, len);
            found = sps.ok;
            printf("  SPS: profile_idc=%d tier=%d level=%d compat=0x%08x chroma_format_idc=%d separate=%d coded %dx%d crop %d/%d/%d/%d visible %dx%d bitdepth=%d/%d\n",
                   sps.profile_idc, sps.tier, sps.level_idc, sps.compat, sps.chroma_format_idc,
                   sps.separate_colour_plane, sps.coded_width, sps.coded_height,
                   sps.crop_left, sps.crop_right, sps.crop_top, sps.crop_bottom, sps.width, sps.height,
                   8 + sps.bit_depth_luma_minus8, 8 + sps.bit_depth_chroma_minus8);
            break;
        }
    }
    if (!found) {
        printf("  FAIL: no parseable SPS in format description\n");
        return 1;
    }
    int fails = 0;
    if (sps.chroma_format_idc != 3) { printf("  FAIL: SPS chroma_format_idc=%d, want 3\n", sps.chroma_format_idc); fails++; }
    if (sps.separate_colour_plane != 0) { printf("  FAIL: separate_colour_plane_flag=%d\n", sps.separate_colour_plane); fails++; }
    if (sps.bit_depth_luma_minus8 != (ten ? 2 : 0) || sps.bit_depth_chroma_minus8 != (ten ? 2 : 0)) {
        printf("  FAIL: SPS bit depth %d/%d, want %d/%d\n", 8 + sps.bit_depth_luma_minus8,
               8 + sps.bit_depth_chroma_minus8, ten ? 10 : 8, ten ? 10 : 8);
        fails++;
    }
    if (sps.width != gW || sps.height != gH) { printf("  FAIL: SPS size %dx%d\n", sps.width, sps.height); fails++; }
    if (sps.profile_idc != 4 && !(sps.compat & (1u << 3)) && !(sps.compat & (1u << 4))) {
        /* HEVC Rext is profile_idc 4; some encoders signal the analogous compatibility flag instead */
        printf("  note: profile_idc=%d compat=0x%08x (HEVC Rext is normally profile_idc 4)\n", sps.profile_idc, sps.compat);
    }
    return fails;
}

static int is444_8(OSType pf)
{
    return pf == kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange || pf == kCVPixelFormatType_444YpCbCr8BiPlanarFullRange;
}
static int is444_10(OSType pf)
{
    return pf == kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange || pf == kCVPixelFormatType_444YpCbCr10BiPlanarFullRange;
}

static double psnr(double sse, long n, double peak)
{
    if (n <= 0) return 0;
    double mse = sse / (double)n;
    if (mse <= 1e-12) return 99.0;
    return 10.0 * log10((peak * peak) / mse);
}

static int compare_frame(CVPixelBufferRef src, CVPixelBufferRef dec, int ten, int idx, double *py, double *pcb, double *pcr)
{
    size_t w = (size_t)gW, h = (size_t)gH;
    if (CVPixelBufferGetWidth(dec) != w || CVPixelBufferGetHeight(dec) != h) {
        printf("    frame %d FAIL: decoded size %zux%zu\n", idx, CVPixelBufferGetWidth(dec), CVPixelBufferGetHeight(dec));
        return 1;
    }
    OSType pf = CVPixelBufferGetPixelFormatType(dec);
    if ((!ten && !is444_8(pf)) || (ten && !is444_10(pf))) {
        char s[5];
        fcc(pf, s);
        printf("    frame %d FAIL: decoded pixel format %.4s is not 4:4:4 %d-bit\n", idx, s, ten ? 10 : 8);
        return 1;
    }
    if (CVPixelBufferGetPlaneCount(dec) != 2) {
        printf("    frame %d FAIL: decoded planes=%zu\n", idx, CVPixelBufferGetPlaneCount(dec));
        return 1;
    }
    CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferLockBaseAddress(dec, kCVPixelBufferLock_ReadOnly);
    const uint8_t *sy = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(src, 0);
    const uint8_t *suv = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(src, 1);
    const uint8_t *dy = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(dec, 0);
    const uint8_t *duv = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(dec, 1);
    size_t sys = CVPixelBufferGetBytesPerRowOfPlane(src, 0), suvs = CVPixelBufferGetBytesPerRowOfPlane(src, 1);
    size_t dys = CVPixelBufferGetBytesPerRowOfPlane(dec, 0), duvs = CVPixelBufferGetBytesPerRowOfPlane(dec, 1);
    double sey = 0, secb = 0, secr = 0;
    if (!ten) {
        for (size_t y = 0; y < h; y++) {
            const uint8_t *syr = sy + y * sys, *dyr = dy + y * dys;
            const uint8_t *sur = suv + y * suvs, *dur = duv + y * duvs;
            for (size_t x = 0; x < w; x++) {
                double a = (double)syr[x] - (double)dyr[x];
                double b = (double)sur[x * 2] - (double)dur[x * 2];
                double c = (double)sur[x * 2 + 1] - (double)dur[x * 2 + 1];
                sey += a * a; secb += b * b; secr += c * c;
            }
        }
        *py = psnr(sey, (long)(w * h), 255.0);
        *pcb = psnr(secb, (long)(w * h), 255.0);
        *pcr = psnr(secr, (long)(w * h), 255.0);
    } else {
        for (size_t y = 0; y < h; y++) {
            const uint16_t *syr = (const uint16_t *)(sy + y * sys);
            const uint16_t *dyr = (const uint16_t *)(dy + y * dys);
            const uint16_t *sur = (const uint16_t *)(suv + y * suvs);
            const uint16_t *dur = (const uint16_t *)(duv + y * duvs);
            for (size_t x = 0; x < w; x++) {
                double a = (double)(syr[x] >> 6) - (double)(dyr[x] >> 6);
                double b = (double)(sur[x * 2] >> 6) - (double)(dur[x * 2] >> 6);
                double c = (double)(sur[x * 2 + 1] >> 6) - (double)(dur[x * 2 + 1] >> 6);
                sey += a * a; secb += b * b; secr += c * c;
            }
        }
        *py = psnr(sey, (long)(w * h), 1023.0);
        *pcb = psnr(secb, (long)(w * h), 1023.0);
        *pcr = psnr(secr, (long)(w * h), 1023.0);
    }
    CVPixelBufferUnlockBaseAddress(dec, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    return 0;
}

static int run_mode(int ten)
{
    printf("=== HEVC Main 4:4:4%s ===\n", ten ? " 10" : "");
    OSType inpf = ten ? kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange
                      : kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange;
    CFStringRef profile = ten ? CFSTR("HEVC_Main44410_AutoLevel") : CFSTR("HEVC_Main444_AutoLevel");
    NSDictionary *spec = @{
        (__bridge id)kVTVideoEncoderSpecification_EncoderID: @"org.nvenc.videoencoder.hevc",
        (__bridge id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES,
        (__bridge id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES,
    };
    NSDictionary *srcattrs = @{
        (__bridge id)kCVPixelBufferPixelFormatTypeKey: @(inpf),
        (__bridge id)kCVPixelBufferWidthKey: @(gW),
        (__bridge id)kCVPixelBufferHeightKey: @(gH),
    };
    EncCtx ec;
    memset(&ec, 0, sizeof ec);
    VTCompressionSessionRef sess = NULL;
    OSStatus st = VTCompressionSessionCreate(kCFAllocatorDefault, gW, gH, kCMVideoCodecType_HEVC,
                                             (__bridge CFDictionaryRef)spec, (__bridge CFDictionaryRef)srcattrs,
                                             NULL, enc_cb, &ec, &sess);
    printf("  encoder create: %d\n", (int)st);
    if (st || !sess) return 1;

    OSStatus p1 = VTSessionSetProperty(sess, kVTCompressionPropertyKey_ProfileLevel, profile);
    printf("  set ProfileLevel %s -> %d\n", ten ? "HEVC_Main44410_AutoLevel" : "HEVC_Main444_AutoLevel", (int)p1);
    if (p1 == kVTPropertyNotSupportedErr) {
        printf("  4:4:4 profile is not offered (expected when NVMTL_NVENC_HEVC_444 is off)\n");
        VTCompressionSessionInvalidate(sess); CFRelease(sess);
        return 2;
    }
    print_profile(sess);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_MaxKeyFrameInterval, (__bridge CFTypeRef)@(30));
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_ExpectedFrameRate, (__bridge CFTypeRef)@(30));
    /* Constant-QP mode: leave AverageBitRate unset so the CBR/VBV rate control cannot starve the noise test frames.
     * 0.9 gives a 1080p 4:4:4 noise IDR large enough to exercise the 4:4:4 bitstream buffer. */
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_Quality, (__bridge CFTypeRef)@(0.9));
    VTCompressionSessionPrepareToEncodeFrames(sess);

    CVPixelBufferRef inputs[MAX_FRAMES] = {0};
    for (int i = 0; i < gFrames; i++) {
        inputs[i] = make_frame(ten, gW, gH, i);
        if (!inputs[i]) { printf("  FAIL: could not create input frame %d\n", i); return 1; }
        CMTime ts = CMTimeMake(i, 30), dur = CMTimeMake(1, 30);
        VTEncodeInfoFlags flags;
        st = VTCompressionSessionEncodeFrame(sess, inputs[i], ts, dur, NULL, NULL, &flags);
        if (st) { printf("  FAIL: encode frame %d -> %d\n", i, (int)st); return 1; }
    }
    VTCompressionSessionCompleteFrames(sess, kCMTimeInvalid);
    usleep(300000);
    size_t total = 0;
    for (int i = 0; i < ec.nsamples; i++) {
        CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(ec.samples[i]);
        if (bb) total += CMBlockBufferGetDataLength(bb);
    }
    printf("  encoded samples: %d, callback errors: %d, total bytes: %zu\n", ec.nsamples, ec.errors, total);
    for (int i = 0; i < ec.nsamples; i++)
        printf("    sample %d pts %.3f\n", i, CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(ec.samples[i])));
    if (ec.errors || ec.nsamples != gFrames) {
        printf("  FAIL: encoder produced %d/%d samples with %d errors\n", ec.nsamples, gFrames, ec.errors);
        return 1;
    }
    CMVideoFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(ec.samples[0]);
    int fails = inspect_format(fmt, ten);

    /* Decode locally. Ask the system decoder (no hardware requirement) and request the same 4:4:4 output. */
    DecCtx dc;
    memset(&dc, 0, sizeof dc);
    VTDecompressionSessionRef dsess = NULL;
    VTDecompressionOutputCallbackRecord cb = { dec_cb, &dc };
    NSDictionary *dattrs = @{ (__bridge id)kCVPixelBufferPixelFormatTypeKey: @(inpf) };
    NSDictionary *dspec = @{
        (__bridge id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @NO,
        (__bridge id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: @NO,
    };
    st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, (__bridge CFDictionaryRef)dspec,
                                      (__bridge CFDictionaryRef)dattrs, &cb, &dsess);
    printf("  decoder create (software preferred, 444 output): %d\n", (int)st);
    if (st || !dsess) {
        st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, (__bridge CFDictionaryRef)dspec,
                                          NULL, &cb, &dsess);
        printf("  decoder create (software preferred, default output): %d\n", (int)st);
    }
    if (st || !dsess) {
        st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, NULL, NULL, &cb, &dsess);
        printf("  decoder create (default decoder): %d\n", (int)st);
    }
    if (st || !dsess) { printf("  FAIL: no decoder accepted the format\n"); return 1; }
    for (int i = 0; i < ec.nsamples; i++) {
        VTDecodeInfoFlags dinfo;
        st = VTDecompressionSessionDecodeFrame(dsess, ec.samples[i], 0, NULL, &dinfo);
        if (st) { printf("  FAIL: decode frame %d -> %d\n", i, (int)st); fails++; }
    }
    VTDecompressionSessionWaitForAsynchronousFrames(dsess);
    printf("  decoded frames: %d, callback errors: %d\n", dc.got, dc.errors);
    if (dc.errors || dc.got != ec.nsamples) { printf("  FAIL: decoder returned %d/%d frames, %d errors\n", dc.got, ec.nsamples, dc.errors); fails++; }

    double miny = 99, mincb = 99, mincr = 99;
    int seen[MAX_FRAMES] = {0};
    for (int i = 0; i < dc.got && i < MAX_FRAMES; i++) {
        char f[5];
        fcc(CVPixelBufferGetPixelFormatType(dc.frames[i]), f);
        double t = CMTimeGetSeconds(dc.pts[i]);
        int srcidx = (int)llround(t * 30.0);
        printf("    decoded[%d] pts %.3f -> source frame %d\n", i, t, srcidx);
        if (srcidx < 0 || srcidx >= gFrames || seen[srcidx]) {
            printf("    FAIL: decoded frame has unexpected or duplicate PTS %.3f\n", t);
            fails++;
            continue;
        }
        seen[srcidx] = 1;
        double py = 0, pcb = 0, pcr = 0;
        int cf = compare_frame(inputs[srcidx], dc.frames[i], ten, srcidx, &py, &pcb, &pcr);
        if (!cf) {
            if (py < miny) miny = py;
            if (pcb < mincb) mincb = pcb;
            if (pcr < mincr) mincr = pcr;
        } else fails += cf;
        printf("      decoded %.4s %zux%zu planes=%zu PSNR Y %.1f Cb %.1f Cr %.1f\n",
               f, CVPixelBufferGetWidth(dc.frames[i]), CVPixelBufferGetHeight(dc.frames[i]),
               CVPixelBufferGetPlaneCount(dc.frames[i]), py, pcb, pcr);
    }
    printf("  min PSNR: Y %.1f Cb %.1f Cr %.1f dB\n", miny, mincb, mincr);
    if (miny < 25 || mincb < 25 || mincr < 25) {
        printf("  FAIL: decoded planes differ too much from the 4:4:4 source\n");
        fails++;
    }

    for (int i = 0; i < ec.nsamples; i++) CFRelease(ec.samples[i]);
    for (int i = 0; i < dc.got; i++) CVPixelBufferRelease(dc.frames[i]);
    for (int i = 0; i < gFrames; i++) if (inputs[i]) CVPixelBufferRelease(inputs[i]);
    VTDecompressionSessionInvalidate(dsess); CFRelease(dsess);
    VTCompressionSessionInvalidate(sess); CFRelease(sess);
    printf("=== %s ===\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int enable = 0, offcheck = 0;
        const char *lib = "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/libnvencvt.dylib";
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--enable-444")) enable = 1;
            else if (!strcmp(argv[i], "--off-check")) offcheck = 1;
            else if (!strcmp(argv[i], "--size") && i + 1 < argc) {
                if (sscanf(argv[++i], "%dx%d", &gW, &gH) != 2 || gW < 16 || gH < 16) {
                    printf("bad --size, want WxH\n");
                    return 1;
                }
            } else lib = argv[i];
        }
        if (enable) setenv("NVMTL_NVENC_HEVC_444", "1", 1);
        else if (offcheck) setenv("NVMTL_NVENC_HEVC_444", "0", 1);
        else unsetenv("NVMTL_NVENC_HEVC_444");
        printf("lib: %s (NVMTL_NVENC_HEVC_444 %s)\n", lib,
               enable ? "=1" : offcheck ? "=0" : "unset (default on)");
        void *h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
        if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
        typedef OSStatus (*RegFn)(int);
        RegFn reg = (RegFn)dlsym(h, "NVEncVT_Register");
        if (!reg) { printf("dlsym NVEncVT_Register failed\n"); return 1; }
        OSStatus rst = reg(1100);
        printf("NVEncVT_Register -> %d\n", (int)rst);
        if (rst) { printf("FAIL: encoder registration failed\n"); return 1; }

        if (offcheck) {
            /* Build a session and try to set the 4:4:4 profile; without the opt-in it must be refused. */
            NSDictionary *spec = @{
                (__bridge id)kVTVideoEncoderSpecification_EncoderID: @"org.nvenc.videoencoder.hevc",
            };
            NSDictionary *src = @{
                (__bridge id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange),
                (__bridge id)kCVPixelBufferWidthKey: @(gW),
                (__bridge id)kCVPixelBufferHeightKey: @(gH),
            };
            EncCtx ec; memset(&ec, 0, sizeof ec);
            VTCompressionSessionRef s = NULL;
            OSStatus st = VTCompressionSessionCreate(NULL, gW, gH, kCMVideoCodecType_HEVC,
                                                     (__bridge CFDictionaryRef)spec, (__bridge CFDictionaryRef)src,
                                                     NULL, enc_cb, &ec, &s);
            if (st || !s) { printf("FAIL: could not create HEVC session (%d)\n", (int)st); return 1; }
            OSStatus ps = VTSessionSetProperty(s, kVTCompressionPropertyKey_ProfileLevel, CFSTR("HEVC_Main444_AutoLevel"));
            printf("off-check (NVMTL_NVENC_HEVC_444=0) set HEVC_Main444_AutoLevel -> %d (%s)\n", (int)ps,
                   ps == kVTPropertyNotSupportedErr ? "refused as expected" : "UNEXPECTED");
            VTCompressionSessionInvalidate(s); CFRelease(s);
            return ps == kVTPropertyNotSupportedErr ? 0 : 1;
        }
        int r8 = run_mode(0);
        int r10 = run_mode(1);
        return (r8 || r10) ? 1 : 0;
    }
}