/* Encodes a short H.264 stream through NVEncVT with the macOS 26 VBR/VBV rate-control properties set.
 * usage: vt_ratecontrol_probe <libnvencvt.dylib>; built by test_nvencvt_ratecontrol.py */
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NFRAMES 30
static int gOut, gErr;
static size_t gBytes;

static void out_cb(void *refCon, void *src, OSStatus st, VTEncodeInfoFlags info, CMSampleBufferRef sb)
{
    (void)refCon; (void)src; (void)info;
    if (st || !sb) { gErr++; return; }
    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sb);
    if (bb) gBytes += CMBlockBufferGetDataLength(bb);
    gOut++;
}

static CVPixelBufferRef frame(int w, int h, int i)
{
    CVPixelBufferRef pb = NULL;
    NSDictionary *attrs = @{ (__bridge id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
    if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                            (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *y = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    uint8_t *uv = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), uvs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    int bar = (i * 12) % (w + 120) - 120;
    for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) {
        int v = 16 + c * 180 / w;
        if (r >= 100 && r < 180 && c >= bar && c < bar + 120) v = 220;
        v += (int)(((uint32_t)(r * 73856093u) ^ (uint32_t)(c * 19349663u) ^ (uint32_t)(i * 83492791u)) >> 27) & 7;
        if (v > 235) v = 235;
        y[(size_t)r * ys + c] = (uint8_t)v;
    }
    for (int r = 0; r < h / 2; r++) for (int c = 0; c < w / 2; c++) {
        uv[(size_t)r * uvs + c * 2] = (uint8_t)(128 + (c * 40 / (w / 2)) - 20);
        uv[(size_t)r * uvs + c * 2 + 1] = (uint8_t)(128 + (r * 40 / (h / 2)) - 20);
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("usage: %s <libnvencvt.dylib>\n", argv[0]); return 2; }
    if (!__builtin_available(macOS 26.0, *)) { printf("skip: needs macOS 26\n"); return 0; }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
    typedef OSStatus (*RegFn)(int);
    RegFn reg = (RegFn)dlsym(h, "NVEncVT_Register");
    if (!reg) { printf("dlsym NVEncVT_Register failed\n"); return 1; }
    OSStatus rst = reg(1100);
    printf("NVEncVT_Register -> %d\n", (int)rst);
    if (rst) return 1;

    const int w = 640, hh = 360;
    NSDictionary *spec = @{
        (__bridge id)kVTVideoEncoderSpecification_EncoderID: @"org.nvenc.videoencoder.avc",
        (__bridge id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES,
        (__bridge id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES,
    };
    NSDictionary *src = @{
        (__bridge id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
        (__bridge id)kCVPixelBufferWidthKey: @(w),
        (__bridge id)kCVPixelBufferHeightKey: @(hh),
    };
    VTCompressionSessionRef sess = NULL;
    OSStatus st = VTCompressionSessionCreate(kCFAllocatorDefault, w, hh, kCMVideoCodecType_H264,
                                             (__bridge CFDictionaryRef)spec, (__bridge CFDictionaryRef)src,
                                             NULL, out_cb, NULL, &sess);
    printf("session create -> %d\n", (int)st);
    if (st || !sess) return 1;

    int ok = 1;
    struct { CFStringRef k; CFTypeRef v; const char *name; } props[] = {
        { kVTCompressionPropertyKey_RealTime, kCFBooleanTrue, "RealTime" },
        { kVTCompressionPropertyKey_MaxKeyFrameInterval, (__bridge CFTypeRef)@(30), "MaxKeyFrameInterval" },
        { kVTCompressionPropertyKey_ExpectedFrameRate, (__bridge CFTypeRef)@(30), "ExpectedFrameRate" },
        { kVTCompressionPropertyKey_VariableBitRate, (__bridge CFTypeRef)@(2000000), "VariableBitRate" },
        { kVTCompressionPropertyKey_VBVMaxBitRate, (__bridge CFTypeRef)@(4000000), "VBVMaxBitRate" },
        { kVTCompressionPropertyKey_VBVBufferDuration, (__bridge CFTypeRef)@(0.5), "VBVBufferDuration" },
        { kVTCompressionPropertyKey_VBVInitialDelayPercentage, (__bridge CFTypeRef)@(20), "VBVInitialDelayPercentage" },
    };
    for (size_t i = 0; i < sizeof props / sizeof props[0]; i++) {
        OSStatus ps = VTSessionSetProperty(sess, props[i].k, props[i].v);
        printf("set %s -> %d\n", props[i].name, (int)ps);
        if (ps) ok = 0;
    }
    if (ok) {
        VTCompressionSessionPrepareToEncodeFrames(sess);
        for (int i = 0; i < NFRAMES; i++) {
            CVPixelBufferRef pb = frame(w, hh, i);
            if (!pb) { printf("FAIL: frame %d\n", i); ok = 0; break; }
            CMTime ts = CMTimeMake(i, 30), dur = CMTimeMake(1, 30);
            VTEncodeInfoFlags flags;
            OSStatus es = VTCompressionSessionEncodeFrame(sess, pb, ts, dur, NULL, NULL, &flags);
            CVPixelBufferRelease(pb);
            if (es) { printf("FAIL: encode frame %d -> %d\n", i, (int)es); ok = 0; break; }
        }
        VTCompressionSessionCompleteFrames(sess, kCMTimeInvalid);
        usleep(500000);
    }
    double seconds = (double)NFRAMES / 30.0;
    double mbps = gBytes * 8.0 / seconds / 1e6;
    printf("encoded %d/%d frames, errors %d, %zu bytes, %.2f Mbit/s\n", gOut, NFRAMES, gErr, gBytes, mbps);
    if (gErr || gOut != NFRAMES || gBytes < 1000) ok = 0;
    /* 4 Mbit/s VBVMax over 1 s plus the initial buffer allowance: allow 4.5 Mbit/s average. */
    if (mbps > 4.5) { printf("FAIL: average %.2f Mbit/s exceeds the VBV cap allowance\n", mbps); ok = 0; }
    VTCompressionSessionInvalidate(sess); CFRelease(sess);
    printf("=== %s ===\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
