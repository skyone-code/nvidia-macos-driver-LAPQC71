#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <dlfcn.h>
#import <stdio.h>
#import <stdlib.h>

static int outFrames = 0; static size_t outBytes = 0;
static void onOut(void *refCon, void *frameRefCon, OSStatus st, VTEncodeInfoFlags info, CMSampleBufferRef buf) {
    if (st || !buf) return;
    outFrames++;
    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(buf);
    if (bb) { size_t len = CMBlockBufferGetDataLength(bb); outBytes += len; }
}

static int runEncoder(CMVideoCodecType codec, const char *tag, NSString *encID, int w, int h, int n) {
    NSMutableDictionary *spec = [NSMutableDictionary dictionaryWithDictionary:@{
        (__bridge id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES,
        (__bridge id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES,
        (__bridge id)kVTVideoEncoderSpecification_EncoderID: encID }];
    VTCompressionSessionRef sess = NULL;
    OSStatus s = VTCompressionSessionCreate(kCFAllocatorDefault, w, h, codec,
        (__bridge CFDictionaryRef)spec,
        (__bridge CFDictionaryRef)@{(__bridge id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)},
        NULL, onOut, NULL, &sess);
    printf("[%s] session %s (%d)\n", tag, s == 0 ? "CREATED" : "FAILED", (int)s);
    if (s) return 1;
    CFBooleanRef hw = kCFBooleanFalse;
    VTSessionCopyProperty(sess, (__bridge CFStringRef)@"UsingHardwareAcceleratedVideoEncoder", kCFAllocatorDefault, &hw);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
    VTCompressionSessionPrepareToEncodeFrames(sess);
    // 1080p NV12 gradient frames
    size_t psz = w * h, total = psz * 3 / 2;
    uint8_t *y = malloc(total); memset(y, 128, total);
    for (int i = 0; i < n; i++) {
        for (size_t k = 0; k < total; k++) y[k] = (uint8_t)((k * 2654435761u + i * 40503u) >> 13);  // 高熵噪声
        CVImageBufferRef pix = NULL;
        CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, NULL, &pix);
        CVPixelBufferLockBaseAddress(pix, 0);
        uint8_t *base = CVPixelBufferGetBaseAddress(pix);
        memcpy(base, y, total);
        CVPixelBufferUnlockBaseAddress(pix, 0);
        CMTime ts = CMTimeMake(i, 30), dur = CMTimeMake(1, 30);
        VTEncodeInfoFlags info;
        s = VTCompressionSessionEncodeFrame(sess, pix, ts, dur, NULL, NULL, &info);
        if (s) { printf("[%s] encode frame %d err %d\n", tag, i, (int)s); break; }
        CFRelease(pix);
    }
    VTCompressionSessionCompleteFrames(sess, kCMTimeInvalid);
    [NSThread sleepForTimeInterval:0.5];
    CFBooleanRef re = kCFBooleanFalse;
    VTSessionCopyProperty(sess, (__bridge CFStringRef)@"UsingHardwareAcceleratedVideoEncoder", kCFAllocatorDefault, &re);
    printf("[%s] frames out: %d, bytes: %zu, hw-encoder: %d\n", tag, outFrames, outBytes, re == kCFBooleanTrue);
    VTCompressionSessionInvalidate(sess); CFRelease(sess);
    free(y);
    int ok = outFrames > 0 && outBytes > 1000;
    outFrames = 0; outBytes = 0;
    return ok ? 0 : 1;
}

static void listEnc(const char *tag) {
    CFArrayRef list = NULL;
    if (VTCopyVideoEncoderList(NULL, &list) != 0) return;
    printf("[%s] encoder list:\n", tag);
    for (CFIndex i = 0; i < CFArrayGetCount(list); i++) {
        NSDictionary *e = (__bridge NSDictionary *)CFArrayGetValueAtIndex(list, i);
        NSString *id = e[(__bridge NSString *)kVTVideoEncoderList_EncoderID];
        NSString *nm = e[(__bridge NSString *)kVTVideoEncoderList_EncoderName];
        if ([id containsString:@"nvenc"] || [nm containsString:@"Dynamically"])
            printf("    id=%s name=%s hw=%s\n", id.UTF8String, nm.UTF8String,
                   [e[(__bridge NSString *)kVTVideoEncoderList_IsHardwareAccelerated] boolValue] ? "yes" : "no");
    }
    CFRelease(list);
}

int main(int argc, char **argv) {
    const char *lib = argc > 1 ? argv[1] : "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/libnvencvt.dylib";
    void *h = dlopen(lib, RTLD_NOW);
    if (!h) { printf("dlopen %s: %s\n", lib, dlerror()); return 1; }
    printf("lib: %s\n", lib);
    typedef int32_t (*RegFn)(int);
    RegFn reg = (RegFn)dlsym(h, "NVEncVT_Register");
    // 强制按 Ada 注册编码器（TU10x 默认 decoders-only）：NVENCVT_ANY_GPU=1
    setenv("NVENCVT_QUALITY", "1", 1);
    int32_t st = reg(1100);
    printf("NVEncVT_Register(ANY_GPU) -> %d\n", (int)st);
    listEnc("registered");
    int h264ok = runEncoder(kCMVideoCodecType_H264, "H264", @"org.nvenc.videoencoder.avc", 1920, 1080, 30);
    int hevcok = runEncoder(kCMVideoCodecType_HEVC, "HEVC", @"org.nvenc.videoencoder.hevc", 1920, 1080, 30);
    printf("RESULT: H264 %s, HEVC %s\n", h264ok == 0 ? "OK" : "FAIL", hevcok == 0 ? "OK" : "FAIL");
    return 0;
}
