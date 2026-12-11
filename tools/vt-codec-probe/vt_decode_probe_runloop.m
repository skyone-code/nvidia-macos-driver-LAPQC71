#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <stdio.h>

static void probe(const char *tag) {
    CMVideoFormatDescriptionRef fmt = NULL;
    OSStatus s = CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCMVideoCodecType_VP9,
        1920, 1080, NULL, &fmt);
    if (s != 0) { printf("[%s] format create err %d\n", tag, (int)s); return; }
    NSDictionary *spec = @{
        (__bridge id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
        (__bridge id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: @YES
    };
    VTDecompressionOutputCallbackRecord cb = {NULL, NULL};
    VTDecompressionSessionRef sess = NULL;
    s = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, (__bridge CFDictionaryRef)spec,
        NULL, &cb, &sess);
    printf("[%s] VP9 hw session: %s (%d)\n", tag, s == 0 ? "CREATED" : "FAILED", (int)s);
    if (s == 0) { VTDecompressionSessionInvalidate(sess); CFRelease(sess); }
    CFRelease(fmt);
}

int main() {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    for (id<MTLDevice> d in devs) printf("Metal: %s\n", d.name.UTF8String);
    // 让驱动的主队列延迟注册有机会执行
    [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:2.0]];
    probe("after-2s-runloop");
    [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:1.0]];
    probe("after-3s-runloop");
    return 0;
}
