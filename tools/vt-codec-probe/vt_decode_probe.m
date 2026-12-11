#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <dlfcn.h>
#import <stdio.h>

static void probe(const char *tag) {
    CMVideoFormatDescriptionRef fmt = NULL;
    OSStatus s = CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCMVideoCodecType_VP9,
        1920, 1080, NULL, &fmt);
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

int main(int argc, char **argv) {
    id<MTLDevice> d = MTLCopyAllDevices().lastObject;
    printf("Metal: %s\n", d.name.UTF8String);
    void *h = dlopen("/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/NVMTLDriver", RTLD_LAZY);
    printf("plugin dlopen: %s\n", h ? "OK" : dlerror());
    [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:3.0]];
    probe("decode-service-sim");
    return 0;
}
