/* Tests the macOS 26 VariableBitRate / VBV properties against a libnvencvt encoder instance. No GPU is touched.
 * usage: nvencvt_ratecontrol_probe <libnvencvt.dylib>; built by test_nvencvt_ratecontrol.py */
#include <VideoToolbox/VideoToolbox.h>
typedef struct CMBaseProtocolVTable CMBaseProtocolVTable;
typedef struct CMBaseProtocolTable CMBaseProtocolTable;
#include "CMBaseObjectSPI.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>

static OSStatus (*g_create)(FourCharCode, CFAllocatorRef, void **);
static int g_fail;

static void check(const char *name, int ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    if (!ok) g_fail++;
}
static void *make_enc(void)
{
    void *enc = NULL;
    OSStatus st = g_create(kCMVideoCodecType_H264, NULL, &enc);
    return st == 0 ? enc : NULL;
}
static OSStatus setp(void *o, CFStringRef k, CFTypeRef v)
{
    return CMBaseObjectGetVTable((CMBaseObjectRef)o)->baseClass->setProperty((CMBaseObjectRef)o, k, v);
}
static CFTypeRef copyp(void *o, CFStringRef k)
{
    CFTypeRef v = NULL;
    OSStatus st = CMBaseObjectGetVTable((CMBaseObjectRef)o)->baseClass->copyProperty((CMBaseObjectRef)o, k, kCFAllocatorDefault, &v);
    return st == 0 ? v : NULL;
}
static int get_int(void *o, CFStringRef k, int want)
{
    CFTypeRef v = copyp(o, k);
    int x = -1;
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(v, kCFNumberIntType, &x);
    if (v) CFRelease(v);
    return x == want;
}
static int get_dbl(void *o, CFStringRef k, double want)
{
    CFTypeRef v = copyp(o, k);
    double x = -1;
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(v, kCFNumberDoubleType, &x);
    if (v) CFRelease(v);
    return fabs(x - want) < 0.01;
}
static CFTypeRef number(double x)
{
    return CFNumberCreate(NULL, kCFNumberDoubleType, &x);
}
static OSStatus set_num(void *o, CFStringRef k, double x)
{
    CFTypeRef v = number(x);
    OSStatus st = setp(o, k, v);
    CFRelease(v);
    return st;
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("usage: %s <libnvencvt.dylib>\n", argv[0]); return 2; }
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 1; }
    g_create = (OSStatus (*)(FourCharCode, CFAllocatorRef, void **))dlsym(h, "NVEncVT_CreateInstance");
    if (!g_create) { printf("no NVEncVT_CreateInstance\n"); return 1; }
    if (!__builtin_available(macOS 26.0, *)) { printf("skip: needs macOS 26\n"); return 0; }
    if (!kVTCompressionPropertyKey_VariableBitRate || !kVTCompressionPropertyKey_VBVMaxBitRate ||
        !kVTCompressionPropertyKey_VBVBufferDuration || !kVTCompressionPropertyKey_VBVInitialDelayPercentage) {
        printf("skip: VideoToolbox has no macOS 26 VBV keys\n"); return 0;
    }

    // 1. VBR + VBV values set, read back, and incompatible properties refused.
    void *e = make_enc();
    check("created an H.264 encoder instance", e != NULL);
    if (!e) return 1;
    check("VariableBitRate=8000000 accepted", set_num(e, kVTCompressionPropertyKey_VariableBitRate, 8000000) == 0);
    check("VariableBitRate reads back 8000000", get_int(e, kVTCompressionPropertyKey_VariableBitRate, 8000000));
    check("VBVMaxBitRate=12000000 accepted", set_num(e, kVTCompressionPropertyKey_VBVMaxBitRate, 12000000) == 0);
    check("VBVMaxBitRate reads back 12000000", get_int(e, kVTCompressionPropertyKey_VBVMaxBitRate, 12000000));
    check("VBVBufferDuration=1.5 accepted", set_num(e, kVTCompressionPropertyKey_VBVBufferDuration, 1.5) == 0);
    check("VBVBufferDuration reads back 1.5", get_dbl(e, kVTCompressionPropertyKey_VBVBufferDuration, 1.5));
    check("VBVInitialDelayPercentage=25 accepted", set_num(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 25) == 0);
    check("VBVInitialDelayPercentage reads back 25", get_dbl(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 25));
    check("AverageBitRate after VariableBitRate refused", set_num(e, kVTCompressionPropertyKey_AverageBitRate, 6000000) == kVTParameterErr);
    check("ConstantBitRate after VariableBitRate refused", set_num(e, kVTCompressionPropertyKey_ConstantBitRate, 6000000) == kVTParameterErr);
    CFNumberRef cap = CFNumberCreate(NULL, kCFNumberDoubleType, &(double){ 1000000 });
    CFNumberRef sec = CFNumberCreate(NULL, kCFNumberDoubleType, &(double){ 1 });
    CFArrayRef lim = CFArrayCreate(NULL, (const void *[]){ cap, sec }, 2, &kCFTypeArrayCallBacks);
    check("DataRateLimits after VariableBitRate refused", setp(e, kVTCompressionPropertyKey_DataRateLimits, lim) == kVTParameterErr);
    CFRelease(lim); CFRelease(cap); CFRelease(sec);
    check("EnableLowLatencyRateControl after VBV refused", setp(e, kVTVideoEncoderSpecification_EnableLowLatencyRateControl, kCFBooleanTrue) == kVTParameterErr);
    check("VBVBufferDuration=0 refused", set_num(e, kVTCompressionPropertyKey_VBVBufferDuration, 0) == kVTParameterErr);
    check("VBVInitialDelayPercentage=101 refused", set_num(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 101) == kVTParameterErr);
    CFRelease(e);

    // 2. AverageBitRate first rejects the VBR/VBV keys.
    e = make_enc();
    check("AverageBitRate=6000000 accepted", set_num(e, kVTCompressionPropertyKey_AverageBitRate, 6000000) == 0);
    check("VariableBitRate after AverageBitRate refused", set_num(e, kVTCompressionPropertyKey_VariableBitRate, 8000000) == kVTParameterErr);
    check("VBVMaxBitRate after AverageBitRate refused", set_num(e, kVTCompressionPropertyKey_VBVMaxBitRate, 12000000) == kVTParameterErr);
    check("VBVBufferDuration after AverageBitRate refused", set_num(e, kVTCompressionPropertyKey_VBVBufferDuration, 1.5) == kVTParameterErr);
    check("VBVInitialDelayPercentage after AverageBitRate refused", set_num(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 25) == kVTParameterErr);
    CFRelease(e);

    // 3. Low-latency spec first rejects the VBR/VBV keys.
    e = make_enc();
    check("EnableLowLatencyRateControl accepted", setp(e, kVTVideoEncoderSpecification_EnableLowLatencyRateControl, kCFBooleanTrue) == 0);
    check("VariableBitRate after low latency refused", set_num(e, kVTCompressionPropertyKey_VariableBitRate, 8000000) == kVTParameterErr);
    check("VBVBufferDuration after low latency refused", set_num(e, kVTCompressionPropertyKey_VBVBufferDuration, 1.5) == kVTParameterErr);
    CFRelease(e);

    // 4. CBR accepts VBV duration and initial delay, but not VBR or VBVMaxBitRate.
    e = make_enc();
    check("ConstantBitRate=8000000 accepted", set_num(e, kVTCompressionPropertyKey_ConstantBitRate, 8000000) == 0);
    check("VBVBufferDuration=0.5 accepted with CBR", set_num(e, kVTCompressionPropertyKey_VBVBufferDuration, 0.5) == 0);
    check("VBVInitialDelayPercentage=10 accepted with CBR", set_num(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 10) == 0);
    check("VBVBufferDuration reads back 0.5", get_dbl(e, kVTCompressionPropertyKey_VBVBufferDuration, 0.5));
    check("VBVInitialDelayPercentage reads back 10", get_dbl(e, kVTCompressionPropertyKey_VBVInitialDelayPercentage, 10));
    check("VariableBitRate after CBR refused", set_num(e, kVTCompressionPropertyKey_VariableBitRate, 8000000) == kVTParameterErr);
    check("VBVMaxBitRate after CBR refused", set_num(e, kVTCompressionPropertyKey_VBVMaxBitRate, 12000000) == kVTParameterErr);
    CFRelease(e);

    printf("%d failed\n", g_fail);
    return g_fail ? 1 : 0;
}
