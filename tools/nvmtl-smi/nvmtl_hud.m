/*
 * nvmtl-hud: a small always-on-top telemetry HUD fed by the driver's RUSD sample.
 *
 * Pure user space: one borderless panel plus a menu-bar item. It polls the NVAccel
 * registry once a second, so it never touches the kernel display path and exits
 * cleanly. Run with --once to print one line and quit (useful without a desktop).
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */
#import <Cocoa/Cocoa.h>
#include <IOKit/IOKitLib.h>
#include <stdio.h>
#include <string.h>
#include "nvmtl_metrics.h"

/* Mixed-display mode (nmhybrid=4): NMIntelFB keeps the panel scanning out while
 * NVIDIA renders, and the Intel 3D driver is not loaded. Surface that role so the
 * HUD does not imply the iGPU just stopped appearing. */
static void igpuDisplayInfo(char *role, size_t rcap, char *mode, size_t mcap)
{
    if (role && rcap) role[0] = '\0';
    if (mode && mcap) mode[0] = '\0';
    CFMutableDictionaryRef match = IOServiceMatching("NMIntelFB");
    if (!match) return;
    io_iterator_t it = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != KERN_SUCCESS) return;
    io_object_t svc = IOIteratorNext(it);
    if (svc != IO_OBJECT_NULL) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(svc, CFSTR("NMIntelFBIgpuRole"),
                                                      kCFAllocatorDefault, 0);
        if (v && CFGetTypeID(v) == CFStringGetTypeID())
            CFStringGetCString((CFStringRef)v, role, (CFIndex)rcap, kCFStringEncodingUTF8);
        if (v) CFRelease(v);
        v = IORegistryEntryCreateCFProperty(svc, CFSTR("NMIntelFBCurrentMode"),
                                            kCFAllocatorDefault, 0);
        if (v && CFGetTypeID(v) == CFStringGetTypeID())
            CFStringGetCString((CFStringRef)v, mode, (CFIndex)mcap, kCFStringEncodingUTF8);
        if (v) CFRelease(v);
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
}

static NSString *hudText(const nvmtl_snapshot_t *s, int ok)
{
    if (!ok) return @"NullMoth GPU\nNVIDIA 驱动未加载";
    char ps[8]; nvmtl_pstate_string(s->pstate, ps);
    NSMutableString *t = [NSMutableString string];
    [t appendFormat:@"NullMoth GPU  %s\n", (s->valid & NVMTL_V_PSTATE) ? ps : "P?"];
    if (s->valid & NVMTL_V_NAME) [t appendFormat:@"%@\n", [NSString stringWithUTF8String:s->name]];
    if (s->valid & NVMTL_V_UTIL)
        [t appendFormat:@"GPU %3u%%   MEM util %3u%%\n", s->util_gpu_pct, s->util_memory_pct];
    if (s->valid & NVMTL_V_TEMP)
        [t appendFormat:@"Temp %d°C   Pwr %.1f / %.0f W\n", s->temp_c, s->power_mw / 1000.0,
         s->valid & NVMTL_V_POWER_LIMIT ? s->power_limit_mw / 1000.0 : 0.0];
    if (s->valid & NVMTL_V_VRAM)
        [t appendFormat:@"VRAM %4.0f / %.0f MiB\n", s->vram_used_bytes / 1048576.0,
         s->vram_total_bytes / 1048576.0];
    if (s->valid & NVMTL_V_CLOCK_GFX)
        [t appendFormat:@"Core %d MHz   Mem %d MHz\n", s->clock_graphics_mhz, s->clock_memory_mhz];
    if (s->valid & NVMTL_V_PCIE) {
        [t appendFormat:@"PCIe Gen%u x%-2u", s->pcie_gen, s->pcie_width];
        if (s->valid & NVMTL_V_FAN) [t appendFormat:@"  Fan %u RPM", s->fan_rpm];
        else [t appendString:@"  Fan n/a"];
    } else if (s->valid & NVMTL_V_FAN) {
        [t appendFormat:@"Fan %u RPM", s->fan_rpm];
    }
    char role[32], mode[80];
    igpuDisplayInfo(role, sizeof role, mode, sizeof mode);
    if (role[0]) {
        NSString *r = !strcmp(role, "scanout-only") ? @"仅扫描输出" : [NSString stringWithUTF8String:role];
        [t appendFormat:@"\niGPU %@%@%@", r, mode[0] ? @" · " : @"",
                         mode[0] ? [NSString stringWithUTF8String:mode] : @""];
    }
    return t;
}

@interface HUDAppDelegate : NSObject <NSApplicationDelegate>
@property (strong) NSPanel *panel;
@property (strong) NSTextField *label;
@property (strong) NSStatusItem *statusItem;
@property (strong) NSTimer *timer;
@property (strong) NSStatusItem *item;
@end

@implementation HUDAppDelegate

- (instancetype)init
{
    if ((self = [super init])) {
        self.statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
        self.statusItem.button.title = @"GPU";
        NSMenu *menu = [[NSMenu alloc] init];
        [menu addItemWithTitle:@"显示/隐藏 HUD" action:@selector(toggleHUD:) keyEquivalent:@"h"];
        [menu addItem:[NSMenuItem separatorItem]];
        [menu addItemWithTitle:@"退出" action:@selector(quit:) keyEquivalent:@"q"];
        for (NSMenuItem *it in menu.itemArray) it.target = self;
        self.statusItem.menu = menu;
    }
    return self;
}

- (void)buildPanel
{
    NSRect frame = NSMakeRect(0, 0, 360, 180);
    NSPanel *p = [[NSPanel alloc] initWithContentRect:frame
                                            styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                              backing:NSBackingStoreBuffered
                                                defer:NO];
    p.opaque = NO;
    p.backgroundColor = [NSColor clearColor];
    p.hasShadow = YES;
    p.level = NSFloatingWindowLevel;
    p.ignoresMouseEvents = YES;
    p.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces |
                           NSWindowCollectionBehaviorFullScreenAuxiliary |
                           NSWindowCollectionBehaviorStationary;
    p.hidesOnDeactivate = NO;
    p.movableByWindowBackground = NO;
    p.titleVisibility = NSWindowTitleHidden;
    p.titlebarAppearsTransparent = YES;
    p.releasedWhenClosed = NO;

    NSVisualEffectView *effect = [[NSVisualEffectView alloc] initWithFrame:frame];
    effect.material = NSVisualEffectMaterialHUDWindow;
    effect.blendingMode = NSVisualEffectBlendingModeBehindWindow;
    effect.state = NSVisualEffectStateActive;
    effect.wantsLayer = YES;
    effect.layer.cornerRadius = 12;
    effect.layer.masksToBounds = YES;
    p.contentView = effect;

    NSTextField *l = [[NSTextField alloc] initWithFrame:NSMakeRect(14, 10, 332, 160)];
    l.editable = NO;
    l.selectable = NO;
    l.bordered = NO;
    l.drawsBackground = NO;
    l.alignment = NSTextAlignmentLeft;
    l.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    l.lineBreakMode = NSLineBreakByWordWrapping;
    l.maximumNumberOfLines = 0;
    [effect addSubview:l];
    self.label = l;
    self.panel = p;

    NSScreen *scr = [NSScreen mainScreen];
    NSRect vf = scr ? scr.visibleFrame : NSMakeRect(0, 0, 1440, 900);
    [p setFrameOrigin:NSMakePoint(NSMaxX(vf) - frame.size.width - 16,
                                  NSMaxY(vf) - frame.size.height - 16)];
    [p orderFrontRegardless];
}

- (void)refresh
{
    nvmtl_snapshot_t s;
    int ok = nvmtl_snapshot_read(&s) == 0;
    NSString *text = hudText(&s, ok);
    NSMutableParagraphStyle *para = [[NSMutableParagraphStyle alloc] init];
    para.lineSpacing = 2;
    NSFont *font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightMedium];
    NSAttributedString *attr = [[NSAttributedString alloc] initWithString:text attributes:@{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: [NSColor colorWithWhite:0.95 alpha:1.0],
        NSParagraphStyleAttributeName: para
    }];
    self.label.attributedStringValue = attr;
}

- (void)timerFired:(NSTimer *)t { [self refresh]; }

- (void)applicationDidFinishLaunching:(NSNotification *)note
{
    (void)note;
    [self buildPanel];
    [self refresh];
    self.timer = [NSTimer scheduledTimerWithTimeInterval:1.0 target:self
                                                selector:@selector(timerFired:)
                                                userInfo:nil repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:self.timer forMode:NSRunLoopCommonModes];
}

- (void)toggleHUD:(id)sender
{
    (void)sender;
    if (self.panel.isVisible) [self.panel orderOut:nil];
    else { [self.panel orderFrontRegardless]; [self refresh]; }
}

- (void)quit:(id)sender
{
    (void)sender;
    [NSApp terminate:nil];
}

@end

static int print_once(void)
{
    nvmtl_snapshot_t s;
    if (nvmtl_snapshot_read(&s) != 0) {
        fprintf(stderr, "nvmtl-hud: NVIDIA driver not loaded\n");
        return 2;
    }
    char ps[8]; nvmtl_pstate_string(s.pstate, ps);
    printf("%s | %s | temp %d C | power %.1f/%.0f W | util %u%%/%u%% | vram %.0f/%.0f MiB | "
           "core %d MHz | mem %d MHz | pcie Gen%u x%u | ",
           s.name, ps, s.temp_c, s.power_mw / 1000.0, s.power_limit_mw / 1000.0,
           s.util_gpu_pct, s.util_memory_pct, s.vram_used_bytes / 1048576.0,
           s.vram_total_bytes / 1048576.0, s.clock_graphics_mhz, s.clock_memory_mhz,
           s.pcie_gen, s.pcie_width);
    if (s.valid & NVMTL_V_FAN) printf("fan %u RPM", s.fan_rpm); else printf("fan n/a");
    char role[32], mode[80];
    igpuDisplayInfo(role, sizeof role, mode, sizeof mode);
    if (role[0]) {
        printf(" | iGPU %s%s%s", !strcmp(role, "scanout-only") ? "仅扫描输出" : role,
               mode[0] ? " " : "", mode);
    }
    putchar('\n');
    return 0;
}

int main(int argc, const char *argv[])
{
    @autoreleasepool {
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--once")) return print_once();
            if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
                puts("usage: nvmtl-hud [--once]\n"
                     "  Shows a borderless always-on-top GPU telemetry overlay and a menu-bar item.\n"
                     "  --once prints one summary line and exits.");
                return 0;
            }
        }
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        HUDAppDelegate *delegate = [[HUDAppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}