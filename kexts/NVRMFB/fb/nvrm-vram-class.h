/* Request sizes for the zero-copy surface path on a small BAR1.
 *
 * On a 256 MB BAR1 every surface is a mapping in a window RM allocates from, and surfaces of many different sizes come
 * and go: a request of 8 MB failed at 217 MB of 243 MB in use with nothing parked (issues #364, #462) because the holes
 * left by freed surfaces no longer fit. Rounding each request up to a power of two between 512 KB and 16 MB leaves few
 * hole sizes, so a freed block fits the next request of its class. An offline model of those surface sizes
 * (tools/test_vram_class.py) still refuses about a quarter fewer allocations with the bytes free but no contiguous hole
 * once the exact MiB classes below are added. Larger requests keep their size. A cache of freed blocks was modelled too
 * and made it worse, so there is none.
 *
 * Power-of-two classes alone wasted whole megabytes on the exact MiB window surfaces the reports show: 3 MB, 6 MB and
 * 12 MB were rounded to 4, 8 and 16 MB (1, 2 and 4 MB of BAR1 gone per surface on a 256 MB window). The table keeps the
 * power-of-two stops and adds the intermediate sizes those surfaces actually ask for, still with only a handful of
 * classes rather than exact byte-sized holes. */
#ifndef NVRM_VRAM_CLASS_H
#define NVRM_VRAM_CLASS_H

static const unsigned long long kNvrmVramClasses[] = {
    512ULL << 10, 1ULL << 20, 2ULL << 20, 3ULL << 20, 4ULL << 20, 6ULL << 20, 8ULL << 20, 12ULL << 20, 16ULL << 20,
};
#define NVRM_VRAM_CLASS_COUNT ((int)(sizeof(kNvrmVramClasses) / sizeof(kNvrmVramClasses[0])))

static inline unsigned long long nvrmVramSizeClass(unsigned long long size)
{
    if (size > kNvrmVramClasses[NVRM_VRAM_CLASS_COUNT - 1]) return size;
    for (int i = 0; i < NVRM_VRAM_CLASS_COUNT; i++)
        if (kNvrmVramClasses[i] >= size) return kNvrmVramClasses[i];
    return kNvrmVramClasses[NVRM_VRAM_CLASS_COUNT - 1];
}

/* The table index nvrmVramSizeClass() selected; the extra index NVRM_VRAM_CLASS_COUNT covers unrounded > 16 MB
 * requests, and -1 is an unexpected non-class size. */
static inline int nvrmVramClassIndex(unsigned long long want)
{
    for (int i = 0; i < NVRM_VRAM_CLASS_COUNT; i++)
        if (kNvrmVramClasses[i] == want) return i;
    return want > kNvrmVramClasses[NVRM_VRAM_CLASS_COUNT - 1] ? NVRM_VRAM_CLASS_COUNT : -1;
}

#endif