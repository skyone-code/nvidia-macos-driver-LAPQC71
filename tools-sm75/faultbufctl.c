/*
 * faultbufctl.c — userland RM MMU fault buffer reader (diagnostic).
 *
 * Why: on this port the MMU fault interrupt path forwards faults to the fault
 * buffer via INFO_FAULT doorbell and nothing registers as a consumer, so
 * faults vanish silently (no Xid, no log — the assert on that path is the
 * NoLog variant). This tool registers nothing by default; it allocates the
 * RM-owned MmuFaultBuffer object, maps its memory and decodes whatever the
 * HW left there — turning "silent fault" into a readable table.
 *
 * Object chain (all through NVAccel/NVRM user client escapes, same as rmmsgctl):
 *   client NV01_ROOT_CLIENT (0x41)
 *     -> device NV01_DEVICE_0 (0x80)        NV0080_ALLOC_PARAMETERS (vaMode 0)
 *        -> subdevice NV20_SUBDEVICE_0 (0x2080)
 *           -> MmuFaultBuffer MAXWELL_FAULT_BUFFER_A (0xB069, flags 0)
 *
 * Controls (implemented in the release RM, symbols verified):
 *   NVB069_CTRL_CMD_FAULTBUFFER_GET_SIZE             0xb0690105
 *   NVB069_CTRL_CMD_FAULTBUFFER_GET_REGISTER_MAPPINGS 0xb0690106
 * Map: NV_ESC_RM_MAP_MEMORY 0x4E (NVOS33) on the buffer object.
 *
 * Entry format (NVC369_BUF / Maxwell-A, 8 words = 32 bytes, 32 entries):
 *   word7 bit31 VALID; ADDR bits[127:76] -> VA (4KB granularity);
 *   type [4:0], replayable [7], client [14:8], access [19:16],
 *   gpc [28:24]; engine = word6[8:0]; inst = words0/1; ts = words4/5.
 *
 * Build: clang faultbufctl.c -o faultbufctl -framework IOKit -framework CoreFoundation
 * Usage: sudo ./faultbufctl SCAN     (decode valid entries)
 *        sudo ./faultbufctl RAW      (hex dump all 32 entries)
 */
#include <IOKit/IOKitLib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>

typedef uint32_t NvU32;
typedef uint32_t NvHandle;
typedef uint64_t NvP64;

#define NV01_ROOT_CLIENT     0x00000041u
#define NV01_DEVICE_0        0x00000080u
#define NV20_SUBDEVICE_0     0x00002080u
#define MMU_FAULT_BUFFER     0x0000B069u

#define NV_ESC_RM_ALLOC      0x2Bu
#define NV_ESC_RM_FREE       0x29u
#define NV_ESC_RM_CONTROL    0x2Au
#define NV_ESC_RM_MAP_MEMORY 0x4Eu
#define SEL_ESC              1u

#define CMD_GET_SIZE             0xb0690105u
#define CMD_GET_REG_MAPPINGS     0xb0690106u

#define MAX_ENTRIES 32u
#define ENTRY_WORDS 8u

typedef struct {                 /* NVOS21_PARAMETERS */
    NvHandle hRoot, hObjectParent, hObjectNew;
    int32_t  hClass;
    NvP64    pAllocParms;
    NvU32    paramsSize;
    int32_t  status;
} Nvos21;

typedef struct {                 /* NVOS20_PARAMETERS */
    NvHandle hRoot, hObjectOld;
    int32_t  status;
} Nvos20;

typedef struct {                 /* NVOS54_PARAMETERS */
    NvHandle hClient, hObject;
    NvU32    cmd, flags;
    NvP64    params;
    NvU32    paramsSize;
    int32_t  status;
} Nvos54;

typedef struct {                 /* NV0080_ALLOC_PARAMETERS */
    NvU32    deviceId;
    NvHandle hClientShare, hTargetClient, hTargetDevice;
    int32_t  flags;
    uint64_t vaSpaceSize, vaStartInternal, vaLimitInternal;
    int32_t  vaMode;
} DevAlloc;

typedef struct {                 /* NV2080_ALLOC_PARAMETERS */
    NvU32 subDeviceId;
} SubdevAlloc;

typedef struct {                 /* NVB069_ALLOCATION_PARAMETERS */
    NvU32 flags;
} FaultBufAlloc;

typedef struct {                 /* NVB069_CTRL_FAULTBUFFER_GET_SIZE_PARAMS */
    NvU32 faultBufferSize;
} GetSizeParams;

typedef struct {                 /* GET_REGISTER_MAPPINGS_PARAMS (packed 8-aligned) */
    NvP64 pFaultBufferGet, pFaultBufferPut, pFaultBufferInfo;
    NvP64 pPmcIntr, pPmcIntrEnSet, pPmcIntrEnClear;
    NvU32 replayableFaultMask;
    NvP64 pPrefetchCtrl;
    NvU32 faultBufferType;
} RegMapParams;

typedef struct {                 /* NVOS33_PARAMETERS */
    NvHandle hClient, hDevice, hMemory;
    uint64_t offset, length;
    NvP64    pLinearAddress;
    int32_t  status;
    NvU32    flags;
} Nvos33;

/* wire form of escape 0x4E: RM validates dataSize == sizeof(nv_ioctl_nvos33_parameters_with_fd) */
typedef struct { Nvos33 params; int32_t fd; uint32_t pad; } MapWithFd;

static const char *faultTypeName(NvU32 t)
{
    switch (t) {
    case 0: return "PDE";
    case 1: return "PDE_SIZE";
    case 2: return "PTE";
    case 3: return "VA_LIMIT_VIOLATION";
    case 4: return "UNBOUND_INST_BLOCK";
    case 5: return "PRIV_VIOLATION";
    case 6: return "RO_VIOLATION";
    case 8: return "PITCH_MASK_VIOLATION";
    case 9: return "WORK_CREATION";
    case 10: return "UNSUPPORTED_APERTURE";
    case 11: return "COMPRESSION_FAILURE";
    case 12: return "UNSUPPORTED_KIND";
    case 13: return "REGION_VIOLATION";
    case 14: return "POISONED";
    case 15: return "ATOMIC_VIOLATION";
    default: return "?";
    }
}

static const char *accessTypeName(NvU32 a)
{
    switch (a) {
    case 0: return "read";
    case 1: return "write";
    case 2: return "atomic";
    case 3: return "prefetch";
    case 4: return "instr";
    default: return "?";
    }
}

/* HW PUT/GET pointers straight from the registers (0xb0690103 / 0xb0690101):
   PUT != GET proves the HW actually wrote fault packets into a buffer. */
/* NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_NON_REPLAY_BUF (0xc3690101):
   all three pointers are OUT — RM allocates its own shadow queue and, from then
   on, services non-replayable fault packets (kgmmuPrintFaultInfo prints them). */
/* READ_PUT/READ_GET params (B069 only) */
typedef struct { NvU32 offset, type; } PtrParams;
typedef struct { NvP64 pShadowBuffer, pShadowBufferContext, pShadowBufferMetadata; NvU32 bufferSize; } NonReplayParams;

static int esc(io_connect_t conn, NvU32 cmd, void *data, NvU32 size);

static void dumpHwPtrs(io_connect_t conn, NvHandle hClient, NvHandle hBuf, const char *tag)
{
    for (NvU32 type = 0; type <= 1; type++) {
        PtrParams put = { 0, type }, get = { 0, type };
        Nvos54 cp = { .hClient = hClient, .hObject = hBuf, .cmd = 0xb0690103u, .flags = 0,
                      .params = (NvP64)(uintptr_t)&put, .paramsSize = sizeof put };
        Nvos54 cg = { .hClient = hClient, .hObject = hBuf, .cmd = 0xb0690101u, .flags = 0,
                      .params = (NvP64)(uintptr_t)&get, .paramsSize = sizeof get };
        int ep = esc(conn, NV_ESC_RM_CONTROL, &cp, sizeof cp);
        int eg = esc(conn, NV_ESC_RM_CONTROL, &cg, sizeof cg);
        printf("  [%s] %s: PUT=%u(0x%x) GET=%u(0x%x)%s%s\n", tag,
               type ? "replayable   " : "non-replayable",
               put.offset, put.offset, get.offset, get.offset,
               ep || cp.status ? " [put err]" : "", eg || cg.status ? " [get err]" : "");
    }
}

static io_connect_t openCtl(void)
{
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
    uint32_t type = 0x4E560000u | 0u;
    io_connect_t conn = 0;
    if (svc) {
        kern_return_t kr = IOServiceOpen(svc, mach_task_self(), type, &conn);
        IOObjectRelease(svc);
        if (kr == KERN_SUCCESS) return conn;
        fprintf(stderr, "IOServiceOpen(NVAccel, 0x%08x) -> 0x%08x, falling back to NVRM\n", type, kr);
    }
    svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVRM"));
    if (!svc) { fprintf(stderr, "no NVAccel / NVRM service\n"); return 0; }
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "IOServiceOpen(NVRM) -> 0x%08x\n", kr); return 0; }
    return conn;
}

static int esc(io_connect_t conn, NvU32 cmd, void *data, NvU32 size)
{
    uint64_t in = cmd; size_t out = size;
    kern_return_t kr = IOConnectCallMethod(conn, SEL_ESC, &in, 1, data, size, NULL, NULL, data, &out);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "  esc 0x%02x -> mach 0x%08x\n", cmd, kr); return -1; }
    return 0;
}

static int rmAlloc(io_connect_t conn, NvHandle hClient, NvHandle parent, uint32_t cls, void *parms, NvU32 parmsSize, NvHandle *out)
{
    Nvos21 a;
    memset(&a, 0, sizeof a);
    a.hRoot = hClient;            /* ownership tree root = the client handle */
    a.hObjectParent = parent;
    a.hClass = (int32_t)cls;
    a.pAllocParms = (NvP64)(uintptr_t)parms;
    a.paramsSize = parmsSize;
    if (esc(conn, NV_ESC_RM_ALLOC, &a, sizeof a)) return -1;
    if (a.status) { fprintf(stderr, "  alloc class 0x%x under 0x%x -> status 0x%x\n", cls, parent, a.status); return -1; }
    *out = a.hObjectNew;
    printf("  alloc 0x%04x under 0x%x -> h=0x%x\n", cls, parent, *out);
    return 0;
}

/*
 * The HW buffer only holds a fault while the object exists — RM allocates it when
 * this tool allocates 0xC369 and frees it on exit. WATCH keeps the object (and the
 * mapping) alive so faults raised by another process land somewhere readable.
 */
static int scanBuffer(const volatile uint32_t *ent, uint32_t nEnt, int raw, unsigned char *seen)
{
    int nValid = 0;
    for (NvU32 i = 0; i < nEnt; i++) {
        const volatile uint32_t *w = ent + i * ENTRY_WORDS;
        uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        uint32_t w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];

        if (raw) {
            printf("[%02u] %08x %08x %08x %08x %08x %08x %08x %08x\n",
                   i, w0, w1, w2, w3, w4, w5, w6, w7);
            continue;
        }
        if (!((w7 >> 31) & 1)) continue;
        nValid++;
        if (seen) { if (seen[i]) continue; seen[i] = 1; }

        uint64_t va = (((w2 >> 12) & 0xFFFFFu) | ((uint64_t)w3 << 20)) << 12;
        uint32_t type = w7 & 0x1F;
        uint32_t replayable = (w7 >> 7) & 1;
        uint32_t client = (w7 >> 8) & 0x7F;
        uint32_t access = (w7 >> 16) & 0xF;
        uint32_t gpc = (w7 >> 24) & 0xF;
        uint32_t engine = w6 & 0x1FF;
        uint64_t ts = ((uint64_t)w5 << 32) | w4;
        uint32_t aperture = (w0 >> 8) & 0x3;
        uint64_t inst = (((w0 >> 12) & 0xFFFFF) | ((uint64_t)w1 << 20));
        const char *ap = aperture == 0 ? "vidmem" : aperture == 2 ? "sysmem-coh"
                        : aperture == 3 ? "sysmem-noncoh" : "sysmem?";

        printf("[%02u] VA=0x%012llx %s  type=%u(%s)  client=%u  access=%s  gpc=%u  engine=%u  replayable=%u\n"
               "     inst=0x%llx(%s)  ts=0x%llx\n",
               i, (unsigned long long)va, (va == 0x100000000000ULL) ? "(16TB probe)" : "",
               type, faultTypeName(type), client, accessTypeName(access & 7), gpc, engine, replayable,
               (unsigned long long)inst, ap, (unsigned long long)ts);
    }
    return nValid;
}

static void watchLoop(const volatile uint32_t *ent, uint32_t nEnt, unsigned secs, char **child)
{
    unsigned char *seen = calloc(nEnt, 1);
    pid_t pid = -1;

    if (child) {
        fflush(stdout);
        pid = fork();
        if (pid == 0) { execvp(child[0], child); perror("exec"); _exit(127); }
        printf("  child pid %d running, watching buffer\n", (int)pid);
    }

    for (unsigned t = 0; t < secs * 5; t++) {
        scanBuffer(ent, nEnt, 0, seen);
        if (pid > 0) {
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) {
                pid = -1;
                usleep(800000);                        /* let the last fault settle */
                int n = scanBuffer(ent, nEnt, 0, seen);
                printf("  child finished (status %d), %d valid entries readable\n", st, n);
                break;
            }
        }
        usleep(200000);
    }
    if (pid > 0) { kill(pid, SIGTERM); printf("  watch window (%u s) ended\n", secs); }
    free(seen);
}

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "SCAN";
    int raw = strcmp(mode, "RAW") == 0;
    int watchMode = strcmp(mode, "WATCH") == 0;
    unsigned watchSec = 30;
    char **childArgv = NULL;
    if (watchMode) {
        if (argc > 2 && strcmp(argv[2], "-x") != 0) watchSec = (unsigned)atoi(argv[2]);
        if (argc > 2 && strcmp(argv[2], "-x") == 0 && argc > 3) { childArgv = &argv[3]; watchSec = 120; }
        else if (argc > 3 && strcmp(argv[3], "-x") == 0 && argc > 4) { childArgv = &argv[4]; }
    } else if (!raw && strcmp(mode, "SCAN")) {
        fprintf(stderr, "usage: %s SCAN | RAW | WATCH [secs] [-x cmd args...]\n", argv[0]);
        return 2;
    }

    io_connect_t conn = openCtl();
    if (!conn) return 1;

    NvHandle hClient = 0, hDevice = 0, hSubdev = 0, hBuf = 0;
    /* class id differs per GPU gen: 0xB069 MAXWELL_FAULT_BUFFER_A, 0xC369 MMU_FAULT_BUFFER (Turing+) */
    uint32_t bufClass = getenv("FAULTBUF_CLASS") ? (uint32_t)strtoul(getenv("FAULTBUF_CLASS"), NULL, 0) : 0xC369u;
    const char *clsEnv = getenv("FAULTBUF_PARENT");   /* "subdev" | "device" | "client" */

    DevAlloc da; memset(&da, 0, sizeof da);
    SubdevAlloc sa; memset(&sa, 0, sizeof sa);
    FaultBufAlloc fa; memset(&fa, 0, sizeof fa);

    if (rmAlloc(conn, hClient, 0, NV01_ROOT_CLIENT, NULL, 0, &hClient)) goto fail;
    if (rmAlloc(conn, hClient, hClient, NV01_DEVICE_0, &da, sizeof da, &hDevice)) goto fail;
    if (rmAlloc(conn, hClient, hDevice, NV20_SUBDEVICE_0, &sa, sizeof sa, &hSubdev)) goto fail;

    {
        NvHandle parent = hSubdev;
        if (clsEnv && !strcmp(clsEnv, "device")) parent = hDevice;
        else if (clsEnv && !strcmp(clsEnv, "client")) parent = hClient;
        int rc = rmAlloc(conn, hClient, parent, bufClass, &fa, sizeof fa, &hBuf);
        if (rc && (!clsEnv || !strcmp(clsEnv, "subdev"))) {
            printf("  retrying with device as parent...\n");
            rc = rmAlloc(conn, hClient, hDevice, bufClass, &fa, sizeof fa, &hBuf);
        }
        if (rc) goto fail;
    }

    /* buffer size (entries) */
    Nvos54 cs = { .hClient = hClient, .hObject = hBuf, .cmd = CMD_GET_SIZE, .flags = 0,
                  .params = (NvP64)(uintptr_t)&(GetSizeParams){0}, .paramsSize = sizeof(GetSizeParams) };
    GetSizeParams gs; memset(&gs, 0, sizeof gs);
    cs.params = (NvP64)(uintptr_t)&gs;
    if (esc(conn, NV_ESC_RM_CONTROL, &cs, sizeof cs)) goto fail;
    if (cs.status) { fprintf(stderr, "GET_SIZE -> 0x%x\n", cs.status); } else {
        printf("  GET_SIZE: %u\n", gs.faultBufferSize);
    }

    /* register mappings (info: where HW PUT/GET live, which buffer type) */
    RegMapParams rm; memset(&rm, 0, sizeof rm);
    Nvos54 cr = { .hClient = hClient, .hObject = hBuf, .cmd = CMD_GET_REG_MAPPINGS, .flags = 0,
                  .params = (NvP64)(uintptr_t)&rm, .paramsSize = sizeof rm };
    if (esc(conn, NV_ESC_RM_CONTROL, &cr, sizeof cr) || cr.status) {
        fprintf(stderr, "GET_REGISTER_MAPPINGS -> 0x%x\n", cr.status);
    } else {
        printf("  faultBufferType=%u  replayableMask=0x%x\n", rm.faultBufferType, rm.replayableFaultMask);
        printf("  PUT reg=0x%llx  GET reg=0x%llx  INFO=0x%llx\n",
               rm.pFaultBufferPut, rm.pFaultBufferGet, rm.pFaultBufferInfo);
    }

    /* map the buffer object memory. Escape 0x4E takes {NVOS33, fd} (RM checks the
       exact struct size); on success RM has both the CPU VA and an mmap context,
       and the user view comes through IOKit -> clientMemoryForType. */
    uint64_t mapLen = gs.faultBufferSize ? (uint64_t)gs.faultBufferSize
                                         : (uint64_t)MAX_ENTRIES * ENTRY_WORDS * 4;
    MapWithFd mw; memset(&mw, 0, sizeof mw);
    mw.params.hClient = hClient; mw.params.hDevice = hSubdev; mw.params.hMemory = hBuf;
    mw.params.offset = 0; mw.params.length = mapLen; mw.params.flags = 0;
    if (esc(conn, NV_ESC_RM_MAP_MEMORY, &mw, sizeof mw)) goto fail;
    if (mw.params.status) { fprintf(stderr, "map memory -> 0x%x\n", mw.params.status); goto fail; }
    printf("  RM map ctx: kernel va=0x%llx len=%llu\n",
           (unsigned long long)mw.params.pLinearAddress, (unsigned long long)mapLen);

    mach_vm_address_t addr = 0; mach_vm_size_t mlen = (mach_vm_size_t)mapLen;
    kern_return_t mkr = IOConnectMapMemory(conn, 0, mach_task_self(), &addr, &mlen, kIOMapAnywhere);
    if (mkr != KERN_SUCCESS) { fprintf(stderr, "  IOConnectMapMemory -> 0x%08x\n", mkr); goto fail; }
    printf("  user mapping: %p (%llu bytes)\n", (void *)(uintptr_t)addr, (unsigned long long)mlen);

    volatile uint32_t *ent = (volatile uint32_t *)(uintptr_t)addr;
    const uint32_t nEnt = (uint32_t)(mlen / (ENTRY_WORDS * 4));
    if (watchMode) {
        /* stand in for UVM: register as the non-replayable fault consumer */
        NonReplayParams nr; memset(&nr, 0, sizeof nr);
        Nvos54 cr2 = { .hClient = hClient, .hObject = hBuf, .cmd = 0xc3690101u, .flags = 0,
                       .params = (NvP64)(uintptr_t)&nr, .paramsSize = sizeof nr };
        if (esc(conn, NV_ESC_RM_CONTROL, &cr2, sizeof cr2) || cr2.status) {
            printf("  REGISTER_NON_REPLAY_BUF -> 0x%x\n", cr2.status);
        } else {
            printf("  non-replay consumer registered: shadow=0x%llx ctx=0x%llx meta=0x%llx size=%u\n",
                   (unsigned long long)nr.pShadowBuffer, (unsigned long long)nr.pShadowBufferContext,
                   (unsigned long long)nr.pShadowBufferMetadata, nr.bufferSize);
        }
        dumpHwPtrs(conn, hClient, hBuf, "pre ");
        watchLoop(ent, nEnt, watchSec, childArgv);
        dumpHwPtrs(conn, hClient, hBuf, "post");
    } else {
        int nValid = scanBuffer(ent, nEnt, raw, NULL);
        if (!raw && !nValid) printf("  buffer empty (no valid entries) — run faultprobe to generate faults, then SCAN again\n");
    }

    /* cleanup: free handles while the connection is still open, then close it */
    IOConnectUnmapMemory(conn, 0, mach_task_self(), addr);
    {
        Nvos20 f = { .hRoot = hClient, .hObjectOld = hBuf };
        esc(conn, NV_ESC_RM_FREE, &f, sizeof f);
        Nvos20 fd = { .hRoot = hClient, .hObjectOld = hSubdev };
        esc(conn, NV_ESC_RM_FREE, &fd, sizeof fd);
        Nvos20 fc = { .hRoot = hClient, .hObjectOld = hDevice };
        esc(conn, NV_ESC_RM_FREE, &fc, sizeof fc);
        Nvos20 fcl = { .hRoot = hClient, .hObjectOld = hClient };
        esc(conn, NV_ESC_RM_FREE, &fcl, sizeof fcl);
    }
    IOObjectRelease(conn);
    return 0;

fail:
    fprintf(stderr, "aborted\n");
    return 1;
}
