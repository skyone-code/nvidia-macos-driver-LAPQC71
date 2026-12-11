/*
 * rmmsgctl.c — set / clear the RM core's RmMsg debug filter at runtime.
 *
 * Upstream mechanism (ogkm, already implemented by NVIDIA):
 *   NV0000_CTRL_CMD_SYSTEM_DEBUG_RMMSG_CTRL (0x121)
 *   params { cmd(GET=0/SET=1), count, data[512] }  (ctrl0000system.h)
 * This port's RM core implements cliresCtrlCmdSystemDebugCtrlRmMsg_IMPL,
 * reachable through the standard NV_ESC_RM_CONTROL (0x2A) escape on the
 * NVRM/NVAccel user client (selector 1 = sEsc, scalarInput[0] = escape cmd).
 * No kext modification, no reboot.
 *
 * Rules format (ogkm nvlog_printf.c nvDbgRmMsgCheck):
 *   [!]<noun>[:line[-line]][@level][^prefix], comma separated.
 *   noun matches filename/function substrings; @level is a floor: prints with
 *   debuglevel < level are HIDDEN, everything at/above passes. So "kgmmu@1"
 *   lets all INFO-and-above prints whose file/function contains "kgmmu" out.
 *
 * Build: clang rmmsgctl.c -o rmmsgctl -framework IOKit -framework CoreFoundation
 * Usage: sudo ./rmmsgctl GET
 *        sudo ./rmmsgctl SET kgmmu@1,kernelgmmu@1,faultbuf@1,intr@1
 *        sudo ./rmmsgctl SET ""          (clear — back to release silence)
 */
#include <IOKit/IOKitLib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef uint32_t NvU32;
typedef uint32_t NvHandle;
typedef uint64_t NvP64;

#define NV01_ROOT_CLIENT     0x00000041u
#define NV_ESC_RM_ALLOC      0x2Bu
#define NV_ESC_RM_CONTROL    0x2Au
#define SEL_ESC              1u

#define RMMSG_CTRL_CMD       0x121u
#define RMMSG_SET            1u
#define RMMSG_GET            0u
#define RMMSG_SIZE           512u

typedef struct {                 /* NVOS21_PARAMETERS */
    NvHandle hRoot, hObjectParent, hObjectNew;
    int32_t  hClass;
    NvP64    pAllocParms;
    NvU32    paramsSize;
    int32_t  status;
} Nvos21;

typedef struct {                 /* NVOS54_PARAMETERS */
    NvHandle hClient, hObject;
    NvU32    cmd, flags;
    NvP64    params;
    NvU32    paramsSize;
    int32_t  status;
} Nvos54;

typedef struct {                 /* NV0000_CTRL_SYSTEM_DEBUG_RMMSG_CTRL_PARAMS */
    NvU32 cmd;
    NvU32 count;
    unsigned char data[RMMSG_SIZE];
} RmMsgParams;

static io_connect_t openCtl(void)
{
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
    uint32_t type = 0x4E560000u | 0u;          /* the accelerator vends NVRM's ctl client under this type */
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
    if (kr != KERN_SUCCESS) { fprintf(stderr, "esc 0x%02x -> 0x%08x\n", cmd, kr); return -1; }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2 || (strcmp(argv[1], "GET") && strcmp(argv[1], "SET"))) {
        fprintf(stderr, "usage: %s GET | SET <rules|\"\">\n", argv[0]);
        return 2;
    }
    io_connect_t conn = openCtl();
    if (!conn) return 1;

    Nvos21 a = { .hRoot = 0, .hObjectParent = 0, .hObjectNew = 0, .hClass = (uint32_t)(getenv("RMMSG_CLASS") ? strtoul(getenv("RMMSG_CLASS"), NULL, 0) : NV01_ROOT_CLIENT), .paramsSize = 0 };
    if (esc(conn, NV_ESC_RM_ALLOC, &a, sizeof a) || a.status) {
        fprintf(stderr, "client alloc failed: status 0x%x\n", a.status);
        return 1;
    }
    NvHandle hClient = a.hObjectNew;

    RmMsgParams rp;
    memset(&rp, 0, sizeof rp);
    int isSet = strcmp(argv[1], "SET") == 0;
    if (isSet) {
        const char *rules = argc > 2 ? argv[2] : "";
        size_t n = strlen(rules);
        if (n >= RMMSG_SIZE) { fprintf(stderr, "rules too long (max %u)\n", RMMSG_SIZE - 1); return 2; }
        rp.cmd = RMMSG_SET;
        rp.count = (NvU32)n;
        memcpy(rp.data, rules, n);
    } else {
        rp.cmd = RMMSG_GET;
        rp.count = RMMSG_SIZE;
    }

    Nvos54 c = {
        .hClient = hClient, .hObject = hClient,
        .cmd = RMMSG_CTRL_CMD, .flags = 0,
        .params = (NvP64)(uintptr_t)&rp, .paramsSize = sizeof rp,
    };
    if (esc(conn, NV_ESC_RM_CONTROL, &c, sizeof c) || c.status) {
        fprintf(stderr, "RmMsg control failed: status 0x%x (0x121 may require a privileged/root caller)\n", c.status);
        return 1;
    }

    if (isSet) {
        printf("ok  RmMsg set to \"%s\" (active immediately, no reboot)\n", argv[2]);
        printf("    watch: log stream --predicate 'eventMessage CONTAINS \"NVRM\"' | grep -iE 'kgmmu|faultbuf|intr'\n");
        printf("    clear: sudo %s SET \"\"\n", argv[0]);
    } else {
        rp.data[sizeof rp.data - 1] = 0;
        printf("RmMsg = \"%s\"\n", (const char *)rp.data);
    }
    return 0;
}
