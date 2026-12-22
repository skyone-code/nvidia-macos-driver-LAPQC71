/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

// NVIDIA's open-gpu-kernel-modules headers (third-party) carry their own integer-conversion warnings under the kernel
// compiler's defaults; the exception is scoped to these includes and our code below stays checked.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundef"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wimplicit-int-conversion"
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nv.h>
#include <nv-priv.h>
#include <os/os.h>
#include <osapi.h>
#include "gpu/gpu.h"
#include <core/thread_state.h>
#include <core/locks.h>
#include <mem_mgr/mem.h>
#include "kernel/gpu/mem_mgr/mem_mgr.h"
#include "kernel/gpu/mem_mgr/ce_utils.h"
#include "ctrl/ctrl0050.h"
#include "rmapi/rs_utils.h"
#include "resserv/rs_server.h"
#include "resserv/rs_client.h"
#pragma clang diagnostic pop

// XNU scheduler/clock exports used only for the CE completion sleep. Declared here to keep the RM's own include order
// (pulling Kernel.framework headers into this file changes the system-header resolution of the RM headers).
extern void clock_interval_to_deadline(unsigned int interval, unsigned int scale_factor, unsigned long long *result);
extern int assert_wait_deadline(void *event, unsigned int interruptible, unsigned long long deadline);
extern int thread_block(void *continuation);

NV_STATUS nvrm_ce_copy_to_pages(nv_state_t *nv, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                NvU64 length, NvU64 *pUsec);

volatile NvU64 nvrm_pageoff_last_runs, nvrm_pageoff_last_pages, nvrm_pageoff_coalesced, nvrm_pageoff_perpage;
volatile NvU64 nvrm_pageoff_last_usec, nvrm_pageoff_max_usec, nvrm_pageoff_total_usec, nvrm_pageoff_count;

static NV_STATUS _nvrmCopyLocked(OBJGPU *pGpu, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount, NvU64 length)
{
    MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
    RsClient *pClient = NULL;
    Memory *pMemory = NULL;
    MEMORY_DESCRIPTOR *pDst = NULL;
    NV_STATUS st;

    if (pMemoryManager == NULL) return NV_ERR_INVALID_STATE;
    if (pMemoryManager->pCeUtils == NULL) {
        st = memmgrInitCeUtils(pMemoryManager, NV_FALSE, NV_TRUE);
        if (st != NV_OK) return st;
    }
    st = serverGetClientUnderLock(&g_resServ, hClient, &pClient);
    if (st != NV_OK) return st;
    st = memGetByHandle(pClient, hMemory, &pMemory);
    if (st != NV_OK) return st;
    if (length > memdescGetSize(pMemory->pMemDesc) || length > pageCount * RM_PAGE_SIZE) return NV_ERR_INVALID_ARGUMENT;

    NvU64 runs = 1, i;
    for (i = 1; i < pageCount; i++) if (pages[i] != pages[i - 1] + RM_PAGE_SIZE) runs++;
    nvrm_pageoff_last_runs = runs; nvrm_pageoff_last_pages = pageCount;
    // One copy-engine command with a scatter/gather destination (memdescFillPages). Submitting one memcopy per
    // contiguous run meant hundreds of commands per frame for a fragmented 8 MiB panel buffer (~507 in practice),
    // and their submission overhead dominated the 6.9 ms budget of the 144 Hz panel. The SG form is one command
    // whether the buffer has one run or thousands.
    nvrm_pageoff_coalesced++;
    (void)runs;
    st = memdescCreate(&pDst, pGpu, pageCount * RM_PAGE_SIZE, 0, NV_FALSE, ADDR_SYSMEM, NV_MEMORY_CACHED, MEMDESC_FLAGS_NONE);
    if (st != NV_OK) return st;
    if (runs == 1) {
        // The owned buffer is physically contiguous now: describe it as one region so CE submits one
        // full-size DMA instead of iterating 4 KiB page entries (8 MiB = 2025 push-buffer submissions).
        memdescDescribe(pDst, ADDR_SYSMEM, pages[0], pageCount * RM_PAGE_SIZE);
    } else {
        memdescFillPages(pDst, 0, (NvU64 *)pages, (NvU32)pageCount, RM_PAGE_SIZE);
    }

    CEUTILS_MEMCOPY_PARAMS p = {0};
    p.pDstMemDesc = pDst;  p.dstOffset = 0;
    p.pSrcMemDesc = pMemory->pMemDesc;  p.srcOffset = 0;
    p.length = length;
    p.flags = NV0050_CTRL_MEMSET_FLAGS_ASYNC;
    st = ceutilsMemcopy(pMemoryManager->pCeUtils, &p);
    if (st == NV_OK) {
        // Never spin on the CE semaphore in the kernel: the stock blocking path busy-reads the GPU register for the
        // whole DMA (~1.3 ms at P5), which cost the display workloop ~20% of a CPU core. Submit async and sleep in
        // short timed intervals instead; completion latency grows by at most the 200 us polling slice.
        NvU32 spins = 0;
        while (ceutilsUpdateProgress(pMemoryManager->pCeUtils) < p.submittedWorkId) {
            if (++spins > 100000) { st = NV_ERR_TIMEOUT; break; }
            uint64_t deadline = 0;
            clock_interval_to_deadline(200, 1000, &deadline);
            assert_wait_deadline((void *)&pDst, 0u, deadline);   // 0 = THREAD_UNINT
            thread_block((void *)0);                          // THREAD_CONTINUE_NULL
        }
    }
    memdescDestroy(pDst);
    return st;
}

NV_STATUS nvrm_ce_copy_to_pages(nv_state_t *nv, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                NvU64 length, NvU64 *pUsec)
{
    THREAD_STATE_NODE threadState;
    NV_STATUS st;
    void *fp;
    nvidia_stack_t *sp = NULL;
    NvU64 t0 = 0, t1 = 0;
    OBJGPU *pGpu = NV_GET_NV_PRIV_PGPU(nv);

    if (pGpu == NULL || pages == NULL || pageCount == 0 || length == 0) return NV_ERR_INVALID_ARGUMENT;
    NV_ENTER_RM_RUNTIME(sp, fp);
    threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
    t0 = osGetMonotonicTimeNs();
    if ((st = rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
        if ((st = rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
            st = _nvrmCopyLocked(pGpu, hClient, hMemory, pages, pageCount, length);
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        }
        rmapiLockRelease();
    }
    t1 = osGetMonotonicTimeNs();
    if (pUsec) *pUsec = (t1 - t0) / 1000;
    const NvU64 us = (t1 - t0) / 1000;
    nvrm_pageoff_last_usec = us;
    nvrm_pageoff_total_usec += us;
    nvrm_pageoff_count++;
    if (us > nvrm_pageoff_max_usec) nvrm_pageoff_max_usec = us;
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    return st;
}
