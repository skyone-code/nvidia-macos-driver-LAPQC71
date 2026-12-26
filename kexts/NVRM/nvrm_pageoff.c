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
// Breakdown of the copy-engine page-off: RM/GPU lock wait, CE submission, completion wait, memdesc teardown.
volatile NvU64 nvrm_pageoff_lock_total_usec, nvrm_pageoff_lock_max_usec;
volatile NvU64 nvrm_pageoff_submit_total_usec, nvrm_pageoff_submit_max_usec;
volatile NvU64 nvrm_pageoff_wait_total_usec, nvrm_pageoff_wait_max_usec;
volatile NvU64 nvrm_pageoff_destroy_total_usec, nvrm_pageoff_destroy_max_usec;
// Async copy-engine page-off: submit under the RM/GPU lock, release the locks, then poll/wait for completion.
// Slots are reserved by the caller without any RM lock, so a hybrid display worker can give back the accelerator
// family lock before it waits for the copy engine and let rendering submissions run in parallel with the DMA.
#define NV_PAGEOFF_ASYNC_SLOTS 8
struct NvrmPageoffSlot {
    volatile int busy;
    MEMORY_DESCRIPTOR *pDst;
    NvU64 workId;
    OBJGPU *pGpu;
    NvU64 tBegin;
};
static struct NvrmPageoffSlot gPoSlots[NV_PAGEOFF_ASYNC_SLOTS];
volatile NvU64 nvrm_pageoff_async_begin, nvrm_pageoff_async_done, nvrm_pageoff_async_abort;
volatile NvU64 nvrm_pageoff_async_submit_total_usec, nvrm_pageoff_async_submit_max_usec;
volatile NvU64 nvrm_pageoff_async_wait_total_usec, nvrm_pageoff_async_wait_max_usec;
volatile NvU64 nvrm_pageoff_async_slot_busy, nvrm_pageoff_async_submit_fail, nvrm_pageoff_async_poll_calls;
volatile NvU64 nvrm_pageoff_async_poll_total_usec, nvrm_pageoff_async_poll_max_usec;
volatile NvU64 nvrm_pageoff_async_interval_last_usec, nvrm_pageoff_async_wait_ewma_usec;
// Last observed wait across async page-offs; the next wait polls at a quarter of it (clamped), skipping the first
// immediate poll that always finds a fresh 8 MB copy unfinished. Kept lockless: only the display worker waits, and
// even with concurrent heads a stale value merely changes the sleep length.
static volatile NvU64 g_po_wait_ewma_usec = 1200;

static inline void nvrm_pageoff_add(volatile NvU64 *total, volatile NvU64 *max, NvU64 t0)
{
    const NvU64 us = (osGetMonotonicTimeNs() - t0) / 1000;
    *total += us;
    if (us > *max) *max = us;
}



static int nvrm_pageoff_slot_alloc(void)
{
    for (int i = 0; i < NV_PAGEOFF_ASYNC_SLOTS; i++) {
        if (__sync_bool_compare_and_swap(&gPoSlots[i].busy, 0, 1)) {
            gPoSlots[i].pDst = NULL;
            gPoSlots[i].workId = 0;
            gPoSlots[i].pGpu = NULL;
            gPoSlots[i].tBegin = osGetMonotonicTimeNs();
            return i;
        }
    }
    nvrm_pageoff_async_slot_busy++;
    return -1;
}

static void nvrm_pageoff_slot_free(int slot)
{
    if (slot < 0 || slot >= NV_PAGEOFF_ASYNC_SLOTS) return;
    gPoSlots[slot].pDst = NULL;
    gPoSlots[slot].workId = 0;
    gPoSlots[slot].pGpu = NULL;
    __atomic_store_n(&gPoSlots[slot].busy, 0, __ATOMIC_RELEASE);
}

// Create the destination memdesc and submit one asynchronous copy-engine command. The RM/GPU locks must be held.
static NV_STATUS nvrm_pageoff_submit_locked(OBJGPU *pGpu, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                            NvU64 length, int slot, NvU64 *submitNs)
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
    nvrm_pageoff_coalesced++;
    (void)runs;
    st = memdescCreate(&pDst, pGpu, pageCount * RM_PAGE_SIZE, 0, NV_FALSE, ADDR_SYSMEM, NV_MEMORY_CACHED, MEMDESC_FLAGS_NONE);
    if (st != NV_OK) return st;
    if (runs == 1) {
        memdescDescribe(pDst, ADDR_SYSMEM, pages[0], pageCount * RM_PAGE_SIZE);
    } else {
        memdescFillPages(pDst, 0, (NvU64 *)pages, (NvU32)pageCount, RM_PAGE_SIZE);
    }

    CEUTILS_MEMCOPY_PARAMS p = {0};
    p.pDstMemDesc = pDst;  p.dstOffset = 0;
    p.pSrcMemDesc = pMemory->pMemDesc;  p.srcOffset = 0;
    p.length = length;
    p.flags = NV0050_CTRL_MEMSET_FLAGS_ASYNC;
    NvU64 tSubmit = osGetMonotonicTimeNs();
    st = ceutilsMemcopy(pMemoryManager->pCeUtils, &p);
    const NvU64 submit = osGetMonotonicTimeNs() - tSubmit;
    if (submitNs) *submitNs = submit;
    nvrm_pageoff_async_submit_total_usec += submit / 1000;
    if (submit / 1000 > nvrm_pageoff_async_submit_max_usec) nvrm_pageoff_async_submit_max_usec = submit / 1000;
    if (st != NV_OK || p.submittedWorkId == 0) {
        memdescDestroy(pDst);
        return st != NV_OK ? st : NV_ERR_INVALID_STATE;
    }
    gPoSlots[slot].pDst = pDst;
    gPoSlots[slot].workId = p.submittedWorkId;
    gPoSlots[slot].pGpu = pGpu;
    __atomic_store_n(&gPoSlots[slot].busy, 1, __ATOMIC_RELEASE);
    nvrm_pageoff_async_begin++;
    return NV_OK;
}

// Start an asynchronous copy. Returns the slot to hand to nvrm_ce_copy_to_pages_wait/abort.
NV_STATUS nvrm_ce_copy_to_pages_begin(nv_state_t *nv, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                      NvU64 length, NvU64 *pUsec, unsigned int *pSlot)
{
    THREAD_STATE_NODE threadState;
    NV_STATUS st;
    void *fp;
    nvidia_stack_t *sp = NULL;
    OBJGPU *pGpu = NV_GET_NV_PRIV_PGPU(nv);
    NvU64 t0 = osGetMonotonicTimeNs();

    if (pGpu == NULL || pages == NULL || pageCount == 0 || length == 0 || pSlot == NULL) return NV_ERR_INVALID_ARGUMENT;
    const int slot = nvrm_pageoff_slot_alloc();
    if (slot < 0) return NV_ERR_INSUFFICIENT_RESOURCES;
    NV_ENTER_RM_RUNTIME(sp, fp);
    threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
    NvU64 submitNs = 0;
    if ((st = rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
        if ((st = rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
            nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
            st = nvrm_pageoff_submit_locked(pGpu, hClient, hMemory, pages, pageCount, length, slot, &submitNs);
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        } else {
            nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
        }
        rmapiLockRelease();
    } else {
        nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
    }
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    const NvU64 us = (osGetMonotonicTimeNs() - t0) / 1000;
    if (pUsec) *pUsec = us;
    nvrm_pageoff_last_usec = us;
    nvrm_pageoff_total_usec += us;
    nvrm_pageoff_count++;
    if (us > nvrm_pageoff_max_usec) nvrm_pageoff_max_usec = us;
    if (st == NV_OK) {
        *pSlot = (unsigned int)slot;
    } else {
        nvrm_pageoff_async_submit_fail++;
        nvrm_pageoff_slot_free(slot);
    }
    return st;
}

// Poll without holding any lock across a sleep. Called by WAIT and by POLL. Destruction also happens under the lock.
static NV_STATUS nvrm_pageoff_poll_once(int slot, int *complete, NvU64 *destroyNs)
{
    OBJGPU *pGpu = gPoSlots[slot].pGpu;
    if (pGpu == NULL) return NV_ERR_INVALID_STATE;
    THREAD_STATE_NODE threadState;
    void *fp;
    nvidia_stack_t *sp = NULL;
    NV_STATUS st = NV_OK;
    int done = 0;
    NvU64 dstart = 0;

    NV_ENTER_RM_RUNTIME(sp, fp);
    threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
    if ((st = rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
        if ((st = rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
            MemoryManager *pMemoryManager = GPU_GET_MEMORY_MANAGER(pGpu);
            CeUtils *pCeUtils = pMemoryManager ? pMemoryManager->pCeUtils : NULL;
            if (pCeUtils == NULL) {
                st = NV_ERR_INVALID_STATE;
            } else if (ceutilsUpdateProgress(pCeUtils) >= gPoSlots[slot].workId) {
                dstart = osGetMonotonicTimeNs();
                if (gPoSlots[slot].pDst) memdescDestroy(gPoSlots[slot].pDst);
                if (destroyNs) *destroyNs = osGetMonotonicTimeNs() - dstart;
                gPoSlots[slot].pDst = NULL;
                done = 1;
            }
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        }
        rmapiLockRelease();
    }
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    if (complete) *complete = done;
    return st;
}

// Wait for the copy to complete. No RM/GPU (or accelerator family) lock is held across the sleeps.
NV_STATUS nvrm_ce_copy_to_pages_wait(nv_state_t *nv, unsigned int slot, NvU64 *pDone, NvU64 *pUsec)
{
    (void)nv;
    if (slot >= NV_PAGEOFF_ASYNC_SLOTS || !__atomic_load_n(&gPoSlots[slot].busy, __ATOMIC_ACQUIRE)) return NV_ERR_INVALID_ARGUMENT;
    const NvU64 tWait = osGetMonotonicTimeNs();
    NV_STATUS st = NV_ERR_TIMEOUT;
    unsigned spins = 0;
    // Every poll maps the CE semaphore page through BAR1 and takes the RM/GPU locks, so the immediate poll after
    // BEGIN only burns that work: an 8 MB copy cannot finish in the few microseconds before it. Sleep before the
    // first poll and pace the rest at a quarter of the recent wait (clamped to 180-300 us): still one check per
    // quarter of the expected copy, fewer lock/BAR1 round trips than the old 0/100/100/250... schedule.
    NvU64 ewma = __atomic_load_n(&g_po_wait_ewma_usec, __ATOMIC_RELAXED);
    unsigned pollUs = (unsigned)(ewma / 4);
    if (pollUs < 180u) pollUs = 180u;
    if (pollUs > 300u) pollUs = 300u;
    nvrm_pageoff_async_interval_last_usec = pollUs;
    for (;;) {
        uint64_t deadline = 0;
        clock_interval_to_deadline(pollUs, 1000, &deadline);
        assert_wait_deadline((void *)&gPoSlots[slot], 0u, deadline);
        thread_block((void *)0);
        int complete = 0;
        NvU64 destroyNs = 0;
        nvrm_pageoff_async_poll_calls++;
        const NvU64 tPoll = osGetMonotonicTimeNs();
        st = nvrm_pageoff_poll_once((int)slot, &complete, &destroyNs);
        const NvU64 pollUsSpent = (osGetMonotonicTimeNs() - tPoll) / 1000;
        nvrm_pageoff_async_poll_total_usec += pollUsSpent;
        if (pollUsSpent > nvrm_pageoff_async_poll_max_usec) nvrm_pageoff_async_poll_max_usec = pollUsSpent;
        if (complete) { st = NV_OK; break; }
        if (st != NV_OK) break;
        if (++spins > 100000) { st = NV_ERR_TIMEOUT; break; }
    }
    if (st != NV_OK && gPoSlots[slot].pDst) {
        // Timed out or failed: release the destination descriptor; the caller quarantines the panel buffer.
        NV_STATUS st2 = nvrm_pageoff_poll_once((int)slot, NULL, NULL);
        (void)st2;
        if (gPoSlots[slot].pDst) {
            THREAD_STATE_NODE threadState;
            void *fp; nvidia_stack_t *sp = NULL;
            OBJGPU *pGpu = gPoSlots[slot].pGpu;
            NV_ENTER_RM_RUNTIME(sp, fp);
            threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
            if (pGpu && rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI) == NV_OK) {
                if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI) == NV_OK) {
                    if (gPoSlots[slot].pDst) { memdescDestroy(gPoSlots[slot].pDst); gPoSlots[slot].pDst = NULL; }
                    rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
                }
                rmapiLockRelease();
            }
            threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
            NV_EXIT_RM_RUNTIME(sp, fp);
        }
    }
    const NvU64 end = osGetMonotonicTimeNs();
    const NvU64 waitUs = (end - tWait) / 1000;
    if (st == NV_OK) {
        const NvU64 next = (ewma * 3 + waitUs) / 4;
        __atomic_store_n(&g_po_wait_ewma_usec, next, __ATOMIC_RELAXED);
        nvrm_pageoff_async_wait_ewma_usec = next;
    }
    nvrm_pageoff_async_wait_total_usec += waitUs;
    if (waitUs > nvrm_pageoff_async_wait_max_usec) nvrm_pageoff_async_wait_max_usec = waitUs;
    if (pUsec) *pUsec = (end - gPoSlots[slot].tBegin) / 1000;
    if (pDone) *pDone = (st == NV_OK);
    if (st == NV_OK) nvrm_pageoff_async_done++;
    nvrm_pageoff_slot_free((int)slot);
    return st;
}

void nvrm_ce_copy_to_pages_abort(nv_state_t *nv, unsigned int slot)
{
    (void)nv;
    if (slot >= NV_PAGEOFF_ASYNC_SLOTS || !__atomic_load_n(&gPoSlots[slot].busy, __ATOMIC_ACQUIRE)) return;
    OBJGPU *pGpu = gPoSlots[slot].pGpu;
    THREAD_STATE_NODE threadState;
    void *fp; nvidia_stack_t *sp = NULL;
    NV_ENTER_RM_RUNTIME(sp, fp);
    threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
    if (pGpu && rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI) == NV_OK) {
        if (rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI) == NV_OK) {
            if (gPoSlots[slot].pDst) { memdescDestroy(gPoSlots[slot].pDst); gPoSlots[slot].pDst = NULL; }
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        }
        rmapiLockRelease();
    }
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    nvrm_pageoff_async_abort++;
    nvrm_pageoff_slot_free((int)slot);
}

static NV_STATUS _nvrmCopyLocked(OBJGPU *pGpu, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount, NvU64 length,
                                 NvU64 *submitNs, NvU64 *waitNs, NvU64 *destroyNs)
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
    NvU64 tSubmit = osGetMonotonicTimeNs();
    st = ceutilsMemcopy(pMemoryManager->pCeUtils, &p);
    if (submitNs) *submitNs = osGetMonotonicTimeNs() - tSubmit;
    NvU64 tWait = osGetMonotonicTimeNs();
    if (st == NV_OK) {
        // Never spin on the CE semaphore in the kernel: the stock blocking path busy-reads the GPU register for the
        // whole DMA (~1.3 ms at P5), which cost the display workloop ~20% of a CPU core. Submit async and sleep in
        // short timed intervals instead. The slice was 200 us; 50 us trims up to 150 us of completion latency per
        // frame on the 144 Hz desktop (the copy itself is ~0.8-1.0 ms).
        const unsigned pollUs = 50;
        NvU32 spins = 0;
        while (ceutilsUpdateProgress(pMemoryManager->pCeUtils) < p.submittedWorkId) {
            if (++spins > 100000) { st = NV_ERR_TIMEOUT; break; }
            uint64_t deadline = 0;
            clock_interval_to_deadline(pollUs, 1000, &deadline);
            assert_wait_deadline((void *)&pDst, 0u, deadline);   // 0 = THREAD_UNINT
            thread_block((void *)0);                          // THREAD_CONTINUE_NULL
        }
    }
    if (waitNs) *waitNs = osGetMonotonicTimeNs() - tWait;
    NvU64 tDestroy = osGetMonotonicTimeNs();
    memdescDestroy(pDst);
    if (destroyNs) *destroyNs = osGetMonotonicTimeNs() - tDestroy;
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
    NvU64 submitNs = 0, waitNs = 0, destroyNs = 0;
    if ((st = rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
        if ((st = rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
            nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
            st = _nvrmCopyLocked(pGpu, hClient, hMemory, pages, pageCount, length, &submitNs, &waitNs, &destroyNs);
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        } else {
            nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
        }
        rmapiLockRelease();
    } else {
        nvrm_pageoff_add(&nvrm_pageoff_lock_total_usec, &nvrm_pageoff_lock_max_usec, t0);
    }
    t1 = osGetMonotonicTimeNs();
    if (pUsec) *pUsec = (t1 - t0) / 1000;
    const NvU64 us = (t1 - t0) / 1000;
    nvrm_pageoff_last_usec = us;
    nvrm_pageoff_total_usec += us;
    nvrm_pageoff_count++;
    if (us > nvrm_pageoff_max_usec) nvrm_pageoff_max_usec = us;
    if (st == NV_OK) {
        const NvU64 su = submitNs / 1000, wa = waitNs / 1000, de = destroyNs / 1000;
        nvrm_pageoff_submit_total_usec += su; if (su > nvrm_pageoff_submit_max_usec) nvrm_pageoff_submit_max_usec = su;
        nvrm_pageoff_wait_total_usec += wa;   if (wa > nvrm_pageoff_wait_max_usec) nvrm_pageoff_wait_max_usec = wa;
        nvrm_pageoff_destroy_total_usec += de; if (de > nvrm_pageoff_destroy_max_usec) nvrm_pageoff_destroy_max_usec = de;
    }
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    return st;
}
