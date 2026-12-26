/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#include "nv-xnu.h"
#include <IOKit/IOLib.h>

extern "C" {
#include "nvtypes.h"
#include "nvos.h"
#include "nvmisc.h"
#include "nv-kernel-rmapi-ops.h"
#include "rs_access.h"
void NV_API_CALL rm_kernel_rmapi_op(nvidia_stack_t *sp, void *ops_cmd);
unsigned int nvrm_kapi_mem_handle(const void *mem);
int nvrm_kapi_dev_handles(const void *dev, unsigned int *c, unsigned int *d, unsigned int *s);
}
#define NVRM_SS_KERNEL_ABI 1
#include "nvrm_surfshare_abi.h"

static inline void ssZero(void *p, unsigned long n) { volatile unsigned char *b = (volatile unsigned char *)p; while (n--) *b++ = 0; }

extern "C" int nvrm_surfshare_rm(struct NVRMSurfShareRm *r)
{
    if (!r || r->version != NVRM_SS_RM_VERSION || r->op != NVRM_SS_RM_SHARE_KAPI) { if (r) r->status = NVRM_SS_BAD_VERSION; return 0; }
    unsigned int c = 0, d = 0, s = 0;
    if (!r->kapiDevice || !r->kapiMemory || !nvrm_kapi_dev_handles(r->kapiDevice, &c, &d, &s) || !c) { r->status = NVRM_SS_OFF; return 0; }
    unsigned int m = nvrm_kapi_mem_handle(r->kapiMemory);
    if (!m) { r->status = NVRM_SS_NO_VRAM; return 0; }
    nvidia_kernel_rmapi_ops_t ops; ssZero(&ops, sizeof ops);
    ops.op = NV04_SHARE;
    ops.params.share.hClient = c; ops.params.share.hObject = m;
    ops.params.share.sharePolicy.type = RS_SHARE_TYPE_CLIENT; ops.params.share.sharePolicy.target = r->target;
    ops.params.share.sharePolicy.action = 0;
    RS_ACCESS_MASK_ADD(&ops.params.share.sharePolicy.accessMask, RS_ACCESS_DUP_OBJECT);
    rm_kernel_rmapi_op(NULL, &ops);
    r->status = ops.params.share.status; r->hClient = c; r->hObject = m;
    return 0;
}

#include <sys/sysctl.h>
#include <libkern/OSAtomic.h>
extern "C" volatile unsigned long long nvrm_pageoff_last_runs, nvrm_pageoff_last_pages, nvrm_pageoff_coalesced, nvrm_pageoff_perpage;
extern "C" volatile unsigned long long nvrm_pageoff_last_usec, nvrm_pageoff_max_usec, nvrm_pageoff_total_usec, nvrm_pageoff_count;
extern "C" volatile unsigned long long nvrm_pageoff_lock_total_usec, nvrm_pageoff_lock_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_submit_total_usec, nvrm_pageoff_submit_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_wait_total_usec, nvrm_pageoff_wait_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_destroy_total_usec, nvrm_pageoff_destroy_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_async_begin, nvrm_pageoff_async_done, nvrm_pageoff_async_abort;
extern "C" volatile unsigned long long nvrm_pageoff_async_submit_total_usec, nvrm_pageoff_async_submit_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_async_wait_total_usec, nvrm_pageoff_async_wait_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_async_slot_busy, nvrm_pageoff_async_submit_fail, nvrm_pageoff_async_poll_calls;
extern "C" volatile unsigned long long nvrm_pageoff_async_poll_total_usec, nvrm_pageoff_async_poll_max_usec;
extern "C" volatile unsigned long long nvrm_pageoff_async_interval_last_usec, nvrm_pageoff_async_wait_ewma_usec;
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_runs, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_last_runs, "runs in the last page-off");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_pages, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_last_pages, "pages in the last page-off");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_coalesced, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_coalesced, "page-offs copied per run");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_perpage, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_perpage, "page-offs copied per 4 KB page");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_last_usec, "duration of the last copy-engine page-off in us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_max_usec, "longest copy-engine page-off in us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_count, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_count, "copy-engine page-offs completed");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_lock_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_lock_total_usec, "total RM/GPU lock wait in copy-engine page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_lock_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_lock_max_usec, "longest RM/GPU lock wait in a copy-engine page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_submit_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_submit_total_usec, "total CE submission time in copy-engine page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_submit_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_submit_max_usec, "longest CE submission in a copy-engine page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_wait_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_wait_total_usec, "total CE completion wait in copy-engine page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_wait_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_wait_max_usec, "longest CE completion wait in a copy-engine page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_destroy_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_destroy_total_usec, "total memdesc teardown time in copy-engine page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_destroy_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_destroy_max_usec, "longest memdesc teardown in a copy-engine page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_begin, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_begin, "async page-offs submitted");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_done, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_done, "async page-offs completed");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_abort, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_abort, "async page-offs aborted");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_submit_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_submit_total_usec, "total CE submission time in async page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_submit_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_submit_max_usec, "longest CE submission in an async page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_wait_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_wait_total_usec, "total unlocked CE completion wait in async page-offs, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_wait_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_wait_max_usec, "longest unlocked CE completion wait in an async page-off, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_slot_busy, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_slot_busy, "async page-off begins refused because all async slots were busy");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_submit_fail, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_submit_fail, "async page-off begins failed during CE submission");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_poll_calls, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_poll_calls, "CE completion polls taken in async page-offs");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_poll_total_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_poll_total_usec, "total time spent in CE completion polls, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_poll_max_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_poll_max_usec, "longest single CE completion poll, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_interval_last_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_interval_last_usec, "poll interval chosen for the latest async wait, us");
SYSCTL_QUAD(_debug, OID_AUTO, nvrm_pageoff_async_wait_ewma_usec, CTLFLAG_RD | CTLFLAG_LOCKED, (long long *)&nvrm_pageoff_async_wait_ewma_usec, "EWMA of async wait used to pick the next poll interval, us");
static volatile SInt32 gSsSysctl = 0;
extern "C" NV_STATUS nvrm_ce_copy_to_pages(void *nv, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                           NvU64 length, NvU64 *pUsec);
extern "C" NV_STATUS nvrm_ce_copy_to_pages_begin(void *nv, NvU32 hClient, NvU32 hMemory, const NvU64 *pages, NvU64 pageCount,
                                                 NvU64 length, NvU64 *pUsec, unsigned int *pSlot);
extern "C" NV_STATUS nvrm_ce_copy_to_pages_wait(void *nv, unsigned int slot, NvU64 *pDone, NvU64 *pUsec);
extern "C" void nvrm_ce_copy_to_pages_abort(void *nv, unsigned int slot);
extern "C" int nvrm_surfshare_pageoff(struct NVRMSurfPageoff *p, void *nv)
{
    if (!p || p->version != NVRM_SS_RM_VERSION) { if (p) p->status = NVRM_SS_BAD_VERSION; return 0; }
    if (p->op == NVRM_SS_PAGEOFF_WAIT) {
        NvU64 done = 0, us = 0;
        p->status = nvrm_ce_copy_to_pages_wait(nv, p->slot, &done, &us);
        p->done = (unsigned int)done;
        p->usec = us;
        return 0;
    }
    if (p->op == NVRM_SS_PAGEOFF_ABORT) {
        nvrm_ce_copy_to_pages_abort(nv, p->slot);
        p->status = 0;
        return 0;
    }
    unsigned int c = 0, d = 0, s = 0;
    if (!p->kapiDevice || !p->kapiMemory || !nvrm_kapi_dev_handles(p->kapiDevice, &c, &d, &s) || !c) { p->status = NVRM_SS_OFF; return 0; }
    unsigned int m = nvrm_kapi_mem_handle(p->kapiMemory);
    if (!m) { p->status = NVRM_SS_NO_VRAM; return 0; }
    if (OSCompareAndSwap(0, 1, &gSsSysctl)) {
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_runs); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_pages);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_coalesced); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_perpage);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_count);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_lock_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_lock_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_submit_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_submit_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_wait_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_wait_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_destroy_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_destroy_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_begin); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_done);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_abort);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_submit_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_submit_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_wait_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_wait_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_slot_busy); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_submit_fail);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_poll_calls);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_poll_total_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_poll_max_usec);
        sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_interval_last_usec); sysctl_register_oid(&sysctl__debug_nvrm_pageoff_async_wait_ewma_usec);
    }
    NvU64 us = 0;
    if (p->op == NVRM_SS_PAGEOFF_BEGIN) {
        unsigned int slot = 0;
        p->status = nvrm_ce_copy_to_pages_begin(nv, c, m, (const NvU64 *)p->pages, p->pageCount, p->length, &us, &slot);
        p->slot = slot;
        p->usec = us;
        return 0;
    }
    p->status = nvrm_ce_copy_to_pages(nv, c, m, (const NvU64 *)p->pages, p->pageCount, p->length, &us);
    p->usec = us;
    return 0;
}
